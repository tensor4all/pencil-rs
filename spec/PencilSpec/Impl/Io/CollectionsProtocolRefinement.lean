import Aeneas
import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Io.Agreement
import PencilSpec.Algorithm.Io.AgreementEntry
import PencilSpec.Algorithm.Io.Collections
import PencilSpec.Algorithm.Io.IoFormat
import PencilSpec.Impl.MpiProtocolKernel
import PencilSpec.Impl.Io.IoCommon
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Io.MpiOptionsAndCatalogRefinement
import PencilSpec.Impl.Io.IoDecisionsRefinement
import PencilSpec.Impl.Io.AgreementLocalRefinement
import PencilSpec.Impl.Io.AgreementProtocolRefinement
import PencilSpec.Impl.Io.AgreementEntryRefinement

/-!
# Collection preparation protocols composed under `MpiSemantics` (#445, PR 11e)

Finals for the three collection-preparation protocol declarations:
- `firstIncompatible_final` (`collections.rs::prepare_metadata`: `IoFormat.firstIncompatible`)
- `prepareMembers_final` (`collections.rs::prepare_metadata`: `Collections.prepareMembers`,
  including F16's `agree_prepared` vs `agree_local` branch)
- `prepare_final` (`collections.rs::header`: `Collections.prepare`)
-/

namespace PencilSpec.Impl.Io.CollectionsProtocolRefinement

open Aeneas Aeneas.Std Result
open Finset
open PencilSpec.Spec.Io.IoPersistence
open PencilSpec.Algorithm
open PencilSpec.Algorithm.Io
open PencilSpec.Impl
open PencilSpec.Impl.MpiProtocolKernel
open PencilSpec.Impl.RefinementCommon PencilSpec.Impl.Io.IoCommon
open PencilSpec.Impl.Io.MpiOptionsAndCatalogRefinement
open PencilSpec.Impl.Io.IoDecisionsRefinement
open PencilSpec.Impl.Io.AgreementLocalRefinement
open PencilSpec.Impl.Io.AgreementProtocolRefinement
open PencilSpec.Impl.Io.AgreementEntryRefinement

variable {k : ℕ} [NeZero k]

/-! ## Local helpers and kernel specifications -/

private lemma ok_inj {α : Type} {a b : α} (h : (ok a : Result α) = ok b) : a = b := by
  have hs : (ok a : Result α) ⦃ z => z = a ⦄ := by simp [WP.spec_ok]
  rw [h] at hs
  exact (by simpa [WP.spec_ok] using hs : b = a).symm

private lemma inf'_cast (f : Fin k → ℕ) :
    univ.inf' univ_nonempty (fun s => (f s : ℤ)) = ((univ.inf' univ_nonempty f : ℕ) : ℤ) :=
  (apply_inf'_eq_inf'_comp univ_nonempty (fun n : ℕ => (n : ℤ))
    (fun a b => Nat.cast_min a b)).symm

theorem collection_fixed_header_spec (operation : Std.U64) (count : Std.Usize) :
    ∃ arr : Array Std.U64 5#usize, collection_fixed_header operation count = ok arr ∧
      wireU64 arr.to_slice = [0x494f0000, (operation.val : ℤ), 4, (count.val : ℤ), 1] := by
  have hc := cast_u64_val count
  unfold collection_fixed_header IO_NAMESPACE FORMAT_VERSION
  simp only [lift, bind_ok]
  exact ⟨_, rfl, by simp [wireU64, Array.to_slice, Array.make, hc]⟩

theorem collection_is_empty_spec (count : Std.Usize) :
    collection_is_empty count = ok (decide (count.val = 0)) := by
  unfold collection_is_empty
  congr 1
  rw [decide_eq_decide]
  exact ⟨fun h => by rw [h]; rfl, fun h => UScalar.eq_of_val_eq (by simpa using h)⟩

theorem incompatible_index_spec (reduced : Std.U64)
    (hbound : reduced.val = 2 ^ 64 - 1 ∨ reduced.val ≤ Usize.max) :
    ∃ res : Option Std.Usize, incompatible_index reduced = ok res ∧
      if reduced.val = 2 ^ 64 - 1 then res = none
      else ∃ idx, res = some idx ∧ idx.val = reduced.val := by
  have hmax : core.num.U64.MAX.val = 2 ^ 64 - 1 := by simp [core.num.U64.MAX, U64.rMax]
  unfold incompatible_index
  by_cases heq : reduced = core.num.U64.MAX
  · subst heq
    simp only [↓reduceIte, hmax]
    exact ⟨none, rfl, rfl⟩
  · have hne : reduced.val ≠ 2 ^ 64 - 1 := fun h =>
      heq (UScalar.eq_of_val_eq (h.trans hmax.symm))
    have hle : reduced.val ≤ Usize.max := hbound.resolve_left hne
    rw [ite_eq_right heq]
    simp only [lift, bind_ok, hne, ↓reduceIte]
    exact ⟨some (UScalar.cast .Usize reduced), rfl, UScalar.cast .Usize reduced, rfl,
      cast_to_usize_val reduced hle⟩

private lemma firstIncompatible_bound {count : Std.Usize}
    (compatible : Fin k → Fin count.val → Bool) :
    IoFormat.firstIncompatible compatible = 2 ^ 64 - 1 ∨
      IoFormat.firstIncompatible compatible ≤ Usize.max := by
  have hcmax := usize_val_le_max count
  have hmem : ∃ r : Fin k, IoFormat.firstIncompatible compatible = IoFormat.firstBad (compatible r) := by
    obtain ⟨r, -, hr⟩ := Finset.exists_mem_eq_inf' univ_nonempty (fun s => IoFormat.firstBad (compatible s))
    exact ⟨r, hr⟩
  obtain ⟨r, hr⟩ := hmem
  rw [hr]
  unfold IoFormat.firstBad
  cases hfind : (List.finRange count.val).findIdx? (fun i => !(compatible r i)) with
  | none => left; rfl
  | some idx =>
    right
    obtain ⟨hlt, _, _⟩ := List.findIdx?_eq_some_iff_getElem.mp hfind
    rw [List.length_finRange] at hlt
    simp only [Option.getD_some]
    omega

/-! ## 1. `firstIncompatible` (`collections.rs::prepare_metadata`) -/

/-- **`IoFormat.firstIncompatible`** (`collections.rs::prepare_metadata`): every rank scans its
`count` members with `first_incompatible` (receiving each member's local compatibility via the
`MemberCompatibility` callback) and reduces the `u64` result across ranks via
`MPI_Allreduce(MIN, u64, 1)`. -/
theorem firstIncompatible_final (sem : MpiSemantics k) {C : Type}
    (inst : MpiProtocolKernel.MemberCompatibility C) (members : Fin k → C)
    (count : Std.Usize) (compatible : Fin k → Fin count.val → Bool)
    (hcall : ∀ s (i : Std.Usize) (h : i.val < count.val),
      inst.compatible (members s) i = ok (compatible s ⟨i.val, h⟩))
    (r : Fin k) :
    ∃ bad : Fin k → Std.U64,
      (∀ s, MpiProtocolKernel.first_incompatible inst (members s) count = ok (bad s)) ∧
      ∀ firstBad : Std.U64,
        [(firstBad.val : ℤ)] = sem.allreduceMin (fun s => [((bad s).val : ℤ)]) r →
        firstBad.val = IoFormat.firstIncompatible compatible := by
  choose bad hbad hval using fun s => firstBad_final inst (members s) count (compatible s) (hcall s)
  refine ⟨bad, hbad, fun firstBad hred => ?_⟩
  rw [sem.allreduceMin_lanes 1 _ (fun _ => rfl) r] at hred
  simp only [List.ofFn_succ, List.ofFn_zero, List.cons.injEq, and_true] at hred
  have hmin : (firstBad.val : ℤ) =
      ((univ.inf' univ_nonempty fun s => IoFormat.firstBad (compatible s) : ℕ) : ℤ) := by
    rw [hred, ← inf'_cast]; simp [hval]
  exact Int.ofNat.inj hmin

/-! ## 2. `prepareMembers` (`collections.rs::prepare_metadata`) -/

/-- **`Collections.prepareMembers`** (`collections.rs::prepare_metadata`): staged in execution
order across:
1. member compatibility scan (`member_compatible` inside `first_incompatible`),
   `MPI_Allreduce(MIN, u64, 1)`, and `incompatible_index`;
2. combined-shape / preflight agreement: `agree_prepared` (`preparation_state_word`,
   `MPI_Allreduce(MAX, i32, 1)`, `preparation_outcome`) when `preflight = true` (MPI collections),
   and `agree_local` (`phase_word`, `MPI_Allreduce(MIN, i32, 1)`, `phase_passed`) when
   `preflight = false` (HDF5 collections, F16);
3. `descriptor_agreement`;
4. `agree_decomposition` (`agree_controls` on `axes` with `mode = 0`, `count = 0`). -/
theorem prepareMembers_final (sem : MpiSemantics k) (ranks : Std.U64) (hranks : ranks.val = k)
    {N M : ℕ} (count : Std.Usize) [NeZero count.val] (preflight : Bool)
    (calls : Fin k → Collections.Call N M count.val)
    {C : Type} (inst : MpiProtocolKernel.MemberCompatibility C) (members : Fin k → C)
    (sameComm sameLayout : Fin k → Fin count.val → Bool)
    (firstExtra : Fin k → Slice Std.Usize)
    (memExtra : Fin k → Fin count.val → Slice Std.Usize)
    (firstLen : Fin k → Std.Usize)
    (memLen : Fin k → Fin count.val → Std.Usize)
    (hcomm : ∀ s i, sameComm s i = (((calls s).members i).communicator == (calls s).communicator))
    (hlayout : ∀ s i, sameLayout s i ↔
      PencilSpec.Spec.Array.ArrayOps.SameLayout ((calls s).members 0).layout ((calls s).members i).layout)
    (hfirstExtra : ∀ s, vals (firstExtra s) = ((calls s).members 0).extra)
    (hmemExtra : ∀ s i, vals (memExtra s i) = ((calls s).members i).extra)
    (hfirstLen : ∀ s, (firstLen s).val = ((calls s).members 0).localLen)
    (hmemLen : ∀ s i, (memLen s i).val = ((calls s).members i).localLen)
    (hcall : ∀ s (i : Std.Usize) (hi : i.val < count.val),
      inst.compatible (members s) i =
        member_compatible (sameComm s ⟨i.val, hi⟩) (sameLayout s ⟨i.val, hi⟩)
          (firstExtra s) (memExtra s ⟨i.val, hi⟩) (firstLen s) (memLen s ⟨i.val, hi⟩))
    (r : Fin k) :
    ∃ bad : Fin k → Std.U64,
      (∀ s, MpiProtocolKernel.first_incompatible inst (members s) count = ok (bad s)) ∧
      ∀ firstBad : Std.U64,
        [(firstBad.val : ℤ)] = sem.allreduceMin (fun s => [((bad s).val : ℤ)]) r →
        ∃ badIdx, incompatible_index firstBad = ok badIdx ∧
          match badIdx with
          | some idx =>
              idx.val = IoFormat.firstIncompatible (fun s => (calls s).compatible) ∧
              Collections.prepareMembers preflight calls r = .error (.incompatible idx.val)
          | none =>
              -- Stage 2: `agree_prepared` (`preflight = true`) or `agree_local` (`preflight = false`)
              (if preflight then
                ∃ wShape : Fin k → Std.I32,
                  (∀ s, preparation_state_word (preparationLocalOf (calls s).shape) = ok (wShape s)) ∧
                  ∀ redShape : Std.I32,
                    [redShape.val] = sem.allreduceMax (fun s => [(wShape s).val]) r →
                    ∃ shapeOut, preparation_outcome redShape = ok shapeOut ∧
                      match shapeOut with
                      | .PriorityLimit =>
                          Collections.prepareMembers true calls r = .error (.io .sizeLimit)
                      | .Precondition =>
                          Collections.prepareMembers true calls r =
                            .error (.io (match (calls r).shape with
                              | some (.other e) => e
                              | _ => .collectivePrecondition))
                      | .Ok =>
                        -- Stage 3: `descriptor_agreement`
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
                                    Collections.prepareMembers true calls r =
                                      .error (.io (match built r with
                                        | .error e => e
                                        | .ok _ => .collectiveDescriptorMismatch))
                                  else
                                    match built r with
                                    | .error e => Collections.prepareMembers true calls r = .error (.io e)
                                    | .ok _ =>
                                      ∀ desc : Fin k → Slice Std.U8,
                                        (∀ s, built s = .ok (toBytes (desc s))) →
                                        ∃ lim, allgather_total (desc r).len ranks = ok lim ∧
                                          match lim with
                                          | .Err _ => Collections.prepareMembers true calls r = .error (.io .sizeLimit)
                                          | .Ok total =>
                                              total.val = (desc r).length * k ∧
                                              ∃ wDesc : Fin k → Std.I32,
                                                (∀ s, phase_word (calls s).primary.allocates = ok (wDesc s)) ∧
                                                ∀ redDesc : Std.I32,
                                                  [redDesc.val] = sem.allreduceMin (fun s => [(wDesc s).val]) r →
                                                  ∃ descAllocOk, phase_passed redDesc = ok descAllocOk ∧
                                                    if !descAllocOk then
                                                      Collections.prepareMembers true calls r =
                                                        .error (.io (if (calls r).primary.allocates then
                                                          .collectivePrecondition else .allocationFailed))
                                                    else
                                                      ∀ gathered : Slice Std.U8,
                                                        wireU8 gathered = sem.allgather (fun s => wireU8 (desc s)) r →
                                                        ∃ descEq, gathered_chunks_equal gathered (desc r) = ok descEq ∧
                                                          if !descEq then
                                                            Collections.prepareMembers true calls r =
                                                              .error (.io .collectiveDescriptorMismatch)
                                                          else
                                                            -- Stage 4: `agree_decomposition` (`axes`)
                                                            ∀ {HA : Type} (instA : OptionHints HA) (hA : Fin k → HA)
                                                              (axesExtra : Fin k → Slice Std.U64)
                                                              (max_key_a max_val_a : Fin k → Std.Usize),
                                                              (∀ s, (calls s).axes.extra = (axesExtra s).val.map (·.val)) →
                                                              (∀ s, HintBytes instA (hA s) []) →
                                                              ∀ (outA : ∀ (s : Fin k) (sz : Std.Usize),
                                                                  (calls s).axes.size = some sz.val →
                                                                  (calls s).axes.builds = true → Slice Std.U8),
                                                                (∀ s sz hs hb, (outA s sz hs hb).length = sz.val) →
                                                                ∃ (localResA : Fin k → Except PreAgreementError Agreement.Bytes)
                                                                  (wBuildA : Fin k → Std.I32),
                                                                  (∀ s,
                                                                    (∃ srA, options_descriptor_size instA (axesExtra s).len (hA s) 0#usize = ok srA ∧
                                                                      match srA with
                                                                      | .Err _ => localResA s = .error .sizeLimit
                                                                      | .Ok szA =>
                                                                          ∃ hsA : (calls s).axes.size = some szA.val,
                                                                            if hbA : (calls s).axes.builds then
                                                                              ∃ validA outA',
                                                                                write_options_descriptor instA
                                                                                  (outA s szA hsA hbA) 0#u64
                                                                                  (axesExtra s) (hA s) 0#usize
                                                                                  (max_key_a s) (max_val_a s) =
                                                                                    ok (validA, outA') ∧
                                                                                localResA s =
                                                                                  if validA then .ok (toBytes outA')
                                                                                  else .error .invalidInput
                                                                            else
                                                                              localResA s = .error .allocationFailed) ∧
                                                                    phase_word (localResA s).isOk = ok (wBuildA s)) ∧
                                                                  ∀ redBuildA : Std.I32,
                                                                    [redBuildA.val] = sem.allreduceMin (fun s => [(wBuildA s).val]) r →
                                                                    ∃ allBuiltA, phase_passed redBuildA = ok allBuiltA ∧
                                                                      if !allBuiltA then
                                                                        Collections.prepareMembers true calls r =
                                                                          .error (.io (match localResA r with
                                                                            | .error e => e
                                                                            | .ok _ => .collectivePrecondition))
                                                                      else
                                                                        ∀ descA : Fin k → Slice Std.U8,
                                                                          (∀ s, localResA s = .ok (toBytes (descA s))) →
                                                                          ∀ lenSliceA : Fin k → Slice Std.U64,
                                                                            (∀ s, wireU64 (lenSliceA s) = [((descA s).length : ℤ)]) →
                                                                            ∀ minLenA maxLenA : Slice Std.U64,
                                                                              wireU64 minLenA = sem.allreduceMin (fun s => wireU64 (lenSliceA s)) r →
                                                                              wireU64 maxLenA = sem.allreduceMax (fun s => wireU64 (lenSliceA s)) r →
                                                                              ∃ lenEqA, values_equal_u64 minLenA maxLenA = ok lenEqA ∧
                                                                                if !lenEqA then
                                                                                  Collections.prepareMembers true calls r =
                                                                                    .error (.io .collectiveDescriptorMismatch)
                                                                                else
                                                                                  ∃ limA, allgather_total (descA r).len ranks = ok limA ∧
                                                                                    match limA with
                                                                                    | .Err _ => Collections.prepareMembers true calls r = .error (.io .sizeLimit)
                                                                                    | .Ok totalA =>
                                                                                        totalA.val = (descA r).length * k ∧
                                                                                        ∃ wAllocA : Fin k → Std.I32,
                                                                                          (∀ s, phase_word (calls s).axes.allocates = ok (wAllocA s)) ∧
                                                                                          ∀ redAllocA : Std.I32,
                                                                                            [redAllocA.val] = sem.allreduceMin (fun s => [(wAllocA s).val]) r →
                                                                                            ∃ allocOkA, phase_passed redAllocA = ok allocOkA ∧
                                                                                              if !allocOkA then
                                                                                                Collections.prepareMembers true calls r =
                                                                                                  .error (.io (if (calls r).axes.allocates then
                                                                                                    .collectivePrecondition else .allocationFailed))
                                                                                              else
                                                                                                ∀ gatheredA : Slice Std.U8,
                                                                                                  wireU8 gatheredA = sem.allgather (fun s => wireU8 (descA s)) r →
                                                                                                  ∃ eqA, gathered_chunks_equal gatheredA (descA r) = ok eqA ∧
                                                                                                    Collections.prepareMembers true calls r =
                                                                                                      if eqA then .ok (calls r).dims
                                                                                                      else .error (.io .collectiveDescriptorMismatch)
              else
                ∃ wShape : Fin k → Std.I32,
                  (∀ s, phase_word (((calls s).shape).isNone) = ok (wShape s)) ∧
                  ∀ redShape : Std.I32,
                    [redShape.val] = sem.allreduceMin (fun s => [(wShape s).val]) r →
                    ∃ shapeOk, phase_passed redShape = ok shapeOk ∧
                      if !shapeOk then
                        Collections.prepareMembers false calls r =
                          .error (.io (((calls r).shape.map fun
                            | .byteLimit => .sizeLimit
                            | .other e => e).getD .collectivePrecondition))
                      else
                        -- Stage 3: `descriptor_agreement`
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
                                    Collections.prepareMembers false calls r =
                                      .error (.io (match built r with
                                        | .error e => e
                                        | .ok _ => .collectiveDescriptorMismatch))
                                  else
                                    match built r with
                                    | .error e => Collections.prepareMembers false calls r = .error (.io e)
                                    | .ok _ =>
                                      ∀ desc : Fin k → Slice Std.U8,
                                        (∀ s, built s = .ok (toBytes (desc s))) →
                                        ∃ lim, allgather_total (desc r).len ranks = ok lim ∧
                                          match lim with
                                          | .Err _ => Collections.prepareMembers false calls r = .error (.io .sizeLimit)
                                          | .Ok total =>
                                              total.val = (desc r).length * k ∧
                                              ∃ wDesc : Fin k → Std.I32,
                                                (∀ s, phase_word (calls s).primary.allocates = ok (wDesc s)) ∧
                                                ∀ redDesc : Std.I32,
                                                  [redDesc.val] = sem.allreduceMin (fun s => [(wDesc s).val]) r →
                                                  ∃ descAllocOk, phase_passed redDesc = ok descAllocOk ∧
                                                    if !descAllocOk then
                                                      Collections.prepareMembers false calls r =
                                                        .error (.io (if (calls r).primary.allocates then
                                                          .collectivePrecondition else .allocationFailed))
                                                    else
                                                      ∀ gathered : Slice Std.U8,
                                                        wireU8 gathered = sem.allgather (fun s => wireU8 (desc s)) r →
                                                        ∃ descEq, gathered_chunks_equal gathered (desc r) = ok descEq ∧
                                                          if !descEq then
                                                            Collections.prepareMembers false calls r =
                                                              .error (.io .collectiveDescriptorMismatch)
                                                          else
                                                            -- Stage 4: `agree_decomposition` (`axes`)
                                                            ∀ {HA : Type} (instA : OptionHints HA) (hA : Fin k → HA)
                                                              (axesExtra : Fin k → Slice Std.U64)
                                                              (max_key_a max_val_a : Fin k → Std.Usize),
                                                              (∀ s, (calls s).axes.extra = (axesExtra s).val.map (·.val)) →
                                                              (∀ s, HintBytes instA (hA s) []) →
                                                              ∀ (outA : ∀ (s : Fin k) (sz : Std.Usize),
                                                                  (calls s).axes.size = some sz.val →
                                                                  (calls s).axes.builds = true → Slice Std.U8),
                                                                (∀ s sz hs hb, (outA s sz hs hb).length = sz.val) →
                                                                ∃ (localResA : Fin k → Except PreAgreementError Agreement.Bytes)
                                                                  (wBuildA : Fin k → Std.I32),
                                                                  (∀ s,
                                                                    (∃ srA, options_descriptor_size instA (axesExtra s).len (hA s) 0#usize = ok srA ∧
                                                                      match srA with
                                                                      | .Err _ => localResA s = .error .sizeLimit
                                                                      | .Ok szA =>
                                                                          ∃ hsA : (calls s).axes.size = some szA.val,
                                                                            if hbA : (calls s).axes.builds then
                                                                              ∃ validA outA',
                                                                                write_options_descriptor instA
                                                                                  (outA s szA hsA hbA) 0#u64
                                                                                  (axesExtra s) (hA s) 0#usize
                                                                                  (max_key_a s) (max_val_a s) =
                                                                                    ok (validA, outA') ∧
                                                                                localResA s =
                                                                                  if validA then .ok (toBytes outA')
                                                                                  else .error .invalidInput
                                                                            else
                                                                              localResA s = .error .allocationFailed) ∧
                                                                    phase_word (localResA s).isOk = ok (wBuildA s)) ∧
                                                                  ∀ redBuildA : Std.I32,
                                                                    [redBuildA.val] = sem.allreduceMin (fun s => [(wBuildA s).val]) r →
                                                                    ∃ allBuiltA, phase_passed redBuildA = ok allBuiltA ∧
                                                                      if !allBuiltA then
                                                                        Collections.prepareMembers false calls r =
                                                                          .error (.io (match localResA r with
                                                                            | .error e => e
                                                                            | .ok _ => .collectivePrecondition))
                                                                      else
                                                                        ∀ descA : Fin k → Slice Std.U8,
                                                                          (∀ s, localResA s = .ok (toBytes (descA s))) →
                                                                          ∀ lenSliceA : Fin k → Slice Std.U64,
                                                                            (∀ s, wireU64 (lenSliceA s) = [((descA s).length : ℤ)]) →
                                                                            ∀ minLenA maxLenA : Slice Std.U64,
                                                                              wireU64 minLenA = sem.allreduceMin (fun s => wireU64 (lenSliceA s)) r →
                                                                              wireU64 maxLenA = sem.allreduceMax (fun s => wireU64 (lenSliceA s)) r →
                                                                              ∃ lenEqA, values_equal_u64 minLenA maxLenA = ok lenEqA ∧
                                                                                if !lenEqA then
                                                                                  Collections.prepareMembers false calls r =
                                                                                    .error (.io .collectiveDescriptorMismatch)
                                                                                else
                                                                                  ∃ limA, allgather_total (descA r).len ranks = ok limA ∧
                                                                                    match limA with
                                                                                    | .Err _ => Collections.prepareMembers false calls r = .error (.io .sizeLimit)
                                                                                    | .Ok totalA =>
                                                                                        totalA.val = (descA r).length * k ∧
                                                                                        ∃ wAllocA : Fin k → Std.I32,
                                                                                          (∀ s, phase_word (calls s).axes.allocates = ok (wAllocA s)) ∧
                                                                                          ∀ redAllocA : Std.I32,
                                                                                            [redAllocA.val] = sem.allreduceMin (fun s => [(wAllocA s).val]) r →
                                                                                            ∃ allocOkA, phase_passed redAllocA = ok allocOkA ∧
                                                                                              if !allocOkA then
                                                                                                Collections.prepareMembers false calls r =
                                                                                                  .error (.io (if (calls r).axes.allocates then
                                                                                                    .collectivePrecondition else .allocationFailed))
                                                                                              else
                                                                                                ∀ gatheredA : Slice Std.U8,
                                                                                                  wireU8 gatheredA = sem.allgather (fun s => wireU8 (descA s)) r →
                                                                                                  ∃ eqA, gathered_chunks_equal gatheredA (descA r) = ok eqA ∧
                                                                                                    Collections.prepareMembers false calls r =
                                                                                                      if eqA then .ok (calls r).dims
                                                                                                      else .error (.io .collectiveDescriptorMismatch)) := by
  have hcall' : ∀ s (i : Std.Usize) (hi : i.val < count.val),
      inst.compatible (members s) i = ok ((calls s).compatible ⟨i.val, hi⟩) := by
    intro s i hi
    rw [hcall s i hi]
    exact member_compatible_final (calls s) ⟨i.val, hi⟩
      (sameComm s ⟨i.val, hi⟩) (sameLayout s ⟨i.val, hi⟩)
      (firstExtra s) (memExtra s ⟨i.val, hi⟩) (firstLen s) (memLen s ⟨i.val, hi⟩)
      (hcomm s ⟨i.val, hi⟩) (hlayout s ⟨i.val, hi⟩)
      (hfirstExtra s) (hmemExtra s ⟨i.val, hi⟩) (hfirstLen s) (hmemLen s ⟨i.val, hi⟩)
  obtain ⟨bad, hbad, hred⟩ :=
    firstIncompatible_final sem inst members count (fun s => (calls s).compatible) hcall' r
  refine ⟨bad, hbad, fun firstBad hfirstBad => ?_⟩
  have hfb : firstBad.val = IoFormat.firstIncompatible (fun s => (calls s).compatible) :=
    hred firstBad hfirstBad
  have hbound : firstBad.val = 2 ^ 64 - 1 ∨ firstBad.val ≤ Usize.max := by
    rw [hfb]; exact firstIncompatible_bound (fun s => (calls s).compatible)
  obtain ⟨badIdx, hbadIdx, hbadSpec⟩ := incompatible_index_spec firstBad hbound
  refine ⟨badIdx, hbadIdx, ?_⟩
  by_cases hmax : firstBad.val = 2 ^ 64 - 1
  · simp only [hmax, ↓reduceIte] at hbadSpec
    subst hbadSpec
    have hcomp_ok : IoFormat.firstIncompatible (fun s => (calls s).compatible) = 2 ^ 64 - 1 :=
      hfb.symm.trans hmax
    -- Helper for stages 3 + 4 once stage 2 succeeded:
    have htail : ∀ (pf : Bool),
        (if pf then AgreementEntry.agreePrepared (fun s => (calls s).shape) r
         else AgreementEntry.agreeLocal (fun s => (calls s).shape.map fun
           | .byteLimit => .sizeLimit | .other e => e) r) = .ok () →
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
                    Collections.prepareMembers pf calls r =
                      .error (.io (match built r with
                        | .error e => e
                        | .ok _ => .collectiveDescriptorMismatch))
                  else
                    match built r with
                    | .error e => Collections.prepareMembers pf calls r = .error (.io e)
                    | .ok _ =>
                      ∀ desc : Fin k → Slice Std.U8,
                        (∀ s, built s = .ok (toBytes (desc s))) →
                        ∃ lim, allgather_total (desc r).len ranks = ok lim ∧
                          match lim with
                          | .Err _ => Collections.prepareMembers pf calls r = .error (.io .sizeLimit)
                          | .Ok total =>
                              total.val = (desc r).length * k ∧
                              ∃ wDesc : Fin k → Std.I32,
                                (∀ s, phase_word (calls s).primary.allocates = ok (wDesc s)) ∧
                                ∀ redDesc : Std.I32,
                                  [redDesc.val] = sem.allreduceMin (fun s => [(wDesc s).val]) r →
                                  ∃ descAllocOk, phase_passed redDesc = ok descAllocOk ∧
                                    if !descAllocOk then
                                      Collections.prepareMembers pf calls r =
                                        .error (.io (if (calls r).primary.allocates then
                                          .collectivePrecondition else .allocationFailed))
                                    else
                                      ∀ gathered : Slice Std.U8,
                                        wireU8 gathered = sem.allgather (fun s => wireU8 (desc s)) r →
                                        ∃ descEq, gathered_chunks_equal gathered (desc r) = ok descEq ∧
                                          if !descEq then
                                            Collections.prepareMembers pf calls r =
                                              .error (.io .collectiveDescriptorMismatch)
                                          else
                                            ∀ {HA : Type} (instA : OptionHints HA) (hA : Fin k → HA)
                                              (axesExtra : Fin k → Slice Std.U64)
                                              (max_key_a max_val_a : Fin k → Std.Usize),
                                              (∀ s, (calls s).axes.extra = (axesExtra s).val.map (·.val)) →
                                              (∀ s, HintBytes instA (hA s) []) →
                                              ∀ (outA : ∀ (s : Fin k) (sz : Std.Usize),
                                                  (calls s).axes.size = some sz.val →
                                                  (calls s).axes.builds = true → Slice Std.U8),
                                                (∀ s sz hs hb, (outA s sz hs hb).length = sz.val) →
                                                ∃ (localResA : Fin k → Except PreAgreementError Agreement.Bytes)
                                                  (wBuildA : Fin k → Std.I32),
                                                  (∀ s,
                                                    (∃ srA, options_descriptor_size instA (axesExtra s).len (hA s) 0#usize = ok srA ∧
                                                      match srA with
                                                      | .Err _ => localResA s = .error .sizeLimit
                                                      | .Ok szA =>
                                                          ∃ hsA : (calls s).axes.size = some szA.val,
                                                            if hbA : (calls s).axes.builds then
                                                              ∃ validA outA',
                                                                write_options_descriptor instA
                                                                  (outA s szA hsA hbA) 0#u64
                                                                  (axesExtra s) (hA s) 0#usize
                                                                  (max_key_a s) (max_val_a s) =
                                                                    ok (validA, outA') ∧
                                                                localResA s =
                                                                  if validA then .ok (toBytes outA')
                                                                  else .error .invalidInput
                                                            else
                                                              localResA s = .error .allocationFailed) ∧
                                                    phase_word (localResA s).isOk = ok (wBuildA s)) ∧
                                                  ∀ redBuildA : Std.I32,
                                                    [redBuildA.val] = sem.allreduceMin (fun s => [(wBuildA s).val]) r →
                                                    ∃ allBuiltA, phase_passed redBuildA = ok allBuiltA ∧
                                                      if !allBuiltA then
                                                        Collections.prepareMembers pf calls r =
                                                          .error (.io (match localResA r with
                                                            | .error e => e
                                                            | .ok _ => .collectivePrecondition))
                                                      else
                                                        ∀ descA : Fin k → Slice Std.U8,
                                                          (∀ s, localResA s = .ok (toBytes (descA s))) →
                                                          ∀ lenSliceA : Fin k → Slice Std.U64,
                                                            (∀ s, wireU64 (lenSliceA s) = [((descA s).length : ℤ)]) →
                                                            ∀ minLenA maxLenA : Slice Std.U64,
                                                              wireU64 minLenA = sem.allreduceMin (fun s => wireU64 (lenSliceA s)) r →
                                                              wireU64 maxLenA = sem.allreduceMax (fun s => wireU64 (lenSliceA s)) r →
                                                              ∃ lenEqA, values_equal_u64 minLenA maxLenA = ok lenEqA ∧
                                                                if !lenEqA then
                                                                  Collections.prepareMembers pf calls r =
                                                                    .error (.io .collectiveDescriptorMismatch)
                                                                else
                                                                  ∃ limA, allgather_total (descA r).len ranks = ok limA ∧
                                                                    match limA with
                                                                    | .Err _ => Collections.prepareMembers pf calls r = .error (.io .sizeLimit)
                                                                    | .Ok totalA =>
                                                                        totalA.val = (descA r).length * k ∧
                                                                        ∃ wAllocA : Fin k → Std.I32,
                                                                          (∀ s, phase_word (calls s).axes.allocates = ok (wAllocA s)) ∧
                                                                          ∀ redAllocA : Std.I32,
                                                                            [redAllocA.val] = sem.allreduceMin (fun s => [(wAllocA s).val]) r →
                                                                            ∃ allocOkA, phase_passed redAllocA = ok allocOkA ∧
                                                                              if !allocOkA then
                                                                                Collections.prepareMembers pf calls r =
                                                                                  .error (.io (if (calls r).axes.allocates then
                                                                                    .collectivePrecondition else .allocationFailed))
                                                                              else
                                                                                ∀ gatheredA : Slice Std.U8,
                                                                                  wireU8 gatheredA = sem.allgather (fun s => wireU8 (descA s)) r →
                                                                                  ∃ eqA, gathered_chunks_equal gatheredA (descA r) = ok eqA ∧
                                                                                    Collections.prepareMembers pf calls r =
                                                                                      if eqA then .ok (calls r).dims
                                                                                      else .error (.io .collectiveDescriptorMismatch) := by
      intro pf hshape_ok op path shape extra grid decomposition permutation type_code width
        hop hpath hshape hextra hgrid hdecomp hperm htype hwidth out hout
      have hpm_step : Collections.prepareMembers pf calls r = (do
          (Agreement.descriptorAgreement (fun s => (calls s).primary) r).mapError .io
          (Agreement.agreeControls (fun s => (calls s).axes) r).mapError .io
          return (calls r).dims) := by
        unfold Collections.prepareMembers
        dsimp only
        rw [ite_eq_right (not_not.mpr hcomp_ok)]
        cases pf with
        | true =>
          simp only [↓reduceIte] at hshape_ok ⊢
          rw [hshape_ok]; rfl
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte] at hshape_ok ⊢
          change (AgreementEntry.agreeLocal (fun s => (calls s).shape.map fun
            | .byteLimit => .sizeLimit | .other e => e) r).mapError Collections.CollectionError.io >>= _ = _
          rw [hshape_ok]; rfl
      obtain ⟨built, localLen, fixed, hstageD, hrestD⟩ :=
        descriptorAgreement_final sem ranks hranks (fun s => (calls s).primary) op
          shape extra grid decomposition permutation type_code width path
          hop hshape hextra hgrid hdecomp hperm htype hwidth hpath out hout r
      refine ⟨built, localLen, fixed, hstageD, fun minFixed maxFixed hminF hmaxF => ?_⟩
      obtain ⟨fixedEq, hfixedEq, hbrD1⟩ := hrestD minFixed maxFixed hminF hmaxF
      refine ⟨fixedEq, hfixedEq, ?_⟩
      cases fixedEq with
      | false =>
        simp only [Bool.not_false, ↓reduceIte] at hbrD1 ⊢
        rw [hpm_step, hbrD1]; cases built r <;> rfl
      | true =>
        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbrD1 ⊢
        cases hbr : built r with
        | error e => rw [hbr] at hbrD1; rw [hpm_step, hbrD1]; rfl
        | ok bytes_r =>
          rw [hbr] at hbrD1
          intro desc hdesc
          obtain ⟨lim, hlim, hbrD2⟩ := hbrD1 desc hdesc
          refine ⟨lim, hlim, ?_⟩
          cases lim with
          | Err e => rw [hpm_step, hbrD2]; rfl
          | Ok total =>
            obtain ⟨htot, wDesc, hwDesc, hbrD3⟩ := hbrD2
            refine ⟨htot, wDesc, hwDesc, fun redDesc hredDesc => ?_⟩
            obtain ⟨descAllocOk, hdescAllocOk, hbrD4⟩ := hbrD3 redDesc hredDesc
            refine ⟨descAllocOk, hdescAllocOk, ?_⟩
            cases descAllocOk with
            | false =>
              simp only [Bool.not_false, Bool.false_eq_true, ↓reduceIte] at hbrD4 ⊢
              rw [hpm_step, hbrD4]; cases (calls r).primary.allocates <;> rfl
            | true =>
              simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbrD4 ⊢
              intro gathered hgathered
              obtain ⟨descEq, hdescEq, hbrD5⟩ := hbrD4 gathered hgathered
              refine ⟨descEq, hdescEq, ?_⟩
              cases descEq with
              | false =>
                simp only [Bool.not_false, Bool.false_eq_true, ↓reduceIte] at hbrD5 ⊢
                rw [hpm_step, hbrD5]; rfl
              | true =>
                simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbrD5 ⊢
                intro HA instA hA axesExtra max_key_a max_val_a hextraA hansA outA houtA
                let axesCalls : Fin k → Agreement.Controls :=
                  fun s => { (calls s).axes with
                    maxKey := (max_key_a s).val, maxVal := (max_val_a s).val }
                have haxes_irrel : Agreement.agreeControls axesCalls r =
                    Agreement.agreeControls (fun s => (calls s).axes) r :=
                  agreeControls_no_hints_max_irrel (fun s => (calls s).axes)
                    (fun _ => rfl) (fun s => (max_key_a s).val) (fun s => (max_val_a s).val) r
                obtain ⟨localResA, wBuildA, hstageA, hrestA⟩ :=
                  agreeControls_final sem ranks hranks instA hA axesCalls
                    (fun _ => 0#u64) axesExtra (fun _ => 0#usize) max_key_a max_val_a
                    (fun _ => rfl) hextraA (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
                    hansA outA houtA r
                refine ⟨localResA, wBuildA, hstageA, fun redBuildA hredBuildA => ?_⟩
                obtain ⟨allBuiltA, hallBuiltA, hbrA1⟩ := hrestA redBuildA hredBuildA
                refine ⟨allBuiltA, hallBuiltA, ?_⟩
                cases allBuiltA with
                | false =>
                  simp only [Bool.not_false, ↓reduceIte] at hbrA1 ⊢
                  rw [hpm_step, hbrD5]
                  simp only [Except.mapError, Bind.bind, Except.bind, ← haxes_irrel, hbrA1]
                  cases localResA r <;> rfl
                | true =>
                  simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbrA1 ⊢
                  intro descA hdescA lenSliceA hlenSliceA minLenA maxLenA hminLenA hmaxLenA
                  obtain ⟨lenEqA, hlenEqA, hbrA2⟩ :=
                    hbrA1 descA hdescA lenSliceA hlenSliceA minLenA maxLenA hminLenA hmaxLenA
                  refine ⟨lenEqA, hlenEqA, ?_⟩
                  cases lenEqA with
                  | false =>
                    simp only [Bool.not_false, ↓reduceIte] at hbrA2 ⊢
                    rw [hpm_step, hbrD5]
                    simp only [Except.mapError, Bind.bind, Except.bind, ← haxes_irrel, hbrA2]
                  | true =>
                    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbrA2 ⊢
                    obtain ⟨limA, hlimA, hbrA3⟩ := hbrA2
                    refine ⟨limA, hlimA, ?_⟩
                    cases limA with
                    | Err e =>
                      rw [hpm_step, hbrD5]
                      simp only [Except.mapError, Bind.bind, Except.bind, ← haxes_irrel, hbrA3]
                    | Ok totalA =>
                      obtain ⟨htotA, wAllocA, hwAllocA, hbrA4⟩ := hbrA3
                      refine ⟨htotA, wAllocA, hwAllocA, fun redAllocA hredAllocA => ?_⟩
                      obtain ⟨allocOkA, hallocOkA, hbrA5⟩ := hbrA4 redAllocA hredAllocA
                      refine ⟨allocOkA, hallocOkA, ?_⟩
                      cases allocOkA with
                      | false =>
                        simp only [Bool.not_false, Bool.false_eq_true, ↓reduceIte] at hbrA5 ⊢
                        rw [hpm_step, hbrD5]
                        simp only [Except.mapError, Bind.bind, Except.bind, ← haxes_irrel, hbrA5]
                        cases (calls r).axes.allocates <;> rfl
                      | true =>
                        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbrA5 ⊢
                        intro gatheredA hgatheredA
                        obtain ⟨eqA, heqA, hbrA6⟩ := hbrA5 gatheredA hgatheredA
                        refine ⟨eqA, heqA, ?_⟩
                        rw [hpm_step, hbrD5]
                        simp only [Except.mapError, Bind.bind, Except.bind, ← haxes_irrel, hbrA6]
                        cases eqA <;> rfl
    cases preflight with
    | true =>
      simp only [↓reduceIte]
      obtain ⟨wShape, hwShape, hshape⟩ := agreePrepared_final sem (fun s => (calls s).shape) r
      refine ⟨wShape, hwShape, fun redShape hredShape => ?_⟩
      obtain ⟨shapeOut, hshapeOut, hshapeRes⟩ := hshape redShape hredShape
      refine ⟨shapeOut, hshapeOut, ?_⟩
      cases shapeOut with
      | PriorityLimit =>
        unfold Collections.prepareMembers; dsimp only
        rw [ite_eq_right (not_not.mpr hcomp_ok)]; simp only [↓reduceIte, hshapeRes]; rfl
      | Precondition =>
        unfold Collections.prepareMembers; dsimp only
        rw [ite_eq_right (not_not.mpr hcomp_ok)]; simp only [↓reduceIte, hshapeRes]
        cases (calls r).shape with
        | none => rfl
        | some e => cases e <;> rfl
      | Ok =>
        exact htail true (by simpa using hshapeRes)
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      let mapped : Fin k → Option PreAgreementError :=
        fun s => (calls s).shape.map fun | .byteLimit => .sizeLimit | .other e => e
      have hisNone : ∀ s, (mapped s).isNone = ((calls s).shape).isNone := fun s => by
        dsimp only [mapped]; cases (calls s).shape <;> rfl
      obtain ⟨wShape, hwShape, hshape⟩ := agreeLocal_final sem mapped r
      refine ⟨wShape, fun s => by rw [← hisNone s]; exact hwShape s, fun redShape hredShape => ?_⟩
      obtain ⟨shapeOk, hshapeOk, hshapeRes⟩ := hshape redShape hredShape
      refine ⟨shapeOk, hshapeOk, ?_⟩
      cases shapeOk with
      | false =>
        simp only [Bool.not_false, Bool.false_eq_true, ↓reduceIte] at hshapeRes ⊢
        unfold Collections.prepareMembers; dsimp only
        rw [ite_eq_right (not_not.mpr hcomp_ok)]; simp only [Bool.false_eq_true, ↓reduceIte]
        change (AgreementEntry.agreeLocal mapped r).mapError Collections.CollectionError.io >>= _ = _
        rw [hshapeRes]; rfl
      | true =>
        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hshapeRes ⊢
        exact htail false (by simpa [mapped] using hshapeRes)
  · simp only [hmax, ↓reduceIte] at hbadSpec
    obtain ⟨idx, rfl, hidx⟩ := hbadSpec
    have hidx_eq : idx.val = IoFormat.firstIncompatible (fun s => (calls s).compatible) :=
      hidx.trans hfb
    refine ⟨hidx_eq, ?_⟩
    unfold Collections.prepareMembers; dsimp only
    rw [ite_eq_left (by omega), hidx_eq]; rfl

/-! ## 3. `prepare` (`collections.rs::header`) -/

/-- Runtime `collections::header` (`collections.rs:68-77`) over per-rank `operation` and `count`:
agrees `[IO_NAMESPACE, operation, FORMAT_VERSION, count, 1]` first, returning
`.error (.io .collectiveDescriptorMismatch)` on any mismatch (even when some ranks pass
`count = 0`), and checking `.error .empty` only after every rank agrees on `count`. -/
noncomputable def runtimeHeader (op count : Fin k → ℕ) (r : Fin k) :
    Except Collections.CollectionError Unit := by
  classical
  exact if Agreement.valuesEqual (fun s => ![0x494f0000, op s, 4, count s, 1]) then
    if count r = 0 then .error .empty else .ok ()
  else
    .error (.io .collectiveDescriptorMismatch)

/-- Full runtime `header` + `prepare_metadata` (`collections.rs:68-77, 108-193`) over per-rank
counts: rejects any header/count mismatch with `.error (.io .collectiveDescriptorMismatch)` before
any `Empty` check, returns `.error .empty` on agreed `count = 0`, and otherwise executes
`Collections.prepare` (= `Collections.prepareMembers`). -/
noncomputable def runtimePrepare {N M : ℕ} (preflight : Bool)
    (op count : Fin k → ℕ) (r : Fin k)
    (calls : (∀ s, count s = count r) → Fin k → Collections.Call N M (count r)) :
    Except Collections.CollectionError (List ℕ) := by
  classical
  exact if h : Agreement.valuesEqual (fun s => ![0x494f0000, op s, 4, count s, 1]) then
    Collections.prepare preflight
      (calls (fun s => congrFun ((Agreement.valuesEqual_iff _).mp h s r) 3)) r
  else
    .error (.io .collectiveDescriptorMismatch)

/-- **`Collections.prepare`** (`collections.rs::header`): every rank encodes
`[IO_NAMESPACE, operation, FORMAT_VERSION, count, 1]` via `collection_fixed_header` and agrees all
five words via `agree_values` (`values_equal_u64`). On header/count mismatch (e.g., counts `0` and
`1` across ranks), `runtimeHeader` and `runtimePrepare` return
`.error (.io .collectiveDescriptorMismatch)` before checking `collection_is_empty`. On header
agreement, all ranks share the same `operation` and `count`, and `collection_is_empty` decides
whether `runtimePrepare` / `Collections.prepare` return `.error .empty` (`count = 0`) or hand off
to `Collections.prepareMembers` (`count > 0`, composed with `prepareMembers_final` by
`prepare_to_prepareMembers_handoff`). -/
theorem prepare_final (sem : MpiSemantics k) {N M : ℕ}
    (op : Fin k → Std.U64) (count : Fin k → Std.Usize) (r : Fin k) :
    ∃ fixed : Fin k → Array Std.U64 5#usize,
      (∀ s, collection_fixed_header (op s) (count s) = ok (fixed s)) ∧
      ∀ minHdr maxHdr : Slice Std.U64,
        wireU64 minHdr = sem.allreduceMin (fun s => wireU64 (fixed s).to_slice) r →
        wireU64 maxHdr = sem.allreduceMax (fun s => wireU64 (fixed s).to_slice) r →
        ∃ hdrEq, values_equal_u64 minHdr maxHdr = ok hdrEq ∧
          if !hdrEq then
            ¬ Agreement.valuesEqual (fun s => ![0x494f0000, (op s).val, 4, (count s).val, 1]) ∧
            runtimeHeader (fun s => (op s).val) (fun s => (count s).val) r =
              .error (.io .collectiveDescriptorMismatch) ∧
            ∀ (preflight : Bool)
              (calls : (∀ s, (count s).val = (count r).val) →
                Fin k → Collections.Call N M (count r).val),
              runtimePrepare preflight (fun s => (op s).val) (fun s => (count s).val) r calls =
                .error (.io .collectiveDescriptorMismatch)
          else
            (∀ s, (op s).val = (op r).val ∧ (count s).val = (count r).val) ∧
            ∃ empty, collection_is_empty (count r) = ok empty ∧
              if empty then
                (count r).val = 0 ∧
                runtimeHeader (fun s => (op s).val) (fun s => (count s).val) r = .error .empty ∧
                ∀ (preflight : Bool) (calls : Fin k → Collections.Call N M (count r).val),
                  runtimePrepare preflight (fun s => (op s).val) (fun s => (count s).val) r
                    (fun _ => calls) = .error .empty ∧
                  Collections.prepare preflight calls r = .error .empty
              else
                ∃ hpos : 0 < (count r).val,
                  runtimeHeader (fun s => (op s).val) (fun s => (count s).val) r = .ok () ∧
                  ∀ (preflight : Bool) (calls : Fin k → Collections.Call N M (count r).val),
                    haveI : NeZero (count r).val := ⟨Nat.ne_of_gt hpos⟩
                    runtimePrepare preflight (fun s => (op s).val) (fun s => (count s).val) r
                      (fun _ => calls) = Collections.prepare preflight calls r ∧
                    Collections.prepare preflight calls r =
                      Collections.prepareMembers preflight calls r := by
  choose fixed hfix_ok hfix_wire using fun s => collection_fixed_header_spec (op s) (count s)
  refine ⟨fixed, hfix_ok, fun minHdr maxHdr hminHdr hmaxHdr => ?_⟩
  have hfixed_len : ∀ s, (fixed s).to_slice.length = 5 := fun s => by
    simp [Array.to_slice, Slice.length]
  have hveq := valuesEqual_final sem (fun s => (fixed s).to_slice) hfixed_len r minHdr maxHdr
    hminHdr hmaxHdr
  let modelHdr : Fin k → Fin 5 → ℕ := fun s => ![0x494f0000, (op s).val, 4, (count s).val, 1]
  have hhdr_fn : (fun s (i : Fin 5) => (((fixed s).to_slice).val[i.val]!).val) = modelHdr := by
    funext s i
    have hi := congrArg (fun l => l.getD i.val 0) (hfix_wire s)
    have hget : (wireU64 (fixed s).to_slice).getD i.val 0 =
        ((((fixed s).to_slice).val[i.val]!).val : ℤ) := by
      unfold wireU64
      rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem!_eq_getElem?_getD]
      cases (fixed s).to_slice.val[i.val]? <;> rfl
    rw [hget] at hi
    fin_cases i <;> exact Int.ofNat.inj (by simpa [modelHdr] using hi)
  rw [hhdr_fn] at hveq
  refine ⟨_, hveq, ?_⟩
  by_cases hhdr : Agreement.valuesEqual modelHdr
  · simp only [hhdr, decide_true, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    have hsame : ∀ s, (op s).val = (op r).val ∧ (count s).val = (count r).val := by
      intro s
      have hall := (Agreement.valuesEqual_iff modelHdr).mp hhdr s r
      exact ⟨congrFun hall 1, congrFun hall 3⟩
    refine ⟨hsame, decide ((count r).val = 0), collection_is_empty_spec (count r), ?_⟩
    by_cases h0 : (count r).val = 0
    · rw [ite_eq_left (decide_eq_true h0)]
      refine ⟨h0, ?_, fun preflight calls => ?_⟩
      · unfold runtimeHeader; exact (ite_eq_left hhdr).trans (ite_eq_left h0)
      · have hprep : Collections.prepare preflight calls r = .error .empty := by
          unfold Collections.prepare; rw [dite_eq_left h0]
        refine ⟨?_, hprep⟩
        unfold runtimePrepare; rw [dite_eq_left hhdr]; exact hprep
    · rw [ite_eq_right (by simp [h0])]
      refine ⟨Nat.pos_of_ne_zero h0, ?_, fun preflight calls => ?_⟩
      · unfold runtimeHeader; exact (ite_eq_left hhdr).trans (ite_eq_right h0)
      · have hprep : Collections.prepare preflight calls r =
            @Collections.prepareMembers N M k (count r).val _ ⟨Nat.ne_of_gt (Nat.pos_of_ne_zero h0)⟩
              preflight calls r := by
          unfold Collections.prepare; rw [dite_eq_right h0]
        refine ⟨?_, hprep⟩
        unfold runtimePrepare; rw [dite_eq_left hhdr]
  · simp only [hhdr, decide_false, Bool.not_false, ↓reduceIte]
    refine ⟨hhdr, ?_, fun preflight calls => ?_⟩
    · unfold runtimeHeader; exact ite_eq_right hhdr
    · unfold runtimePrepare; exact dite_eq_right hhdr

/-- Direct hand-off linking the agreed, nonempty header branch of `prepare_final` to
`prepareMembers_final`: once `collection_fixed_header` + `values_equal_u64` agree and
`collection_is_empty` returns `false`, `Collections.prepare` (and `runtimePrepare`) equal
`Collections.prepareMembers` with `NeZero (count r).val`. -/
theorem prepare_to_prepareMembers_handoff {N M : ℕ}
    (op : Fin k → Std.U64) (count : Fin k → Std.Usize) (r : Fin k)
    (hagreed : Agreement.valuesEqual (fun s => ![0x494f0000, (op s).val, 4, (count s).val, 1]))
    (hpos : 0 < (count r).val) (preflight : Bool)
    (calls : Fin k → Collections.Call N M (count r).val) :
    haveI : NeZero (count r).val := ⟨Nat.ne_of_gt hpos⟩
    runtimePrepare preflight (fun s => (op s).val) (fun s => (count s).val) r (fun _ => calls) =
      Collections.prepareMembers preflight calls r ∧
    Collections.prepare preflight calls r = Collections.prepareMembers preflight calls r := by
  have hne : (count r).val ≠ 0 := Nat.ne_of_gt hpos
  have : NeZero (count r).val := ⟨hne⟩
  have hprep : Collections.prepare preflight calls r = Collections.prepareMembers preflight calls r := by
    unfold Collections.prepare; rw [dite_eq_right hne]
  refine ⟨?_, hprep⟩
  unfold runtimePrepare; rw [dite_eq_left hagreed]; exact hprep

/-! ## 4. Finite-list satisfiability witnesses for `prepare_final` -/

private def listMpiSem2 : MpiSemantics 2 where
  allreduceMax send _ := List.ofFn fun i : Fin (send 0).length =>
    univ.sup' univ_nonempty fun s => (send s).getD i 0
  allreduceMin send _ := List.ofFn fun i : Fin (send 0).length =>
    univ.inf' univ_nonempty fun s => (send s).getD i 0
  allgather send _ := (List.ofFn send).flatten
  bcast root buf _ := buf root
  allreduceMax_lanes n send h _ := by obtain rfl := h 0; rfl
  allreduceMin_lanes n send h _ := by obtain rfl := h 0; rfl
  allgather_concat _ _ _ _ := rfl
  bcast_root _ _ _ _ _ := rfl

private def mkU64Slice5 (a b c d e : Std.U64) : Slice Std.U64 :=
  (Array.make 5#usize [a, b, c, d, e]).to_slice

/-- Concrete 2-rank witness: counts `0` (rank 0) and `1` (rank 1) disagree in `prepare_final` and
return `CollectionError.io .collectiveDescriptorMismatch` on BOTH ranks BEFORE checking `Empty`. -/
theorem prepare_final_witness_count_mismatch_0_1 (r : Fin 2) :
    let op : Fin 2 → Std.U64 := ![61#u64, 61#u64]
    let count : Fin 2 → Std.Usize := ![0#usize, 1#usize]
    ∃ (fixed : Fin 2 → Array Std.U64 5#usize) (minHdr maxHdr : Slice Std.U64),
      (∀ s, collection_fixed_header (op s) (count s) = ok (fixed s)) ∧
      wireU64 minHdr = listMpiSem2.allreduceMin (fun s => wireU64 (fixed s).to_slice) r ∧
      wireU64 maxHdr = listMpiSem2.allreduceMax (fun s => wireU64 (fixed s).to_slice) r ∧
      values_equal_u64 minHdr maxHdr = ok false ∧
      runtimeHeader (fun s => (op s).val) (fun s => (count s).val) r =
        .error (.io .collectiveDescriptorMismatch) ∧
      ∀ (preflight : Bool)
        (calls : (∀ s, (count s).val = (count r).val) → Fin 2 → Collections.Call 1 0 (count r).val),
        runtimePrepare preflight (fun s => (op s).val) (fun s => (count s).val) r calls =
          .error (.io .collectiveDescriptorMismatch) := by
  intro op count
  obtain ⟨fixed, hfix, hcont⟩ := prepare_final (N := 1) (M := 0) listMpiSem2 op count r
  have hw0 : wireU64 (fixed 0).to_slice = [0x494f0000, 61, 4, 0, 1] := by
    obtain ⟨a, ha, hw⟩ := collection_fixed_header_spec (op 0) (count 0)
    rw [ok_inj ((hfix 0).symm.trans ha)]; exact hw
  have hw1 : wireU64 (fixed 1).to_slice = [0x494f0000, 61, 4, 1, 1] := by
    obtain ⟨a, ha, hw⟩ := collection_fixed_header_spec (op 1) (count 1)
    rw [ok_inj ((hfix 1).symm.trans ha)]; exact hw
  have hfn : ∀ s : Fin 2, wireU64 (fixed s).to_slice =
      ![[0x494f0000, 61, 4, 0, 1], [0x494f0000, 61, 4, 1, 1]] s := fun s => by
    fin_cases s <;> simp [hw0, hw1]
  let minHdr := mkU64Slice5 0x494f0000#u64 61#u64 4#u64 0#u64 1#u64
  let maxHdr := mkU64Slice5 0x494f0000#u64 61#u64 4#u64 1#u64 1#u64
  have hmin : wireU64 minHdr = listMpiSem2.allreduceMin (fun s => wireU64 (fixed s).to_slice) r := by
    rw [listMpiSem2.allreduceMin_lanes 5 _ (fun s => by fin_cases s <;> simp [hw0, hw1]) r]
    simp_rw [hfn]; simp [minHdr, mkU64Slice5, wireU64, Array.to_slice, Array.make]; decide
  have hmax : wireU64 maxHdr = listMpiSem2.allreduceMax (fun s => wireU64 (fixed s).to_slice) r := by
    rw [listMpiSem2.allreduceMax_lanes 5 _ (fun s => by fin_cases s <;> simp [hw0, hw1]) r]
    simp_rw [hfn]; simp [maxHdr, mkU64Slice5, wireU64, Array.to_slice, Array.make]; decide
  obtain ⟨hdrEq, hveq, hres⟩ := hcont minHdr maxHdr hmin hmax
  have hne : hdrEq = false := by
    cases hdrEq with
    | false => rfl
    | true =>
      simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hres
      have h01 := (hres.1 0).2.trans (hres.1 1).2.symm
      simp [count] at h01
  subst hne
  simp only [Bool.not_false, ↓reduceIte] at hres
  exact ⟨fixed, minHdr, maxHdr, hfix, hmin, hmax, hveq, hres.2.1, hres.2.2⟩

/-- Concrete 2-rank witness: agreed `count = 0` returns `.error .empty`, and agreed `count = 2`
enters the nonempty branch linking `runtimePrepare = Collections.prepare = Collections.prepareMembers`. -/
theorem prepare_final_witness_agreed_empty_and_nonempty (r : Fin 2) :
    (let op : Fin 2 → Std.U64 := ![61#u64, 61#u64]
     let count : Fin 2 → Std.Usize := ![0#usize, 0#usize]
     ∃ (fixed : Fin 2 → Array Std.U64 5#usize) (minHdr maxHdr : Slice Std.U64),
       (∀ s, collection_fixed_header (op s) (count s) = ok (fixed s)) ∧
       wireU64 minHdr = listMpiSem2.allreduceMin (fun s => wireU64 (fixed s).to_slice) r ∧
       wireU64 maxHdr = listMpiSem2.allreduceMax (fun s => wireU64 (fixed s).to_slice) r ∧
       values_equal_u64 minHdr maxHdr = ok true ∧
       collection_is_empty (count r) = ok true ∧
       runtimeHeader (fun s => (op s).val) (fun s => (count s).val) r = .error .empty) ∧
    (let op : Fin 2 → Std.U64 := ![61#u64, 61#u64]
     let count : Fin 2 → Std.Usize := ![2#usize, 2#usize]
     ∃ (fixed : Fin 2 → Array Std.U64 5#usize) (minHdr maxHdr : Slice Std.U64),
       (∀ s, collection_fixed_header (op s) (count s) = ok (fixed s)) ∧
       wireU64 minHdr = listMpiSem2.allreduceMin (fun s => wireU64 (fixed s).to_slice) r ∧
       wireU64 maxHdr = listMpiSem2.allreduceMax (fun s => wireU64 (fixed s).to_slice) r ∧
       values_equal_u64 minHdr maxHdr = ok true ∧
       collection_is_empty (count r) = ok false ∧
       runtimeHeader (fun s => (op s).val) (fun s => (count s).val) r = .ok () ∧
       ∃ hpos : 0 < (count r).val,
         ∀ (preflight : Bool) (calls : Fin 2 → Collections.Call 1 0 (count r).val),
           haveI : NeZero (count r).val := ⟨Nat.ne_of_gt hpos⟩
           runtimePrepare preflight (fun s => (op s).val) (fun s => (count s).val) r (fun _ => calls) =
             Collections.prepareMembers preflight calls r) := by
  constructor
  · intro op count
    obtain ⟨fixed, hfix, hcont⟩ := prepare_final (N := 1) (M := 0) listMpiSem2 op count r
    have hw : ∀ s, wireU64 (fixed s).to_slice = [0x494f0000, 61, 4, 0, 1] := fun s => by
      obtain ⟨a, ha, hw⟩ := collection_fixed_header_spec (op s) (count s)
      rw [ok_inj ((hfix s).symm.trans ha)]; fin_cases s <;> exact hw
    let hdr := mkU64Slice5 0x494f0000#u64 61#u64 4#u64 0#u64 1#u64
    have hmin : wireU64 hdr = listMpiSem2.allreduceMin (fun s => wireU64 (fixed s).to_slice) r := by
      rw [listMpiSem2.allreduceMin_lanes 5 _ (fun s => by simp [hw s]) r]
      simp_rw [hw]; simp [hdr, mkU64Slice5, wireU64, Array.to_slice, Array.make]
    have hmax : wireU64 hdr = listMpiSem2.allreduceMax (fun s => wireU64 (fixed s).to_slice) r := by
      rw [listMpiSem2.allreduceMax_lanes 5 _ (fun s => by simp [hw s]) r]
      simp_rw [hw]; simp [hdr, mkU64Slice5, wireU64, Array.to_slice, Array.make]
    obtain ⟨hdrEq, hveq, hres⟩ := hcont hdr hdr hmin hmax
    have htr : hdrEq = true := by
      cases hdrEq with
      | true => rfl
      | false =>
        simp only [Bool.not_false, ↓reduceIte] at hres
        exact absurd ((Agreement.valuesEqual_iff _).mpr fun s t => by fin_cases s <;> fin_cases t <;> rfl) hres.1
    subst htr
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hres
    obtain ⟨_, empty, hempty, heRes⟩ := hres
    have hem : empty = true := by
      have hc0 : (count r).val = 0 := by fin_cases r <;> rfl
      rw [collection_is_empty_spec, hc0] at hempty
      exact ok_inj hempty.symm
    subst hem
    simp only [↓reduceIte] at heRes
    exact ⟨fixed, hdr, hdr, hfix, hmin, hmax, hveq, hempty, heRes.2.1⟩
  · intro op count
    obtain ⟨fixed, hfix, hcont⟩ := prepare_final (N := 1) (M := 0) listMpiSem2 op count r
    have hw : ∀ s, wireU64 (fixed s).to_slice = [0x494f0000, 61, 4, 2, 1] := fun s => by
      obtain ⟨a, ha, hw⟩ := collection_fixed_header_spec (op s) (count s)
      rw [ok_inj ((hfix s).symm.trans ha)]; fin_cases s <;> exact hw
    let hdr := mkU64Slice5 0x494f0000#u64 61#u64 4#u64 2#u64 1#u64
    have hmin : wireU64 hdr = listMpiSem2.allreduceMin (fun s => wireU64 (fixed s).to_slice) r := by
      rw [listMpiSem2.allreduceMin_lanes 5 _ (fun s => by simp [hw s]) r]
      simp_rw [hw]; simp [hdr, mkU64Slice5, wireU64, Array.to_slice, Array.make]
    have hmax : wireU64 hdr = listMpiSem2.allreduceMax (fun s => wireU64 (fixed s).to_slice) r := by
      rw [listMpiSem2.allreduceMax_lanes 5 _ (fun s => by simp [hw s]) r]
      simp_rw [hw]; simp [hdr, mkU64Slice5, wireU64, Array.to_slice, Array.make]
    obtain ⟨hdrEq, hveq, hres⟩ := hcont hdr hdr hmin hmax
    have htr : hdrEq = true := by
      cases hdrEq with
      | true => rfl
      | false =>
        simp only [Bool.not_false, ↓reduceIte] at hres
        exact absurd ((Agreement.valuesEqual_iff _).mpr fun s t => by fin_cases s <;> fin_cases t <;> rfl) hres.1
    subst htr
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hres
    obtain ⟨_, empty, hempty, heRes⟩ := hres
    have hc2 : (count r).val = 2 := by fin_cases r <;> rfl
    have hem : empty = false := by
      rw [collection_is_empty_spec, hc2] at hempty
      exact ok_inj hempty.symm
    subst hem
    simp only [Bool.false_eq_true, ↓reduceIte] at heRes
    obtain ⟨hpos, hrt, hcalls⟩ := heRes
    exact ⟨fixed, hdr, hdr, hfix, hmin, hmax, hveq, hempty, hrt, hpos, fun preflight calls =>
      (hcalls preflight calls).1.trans (hcalls preflight calls).2⟩

end PencilSpec.Impl.Io.CollectionsProtocolRefinement
