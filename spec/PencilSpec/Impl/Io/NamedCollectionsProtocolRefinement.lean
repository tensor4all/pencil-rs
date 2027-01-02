import Aeneas
import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Io.Agreement
import PencilSpec.Algorithm.Io.AgreementEntry
import PencilSpec.Algorithm.Io.Collections
import PencilSpec.Algorithm.Io.HeaderDecisions
import PencilSpec.Algorithm.Io.IoFormat
import PencilSpec.Algorithm.Io.IoSession.NamedScan
import PencilSpec.Algorithm.Io.NamedCollections
import PencilSpec.Impl.FormatKernel
import PencilSpec.Impl.Hdf5ControlKernel
import PencilSpec.Impl.MpiProtocolKernel
import PencilSpec.Impl.SchemaKernel
import PencilSpec.Impl.SerialLayoutKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Io.IoCommon
import PencilSpec.Impl.Io.IoDecisionsRefinement
import PencilSpec.Impl.Io.IntegerCodecRefinement
import PencilSpec.Impl.Io.FormatKernelRefinement
import PencilSpec.Impl.Io.Hdf5NamedRefinement
import PencilSpec.Impl.Io.MpiOptionsAndCatalogRefinement
import PencilSpec.Impl.Io.MpiProtocolKernelRefinement
import PencilSpec.Impl.Io.NamedRecordRefinement
import PencilSpec.Impl.Io.NamedCatalogCodecRefinement
import PencilSpec.Impl.Io.NamedScanRootRefinement
import PencilSpec.Impl.Io.AgreementLocalRefinement
import PencilSpec.Impl.Io.AgreementProtocolRefinement
import PencilSpec.Impl.Io.AgreementEntryRefinement
import PencilSpec.Impl.Io.CollectionsProtocolRefinement
import PencilSpec.Impl.Io.OpenFlagsGlue
import PencilSpec.Impl.Io.SchemaKernelRefinement
import PencilSpec.Impl.Io.SerialHdf5Refinement

/-!
# Named MPI and parallel HDF5 collection protocols (`#445`, PR 11f)

Refines the six protocol/Rust declarations of `Algorithm.Io.NamedCollections` against the
Aeneas-extracted kernels and `MpiSemantics`:
- `checkAbsent_final` (`hdf5_io.rs::check_named_absent`: `NamedCollections.checkAbsent`)
- `findDataset_final` (`hdf5_io.rs::read_hdf5_inner`: `NamedCollections.findDataset`)
- `mpiWrite_final` (`collections.rs::named_write_collection`: `NamedCollections.mpiWrite`)
- `mpiRead_final` (`collections.rs::named_read_collection`: `NamedCollections.mpiRead`)
- `hdf5Write_final` (`collections.rs::hdf5_named_write`: `NamedCollections.hdf5Write`)
- `hdf5Read_final` (`collections.rs::hdf5_named_read`: `NamedCollections.hdf5Read`)

The stages distinguish protocol exits from the coarser `NamedCollections` model.
-/

namespace PencilSpec.Impl.Io.NamedCollectionsProtocolRefinement

open Aeneas Aeneas.Std Result ControlFlow
open Finset
open PencilSpec.Spec.Io.IoPersistence
open PencilSpec.Algorithm
open PencilSpec.Algorithm.Io
open PencilSpec.Algorithm.Io.IoSession
open PencilSpec.Algorithm.Io.NamedCollections
open PencilSpec.Impl
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.Io.IoCommon
open PencilSpec.Impl.Io.IoDecisionsRefinement
open PencilSpec.Impl.Io.IntegerCodecRefinement
open PencilSpec.Impl.Io.FormatKernelRefinement
open PencilSpec.Impl.Io.Hdf5NamedRefinement
open PencilSpec.Impl.Io.MpiOptionsAndCatalogRefinement
open PencilSpec.Impl.Io.MpiProtocolKernelRefinement
open PencilSpec.Impl.Io.NamedCatalogCodecRefinement
open PencilSpec.Impl.Io.NamedScanRootRefinement
open PencilSpec.Impl.Io.AgreementLocalRefinement
open PencilSpec.Impl.Io.AgreementProtocolRefinement
open PencilSpec.Impl.Io.AgreementEntryRefinement
open PencilSpec.Impl.Io.CollectionsProtocolRefinement
open PencilSpec.Impl.Io.SchemaKernelRefinement
open PencilSpec.Impl.Io.SerialHdf5Refinement

variable {k : ℕ} [NeZero k]

/-! ## Local helpers and new kernel specifications -/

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

/-- `mpi_io.rs::collective_state`: MIN-then-MAX `i32` allreduce over per-rank `0/1` flags. -/
theorem collective_state_spec (sem : MpiSemantics k) (flags : Fin k → Bool) (r : Fin k)
    (minVal maxVal : ℤ)
    (hmin : [minVal] = sem.allreduceMin (fun s => [(if flags s then (1 : ℤ) else 0)]) r)
    (hmax : [maxVal] = sem.allreduceMax (fun s => [(if flags s then (1 : ℤ) else 0)]) r) :
    (decide (minVal = 1) = true ↔ ∀ s, flags s = true) ∧
    (decide (maxVal = 1 ∧ minVal = 0) = true ↔ ∃ s t, flags s ≠ flags t) ∧
    (decide (minVal = 1) = false ∧ decide (maxVal = 1 ∧ minVal = 0) = false ↔
      ∀ s, flags s = false) := by
  let ind : Fin k → ℕ := fun s => if flags s then 1 else 0
  have hind : (fun s => [(if flags s then (1 : ℤ) else 0)]) = fun s => [(ind s : ℤ)] := by
    funext s; simp only [ind]; cases flags s <;> rfl
  rw [hind] at hmin hmax
  rw [sem.allreduceMin_lanes 1 _ (fun _ => rfl) r] at hmin
  rw [sem.allreduceMax_lanes 1 _ (fun _ => rfl) r] at hmax
  simp only [List.ofFn_succ, List.ofFn_zero, List.cons.injEq, and_true] at hmin hmax
  have hminNat : minVal = ((univ.inf' univ_nonempty ind : ℕ) : ℤ) := by
    rw [hmin, ← inf'_cast]; rfl
  have hmaxNat : maxVal = ((univ.sup' univ_nonempty ind : ℕ) : ℤ) := by
    rw [hmax, ← sup'_cast]; rfl
  have hle1 : ∀ s, ind s ≤ 1 := fun s => by simp only [ind]; cases flags s <;> simp
  have hmin_le : univ.inf' univ_nonempty ind ≤ 1 :=
    le_trans (Finset.inf'_le (f := ind) (mem_univ (0 : Fin k))) (hle1 0)
  have hmax_le : univ.sup' univ_nonempty ind ≤ 1 :=
    (Finset.sup'_le_iff univ_nonempty ind).mpr fun s _ => hle1 s
  have hall_true : minVal = 1 ↔ ∀ s, flags s = true := by
    rw [hminNat]
    constructor
    · intro h s
      have hs : 1 ≤ ind s := by
        have h1 : univ.inf' univ_nonempty ind = 1 := by omega
        rw [← h1]; exact Finset.inf'_le ind (mem_univ s)
      simp only [ind] at hs; cases hf : flags s <;> simp [hf] at hs ⊢
    · intro h
      have h1 : univ.inf' univ_nonempty ind = 1 := by
        apply le_antisymm hmin_le
        exact (Finset.le_inf'_iff univ_nonempty ind).mpr fun s _ => by simp [ind, h s]
      omega
  have hall_false : maxVal = 0 ↔ ∀ s, flags s = false := by
    rw [hmaxNat]
    constructor
    · intro h s
      have hs : ind s ≤ 0 := by
        have h0 : univ.sup' univ_nonempty ind = 0 := by omega
        rw [← h0]; exact Finset.le_sup' ind (mem_univ s)
      simp only [ind] at hs; cases hf : flags s <;> simp [hf] at hs ⊢
    · intro h
      have h0 : univ.sup' univ_nonempty ind = 0 := by
        apply Nat.eq_zero_of_le_zero
        exact (Finset.sup'_le_iff univ_nonempty ind).mpr fun s _ => by simp [ind, h s]
      omega
  have hmin_le_max : univ.inf' univ_nonempty ind ≤ univ.sup' univ_nonempty ind :=
    le_trans (Finset.inf'_le ind (mem_univ (0 : Fin k))) (Finset.le_sup' ind (mem_univ (0 : Fin k)))
  have hmixed : (maxVal = 1 ∧ minVal = 0) ↔ ∃ s t, flags s ≠ flags t := by
    constructor
    · rintro ⟨hx, hn⟩
      have hnt : ¬ ∀ s, flags s = true := fun h => by have := hall_true.mpr h; omega
      have hnf : ¬ ∀ s, flags s = false := fun h => by have := hall_false.mpr h; omega
      push Not at hnt hnf
      obtain ⟨s, hs⟩ := hnt
      obtain ⟨t, ht⟩ := hnf
      exact ⟨s, t, by cases hf : flags s <;> cases hg : flags t <;> simp_all⟩
    · rintro ⟨s, t, hne⟩
      have hnt : ¬ ∀ u, flags u = true := fun h => hne ((h s).trans (h t).symm)
      have hnf : ¬ ∀ u, flags u = false := fun h => hne ((h s).trans (h t).symm)
      have h1 : minVal ≠ 1 := fun h => hnt (hall_true.mp h)
      have h0 : maxVal ≠ 0 := fun h => hnf (hall_false.mp h)
      omega
  refine ⟨by simp [hall_true], by simp [hmixed], ?_⟩
  constructor
  · rintro ⟨h1, h2⟩
    have h1' : minVal ≠ 1 := by simpa using h1
    have h2' : ¬ (maxVal = 1 ∧ minVal = 0) := by simpa using h2
    exact hall_false.mp (by omega)
  · intro hf
    have h0 := hall_false.mpr hf
    constructor <;> simp <;> omega

/-- `Hdf5ControlKernel.classify_named_link_absence` on every `(all_exist, mixed)`. -/
theorem classify_named_link_absence_spec (all_exist mixed : Bool) :
    Hdf5ControlKernel.classify_named_link_absence all_exist mixed =
      ok (if mixed then .Mixed else if all_exist then .Duplicate else .Absent) := by
  cases mixed <;> cases all_exist <;> rfl

/-- `Hdf5ControlKernel.named_bytes_equal` equals exact byte-list equality. -/
theorem named_bytes_equal_spec (actual expected : Slice Std.U8) :
    Hdf5ControlKernel.named_bytes_equal actual expected =
      ok (decide (toBytes actual = toBytes expected)) := by
  have h := AgreementProtocolRefinement.bytes_equal_u8_spec actual expected
  have heq : Hdf5ControlKernel.named_bytes_equal actual expected =
      MpiProtocolKernel.bytes_equal_u8 actual expected := rfl
  rw [heq, h]
  congr 1
  apply decide_eq_decide.mpr
  constructor
  · intro hv; simp only [toBytes, hv]
  · intro hb
    apply List.ext_getElem
    · have := congrArg List.length hb; simpa [toBytes] using this
    · intro i h1 h2
      have := congrArg (fun l => l[i]?) hb
      simp only [toBytes, List.getElem?_map, List.getElem?_eq_getElem h1,
        List.getElem?_eq_getElem h2, Option.map_some, Option.some.injEq] at this
      have hv := congrArg UInt8.toNat this
      have hb1 := (actual.val[i]'h1).hBounds
      have hb2 := (expected.val[i]'h2).hBounds
      exact UScalar.eq_of_val_eq (by simpa using hv)

/-- `PartialEqSlice.eq core.cmp.PartialEqUsize` equals exact `vals` list equality. -/
theorem usize_slice_eq_spec (a b : Slice Std.Usize) :
    core.slice.cmp.PartialEqSlice.eq core.cmp.PartialEqUsize a b =
      ok (decide (vals a = vals b)) := by
  have h := slice_eq_ok core.cmp.PartialEqUsize usize_ne_spec a b
  rw [h]
  congr 1
  apply decide_eq_decide.mpr
  constructor
  · intro hv; simp only [vals, hv]
  · intro hb
    apply List.ext_getElem
    · have := congrArg List.length hb; simpa [vals] using this
    · intro i h1 h2
      have := congrArg (fun l => l[i]?) hb
      simp only [vals, List.getElem?_map, List.getElem?_eq_getElem h1,
        List.getElem?_eq_getElem h2, Option.map_some, Option.some.injEq] at this
      exact UScalar.eq_of_val_eq this

/-- `MpiProtocolKernel.named_record_metadata_matches` equals exact conjunction of type, width,
global shape, and extra shape equality. -/
theorem named_record_metadata_matches_spec
    (recTyp : Std.U64) (recWidth : Std.Usize) (recGlobal recExtra : Slice Std.Usize)
    (expTyp : Std.U64) (expWidth : Std.Usize) (expGlobal expExtra : Slice Std.Usize) :
    MpiProtocolKernel.named_record_metadata_matches
      recTyp recWidth recGlobal recExtra expTyp expWidth expGlobal expExtra =
      ok (decide (recTyp.val = expTyp.val ∧ recWidth.val = expWidth.val ∧
        vals recGlobal = vals expGlobal ∧ vals recExtra = vals expExtra)) := by
  unfold MpiProtocolKernel.named_record_metadata_matches
  by_cases ht : recTyp.val = expTyp.val
  · have ht' : recTyp = expTyp := UScalar.eq_of_val_eq ht
    rw [ite_eq_left ht']
    by_cases hw : recWidth.val = expWidth.val
    · have hw' : recWidth = expWidth := UScalar.eq_of_val_eq hw
      rw [ite_eq_left hw', usize_slice_eq_spec, bind_ok]
      by_cases hg : vals recGlobal = vals expGlobal
      · simp only [hg, decide_true, ↓reduceIte, usize_slice_eq_spec, ht, hw, true_and]
      · simp [ht, hw, hg]
    · have hw' : recWidth ≠ expWidth := fun h => hw (by rw [h])
      rw [ite_eq_right hw']; simp [hw]
  · have ht' : recTyp ≠ expTyp := fun h => ht (by rw [h])
    rw [ite_eq_right ht']; simp [ht]

/-- String equality matches UTF-8 byte-list equality. -/
private lemma string_eq_iff_utf8 (a b : String) :
    a.toUTF8.data.toList = b.toUTF8.data.toList ↔ a = b :=
  ⟨fun h => String.toByteArray_inj.mp (ByteArray.ext (Array.toList_inj.mp h)),
   fun h => h ▸ rfl⟩

private lemma valid_of_phase_true (sem : MpiSemantics k) (valid : Fin k → Bool)
    (wValid : Fin k → Std.I32) (r : Fin k) (redValid : Std.I32)
    (hw : ∀ t, MpiProtocolKernel.phase_word (valid t) = ok (wValid t))
    (hred : [redValid.val] = sem.allreduceMin (fun t => [(wValid t).val]) r)
    (hpass : MpiProtocolKernel.phase_passed redValid = ok true) :
    valid r = true := by
  obtain ⟨wP, hwP, hphP⟩ := phase_final sem valid r
  have hwEq : ∀ t, wP t = wValid t := fun t => ok_inj ((hwP t).symm.trans (hw t))
  have hred' : [redValid.val] = sem.allreduceMin (fun t => [(wP t).val]) r := by
    simpa only [hwEq] using hred
  have hagr : Agreement.phase valid = true := ok_inj ((hphP redValid hred').symm.trans hpass)
  exact ((Agreement.phase_iff valid).mp hagr) r

private lemma validName_of_key_check (nm : Slice Std.U8) (key : String) (v : Bool)
    (hkey : toBytes nm = key.toUTF8.data.toList)
    (hcheck : ∃ b, MpiProtocolKernel.valid_named_key_structure nm = ok b ∧
      if b then MpiProtocolKernel.valid_utf8 nm = ok v else v = false) :
    IoSession.NamedScan.validName key.toUTF8.data.toList = v := by
  obtain ⟨b, hb, hbu⟩ := hcheck
  obtain ⟨b', hb', hrest⟩ := NamedRecordRefinement.validName_final nm
  have hbEq : b = b' := ok_inj (hb.symm.trans hb')
  subst hbEq
  cases b with
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte] at hbu hrest
    rw [← hkey, hrest, hbu]
  | true =>
    simp only [↓reduceIte] at hbu hrest
    obtain ⟨u, hu, huv⟩ := hrest
    have huvEq : v = u := ok_inj (hbu.symm.trans hu)
    rw [← hkey, ← huv, ← huvEq]

/-! ## Evaluation lemmas for `NamedCollections` programs -/

lemma mpiRead_run {α : Type} (count : ℕ) (key : String) (s : Steps) (before : Option (MpiFile α)) :
    (mpiRead count key s).run before =
      if !s.headerOk then (.error (.io .collectiveDescriptorMismatch), before)
      else if count = 0 then (.error .empty, before)
      else match checkName key, s.prepared with
      | .error e, _ => (.error e, before)
      | .ok _, .error e => (.error (.io e), before)
      | .ok _, .ok _ =>
        match nativeOpen (mpiFlags .read) ⟨[], false⟩ s.opens before with
        | (some file, true) =>
          match file.find key with
          | .error e => (.error e, some file)
          | .ok val =>
            match s.finish with
            | .error e => (.error e, some file)
            | .ok _ => (.ok val, some file)
        | (file, _) => (.error (.io .collectivePrecondition), file) := by
  unfold mpiRead
  cases hh : s.headerOk with
  | false => simp only [Bool.not_false, ↓reduceIte]; exact run_error rfl
  | true =>
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    by_cases hz : count = 0
    · simp only [hz, ↓reduceIte]; exact run_error rfl
    · simp only [hz, ↓reduceIte]
      cases checkName key with
      | error _ => exact run_error rfl
      | ok _ =>
        refine (run_ok rfl).trans ?_
        cases s.prepared with
        | error _ => exact run_error rfl
        | ok _ =>
          refine (run_ok rfl).trans ?_
          dsimp only
          cases opened : nativeOpen (mpiFlags .read) (⟨[], false⟩ : MpiFile α) s.opens before with
          | mk file success =>
          cases file with
          | none => exact run_error (openFile_error opened (.inl rfl))
          | some file =>
            cases success with
            | false => exact run_error (openFile_error opened (.inr rfl))
            | true =>
              refine (run_ok (openFile_ok opened)).trans ?_
              dsimp only
              cases file.find key with
              | error _ => exact run_error rfl
              | ok val =>
                refine (run_ok rfl).trans ?_
                dsimp only
                cases s.finish with
                | error _ => exact run_error rfl
                | ok _ => exact run_ok rfl

lemma hdf5Write_run {α : Type} (count : ℕ) (append : Bool) (key : String) (value : α) (s : Steps)
    (before : Option (Hdf5File α)) :
    (hdf5Write count append key value s).run before =
      if !s.headerOk then (.error (.io .collectiveDescriptorMismatch), before)
      else if count = 0 then (.error .empty, before)
      else match checkName key, s.prepared with
      | .error e, _ => (.error e, before)
      | .ok _, .error e => (.error (.io e), before)
      | .ok _, .ok _ =>
        match (checkAbsent append key s.opens).run before with
        | (.error e, afterChk) => (.error e, afterChk)
        | (.ok _, afterChk) =>
          match nativeOpen (if append then mpiFlags .update else hdf5CreateFlags) [] s.opens
            afterChk with
          | (some file, true) =>
            (s.finish, some (writeDataset file key value
              (if s.transfer.isOk then .committed else s.image)))
          | (file, _) => (.error (.io .collectivePrecondition), file) := by
  unfold hdf5Write
  cases hh : s.headerOk with
  | false => simp only [Bool.not_false, ↓reduceIte]; exact run_error rfl
  | true =>
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    by_cases hz : count = 0
    · simp only [hz, ↓reduceIte]; exact run_error rfl
    · simp only [hz, ↓reduceIte]
      cases checkName key with
      | error _ => exact run_error rfl
      | ok _ =>
        refine (run_ok rfl).trans ?_
        cases s.prepared with
        | error _ => exact run_error rfl
        | ok _ =>
          refine (run_ok rfl).trans ?_
          dsimp only
          cases hchk : (checkAbsent append key s.opens).run before with
          | mk res afterChk =>
          cases res with
          | error e => exact run_error hchk
          | ok _ =>
            refine (run_ok hchk).trans ?_
            dsimp only
            cases opened : nativeOpen (if append then mpiFlags .update else hdf5CreateFlags)
                ([] : Hdf5File α) s.opens afterChk with
            | mk file success =>
            cases file with
            | none => exact run_error (openFile_error opened (.inl rfl))
            | some file =>
              cases success with
              | false => exact run_error (openFile_error opened (.inr rfl))
              | true =>
                refine (run_ok (openFile_ok opened)).trans ?_
                rfl

lemma hdf5Read_run {α : Type} (count : ℕ) (key : String) (s : Steps) (before : Option (Hdf5File α)) :
    (hdf5Read count key s).run before =
      if !s.headerOk then (.error (.io .collectiveDescriptorMismatch), before)
      else if count = 0 then (.error .empty, before)
      else match checkName key, s.prepared with
      | .error e, _ => (.error e, before)
      | .ok _, .error e => (.error (.io e), before)
      | .ok _, .ok _ =>
        match nativeOpen (mpiFlags .read) [] s.opens before with
        | (some file, true) =>
          match findDataset file key with
          | .error e => (.error e, some file)
          | .ok val =>
            match s.finish with
            | .error e => (.error e, some file)
            | .ok _ => (.ok val, some file)
        | (file, _) => (.error (.io .collectivePrecondition), file) := by
  unfold hdf5Read
  cases hh : s.headerOk with
  | false => simp only [Bool.not_false, ↓reduceIte]; exact run_error rfl
  | true =>
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    by_cases hz : count = 0
    · simp only [hz, ↓reduceIte]; exact run_error rfl
    · simp only [hz, ↓reduceIte]
      cases checkName key with
      | error _ => exact run_error rfl
      | ok _ =>
        refine (run_ok rfl).trans ?_
        cases s.prepared with
        | error _ => exact run_error rfl
        | ok _ =>
          refine (run_ok rfl).trans ?_
          dsimp only
          cases opened : nativeOpen (mpiFlags .read) ([] : Hdf5File α) s.opens before with
          | mk file success =>
          cases file with
          | none => exact run_error (openFile_error opened (.inl rfl))
          | some file =>
            cases success with
            | false => exact run_error (openFile_error opened (.inr rfl))
            | true =>
              refine (run_ok (openFile_ok opened)).trans ?_
              dsimp only
              cases findDataset file key with
              | error _ => exact run_error rfl
              | ok val =>
                refine (run_ok rfl).trans ?_
                dsimp only
                cases s.finish with
                | error _ => exact run_error rfl
                | ok _ => exact run_ok rfl


/-- Scalar check `Metadata::matches_view` on a 1-element slice. -/
private theorem scalar_matches_1 (s : Slice Std.U64) (v exp : Std.U64) (hs : s.val = [v]) :
    SerialLayoutKernel.scalar_matches s exp = ok (decide (v.val = exp.val)) := by
  have h := SerialHdf5Refinement.scalar_matches_spec s exp
  rw [h, hs]
  congr 1
  apply decide_eq_decide.mpr
  constructor
  · intro hv; simp only [List.cons.injEq, and_true] at hv; rw [hv]
  · intro hv; simp [UScalar.eq_of_val_eq hv]

/-! ## 1. `NamedCollections.checkAbsent` (`hdf5_io.rs::check_named_absent`) -/

/-- Exact runtime outcome of `hdf5_io::check_named_absent` (`hdf5_io.rs:452-480`),
including native missing-file errors (`H5Fopen` `code = -1`), path/group/query errors,
first-scope fail-stop cleanup (`finish_hdf5` before `collective_state`), and
`CollectiveDescriptorMismatch` on mixed presence. -/
inductive CheckAbsentOutcome where
  | ok
  | duplicateName
  | mixedPresence
  | pathError (isLocal : Bool)
  | openPreconditionFailed
  | nativeError (operation : String) (code : ℤ)
  | groupOpenFailed
  | linkQueryFailed
  | failStop
  deriving DecidableEq

/-- **`NamedCollections.checkAbsent`** (`hdf5_io.rs::check_named_absent`):
1. On `append = false`, `write_named_impl` skips `check_named_absent` (`checkAbsent false = .ok ()`).
2. On `append = true`, `check_named_absent` stages in exact Rust execution order:
   - `descriptor_path` (`agree_phase`: `phase_word` + MIN + `phase_passed`): returns `.pathError`
     (`InvalidPath` on failing rank, `CollectivePrecondition` on peer) before opening HDF5;
   - `open_hdf5_comm` + `open_hdf5_mode` (`H5Fopen(H5F_ACC_RDWR)` + `H5Pclose` + `collective_state`):
     - mixed open or failed `H5Pclose` / `comm_free` fail-stops (`.failStop`);
     - all-rank failure (including missing file `before = none` or `works = false`) returns
       `.nativeError "H5Fopen" code` (`-1` for the missing-file fixture), relating to the
       model's `(.error (.io .collectivePrecondition), before)`;
   - `collective_handle_phase(group_open)`: mixed -> `.failStop`, all-fail -> `.groupOpenFailed`;
   - `native::link_exists` + `agree_phase`: failure -> `.linkQueryFailed`;
   - **`finish_hdf5` closes the first HDF5 scope (`H5Gclose`, `H5Fclose`, `MPI_Comm_free`)
     BEFORE `collective_state(comm, exists)`**: any failed close fail-stops (`.failStop`);
   - `collective_state(comm, exists)` (MIN + MAX) + `Hdf5ControlKernel.classify_named_link_absence`:
     - `.Mixed` -> `.mixedPresence` (`Io(CollectiveDescriptorMismatch)`) with disagreeing ranks;
     - `.Duplicate` -> `.duplicateName` matching `(checkAbsent true key works).run before`;
     - `.Absent` -> `.ok` matching `(checkAbsent true key works).run before`. -/
theorem checkAbsent_final {α : Type} (sem : MpiSemantics k)
    (key : String) (works : Bool) (before : Option (Hdf5File α))
    (pathOk : Fin k → Bool) (r : Fin k) :
    (checkAbsent false key works).run before = (.ok (), before) ∧
    ∃ wPath : Fin k → Std.I32,
      (∀ s, MpiProtocolKernel.phase_word (pathOk s) = ok (wPath s)) ∧
      ∀ redPath : Std.I32,
        [redPath.val] = sem.allreduceMin (fun s => [(wPath s).val]) r →
        ∃ allPath, MpiProtocolKernel.phase_passed redPath = ok allPath ∧
          (allPath = false →
            ∃ out : CheckAbsentOutcome,
              out = .pathError (!pathOk r) ∧ ∃ s, pathOk s = false) ∧
          (allPath = true →
            ∀ (openMixed : Bool) (preOpenOk faplCloseOk : Fin k → Bool),
              if ¬ (∀ s, preOpenOk s = true) then
                ∃ out : CheckAbsentOutcome, out = .openPreconditionFailed
              else if openMixed ∨ ¬ (∀ s, faplCloseOk s = true) then
                ∃ out : CheckAbsentOutcome, out = .failStop
              else
                match nativeOpen (mpiFlags .update) ([] : Hdf5File α) works before with
                | (some file, true) =>
                  ∀ groupOpenOk : Fin k → Bool,
                    if (∃ s t, groupOpenOk s ≠ groupOpenOk t) then
                      ∃ out : CheckAbsentOutcome, out = .failStop
                    else if (∀ s, groupOpenOk s = false) then
                      ∀ scopeCloseOk : Fin k → Bool,
                        ∃ out : CheckAbsentOutcome,
                          out = if (∀ s, scopeCloseOk s = true) then .groupOpenFailed else .failStop
                    else
                      ∀ queryOk : Fin k → Bool,
                        ∃ wQuery : Fin k → Std.I32,
                          (∀ s, MpiProtocolKernel.phase_word (queryOk s) = ok (wQuery s)) ∧
                          ∀ redQuery : Std.I32,
                            [redQuery.val] = sem.allreduceMin (fun s => [(wQuery s).val]) r →
                            ∃ allQuery, MpiProtocolKernel.phase_passed redQuery = ok allQuery ∧
                              (allQuery = false →
                                ∀ scopeCloseOk : Fin k → Bool,
                                  ∃ out : CheckAbsentOutcome,
                                    out = (if (∀ s, scopeCloseOk s = true) then .linkQueryFailed
                                      else .failStop) ∧ ∃ s, queryOk s = false) ∧
                              (allQuery = true →
                                ∀ scopeCloseOk : Fin k → Bool,
                                  if ¬ (∀ s, scopeCloseOk s = true) then
                                    ∃ out : CheckAbsentOutcome, out = .failStop
                                  else
                                    ∀ existsFlag : Fin k → Bool,
                                      ∀ minEx maxEx : ℤ,
                                        [minEx] = sem.allreduceMin
                                          (fun s => [if existsFlag s then (1 : ℤ) else 0]) r →
                                        [maxEx] = sem.allreduceMax
                                          (fun s => [if existsFlag s then (1 : ℤ) else 0]) r →
                                        ∃ cls out,
                                          Hdf5ControlKernel.classify_named_link_absence
                                            (decide (minEx = 1))
                                            (decide (maxEx = 1 ∧ minEx = 0)) = ok cls ∧
                                          match cls with
                                          | .Mixed =>
                                              out = CheckAbsentOutcome.mixedPresence ∧
                                              ∃ s t, existsFlag s ≠ existsFlag t
                                          | .Duplicate =>
                                              out = CheckAbsentOutcome.duplicateName ∧
                                              (∀ s, existsFlag s = true) ∧
                                              ((∀ s, existsFlag s =
                                                  file.any (fun d => d.link == hexLink key)) →
                                                (checkAbsent true key works).run before =
                                                  (.error .duplicateName, some file))
                                          | .Absent =>
                                              out = CheckAbsentOutcome.ok ∧
                                              (∀ s, existsFlag s = false) ∧
                                              ((∀ s, existsFlag s =
                                                  file.any (fun d => d.link == hexLink key)) →
                                                (checkAbsent true key works).run before =
                                                  (.ok (), some file)))
                | (file, _) =>
                  ∀ commCloseOk : Fin k → Bool,
                    if ¬ (∀ t, commCloseOk t = true) then
                      ∃ out : CheckAbsentOutcome, out = .failStop
                    else
                    ∀ code : ℤ, ∃ out : CheckAbsentOutcome,
                      out = .nativeError "H5Fopen" code ∧
                    (checkAbsent true key works).run before =
                      (.error (.io .collectivePrecondition), file)) := by
  refine ⟨rfl, ?_⟩
  obtain ⟨wPath, hwPath, hPhasePath⟩ := phase_final sem pathOk r
  refine ⟨wPath, hwPath, fun redPath hredPath => ?_⟩
  refine ⟨Agreement.phase pathOk, hPhasePath redPath hredPath, ?_, ?_⟩
  · intro hf
    have hnt : ¬ ∀ s, pathOk s = true := fun h => by
      rw [(Agreement.phase_iff pathOk).mpr h] at hf; cases hf
    push Not at hnt
    obtain ⟨s, hs⟩ := hnt
    exact ⟨.pathError (!pathOk r), rfl, s, Bool.eq_false_iff.mpr hs⟩
  · intro _ openMixed preOpenOk faplCloseOk
    by_cases hpre : ¬ (∀ s, preOpenOk s = true)
    · rw [ite_eq_left hpre]; exact ⟨.openPreconditionFailed, rfl⟩
    · rw [ite_eq_right hpre]
      by_cases hstop : openMixed = true ∨ ¬ (∀ s, faplCloseOk s = true)
      · rw [ite_eq_left hstop]; exact ⟨.failStop, rfl⟩
      · rw [ite_eq_right hstop]
        cases hopen : nativeOpen (mpiFlags .update) ([] : Hdf5File α) works before with
      | mk mfile success =>
      cases mfile with
      | none =>
        intro commCloseOk
        by_cases hc : ¬ (∀ t, commCloseOk t = true)
        · rw [ite_eq_left hc]; exact ⟨.failStop, rfl⟩
        rw [ite_eq_right hc]
        exact fun code => ⟨.nativeError "H5Fopen" code, rfl, run_error (openFile_error hopen (.inl rfl))⟩
      | some file =>
        cases success with
        | false =>
          intro commCloseOk
          by_cases hc : ¬ (∀ t, commCloseOk t = true)
          · rw [ite_eq_left hc]; exact ⟨.failStop, rfl⟩
          rw [ite_eq_right hc]
          exact fun code => ⟨.nativeError "H5Fopen" code, rfl, run_error (openFile_error hopen (.inr rfl))⟩
        | true =>
          intro groupOpenOk
          by_cases hgmix : ∃ s t, groupOpenOk s ≠ groupOpenOk t
          · rw [ite_eq_left hgmix]; exact ⟨.failStop, rfl⟩
          rw [ite_eq_right hgmix]
          by_cases hgallf : ∀ s, groupOpenOk s = false
          · rw [ite_eq_left hgallf]; exact fun _ => ⟨_, rfl⟩
          rw [ite_eq_right hgallf]
          intro queryOk
          obtain ⟨wQuery, hwQuery, hPhaseQuery⟩ := phase_final sem queryOk r
          refine ⟨wQuery, hwQuery, fun redQuery hredQuery => ?_⟩
          refine ⟨Agreement.phase queryOk, hPhaseQuery redQuery hredQuery, ?_, ?_⟩
          · intro hf _
            have hnt : ¬ ∀ s, queryOk s = true := fun h => by
              rw [(Agreement.phase_iff queryOk).mpr h] at hf; cases hf
            push Not at hnt
            obtain ⟨s, hs⟩ := hnt
            exact ⟨_, rfl, s, Bool.eq_false_iff.mpr hs⟩
          · intro _ scopeCloseOk
            by_cases hsc : ¬ (∀ s, scopeCloseOk s = true)
            · rw [ite_eq_left hsc]; exact ⟨.failStop, rfl⟩
            · rw [ite_eq_right hsc]
              intro existsFlag minEx maxEx hminEx hmaxEx
              obtain ⟨hallT, hmix, hallF⟩ :=
                collective_state_spec sem existsFlag r minEx maxEx hminEx hmaxEx
              cases hm : decide (maxEx = 1 ∧ minEx = 0) with
              | true =>
                refine ⟨.Mixed, .mixedPresence, ?_, rfl, hmix.mp hm⟩
                rw [classify_named_link_absence_spec]; rfl
              | false =>
                cases ha : decide (minEx = 1) with
                | true =>
                  refine ⟨.Duplicate, .duplicateName, ?_, rfl, hallT.mp ha, fun hcons => ?_⟩
                  · rw [classify_named_link_absence_spec]; rfl
                  · have hany : file.any (fun d => d.link == hexLink key) = true := by
                      rw [← hcons 0]; exact hallT.mp ha 0
                    have hrun : (checkAbsent true key works).run before =
                        (check (if file.any (fun d => d.link == hexLink key)
                          then .error .duplicateName else .ok ())).run (some file) :=
                      run_ok (openFile_ok hopen)
                    rw [hrun, hany]; rfl
                | false =>
                  refine ⟨.Absent, .ok, ?_, rfl, hallF.mp ⟨ha, hm⟩, fun hcons => ?_⟩
                  · rw [classify_named_link_absence_spec]; rfl
                  · have hany : file.any (fun d => d.link == hexLink key) = false := by
                      rw [← hcons 0]; exact hallF.mp ⟨ha, hm⟩ 0
                    have hrun : (checkAbsent true key works).run before =
                        (check (if file.any (fun d => d.link == hexLink key)
                          then .error .duplicateName else .ok ())).run (some file) :=
                      run_ok (openFile_ok hopen)
                    rw [hrun, hany]; rfl

/-! ## 2. `NamedCollections.findDataset` (`hdf5_io.rs::read_hdf5_inner`) -/

/-- The ten attributes of `hdf5_schema::Attribute` in exact parallel read order. -/
inductive Hdf5SchemaAttr where
  | version | commit | rank | typeCode | width | extraRank
  | extraShape | globalShape | writerGrid | writerPermutation
  deriving DecidableEq

/-- Exact failure modes of parallel `hdf5_io::read_agreed_attr_phase` in `SchemaReadMode::Read`
(`hdf5_io.rs:1852-1870,2051-2134,2335-2353`).
Distinct from serial `SerialHdf5Refinement.AttrReadError`: parallel `usize::try_from(hsize_t)`
failure returns `IoError::InvalidFile { reason: "HDF5 attribute length" }` (`invalidAttrLength`),
whereas representable bad length/rank, missing attribute, bad datatype, or mixed `metadata_gate`
returns `IoError::MetadataMismatch` (`metadataMismatch`), checked `length * 8` overflow returns
`IoError::SizeLimit` (`sizeLimit`), reservation failure returns `IoError::AllocationFailed`
(`allocationFailed`), and `agree_bytes` or peer failure returns `IoError::CollectivePrecondition`
(`collectivePrecondition`). -/
inductive ParallelAttrReadError where
  | metadataMismatch
  | invalidAttrLength
  | sizeLimit
  | allocationFailed
  | collectivePrecondition
  | native
  deriving DecidableEq

inductive OriginalNameReadError where
  | attrOpen | attrType | attrSpace | nativeType | malformedType | allocationFailed
  | peerAllocation | nativeRead | peerRead | missingNul
  deriving DecidableEq

/-- Exact runtime outcome of the named dataset lookup, raw original-name check, sequential
parallel schema metadata validation, and dataset datatype/dimensions checks inside
`hdf5_io.rs::read_hdf5_inner` (with `read_named_impl`'s `"named dataset missing" -> NotFound`
mapping). -/
inductive FindDatasetOutcome (α : Type) where
  | groupOpenFailed
  | failStop
  | linkQueryFailed
  | notFound
  | datasetOpenFailed
  | originalNameReadError (err : OriginalNameReadError)
  | originalNameMismatch
  | attrReadError (attr : Hdf5SchemaAttr) (err : ParallelAttrReadError)
  | unsupportedScalar (code : ℕ)
  | scalarMetadataMismatch
  | incompleteFile
  | invalidCommit
  | extraAbsentCheckFailed (isMismatch : Bool)
  | shapeOrProvenanceMismatch
  | datatypeCheckFailed (isMismatch : Bool)
  | dimensionsCheckFailed (isMismatch : Bool)
  | found (value : α)
  deriving DecidableEq

/-- Native observations, before `read_attr_phase` checks or agrees any of them. The
reserve and read inputs are indexed by the length actually obtained from HDF5. -/
structure ParallelAttrInput where
  existsQuery : Except ℤ Bool
  attrOpenOk : Bool
  typeOpenOk : Bool
  typeMatches : Bool
  spaceOpenOk : Bool
  shape : Except ℤ (List Std.U64)
  isScalar : Bool
  reserve : ℕ → Bool
  memoryOpenOk : Bool
  readCode : ℤ
  values : ℕ → Slice Std.U64

/-- Parallel `attribute_length`: checked conversion precedes the expected/max test. -/
def parallelAttrLength (shape : List Std.U64) (scalar : Bool) (expected : Option ℕ)
    (maxLen : ℕ) : Except ParallelAttrReadError ℕ := do
  let n ← match shape with
    | [] => if scalar then .ok 1 else .error .metadataMismatch
    | [d] => if d.val ≤ Usize.max then .ok d.val else .error .invalidAttrLength
    | _ => .error .metadataMismatch
  if n ≤ maxLen ∧ (expected.isNone ∨ expected = some n) then pure n
  else throw .metadataMismatch

def attrMetadataGate (sem : MpiSemantics k) (r : Fin k) (flags : Fin k → Bool) (localError : ParallelAttrReadError) :
    Except ParallelAttrReadError Unit :=
  let word := fun t => [if flags t then (1 : ℤ) else 0]
  if sem.allreduceMin word r = [1] then .ok ()
  else if sem.allreduceMax word r = [0] then .error localError
  else .error .metadataMismatch

def attrPhase (sem : MpiSemantics k) (r : Fin k) (flags : Fin k → Bool) (localError : ParallelAttrReadError) :
    Except ParallelAttrReadError Unit :=
  if sem.allreduceMin (fun t => [if flags t then (1 : ℤ) else 0]) r = [1] then .ok ()
  else .error localError

private def nativeOrPeer (successHere : Bool) : ParallelAttrReadError :=
  if successHere then .collectivePrecondition else .native

/-- `read_attr_phase` in read mode, conditional on the native handle closes returning.
`values` is the native payload decoded as little-endian words, not a read result:
missing, malformed, unrepresentable, unreserved and unread payloads cannot reach it. -/
def parallelAttrRead (sem : MpiSemantics k) (input : Fin k → ParallelAttrInput) (r : Fin k)
    (expected : Option ℕ) (maxLen : ℕ) :
    Except ParallelAttrReadError (Fin k → Slice Std.U64) := do
  attrPhase sem r (fun t => (input t).existsQuery.isOk) (nativeOrPeer (input r).existsQuery.isOk)
  attrMetadataGate sem r (fun t => (input t).existsQuery == .ok true) .metadataMismatch
  attrPhase sem r (fun t => (input t).attrOpenOk) .collectivePrecondition
  attrPhase sem r (fun t => (input t).typeOpenOk) .collectivePrecondition
  attrMetadataGate sem r (fun t => (input t).typeMatches) .metadataMismatch
  attrPhase sem r (fun t => (input t).spaceOpenOk) .collectivePrecondition
  attrPhase sem r (fun t => (input t).shape.isOk) (nativeOrPeer (input r).shape.isOk)
  let lengths := fun t => (input t).shape.toOption.elim (.error .metadataMismatch)
    (fun shape => parallelAttrLength shape (input t).isScalar expected maxLen)
  attrMetadataGate sem r (fun t => (lengths t).isOk)
    (match lengths r with | .error e => e | .ok _ => .metadataMismatch)
  let length := fun t => (lengths t).toOption.getD 0
  let reserve := fun t => if length t * 8 > Usize.max then some ParallelAttrReadError.sizeLimit
    else if (input t).reserve (length t) then none else some .allocationFailed
  attrPhase sem r (fun t => (reserve t).isNone) ((reserve r).getD .collectivePrecondition)
  attrPhase sem r (fun t => (input t).memoryOpenOk) .collectivePrecondition
  attrPhase sem r (fun t => decide (0 ≤ (input t).readCode)) (nativeOrPeer (decide (0 ≤ (input r).readCode)))
  pure (fun t => (input t).values (length t))

/-- Original-name inputs remain bytes; no UTF-8 premise or conversion precedes
comparison with the requested name. The name type query, reserve, read, and NUL gate
are distinct error sites. -/
structure OriginalNameInput where
  attrOpenOk : Bool
  typeOpenOk : Bool
  spaceOpenOk : Bool
  scalarShape : Bool
  size : Except ℤ Std.Usize
  stringTypeMatches : Bool
  reserve : Std.Usize → Bool
  readCode : ℤ
  bytes : Std.Usize → Slice Std.U8

private def namePhase (sem : MpiSemantics k) (r : Fin k) (flags : Fin k → Bool) (err : OriginalNameReadError) :
    Except OriginalNameReadError Unit :=
  if sem.allreduceMin (fun t => [if flags t then (1 : ℤ) else 0]) r = [1] then .ok ()
  else .error err

def parallelOriginalNameRead (sem : MpiSemantics k) (input : Fin k → OriginalNameInput) (r : Fin k) :
    Except OriginalNameReadError (Fin k → List Std.U8) := do
  namePhase sem r (fun t => (input t).attrOpenOk) .attrOpen
  namePhase sem r (fun t => (input t).typeOpenOk) .attrType
  namePhase sem r (fun t => (input t).spaceOpenOk) .attrSpace
  let size := fun t => (input t).size.toOption.getD 0#usize
  namePhase sem r (fun t => (input t).size.isOk && (input t).scalarShape &&
    decide (1 ≤ (size t).val ∧ (size t).val ≤ 1025) && (input t).stringTypeMatches)
    (if (input r).size.isOk then .malformedType else .nativeType)
  namePhase sem r (fun t => (input t).reserve (size t))
    (if (input r).reserve (size r) then .peerAllocation else .allocationFailed)
  namePhase sem r (fun t => decide (0 ≤ (input t).readCode))
    (if 0 ≤ (input r).readCode then .peerRead else .nativeRead)
  let bytes := fun t => ((input t).bytes (size t)).val
  namePhase sem r (fun t => (bytes t).getLast? == some 0#u8) .missingNul
  pure (fun t => (bytes t).dropLast)

/-- The stack byte buffer in `read_agreed_attr_phase` contains exactly the LE words. -/
def attrBytes (sl : Slice Std.U64) : Agreement.Bytes :=
  (sl.val.map (fun w => Agreement.le64 w.val)).flatten

structure AttrByteKernels where
  lengthEqual : Slice Std.U64 → Slice Std.U64 → Result Bool
  chunkCount : Std.Usize → Result Std.Usize
  chunkBounds : Std.Usize → Std.Usize → Result (Std.Usize × Std.Usize)
  bytesEqual : Slice Std.U8 → Slice Std.U8 → Result Bool

local notation "attrByteKernels" => (AttrByteKernels.mk MpiProtocolKernel.values_equal_u64
  MpiProtocolKernel.agreement_chunk_count MpiProtocolKernel.agreement_chunk_bounds
  MpiProtocolKernel.bytes_equal_u8)

/-- A read that reaches `agree_bytes` supplies its actual re-encoded payload,
then follows `agreeBytes_final` through length and chunk agreement. -/
def AttrBytesStage (sem : MpiSemantics k) (r : Fin k) (values : Fin k → Slice Std.U64)
    (onErr onOk : Prop) (wire : AttrByteKernels := attrByteKernels) : Prop :=
  ∀ bytes : Fin k → Slice Std.U8, (∀ t, toBytes (bytes t) = attrBytes (values t)) →
    ∀ lens : Fin k → Slice Std.U64, (∀ t, wireU64 (lens t) = [((bytes t).length : ℤ)]) →
    ∀ mn mx : Slice Std.U64,
      wireU64 mn = sem.allreduceMin (fun t => wireU64 (lens t)) r →
      wireU64 mx = sem.allreduceMax (fun t => wireU64 (lens t)) r →
      ∃ eq, wire.lengthEqual mn mx = ok eq ∧
        if !eq then onErr
        else ∃ n, wire.chunkCount (bytes r).len = ok n ∧
          (∀ c : Std.Usize, c.val < n.val →
            (∀ j < c.val, chunkAgrees (fun t => toBytes (bytes t)) (bytes r).length j) →
            ∃ start stop, wire.chunkBounds (bytes r).len c = ok (start, stop) ∧
              start.val = c.val * 512 ∧
              stop.val = start.val + min 512 ((bytes r).length - start.val) ∧
              stop.val ≤ (bytes r).length ∧
              ∀ chunk : Fin k → Slice Std.U8,
                (∀ t, toBytes (chunk t) = ((toBytes (bytes t)).drop start.val).take (stop.val - start.val)) →
                ∀ low high : Slice Std.U8,
                  wireU8 low = sem.allreduceMin (fun t => wireU8 (chunk t)) r →
                  wireU8 high = sem.allreduceMax (fun t => wireU8 (chunk t)) r →
                  ∃ eq, wire.bytesEqual low high = ok eq ∧
                    (eq = true ↔ chunkAgrees (fun t => toBytes (bytes t)) (bytes r).length c.val) ∧
                    (eq = false → onErr)) ∧
          ((∀ c < n.val, chunkAgrees (fun t => toBytes (bytes t)) (bytes r).length c) → onOk)

private theorem attrBytesStage_holds (sem : MpiSemantics k) (r : Fin k)
    (values : Fin k → Slice Std.U64) (onErr onOk : Prop)
    (hErr : onErr) (hOk : onOk) : AttrBytesStage sem r values onErr onOk := by
  intro bytes hbytes lens hlens mn mx hmn hmx
  obtain ⟨eq, heq, htail⟩ := agreeBytes_final sem bytes r lens hlens mn mx hmn hmx
  refine ⟨eq, heq, ?_⟩
  cases eq with
  | false => exact hErr
  | true =>
    obtain ⟨_, n, hn, _, hchunks, _⟩ := htail
    refine ⟨n, hn, ?_, fun _ => hOk⟩
    intro c hc hp
    obtain ⟨start, stop, hbound, hs, ht, hle, hstep⟩ := hchunks c hc hp
    refine ⟨start, stop, hbound, hs, ht, hle, fun chunk hchunk lo hi hlo hhi => ?_⟩
    obtain ⟨eq, heq, hcontent, _⟩ := hstep chunk hchunk lo hi hlo hhi
    exact ⟨eq, heq, hcontent, fun _ => hErr⟩

private theorem attrBytesStage_mono {sem : MpiSemantics k} {r : Fin k}
    {values : Fin k → Slice Std.U64} {P Q P' Q' : Prop}
    (h : AttrBytesStage sem r values P Q) (herr : P → P') (hok : Q → Q') :
    AttrBytesStage sem r values P' Q' := by
  intro bytes hbytes lens hlens mn mx hmn hmx
  obtain ⟨eq, heq, htail⟩ := h bytes hbytes lens hlens mn mx hmn hmx
  refine ⟨eq, heq, ?_⟩
  cases eq with
  | false => exact herr htail
  | true =>
    obtain ⟨n, hn, hchunks, halt⟩ := htail
    refine ⟨n, hn, ?_, fun ha => hok (halt ha)⟩
    intro c hc hp
    obtain ⟨start, stop, hbound, hs, ht, hle, hstep⟩ := hchunks c hc hp
    refine ⟨start, stop, hbound, hs, ht, hle, fun chunk hchunk lo hi hlo hhi => ?_⟩
    obtain ⟨eq, heq, hcontent, hfail⟩ := hstep chunk hchunk lo hi hlo hhi
    exact ⟨eq, heq, hcontent, fun hf => herr (hfail hf)⟩

/-- At a scalar attribute, a successful raw transfer provides exactly one word.
The singleton witness is tied to the bytes being agreed, not a separate input value. -/
def ParallelScalarAttrStage {α : Type} (sem : MpiSemantics k) (r : Fin k)
    (attr : Hdf5SchemaAttr) (onErr : FindDatasetOutcome α → Prop)
    (onOk : Slice Std.U64 → Std.U64 → Prop) (wire : AttrByteKernels := attrByteKernels) : Prop :=
  ∀ input : Fin k → ParallelAttrInput,
    match parallelAttrRead sem input r (some 1) 1 with
    | .error e => onErr (.attrReadError attr e)
    | .ok values => AttrBytesStage sem r values (onErr (.attrReadError attr .collectivePrecondition))
        (∀ v : Std.U64, (values r).val = [v] → onOk (values r) v) wire

def ParallelVecAttrStage {α : Type} (sem : MpiSemantics k) (r : Fin k)
    (attr : Hdf5SchemaAttr) (expected : Option ℕ) (maxLen : ℕ)
    (onErr : FindDatasetOutcome α → Prop) (onOk : Slice Std.U64 → Prop)
    (wire : AttrByteKernels := attrByteKernels) : Prop :=
  ∀ input : Fin k → ParallelAttrInput,
    match parallelAttrRead sem input r expected maxLen with
    | .error e => onErr (.attrReadError attr e)
    | .ok values => AttrBytesStage sem r values (onErr (.attrReadError attr .collectivePrecondition))
        (onOk (values r)) wire

private theorem parallelScalarAttrStage_holds {α : Type} (sem : MpiSemantics k) (r : Fin k)
    (attr : Hdf5SchemaAttr) (onErr : FindDatasetOutcome α → Prop)
    (onOk : Slice Std.U64 → Std.U64 → Prop)
    (he : ∀ e, onErr (.attrReadError attr e))
    (ho : ∀ sl v, sl.val = [v] → onOk sl v) : ParallelScalarAttrStage sem r attr onErr onOk := by
  intro input
  cases h : parallelAttrRead sem input r (some 1) 1 with
  | error e => exact he e
  | ok slices => exact attrBytesStage_holds sem r slices _ _ (he _) (ho (slices r))

private theorem parallelScalarAttrStage_mono {α : Type} {sem : MpiSemantics k} {r : Fin k}
    {attr : Hdf5SchemaAttr} {P P' : FindDatasetOutcome α → Prop}
    {Q Q' : Slice Std.U64 → Std.U64 → Prop}
    (h : ParallelScalarAttrStage sem r attr P Q) (he : ∀ o, P o → P' o)
    (ho : ∀ sl v, Q sl v → Q' sl v) : ParallelScalarAttrStage sem r attr P' Q' := by
  intro input
  have hi := h input
  cases hr : parallelAttrRead sem input r (some 1) 1 with
  | error e => simp only [hr] at hi; exact he _ hi
  | ok slices =>
    simp only [hr] at hi
    exact attrBytesStage_mono hi (he _) (fun h v hv => ho _ _ (h v hv))

private theorem parallelVecAttrStage_holds {α : Type} (sem : MpiSemantics k) (r : Fin k)
    (attr : Hdf5SchemaAttr) (expected : Option ℕ) (maxLen : ℕ)
    (onErr : FindDatasetOutcome α → Prop) (onOk : Slice Std.U64 → Prop)
    (he : ∀ e, onErr (.attrReadError attr e)) (ho : ∀ sl, onOk sl) :
    ParallelVecAttrStage sem r attr expected maxLen onErr onOk := by
  intro input
  cases h : parallelAttrRead sem input r expected maxLen with
  | error e => exact he e
  | ok slices => exact attrBytesStage_holds sem r slices _ _ (he _) (ho (slices r))

/-- `finish_schema_shapes` (`hdf5_io.rs:1975-2020`) + dataset datatype/dimensions checks
(`hdf5_io.rs:1459-1484`), reached only after scalar attributes and commit marker pass
`metadata_gate`. -/
def Hdf5ShapeAndDatasetStage {α : Type} (sem : MpiSemantics k) (r : Fin k)
    (vglobal vextra : Slice Std.Usize) (vwidth : Std.Usize) (er : Std.U64)
    (onOutcome : FindDatasetOutcome α → Prop) (value : α) : Prop :=
    let afterExtra (extraSl : Slice Std.U64) : Prop :=
      ParallelVecAttrStage sem r .globalShape (some vglobal.length) vglobal.length onOutcome fun globalSl =>
        ParallelVecAttrStage sem r .writerGrid none 1024 onOutcome fun gridSl =>
          ParallelVecAttrStage sem r .writerPermutation (some vglobal.length) vglobal.length onOutcome fun permSl =>
            ∃ ec bf vs gs xs gr pr,
              FormatKernel.element_count_u64_two globalSl extraSl = ok ec ∧
              SerialLayoutKernel.shape_bytes_fit ec false (UScalar.cast .U64 vwidth) = ok bf ∧
              FormatKernel.valid_shape globalSl = ok vs ∧
              SchemaKernel.same_extents globalSl vglobal = ok gs ∧
              SchemaKernel.same_extents extraSl vextra = ok xs ∧
              SchemaKernel.check_writer_grid gridSl vglobal.len = ok gr ∧
              FormatKernel.is_permutation permSl vglobal.len = ok pr ∧
              let shapeOkLocal : Bool := bf && vs && gs && xs && (match gr with | .Ok () => true | .Err _ => false) && pr
              ∀ shapeFlags : Fin k → Bool,
                shapeFlags r = shapeOkLocal →
                ∀ minSh maxSh : ℤ,
                  [minSh] = sem.allreduceMin
                    (fun s => [if shapeFlags s then (1 : ℤ) else 0]) r →
                  [maxSh] = sem.allreduceMax
                    (fun s => [if shapeFlags s then (1 : ℤ) else 0]) r →
                  if !decide (minSh = 1) then
                    onOutcome .shapeOrProvenanceMismatch
                  else
                    shapeOkLocal = true ∧
                    ∀ (dtypeQueryOk : Bool) (dtypeFlags : Fin k → Bool)
                      (minDt maxDt : ℤ),
                      [minDt] = sem.allreduceMin
                        (fun s => [if dtypeFlags s then (1 : ℤ) else 0]) r →
                      [maxDt] = sem.allreduceMax
                        (fun s => [if dtypeFlags s then (1 : ℤ) else 0]) r →
                      if !dtypeQueryOk then
                        onOutcome (.datatypeCheckFailed false)
                      else if !decide (minDt = 1) then
                        onOutcome (.datatypeCheckFailed true)
                      else
                        ∀ (dimsQueryOk : Bool) (dimsFlags : Fin k → Bool)
                          (minDm maxDm : ℤ),
                          [minDm] = sem.allreduceMin
                            (fun s => [if dimsFlags s then (1 : ℤ) else 0]) r →
                          [maxDm] = sem.allreduceMax
                            (fun s => [if dimsFlags s then (1 : ℤ) else 0]) r →
                          if !dimsQueryOk then
                            onOutcome (.dimensionsCheckFailed false)
                          else if !decide (minDm = 1) then
                            onOutcome (.dimensionsCheckFailed true)
                          else
                            onOutcome (.found value)
    if 0 < er.val then
      ParallelVecAttrStage sem r .extraShape (some er.val) er.val onOutcome afterExtra
    else
      ∀ (extraAbsentQueryOk : Bool) (extraAbsentExists : Fin k → Bool),
      if !extraAbsentQueryOk then
        onOutcome (.extraAbsentCheckFailed false)
      else
        ∀ minEx maxEx : ℤ,
          [minEx] = sem.allreduceMin
            (fun s => [if !extraAbsentExists s then (1 : ℤ) else 0]) r →
          [maxEx] = sem.allreduceMax
            (fun s => [if !extraAbsentExists s then (1 : ℤ) else 0]) r →
          if !decide (minEx = 1) then
            onOutcome (.extraAbsentCheckFailed true)
          else
            ∀ emptyExtra : Slice Std.U64, emptyExtra.val = [] → afterExtra emptyExtra

private theorem hdf5ShapeAndDatasetStage_holds {α : Type} (sem : MpiSemantics k) (r : Fin k)
    (vglobal vextra : Slice Std.Usize) (vwidth : Std.Usize) (er : Std.U64)
    (value : α) (onOutcome : FindDatasetOutcome α → Prop)
    (hOther : ∀ o, (∀ v, o ≠ .found v) → onOutcome o)
    (hFound : onOutcome (.found value)) :
    Hdf5ShapeAndDatasetStage sem r vglobal vextra vwidth er onOutcome value := by
  have hafter : ∀ extraSl : Slice Std.U64,
      ParallelVecAttrStage sem r .globalShape (some vglobal.length) vglobal.length onOutcome fun globalSl =>
        ParallelVecAttrStage sem r .writerGrid none 1024 onOutcome fun gridSl =>
          ParallelVecAttrStage sem r .writerPermutation (some vglobal.length) vglobal.length onOutcome fun permSl =>
            ∃ ec bf vs gs xs gr pr,
              FormatKernel.element_count_u64_two globalSl extraSl = ok ec ∧
              SerialLayoutKernel.shape_bytes_fit ec false (UScalar.cast .U64 vwidth) = ok bf ∧
              FormatKernel.valid_shape globalSl = ok vs ∧
              SchemaKernel.same_extents globalSl vglobal = ok gs ∧
              SchemaKernel.same_extents extraSl vextra = ok xs ∧
              SchemaKernel.check_writer_grid gridSl vglobal.len = ok gr ∧
              FormatKernel.is_permutation permSl vglobal.len = ok pr ∧
              let shapeOkLocal : Bool := bf && vs && gs && xs && (match gr with | .Ok () => true | .Err _ => false) && pr
              ∀ shapeFlags : Fin k → Bool,
                shapeFlags r = shapeOkLocal →
                ∀ minSh maxSh : ℤ,
                  [minSh] = sem.allreduceMin
                    (fun s => [if shapeFlags s then (1 : ℤ) else 0]) r →
                  [maxSh] = sem.allreduceMax
                    (fun s => [if shapeFlags s then (1 : ℤ) else 0]) r →
                  if !decide (minSh = 1) then
                    onOutcome .shapeOrProvenanceMismatch
                  else
                    shapeOkLocal = true ∧
                    ∀ (dtypeQueryOk : Bool) (dtypeFlags : Fin k → Bool)
                      (minDt maxDt : ℤ),
                      [minDt] = sem.allreduceMin
                        (fun s => [if dtypeFlags s then (1 : ℤ) else 0]) r →
                      [maxDt] = sem.allreduceMax
                        (fun s => [if dtypeFlags s then (1 : ℤ) else 0]) r →
                      if !dtypeQueryOk then
                        onOutcome (.datatypeCheckFailed false)
                      else if !decide (minDt = 1) then
                        onOutcome (.datatypeCheckFailed true)
                      else
                        ∀ (dimsQueryOk : Bool) (dimsFlags : Fin k → Bool)
                          (minDm maxDm : ℤ),
                          [minDm] = sem.allreduceMin
                            (fun s => [if dimsFlags s then (1 : ℤ) else 0]) r →
                          [maxDm] = sem.allreduceMax
                            (fun s => [if dimsFlags s then (1 : ℤ) else 0]) r →
                          if !dimsQueryOk then
                            onOutcome (.dimensionsCheckFailed false)
                          else if !decide (minDm = 1) then
                            onOutcome (.dimensionsCheckFailed true)
                          else
                            onOutcome (.found value) := by
    intro extraSl
    apply parallelVecAttrStage_holds sem r _ _ _ _ _ (fun e => hOther _ (fun _ h => by cases h))
    intro globalSl
    apply parallelVecAttrStage_holds sem r _ _ _ _ _ (fun e => hOther _ (fun _ h => by cases h))
    intro gridSl
    apply parallelVecAttrStage_holds sem r _ _ _ _ _ (fun e => hOther _ (fun _ h => by cases h))
    intro permSl
    obtain ⟨ec, hec, _⟩ := wp_spec_to_exists (element_count_u64_two_spec globalSl extraSl)
    have hbf := shape_bytes_fit_spec ec false (UScalar.cast .U64 vwidth)
    obtain ⟨vs, hvs, _⟩ := wp_spec_to_exists (valid_shape_spec globalSl)
    have hgs := (same_extents_iff globalSl vglobal).1
    have hxs := (same_extents_iff extraSl vextra).1
    obtain ⟨gr, hgr, _⟩ := check_writer_grid_refines_both_backends gridSl vglobal.len
    have hpr := is_permutation_refines_spec permSl vglobal.len
    refine ⟨ec, _, vs, _, _, gr, _, hec, hbf, hvs, hgs, hxs, hgr, hpr, ?_⟩
    dsimp only
    intro shapeFlags hsr minSh maxSh hminSh hmaxSh
    obtain ⟨hallSh, _, _⟩ :=
      collective_state_spec sem shapeFlags r minSh maxSh hminSh hmaxSh
    cases hs : decide (minSh = 1) with
    | false =>
      simp only [Bool.not_false, ↓reduceIte]
      exact hOther _ (fun _ hc => by cases hc)
    | true =>
      simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      refine ⟨hsr.symm.trans (hallSh.mp hs r), ?_⟩
      intro dtypeQueryOk dtypeFlags minDt maxDt _ _
      split_ifs
      · exact hOther _ (fun _ hc => by cases hc)
      · exact hOther _ (fun _ hc => by cases hc)
      · intro dimsQueryOk dimsFlags minDm maxDm _ _
        split_ifs
        · exact hOther _ (fun _ hc => by cases hc)
        · exact hOther _ (fun _ hc => by cases hc)
        · exact hFound
  dsimp only [Hdf5ShapeAndDatasetStage]
  by_cases her : 0 < er.val
  · rw [ite_eq_left her]
    exact parallelVecAttrStage_holds sem r _ _ _ _ _
      (fun _ => hOther _ (fun _ h => by cases h)) hafter
  · rw [ite_eq_right her]
    intro extraAbsentQueryOk extraAbsentExists
    cases extraAbsentQueryOk with
    | false => rw [ite_eq_left (by decide)]; exact hOther _ (fun _ hc => by cases hc)
    | true =>
      rw [ite_eq_right (by decide)]
      intro minEx maxEx _ _
      split_ifs
      · exact hOther _ (fun _ hc => by cases hc)
      · intro emptyExtra _; exact hafter emptyExtra

/-- **`NamedCollections.findDataset`** (`hdf5_io.rs::read_hdf5_inner`, called from
`read_named_impl` with `expected_name = Some(key.as_bytes())` and `dataset_name = hexLink key`),
returning `FindDatasetOutcome α` across every reachable stage on `domain = all`. -/
theorem findDataset_final {α : Type} (sem : MpiSemantics k) (file : Hdf5File α) (key : String)
    (groupOpenOk linkQueryOk : Fin k → Bool) (r : Fin k) :
    if (∃ s t, groupOpenOk s ≠ groupOpenOk t) then
      ∃ out : FindDatasetOutcome α, out = .failStop
    else if (∀ s, groupOpenOk s = false) then
      ∃ out : FindDatasetOutcome α, out = .groupOpenFailed
    else
      ∃ wQuery : Fin k → Std.I32,
        (∀ s, MpiProtocolKernel.phase_word (linkQueryOk s) = ok (wQuery s)) ∧
        ∀ redQuery : Std.I32,
          [redQuery.val] = sem.allreduceMin (fun s => [(wQuery s).val]) r →
          ∃ allQuery, MpiProtocolKernel.phase_passed redQuery = ok allQuery ∧
            (allQuery = false →
              ∃ out : FindDatasetOutcome α,
                out = .linkQueryFailed ∧ ∃ s, linkQueryOk s = false) ∧
            (allQuery = true →
              ∀ present : Fin k → Bool,
                ∀ minPres maxPres : ℤ,
                  [minPres] = sem.allreduceMin
                    (fun s => [if present s then (1 : ℤ) else 0]) r →
                  [maxPres] = sem.allreduceMax
                    (fun s => [if present s then (1 : ℤ) else 0]) r →
                  if !decide (minPres = 1) then
                    ∃ out : FindDatasetOutcome α,
                      out = .notFound ∧
                      (∃ s, present s = false) ∧
                      ((∀ s, present s = (file.find? fun d => d.link == hexLink key).isSome) →
                        findDataset file key = .error .notFound)
                  else
                    (∀ s, present s = true) ∧
                    ∀ (datasetOpenOk : Fin k → Bool),
                      if (∃ s t, datasetOpenOk s ≠ datasetOpenOk t) then
                        ∃ out : FindDatasetOutcome α, out = .failStop
                      else if (∀ s, datasetOpenOk s = false) then
                        ∃ out : FindDatasetOutcome α, out = .datasetOpenFailed
                      else
                        ∀ (d : Dataset α),
                          file.find? (fun e => e.link == hexLink key) = some d →
                          ∀ (original : Fin k → OriginalNameInput)
                            (expected : Slice Std.U8),
                            toBytes expected = key.toUTF8.data.toList →
                            match parallelOriginalNameRead sem original r with
                            | .error err =>
                                ∃ out : FindDatasetOutcome α,
                                  out = .originalNameReadError err
                            | .ok rawName =>
                                ∀ actual : Fin k → Slice Std.U8,
                                  (∀ t, (actual t).val = rawName t) →
                                ∃ nameEq : Fin k → Bool,
                                  (∀ s, Hdf5ControlKernel.named_bytes_equal (actual s) expected =
                                    ok (nameEq s)) ∧
                                  ∀ minNm maxNm : ℤ,
                                    [minNm] = sem.allreduceMin
                                      (fun s => [if nameEq s then (1 : ℤ) else 0]) r →
                                    [maxNm] = sem.allreduceMax
                                      (fun s => [if nameEq s then (1 : ℤ) else 0]) r →
                                    if !decide (minNm = 1) then
                                      ∃ out : FindDatasetOutcome α,
                                        out = .originalNameMismatch ∧
                                        (∃ s, toBytes (actual s) ≠ key.toUTF8.data.toList) ∧
                                        ((∀ s, toBytes (actual s) = d.name.toUTF8.data.toList) →
                                          d.name ≠ key ∧
                                          findDataset file key = .error (.io .metadataMismatch))
                                    else
                                      (∀ s, toBytes (actual s) = key.toUTF8.data.toList) ∧
                                      ((∀ s, toBytes (actual s) = d.name.toUTF8.data.toList) →
                                        d.name = key) ∧
                                        ParallelScalarAttrStage (α := α) sem r .version
                                          (fun o => ∃ out : FindDatasetOutcome α, out = o)
                                          fun version ver =>
                                        ParallelScalarAttrStage (α := α) sem r .commit
                                          (fun o => ∃ out : FindDatasetOutcome α, out = o)
                                          fun _commit cm =>
                                        ParallelScalarAttrStage (α := α) sem r .rank
                                          (fun o => ∃ out : FindDatasetOutcome α, out = o)
                                          fun rank _rv =>
                                        ParallelScalarAttrStage (α := α) sem r .typeCode
                                          (fun o => ∃ out : FindDatasetOutcome α, out = o)
                                          fun code cv =>
                                          ∃ retW retRes,
                                            FormatKernel.retired_scalar_width cv = ok retW ∧
                                            SerialLayoutKernel.check_retired_scalar version
                                              retW.isSome = ok retRes ∧
                                            match retRes with
                                            | .Err _ =>
                                                ∃ out : FindDatasetOutcome α,
                                                  out = .unsupportedScalar cv.val ∧
                                                  ver.val = 4 ∧ retW.isSome = true
                                            | .Ok _ =>
                                                ¬ (ver.val = 4 ∧ retW.isSome = true) ∧
                                                  ParallelScalarAttrStage (α := α) sem r .width
                                                    (fun o => ∃ out : FindDatasetOutcome α, out = o)
                                                    fun width _wv =>
                                                  ParallelScalarAttrStage (α := α) sem r .extraRank
                                                    (fun o => ∃ out : FindDatasetOutcome α, out = o)
                                                    fun extraRank ev =>
                                                    ∀ (vglobal vextra : Fin k → Slice Std.Usize)
                                                      (vcode : Fin k → Std.U64)
                                                      (vwidth : Fin k → Std.Usize),
                                                      ∃ (vOk rOk cOk wOk eOk : Fin k → Bool)
                                                        (erOk : Bool)
                                                        (cs : SchemaKernel.CommitStateKernel),
                                                        (∀ s,
                                                          SerialLayoutKernel.scalar_matches version
                                                            4#u64 = ok (vOk s) ∧
                                                          SerialLayoutKernel.scalar_matches rank
                                                            (UScalar.cast .U64 (vglobal s).len) =
                                                              ok (rOk s) ∧
                                                          SerialLayoutKernel.scalar_matches code
                                                            (vcode s) = ok (cOk s) ∧
                                                          SerialLayoutKernel.scalar_matches width
                                                            (UScalar.cast .U64 (vwidth s)) =
                                                              ok (wOk s) ∧
                                                          SerialLayoutKernel.scalar_matches extraRank
                                                            (UScalar.cast .U64 (vextra s).len) =
                                                              ok (eOk s)) ∧
                                                        SchemaKernel.rank_in_range ev = ok erOk ∧
                                                        SchemaKernel.commit_state cm = ok cs ∧
                                                        let metaOk : Fin k → Bool := fun s =>
                                                          vOk s && rOk s && cOk s && wOk s &&
                                                          eOk s && erOk
                                                        let gateOk : Fin k → Bool := fun s =>
                                                          metaOk s && (match cs with | .Complete => true | _ => false)
                                                        ∀ minG maxG : ℤ,
                                                          [minG] = sem.allreduceMin
                                                            (fun s => [if gateOk s then (1 : ℤ) else 0]) r →
                                                          [maxG] = sem.allreduceMax
                                                            (fun s => [if gateOk s then (1 : ℤ) else 0]) r →
                                                          if !decide (minG = 1) then
                                                            if decide (maxG = 1 ∧ minG = 0) then
                                                              ∃ out : FindDatasetOutcome α,
                                                                out = .scalarMetadataMismatch ∧
                                                                ∃ s t, gateOk s ≠ gateOk t
                                                            else if !metaOk r then
                                                              ∃ out : FindDatasetOutcome α,
                                                                out = .scalarMetadataMismatch ∧
                                                                ((∀ s, toBytes (actual s) = d.name.toUTF8.data.toList) →
                                                                  (d.committed = false →
                                                                    findDataset file key =
                                                                      .error (.io .incompleteFile)) ∧
                                                                  (d.committed = true →
                                                                    findDataset file key =
                                                                      .ok d.value))
                                                            else
                                                              match cs with
                                                              | .Incomplete =>
                                                                  ∃ out : FindDatasetOutcome α,
                                                                    out = .incompleteFile ∧
                                                                    cm.val = 0x494e_434f_4d50_4c45 ∧
                                                                    ((∀ s, toBytes (actual s) = d.name.toUTF8.data.toList) →
                                                                      d.committed = false →
                                                                      findDataset file key =
                                                                        .error (.io .incompleteFile))
                                                              | .Invalid =>
                                                                  ∃ out : FindDatasetOutcome α,
                                                                    out = .invalidCommit ∧
                                                                    cm.val ≠ 0x434f_4d4d_4954_5445 ∧
                                                                    cm.val ≠ 0x494e_434f_4d50_4c45
                                                              | .Complete => False
                                                          else
                                                            (∀ s, metaOk s = true) ∧
                                                            cs = .Complete ∧
                                                            cm.val = 0x434f_4d4d_4954_5445 ∧
                                                            ((∀ s, toBytes (actual s) = d.name.toUTF8.data.toList) →
                                                              d.committed = true →
                                                              findDataset file key = .ok d.value) ∧
                                                            Hdf5ShapeAndDatasetStage sem r
                                                              (vglobal r) (vextra r) (vwidth r) ev
                                                              (fun o => ∃ out : FindDatasetOutcome α,
                                                                out = o)
                                                              d.value) := by
  by_cases hgmix : ∃ s t, groupOpenOk s ≠ groupOpenOk t
  · rw [ite_eq_left hgmix]; exact ⟨.failStop, rfl⟩
  rw [ite_eq_right hgmix]
  by_cases hgallf : ∀ s, groupOpenOk s = false
  · rw [ite_eq_left hgallf]; exact ⟨.groupOpenFailed, rfl⟩
  rw [ite_eq_right hgallf]
  obtain ⟨wQuery, hwQuery, hPhaseQuery⟩ := phase_final sem linkQueryOk r
  refine ⟨wQuery, hwQuery, fun redQuery hredQuery => ?_⟩
  refine ⟨Agreement.phase linkQueryOk, hPhaseQuery redQuery hredQuery, ?_, ?_⟩
  · intro hf
    have hnt : ¬ ∀ s, linkQueryOk s = true := fun h => by
      rw [(Agreement.phase_iff linkQueryOk).mpr h] at hf; cases hf
    push Not at hnt
    obtain ⟨s, hs⟩ := hnt
    exact ⟨.linkQueryFailed, rfl, s, Bool.eq_false_iff.mpr hs⟩
  · intro _ present minPres maxPres hminPres hmaxPres
    obtain ⟨hallP, _, _⟩ :=
      collective_state_spec sem present r minPres maxPres hminPres hmaxPres
    cases hp : decide (minPres = 1) with
    | false =>
      simp only [Bool.not_false, ↓reduceIte]
      have hnotAll : ¬ ∀ s, present s = true := fun h => by rw [hallP.mpr h] at hp; cases hp
      push Not at hnotAll
      obtain ⟨s, hs⟩ := hnotAll
      have hsf : present s = false := Bool.eq_false_iff.mpr hs
      refine ⟨.notFound, rfl, ⟨s, hsf⟩, fun hcons => ?_⟩
      have hnone : (file.find? fun d => d.link == hexLink key).isSome = false := by
        rw [← hcons s, hsf]
      cases hfind : file.find? (fun d => d.link == hexLink key) with
      | none => unfold findDataset; rw [hfind]
      | some d => rw [hfind] at hnone; cases hnone
    | true =>
      simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      refine ⟨hallP.mp hp, fun datasetOpenOk => ?_⟩
      by_cases hdmix : ∃ s t, datasetOpenOk s ≠ datasetOpenOk t
      · rw [ite_eq_left hdmix]; exact ⟨.failStop, rfl⟩
      rw [ite_eq_right hdmix]
      by_cases hdallf : ∀ s, datasetOpenOk s = false
      · rw [ite_eq_left hdallf]; exact ⟨.datasetOpenFailed, rfl⟩
      rw [ite_eq_right hdallf]
      intro d hfind original expected hexp
      cases hname : parallelOriginalNameRead sem original r with
      | error err => exact ⟨.originalNameReadError err, rfl⟩
      | ok rawName =>
        intro actual hactual
        let nmEq : Fin k → Bool := fun s => decide (toBytes (actual s) = toBytes expected)
        refine ⟨nmEq, fun s => named_bytes_equal_spec (actual s) expected,
          fun minNm maxNm hminNm hmaxNm => ?_⟩
        obtain ⟨hallN, _, _⟩ :=
          collective_state_spec sem nmEq r minNm maxNm hminNm hmaxNm
        cases hn : decide (minNm = 1) with
        | false =>
          simp only [Bool.not_false, ↓reduceIte]
          have hnotAll : ¬ ∀ s, nmEq s = true := fun h => by rw [hallN.mpr h] at hn; cases hn
          push Not at hnotAll
          obtain ⟨s, hs⟩ := hnotAll
          have hne : toBytes (actual s) ≠ key.toUTF8.data.toList := by
            rw [← hexp]
            exact fun heq => hs (by simp [nmEq, heq])
          refine ⟨.originalNameMismatch, rfl, ⟨s, hne⟩, fun hact => ?_⟩
          have hdne : d.name ≠ key := fun h => hne ((hact s).trans (h ▸ rfl))
          refine ⟨hdne, ?_⟩
          unfold findDataset; rw [hfind]; simp [hdne]
        | true =>
          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
          have hallBytes : ∀ s, toBytes (actual s) = key.toUTF8.data.toList := fun s => by
            have hs := hallN.mp hn s
            rw [← hexp]; exact of_decide_eq_true hs
          have hdEqOf : (∀ s, toBytes (actual s) = d.name.toUTF8.data.toList) → d.name = key :=
            fun hact => (string_eq_iff_utf8 d.name key).mp ((hact 0).symm.trans (hallBytes 0))
          refine ⟨hallBytes, hdEqOf, ?_⟩
          apply parallelScalarAttrStage_holds sem r _ _ _ (fun e => ⟨_, rfl⟩)
          intro version vv hver
          apply parallelScalarAttrStage_holds sem r _ _ _ (fun e => ⟨_, rfl⟩)
          intro _commit cm _
          apply parallelScalarAttrStage_holds sem r _ _ _ (fun e => ⟨_, rfl⟩)
          intro rank rv hrv
          apply parallelScalarAttrStage_holds sem r _ _ _ (fun e => ⟨_, rfl⟩)
          intro code cv hcv
          obtain ⟨retW, retRes, hretW, hretRes, _⟩ :=
            hdf5Retired_final version (cv)
          refine ⟨retW, retRes, hretW, hretRes, ?_⟩
          have hchkR : SerialLayoutKernel.check_retired_scalar version retW.isSome =
              ok (if vv = 4#u64 ∧ retW.isSome = true then .Err .RetiredScalar
                  else .Ok (decide (vv = 4#u64))) := by
            unfold SerialLayoutKernel.check_retired_scalar SerialLayoutKernel.FORMAT_VERSION
            have hlen1 : Slice.len version = 1#usize :=
              UScalar.eq_of_val_eq (by rw [Slice.len_val, Slice.length, hver]; rfl)
            have hidx0 : Slice.index_usize version 0#usize = ok (vv) := by
              have hlt : (0#usize).val < version.length := by
                rw [Slice.length, hver]; simp
              simpa [hver] using slice_index_ok version 0#usize hlt
            simp only [hlen1, ↓reduceIte, hidx0, bind_ok]
            by_cases hv4 : vv = 4#u64
            · simp only [hv4, decide_true, ↓reduceIte, true_and]
              cases retW.isSome <;> rfl
            · simp only [hv4, decide_false, Bool.false_eq_true, ↓reduceIte, false_and]
          have hresEq := ok_inj (hretRes.symm.trans hchkR)
          cases retRes with
          | Err _ =>
            by_cases hcond : vv = 4#u64 ∧ retW.isSome = true
            · exact ⟨.unsupportedScalar (cv).val, rfl,
                by rw [hcond.1]; rfl, hcond.2⟩
            · rw [ite_eq_right hcond] at hresEq; cases hresEq
          | Ok _ =>
            have hnotRet : ¬ ((vv).val = 4 ∧ retW.isSome = true) := by
              rintro ⟨hv4, hrT⟩
              have h4eq : vv = 4#u64 := UScalar.eq_of_val_eq hv4
              have hcond : vv = 4#u64 ∧ retW.isSome = true := ⟨h4eq, hrT⟩
              rw [ite_eq_left hcond] at hresEq; cases hresEq
            refine ⟨hnotRet, ?_⟩
            apply parallelScalarAttrStage_holds sem r _ _ _ (fun e => ⟨_, rfl⟩)
            intro width wv hwv
            apply parallelScalarAttrStage_holds sem r _ _ _ (fun e => ⟨_, rfl⟩)
            intro extraRank ev hev vglobal vextra vcode vwidth
            have her := (combined_rank_in_range_iff (ev) 0#u64).1
            obtain ⟨hComp, hInc, hInv, hExh⟩ :=
              commit_state_exhaustive (cm)
            obtain ⟨cs, hcs, _⟩ := hExh .parallelHdf5
            refine ⟨_, _, _, _, _, _, cs,
              fun s => ⟨scalar_matches_1 version (vv) 4#u64 hver,
                scalar_matches_1 rank (rv) _ hrv,
                scalar_matches_1 code (cv) _ hcv,
                scalar_matches_1 width (wv) _ hwv,
                scalar_matches_1 extraRank (ev) _ hev⟩,
              her, hcs, ?_⟩
            intro minG maxG hminG hmaxG
            obtain ⟨hallG, hmixG, hallGF⟩ :=
              collective_state_spec sem _ r minG maxG hminG hmaxG
            cases hg : decide (minG = 1) with
            | false =>
              simp only [Bool.not_false, ↓reduceIte]
              cases hmx : decide (maxG = 1 ∧ minG = 0) with
              | true =>
                simp only [↓reduceIte]
                exact ⟨.scalarMetadataMismatch, rfl, hmixG.mp hmx⟩
              | false =>
                simp only [Bool.false_eq_true, ↓reduceIte]
                have hgrF := hallGF.mp ⟨hg, hmx⟩ r
                by_cases hmr : (decide ((vv).val = (4#u64).val) &&
                    decide ((rv).val = (UScalar.cast .U64 (vglobal r).len).val) &&
                    decide ((cv).val = (vcode r).val) &&
                    decide ((wv).val = (UScalar.cast .U64 (vwidth r)).val) &&
                    decide ((ev).val = (UScalar.cast .U64 (vextra r).len).val) &&
                    decide ((ev).val ≤ 1024)) = true
                · simp only [hmr, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
                  cases cs with
                  | Incomplete =>
                    refine ⟨.incompleteFile, rfl, hInc.mp hcs, fun hact hunc => ?_⟩
                    unfold findDataset; rw [hfind]; simp [hdEqOf hact, hunc]
                  | Invalid =>
                    exact ⟨.invalidCommit, rfl, hInv.mp hcs⟩
                  | Complete =>
                    have hgrF' := hallGF.mp ⟨hg, hmx⟩ r
                    dsimp only at hgrF'
                    rw [hmr] at hgrF'
                    cases hgrF'
                · have hmrF := Bool.eq_false_iff.mpr hmr
                  simp only [hmrF, Bool.not_false, ↓reduceIte]
                  refine ⟨.scalarMetadataMismatch, rfl, fun hact => ⟨fun hunc => ?_, fun hcom => ?_⟩⟩
                  · unfold findDataset; rw [hfind]; simp [hdEqOf hact, hunc]
                  · unfold findDataset; rw [hfind]; simp [hdEqOf hact, hcom]
            | true =>
              simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
              have hallGT := hallG.mp hg
              have hmrT : ∀ s, (decide ((vv).val = (4#u64).val) &&
                  decide ((rv).val = (UScalar.cast .U64 (vglobal s).len).val) &&
                  decide ((cv).val = (vcode s).val) &&
                  decide ((wv).val = (UScalar.cast .U64 (vwidth s)).val) &&
                  decide ((ev).val = (UScalar.cast .U64 (vextra s).len).val) &&
                  decide ((ev).val ≤ 1024)) = true :=
                fun s => (Bool.and_eq_true _ _).mp (hallGT s) |>.1
              have hcsEq : cs = .Complete := by
                have hc := ((Bool.and_eq_true _ _).mp (hallGT r)).2
                cases cs with
                | Complete => rfl
                | Incomplete => simp at hc
                | Invalid => simp at hc
              subst hcsEq
              refine ⟨hmrT, rfl, hComp.mp hcs, fun hact hcom => ?_,
                hdf5ShapeAndDatasetStage_holds sem r (vglobal r) (vextra r)
                  (vwidth r) (ev) d.value _ (fun o _ => ⟨o, rfl⟩) ⟨_, rfl⟩⟩
              unfold findDataset; rw [hfind]; simp [hdEqOf hact, hcom]

/-! ## 3. Common collection preparation composition (`Collections` + `AgreementEntry`) -/

/-- Exact Rust outcome wrapper for `CollectionIoError` (`collections.rs:50-64`), distinguishing
`CollectionIoError::Incompatible { index }` (which `NamedCollections.Steps.prepared` cannot
express) from all `NamedError`/protocol outcomes and success. -/
inductive CollectionOutcome (E : Type) (α : Type) where
  | incompatible (index : ℕ)
  | err (error : E)
  | ok (value : α)
  deriving DecidableEq

/-- Both target-width products are checked before the collection staging allocation. -/
def collectionStaging {N M : ℕ} (count : Std.Usize) [NeZero count.val]
    (calls : Fin k → Collections.Call N M count.val)
    (reserve : Fin k → Option PreAgreementError) (r : Fin k) : Option PreAgreementError :=
  let elements := ((calls r).members 0).localLen * count.val
  if elements > Usize.max ∨ elements * (calls r).width > Usize.max then some .sizeLimit
  else reserve r

open PencilSpec.Impl.MpiProtocolKernel (OptionHints primary_path_has_nul write_primary_descriptor
  primary_fixed_header values_equal_u64 allgather_total phase_word phase_passed
  gathered_chunks_equal options_descriptor_size write_options_descriptor)

structure CollectionDescriptorKernels where
  pathHasNul : Slice Std.U8 → Result Bool
  pathSpec : ∀ ps, pathHasNul ps = ok ((toBytes ps).contains 0)
  writePrimary : Slice Std.U8 → Slice Std.U8 → Std.U64 →
    Slice Std.Usize → Slice Std.Usize → Slice Std.Usize → Slice Std.Usize → Slice Std.Usize →
    Std.U64 → Std.Usize → Result (core.result.Result Std.Usize MpiProtocolKernel.PrimaryDescriptorError × Slice Std.U8)
  fixed : Std.U64 → Std.Usize → Bool → Result (Array Std.U64 5#usize)
  gatheredEqual : Slice Std.U8 → Slice Std.U8 → Result Bool
  axesSize : {H : Type} → OptionHints H → Std.Usize → H → Std.Usize →
    Result (core.result.Result Std.Usize MpiProtocolKernel.MpiProtocolKernelError)
  writeAxes : {H : Type} → OptionHints H → Slice Std.U8 → Std.U64 →
    Slice Std.U64 → H → Std.Usize → Std.Usize → Std.Usize → Result (Bool × Slice Std.U8)

local notation "collectionDescriptorKernels" => (CollectionDescriptorKernels.mk primary_path_has_nul primary_path_has_nul_spec
  write_primary_descriptor primary_fixed_header gathered_chunks_equal
  (@options_descriptor_size) (@write_options_descriptor))

/-- The primary descriptor and decomposition wire stages of `prepare_metadata`.
The result continuation is reached only on their corresponding failure or final success. -/
def CollectionDescriptorStage {N M count : ℕ} [NeZero count]
    (sem : MpiSemantics k) (ranks : Std.U64) (calls : Fin k → Collections.Call N M count)
    (r : Fin k) (onResult : Except Collections.CollectionError (List ℕ) → Prop)
    (wire : CollectionDescriptorKernels := collectionDescriptorKernels) : Prop :=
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
              ∃ hasNul, ∃ hnul : wire.pathHasNul ps = ok hasNul,
                if hn : hasNul then
                  built s = .error .invalidPath ∧ localLen s = 0#usize
                else
                  ∃ wr out',
                    wire.writePrimary (out s ps hps (by
                      rw [wire.pathSpec] at hnul
                      have heq := ok_inj hnul
                      rw [heq]; exact Bool.eq_false_iff.mpr hn))
                      ps (op s) (shape s) (extra s) (grid s) (decomposition s) (permutation s)
                      (type_code s) (width s) = ok (wr, out') ∧
                    match wr with
                    | .Err .SizeLimit => built s = .error .sizeLimit ∧ localLen s = 0#usize
                    | .Ok l => localLen s = l ∧ l.val ≤ out'.length ∧
                        built s = .ok ((toBytes out').take l.val)) ∧
          wire.fixed (op s) (localLen s) (built s).isOk = ok (fixed s)) ∧
        ∀ minFixed maxFixed : Slice Std.U64,
          wireU64 minFixed = sem.allreduceMin (fun s => wireU64 (fixed s).to_slice) r →
          wireU64 maxFixed = sem.allreduceMax (fun s => wireU64 (fixed s).to_slice) r →
          ∃ fixedEq, values_equal_u64 minFixed maxFixed = ok fixedEq ∧
            if !fixedEq then
              onResult (
                .error (.io (match built r with
                  | .error e => e
                  | .ok _ => .collectiveDescriptorMismatch)))
            else
              match built r with
              | .error e => onResult (.error (.io e))
              | .ok _ =>
                ∀ desc : Fin k → Slice Std.U8,
                  (∀ s, built s = .ok (toBytes (desc s))) →
                  ∃ lim, allgather_total (desc r).len ranks = ok lim ∧
                    match lim with
                    | .Err _ => onResult (.error (.io .sizeLimit))
                    | .Ok total =>
                        total.val = (desc r).length * k ∧
                        ∃ wDesc : Fin k → Std.I32,
                          (∀ s, phase_word (calls s).primary.allocates = ok (wDesc s)) ∧
                          ∀ redDesc : Std.I32,
                            [redDesc.val] = sem.allreduceMin (fun s => [(wDesc s).val]) r →
                            ∃ descAllocOk, phase_passed redDesc = ok descAllocOk ∧
                              if !descAllocOk then
                                onResult (
                                  .error (.io (if (calls r).primary.allocates then
                                    .collectivePrecondition else .allocationFailed)))
                              else
                                ∀ gathered : Slice Std.U8,
                                  wireU8 gathered = sem.allgather (fun s => wireU8 (desc s)) r →
                                  ∃ descEq, wire.gatheredEqual gathered (desc r) = ok descEq ∧
                                    if !descEq then
                                      onResult (
                                        .error (.io .collectiveDescriptorMismatch))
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
                                              (∃ srA, wire.axesSize instA (axesExtra s).len (hA s) 0#usize = ok srA ∧
                                                match srA with
                                                | .Err _ => localResA s = .error .sizeLimit
                                                | .Ok szA =>
                                                    ∃ hsA : (calls s).axes.size = some szA.val,
                                                      if hbA : (calls s).axes.builds then
                                                        ∃ validA outA',
                                                          wire.writeAxes instA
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
                                                  onResult (
                                                    .error (.io (match localResA r with
                                                      | .error e => e
                                                      | .ok _ => .collectivePrecondition)))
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
                                                            onResult (
                                                              .error (.io .collectiveDescriptorMismatch))
                                                          else
                                                            ∃ limA, allgather_total (descA r).len ranks = ok limA ∧
                                                              match limA with
                                                              | .Err _ => onResult (.error (.io .sizeLimit))
                                                              | .Ok totalA =>
                                                                  totalA.val = (descA r).length * k ∧
                                                                  ∃ wAllocA : Fin k → Std.I32,
                                                                    (∀ s, phase_word (calls s).axes.allocates = ok (wAllocA s)) ∧
                                                                    ∀ redAllocA : Std.I32,
                                                                      [redAllocA.val] = sem.allreduceMin (fun s => [(wAllocA s).val]) r →
                                                                      ∃ allocOkA, phase_passed redAllocA = ok allocOkA ∧
                                                                        if !allocOkA then
                                                                          onResult (
                                                                            .error (.io (if (calls r).axes.allocates then
                                                                              .collectivePrecondition else .allocationFailed)))
                                                                        else
                                                                          ∀ gatheredA : Slice Std.U8,
                                                                            wireU8 gatheredA = sem.allgather (fun s => wireU8 (descA s)) r →
                                                                            ∃ eqA, wire.gatheredEqual gatheredA (descA r) = ok eqA ∧
                                                                              onResult (
                                                                                if eqA then .ok (calls r).dims
                                                                                else .error (.io .collectiveDescriptorMismatch))

private theorem collectionDescriptorStage_mono {N M count : ℕ} [NeZero count]
    {sem : MpiSemantics k} {ranks : Std.U64} {calls : Fin k → Collections.Call N M count}
    {r : Fin k} {P Q : Except Collections.CollectionError (List ℕ) → Prop}
    (h : CollectionDescriptorStage sem ranks calls r P) (next : ∀ res, P res → Q res) :
    CollectionDescriptorStage sem ranks calls r Q := by
  intro op path shape extra grid decomp perm code width hop hp hs he hg hd hperm hc hw out hout
  obtain ⟨built, len, fixed, hbuild, hfixed⟩ :=
    h op path shape extra grid decomp perm code width hop hp hs he hg hd hperm hc hw out hout
  refine ⟨built, len, fixed, hbuild, fun mn mx hmn hmx => ?_⟩
  obtain ⟨eq, heq, hb⟩ := hfixed mn mx hmn hmx
  refine ⟨eq, heq, ?_⟩
  cases eq with
  | false => exact next _ hb
  | true =>
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hb ⊢
    cases hlocal : built r with
    | error e => exact next _ (by simpa only [hlocal] using hb)
    | ok _ =>
      simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hlocal] at hb ⊢
      intro desc hdesc
      obtain ⟨lim, hlim, hl⟩ := hb desc hdesc
      refine ⟨lim, hlim, ?_⟩
      cases lim with
      | Err _ => exact next _ hl
      | Ok _ =>
        obtain ⟨htotal, w, hw, hred⟩ := hl
        refine ⟨htotal, w, hw, fun red hr => ?_⟩
        obtain ⟨passed, hp, hpa⟩ := hred red hr
        refine ⟨passed, hp, ?_⟩
        cases passed with
        | false => exact next _ hpa
        | true =>
          intro gathered hgat
          obtain ⟨eq, heq, ha⟩ := hpa gathered hgat
          refine ⟨eq, heq, ?_⟩
          cases eq with
          | false => exact next _ ha
          | true =>
            intro HA inst hints extra maxK maxV hextra hh out hout
            obtain ⟨loc, w, hw, hred⟩ := ha inst hints extra maxK maxV hextra hh out hout
            refine ⟨loc, w, hw, fun red hr => ?_⟩
            obtain ⟨allBuilt, hb, htail⟩ := hred red hr
            refine ⟨allBuilt, hb, ?_⟩
            cases allBuilt with
            | false => exact next _ htail
            | true =>
              intro desc hdesc lens hlens mn mx hmn hmx
              obtain ⟨eq, heq, htail⟩ := htail desc hdesc lens hlens mn mx hmn hmx
              refine ⟨eq, heq, ?_⟩
              cases eq with
              | false => exact next _ htail
              | true =>
                obtain ⟨lim, hlim, htail⟩ := htail
                refine ⟨lim, hlim, ?_⟩
                cases lim with
                | Err _ => exact next _ htail
                | Ok _ =>
                  obtain ⟨htot, w, hw, hred⟩ := htail
                  refine ⟨htot, w, hw, fun red hr => ?_⟩
                  obtain ⟨allocated, ha, htail⟩ := hred red hr
                  refine ⟨allocated, ha, ?_⟩
                  cases allocated with
                  | false => exact next _ htail
                  | true =>
                    intro gathered hg
                    obtain ⟨eq, heq, htail⟩ := htail gathered hg
                    exact ⟨eq, heq, next _ htail⟩

structure CollectionPrepareKernels where
  memberCompatible : Bool → Bool → Slice Std.Usize → Slice Std.Usize → Std.Usize → Std.Usize → Result Bool
  firstIncompatible : {C : Type} → MpiProtocolKernel.MemberCompatibility C → C → Std.Usize → Result Std.U64
  incompatibleIndex : Std.U64 → Result (Option Std.Usize)
  preparedWord : MpiProtocolKernel.PreparationLocal → Result Std.I32
  preparedOutcome : Std.I32 → Result MpiProtocolKernel.PreparationOutcome
  descriptor : CollectionDescriptorKernels

local notation "collectionPrepareKernels" => (CollectionPrepareKernels.mk MpiProtocolKernel.member_compatible
  (@MpiProtocolKernel.first_incompatible) MpiProtocolKernel.incompatible_index
  MpiProtocolKernel.preparation_state_word MpiProtocolKernel.preparation_outcome
  collectionDescriptorKernels)

/-- Nonempty collection preparation: member index, shape, primary descriptor,
decomposition, and only then staging and the continuation (which may open the file). -/
def CollectionPrepStage {N M : ℕ} (sem : MpiSemantics k) (ranks : Std.U64)
    (count : Std.Usize) [NeZero count.val] (preflight : Bool)
    (calls : Fin k → Collections.Call N M count.val)
    (staging : Fin k → Option PreAgreementError) (r : Fin k)
    (onIncompatible : ℕ → Prop)
    (onPrepErr : PreAgreementError → Prop)
    (onOk : List ℕ → Prop) (wire : CollectionPrepareKernels := collectionPrepareKernels) : Prop :=
  let afterDescriptor := CollectionDescriptorStage sem ranks calls r (fun res =>
    match res with
    | .error (.io e) => onPrepErr e
    | .error (.incompatible idx) => onIncompatible idx
    | .error .empty => False
    | .ok dims => StagingStage sem (collectionStaging count calls staging) r onPrepErr (onOk dims)) wire.descriptor
  ∀ {C : Type} (inst : MpiProtocolKernel.MemberCompatibility C) (members : Fin k → C)
    (sameComm sameLayout : Fin k → Fin count.val → Bool)
    (firstExtra : Fin k → Slice Std.Usize)
    (memExtra : Fin k → Fin count.val → Slice Std.Usize)
    (firstLen : Fin k → Std.Usize)
    (memLen : Fin k → Fin count.val → Std.Usize),
    (∀ s i, sameComm s i = (((calls s).members i).communicator == (calls s).communicator)) →
    (∀ s i, sameLayout s i ↔
      PencilSpec.Spec.Array.ArrayOps.SameLayout ((calls s).members 0).layout ((calls s).members i).layout) →
    (∀ s, vals (firstExtra s) = ((calls s).members 0).extra) →
    (∀ s i, vals (memExtra s i) = ((calls s).members i).extra) →
    (∀ s, (firstLen s).val = ((calls s).members 0).localLen) →
    (∀ s i, (memLen s i).val = ((calls s).members i).localLen) →
    (∀ s (i : Std.Usize) (hi : i.val < count.val),
      inst.compatible (members s) i =
        wire.memberCompatible (sameComm s ⟨i.val, hi⟩) (sameLayout s ⟨i.val, hi⟩)
          (firstExtra s) (memExtra s ⟨i.val, hi⟩) (firstLen s) (memLen s ⟨i.val, hi⟩)) →
    ∃ bad : Fin k → Std.U64,
      (∀ s, wire.firstIncompatible inst (members s) count = ok (bad s)) ∧
      ∀ firstBad : Std.U64,
        [(firstBad.val : ℤ)] = sem.allreduceMin (fun s => [((bad s).val : ℤ)]) r →
        ∃ badIdx, wire.incompatibleIndex firstBad = ok badIdx ∧
          match badIdx with
          | some idx =>
              idx.val = IoFormat.firstIncompatible (fun s => (calls s).compatible) ∧
              Collections.prepareMembers preflight calls r = .error (.incompatible idx.val) ∧
              onIncompatible idx.val
          | none =>
              (if preflight then
                let onError := fun e => Collections.prepareMembers true calls r = .error (.io e) ∧ onPrepErr e
                ∃ words : Fin k → Std.I32,
                  (∀ s, wire.preparedWord (preparationLocalOf (calls s).shape) = ok (words s)) ∧
                  ∀ reduced : Std.I32,
                    [reduced.val] = sem.allreduceMax (fun s => [(words s).val]) r →
                    ∃ outcome, wire.preparedOutcome reduced = ok outcome ∧
                      match outcome with
                      | .PriorityLimit => onError .sizeLimit
                      | .Precondition => onError (match (calls r).shape with
                          | some (.other e) => e
                          | _ => .collectivePrecondition)
                      | .Ok => afterDescriptor
              else
                StagingStage sem (fun s => (calls s).shape.map fun
                    | .byteLimit => .sizeLimit
                    | .other e => e) r
                  (fun e => Collections.prepareMembers false calls r = .error (.io e) ∧ onPrepErr e)
                  afterDescriptor)

private lemma except_mapError_ne_empty {β : Type} (x : Except PreAgreementError β)
    (f : β → Except Collections.CollectionError (List ℕ))
    (hf : ∀ a, f a ≠ .error .empty) :
    (x.mapError Collections.CollectionError.io >>= f) ≠ .error .empty := by
  cases x with
  | error e => intro h; cases h
  | ok a => exact hf a

private lemma prepareMembers_ne_empty {N M : ℕ} (count : ℕ) [NeZero count]
    (preflight : Bool) (calls : Fin k → Collections.Call N M count) (r : Fin k) :
    Collections.prepareMembers preflight calls r ≠ .error .empty := by
  unfold Collections.prepareMembers
  dsimp only
  by_cases hbad : IoFormat.firstIncompatible (fun s => (calls s).compatible) ≠ 2 ^ 64 - 1
  · rw [ite_eq_left hbad]; intro h; cases h
  · rw [ite_eq_right hbad]
    refine except_mapError_ne_empty _ _ fun _ =>
      except_mapError_ne_empty _ _ fun _ =>
        except_mapError_ne_empty _ _ fun _ => ?_
    intro h; cases h

private lemma collectionPrepStage_of_prepareMembers {N M : ℕ}
    (sem : MpiSemantics k) (ranks : Std.U64) (hranks : ranks.val = k)
    (count : Std.Usize) [NeZero count.val] (preflight : Bool)
    (calls : Fin k → Collections.Call N M count.val)
    (staging : Fin k → Option PreAgreementError) (r : Fin k)
    {onIncompatible : ℕ → Prop} {onPrepErr : PreAgreementError → Prop} {onOk : List ℕ → Prop}
    (hInc : ∀ idx, Collections.prepareMembers preflight calls r = .error (.incompatible idx) →
      onIncompatible idx)
    (hErr : ∀ e, Collections.prepareMembers preflight calls r = .error (.io e) → onPrepErr e)
    (hStgFail : ∀ dims e, Collections.prepareMembers preflight calls r = .ok dims →
      AgreementEntry.agreeLocal (collectionStaging count calls staging) r = .error e → onPrepErr e)
    (hStgOk : ∀ dims, Collections.prepareMembers preflight calls r = .ok dims →
      AgreementEntry.agreeLocal (collectionStaging count calls staging) r = .ok () → onOk dims) :
    CollectionPrepStage sem ranks count preflight calls staging r
      onIncompatible onPrepErr onOk := by
  intro C inst members sameComm sameLayout firstExtra memExtra firstLen memLen
    hcomm hlayout hfirstExtra hmemExtra hfirstLen hmemLen hcall
  obtain ⟨bad, hbad, hrest⟩ :=
    prepareMembers_final sem ranks hranks count preflight calls inst members
      sameComm sameLayout firstExtra memExtra firstLen memLen
      hcomm hlayout hfirstExtra hmemExtra hfirstLen hmemLen hcall r
  refine ⟨bad, hbad, fun firstBad hfirstBad => ?_⟩
  obtain ⟨badIdx, hbadIdx, hbr⟩ := hrest firstBad hfirstBad
  refine ⟨badIdx, hbadIdx, ?_⟩
  cases badIdx with
  | some idx => exact ⟨hbr.1, hbr.2, hInc idx hbr.2⟩
  | none =>
    have finish (res : Except Collections.CollectionError (List ℕ))
        (hpm : Collections.prepareMembers preflight calls r = res) :
        match res with
        | .error (.io e) => onPrepErr e
        | .error (.incompatible idx) => onIncompatible idx
        | .error .empty => False
        | .ok dims => StagingStage sem (collectionStaging count calls staging) r onPrepErr (onOk dims) := by
      cases res with
      | error e =>
        cases e with
        | io e => exact hErr e hpm
        | incompatible idx => exact hInc idx hpm
        | empty => exact prepareMembers_ne_empty count.val _ calls r hpm
      | ok dims =>
        obtain ⟨w, hw, hstg⟩ := agreeLocal_final sem (collectionStaging count calls staging) r
        refine ⟨w, hw, fun red hred => ?_⟩
        obtain ⟨pass, hp, hres⟩ := hstg red hred
        refine ⟨pass, hp, ?_⟩
        cases pass with
        | false => exact hStgFail dims _ hpm hres
        | true => exact hStgOk dims hpm hres
    cases preflight with
    | true =>
      simp only [↓reduceIte] at hbr ⊢
      obtain ⟨w, hw, hshape⟩ := hbr
      refine ⟨w, hw, fun red hred => ?_⟩
      obtain ⟨out, hout, htail⟩ := hshape red hred
      refine ⟨out, hout, ?_⟩
      cases out with
      | PriorityLimit => exact ⟨htail, hErr _ htail⟩
      | Precondition => exact ⟨htail, hErr _ htail⟩
      | Ok =>
        refine collectionDescriptorStage_mono htail (fun res h => ?_)
        rcases res with e | dims
        · cases e <;> exact finish _ h
        · exact finish _ h
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte] at hbr ⊢
      obtain ⟨w, hw, hshape⟩ := hbr
      refine ⟨w, fun s => ?_, fun red hred => ?_⟩
      · have h := hw s
        cases hs : (calls s).shape <;> simp [hs] at h ⊢ <;> exact h
      · obtain ⟨pass, hp, htail⟩ := hshape red hred
        refine ⟨pass, hp, ?_⟩
        cases pass with
        | false => exact ⟨htail, hErr _ htail⟩
        | true =>
          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at htail ⊢
          refine collectionDescriptorStage_mono htail (fun res h => ?_)
          rcases res with e | dims
          · cases e <;> exact finish _ h
          · exact finish _ h

/-- Helper building `ControlsStage` (`agree_options`) from `AgreementProtocolRefinement.agreeControls_final`. -/
private lemma controlsStage_of_agreeControls' (sem : MpiSemantics k) (ranks : Std.U64)
    (hranks : ranks.val = k) (ctrl : Fin k → Agreement.Controls) (r : Fin k)
    {onFail : PreAgreementError → Prop} {onOk : Prop}
    (hfail : ∀ e, Agreement.agreeControls ctrl r = .error e → onFail e)
    (hok : Agreement.agreeControls ctrl r = .ok () → onOk) :
    ControlsStage sem ranks ctrl r onFail onOk := by
  intro H inst h mode extra count max_key max_val hmode hextra hcount hmaxk hmaxv hans out hout
  obtain ⟨localRes, wBuild, hst, hrest⟩ :=
    agreeControls_final sem ranks hranks inst h ctrl mode extra count max_key max_val
      hmode hextra hcount hmaxk hmaxv hans out hout r
  refine ⟨localRes, wBuild, hst, fun redBuild hredBuild => ?_⟩
  obtain ⟨allBuilt, hallBuilt, hbr1⟩ := hrest redBuild hredBuild
  refine ⟨allBuilt, hallBuilt, ?_⟩
  cases allBuilt with
  | false =>
    simp only [Bool.not_false, ↓reduceIte] at hbr1 ⊢
    cases hlr : localRes r <;> rw [hlr] at hbr1 <;> exact hfail _ hbr1
  | true =>
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbr1 ⊢
    intro desc hdesc lenSlice hlenSlice minLen maxLen hminLen hmaxLen
    obtain ⟨lenEq, hlenEq, hbr2⟩ :=
      hbr1 desc hdesc lenSlice hlenSlice minLen maxLen hminLen hmaxLen
    refine ⟨lenEq, hlenEq, ?_⟩
    cases lenEq with
    | false => simp only [Bool.not_false, ↓reduceIte] at hbr2 ⊢; exact hfail _ hbr2
    | true =>
      simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbr2 ⊢
      obtain ⟨lim, hlim, hbr3⟩ := hbr2
      refine ⟨lim, hlim, ?_⟩
      cases lim with
      | Err _ => exact hfail _ hbr3
      | Ok total =>
        obtain ⟨htot, wAlloc, hwAlloc, hbr4⟩ := hbr3
        refine ⟨htot, wAlloc, hwAlloc, fun redAlloc hredAlloc => ?_⟩
        obtain ⟨allocOk, hallocOk, hbr5⟩ := hbr4 redAlloc hredAlloc
        refine ⟨allocOk, hallocOk, ?_⟩
        cases allocOk with
        | false =>
          simp only [Bool.not_false, ↓reduceIte] at hbr5 ⊢
          cases ha : (ctrl r).allocates <;> rw [ha] at hbr5 <;> exact hfail _ hbr5
        | true =>
          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbr5 ⊢
          intro gathered hgathered
          obtain ⟨eq, heq, hbr6⟩ := hbr5 gathered hgathered
          refine ⟨eq, heq, ?_⟩
          cases eq with
          | false => simp only [Bool.not_false, ↓reduceIte] at hbr6 ⊢; exact hfail _ hbr6
          | true => simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbr6 ⊢; exact hok hbr6

/-- Helper building `StagingStage` (`agree_local`) from `agreeLocal_final`. -/
private lemma stagingStage_of_agreeLocal' (sem : MpiSemantics k)
    (staging : Fin k → Option PreAgreementError) (r : Fin k)
    {onFail : PreAgreementError → Prop} {onOk : Prop}
    (hfail : ∀ e, AgreementEntry.agreeLocal staging r = .error e → onFail e)
    (hok : AgreementEntry.agreeLocal staging r = .ok () → onOk) :
    StagingStage sem staging r onFail onOk := by
  obtain ⟨w, hw, hst⟩ := agreeLocal_final sem staging r
  refine ⟨w, hw, fun red hred => ?_⟩
  obtain ⟨okB, hokB, hres⟩ := hst red hred
  refine ⟨okB, hokB, ?_⟩
  cases okB with
  | false => simp only [Bool.not_false, Bool.false_eq_true, ↓reduceIte] at hres ⊢; exact hfail _ hres
  | true => simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hres ⊢; exact hok hres

/-- Helper building `PreparedStage` (`agree_prepared`) from `agreePrepared_final`. -/
private lemma preparedStage_of_agreePrepared' (sem : MpiSemantics k)
    (prep : Fin k → Option AgreementEntry.LocalError) (r : Fin k)
    {onFail : PreAgreementError → Prop} {onOk : Prop}
    (hfail : ∀ e, AgreementEntry.agreePrepared prep r = .error e → onFail e)
    (hok : AgreementEntry.agreePrepared prep r = .ok () → onOk) :
    PreparedStage sem prep r onFail onOk := by
  obtain ⟨w, hw, hst⟩ := agreePrepared_final sem prep r
  refine ⟨w, hw, fun red hred => ?_⟩
  obtain ⟨out, hout, hres⟩ := hst red hred
  refine ⟨out, hout, ?_⟩
  cases out with
  | Ok => exact hok hres
  | PriorityLimit => exact hfail _ hres
  | Precondition =>
    cases hpr : prep r with
    | none => rw [hpr] at hres; exact hfail _ hres
    | some le => cases le with
      | byteLimit => rw [hpr] at hres; exact hfail _ hres
      | other e => rw [hpr] at hres; exact hfail _ hres

/-- Helper building `InfoStage` (`InfoGuard::new`) from `phase_final`. -/
private lemma infoStage_of_phase' (sem : MpiSemantics k) (infoOk : Fin k → Bool) (r : Fin k)
    {onFail : EntryError → Prop} {onOk : Prop}
    (hfail : ∀ e, runtimeInfoGuard infoOk r = .error e → onFail e)
    (hok : runtimeInfoGuard infoOk r = .ok () → onOk) :
    InfoStage sem infoOk r onFail onOk := by
  obtain ⟨wInfo, hwInfo, hphase⟩ := phase_final sem infoOk r
  refine ⟨wInfo, hwInfo, fun redInfo hredInfo => ⟨Agreement.phase infoOk, hphase redInfo hredInfo, ?_⟩⟩
  cases hph : Agreement.phase infoOk with
  | false =>
    simp only [Bool.not_false, ↓reduceIte]
    apply hfail; unfold runtimeInfoGuard; rw [hph]; cases infoOk r <;> rfl
  | true =>
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    apply hok; unfold runtimeInfoGuard; rw [hph]; rfl

/-! ## 4. Named MPI scan stage (`named_mpi.rs::scan_file_bounded`) -/

/-- Exact error exits of `named_mpi::scan_file_bounded` (`named_mpi.rs:674-773`) before
`check_append_target` or `find_record`. -/
inductive MpiScanError where
  | getSizeFailed (isLocal : Bool)
  | fileSizeDisagreed
  | reportBcastFailed
  | statusError (status : Std.U64)
  | prepFailed
  | catalogBcastFailed
  | decodeFailed
  deriving DecidableEq

/-- Wire word used by `agree_file_size_value`, including the negative-offset sentinel. -/
def scanSizeWord (size : Std.I64) : ℤ :=
  if size.val < 0 then (2 : ℤ) ^ 64 - 1 else size.val

/-- The subsequent target-width conversion is independent of the wire word's width. -/
def scanSizeUsize (size : Std.I64) : Option Std.Usize :=
  if size.val < 0 then none else UScalar.tryMkOpt .Usize size.val.toNat

abbrev CatalogWriteReservation :=
  Option (Σ W : Type, Σ inst : MpiProtocolKernel.CatalogByteSink W,
    Σ model : CatalogByteSinkModel inst, { sink : W // model.bytesOf sink = [] })

abbrev CatalogReadReservation :=
  Option (Σ S : Type, Σ inst : MpiProtocolKernel.CatalogDecodeSink S,
    Σ model : DecodeSinkModel inst, { sink : S // model.records sink = [] })

/-- Rank zero keeps the scan's records. Peers reserve their own record tables and
invoke the decoder on the actual transported bytes before agreeing its result. -/
def CatalogDecodeStage (sem : MpiSemantics k) (r : Fin k) (rootRecords : List NamedScan.Record)
    (rootBytes : IoFormat.Bytes) (count tail size : Std.Usize) (onError : Prop)
    (onOk : List NamedScan.Record → Prop) : Prop :=
  ∀ (receive : {s : Fin k // s ≠ 0} → Slice Std.U8)
    (reserved : {s : Fin k // s ≠ 0} → CatalogReadReservation),
    (∀ s, toBytes (receive s) = rootBytes) →
    ∃ decoded : {s : Fin k // s ≠ 0} → Option (List NamedScan.Record),
      (∀ s, match reserved s with
        | none => decoded s = none
        | some ⟨_, inst, model, ⟨sink, _⟩⟩ =>
          ∃ flag sink',
            MpiProtocolKernel.decode_named_catalog inst (receive s) count tail size sink =
              ok (flag, sink') ∧
            decoded s = if flag then some (model.records sink') else none) ∧
      let decodeOk : Fin k → Bool := fun s =>
        if h : s ≠ 0 then (decoded ⟨s, h⟩).isSome else true
      ∃ wDec : Fin k → Std.I32,
        (∀ s, MpiProtocolKernel.phase_word (decodeOk s) = ok (wDec s)) ∧
        ∀ redDec : Std.I32,
          [redDec.val] = sem.allreduceMin (fun s => [(wDec s).val]) r →
          ∃ allDec, MpiProtocolKernel.phase_passed redDec = ok allDec ∧
            if !allDec then onError
            else if h : r ≠ 0 then
              decoded ⟨r, h⟩ = some rootRecords ∧ onOk rootRecords
            else onOk rootRecords

private theorem catalogDecodeStage_holds (sem : MpiSemantics k) (r : Fin k)
    (records : List NamedScan.Record) (bytes : IoFormat.Bytes) (count tail size : Std.Usize)
    (hModel : NamedScan.decodeCatalog bytes count.val tail.val size.val = some records)
    {onError : Prop} {onOk : List NamedScan.Record → Prop}
    (herr : onError) (hok : onOk records) :
    CatalogDecodeStage sem r records bytes count tail size onError onOk := by
  intro receive reserved hbytes
  choose decoded hdecoded using fun s => decodeCatalog_final (receive s) count tail size (reserved s)
  refine ⟨decoded, fun s => ?_, ?_⟩
  · have hd := hdecoded s
    revert hd
    cases reserved s with
    | none => exact id
    | some slot =>
      rcases slot with ⟨S, inst, model, sink⟩
      rintro ⟨flag, sink', hrun, hres, _⟩
      exact ⟨flag, sink', hrun, hres⟩
  · let decodeOk : Fin k → Bool := fun s =>
      if h : s ≠ 0 then (decoded ⟨s, h⟩).isSome else true
    obtain ⟨wDec, hwDec, hphase⟩ := phase_final sem decodeOk r
    refine ⟨wDec, hwDec, fun redDec hredDec => ⟨Agreement.phase decodeOk, hphase redDec hredDec, ?_⟩⟩
    cases hAll : Agreement.phase decodeOk with
    | false => exact herr
    | true =>
      simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      split_ifs with hr
      · have hlocal := (Agreement.phase_iff decodeOk).mp hAll r
        simp only [decodeOk, dite_eq_left hr] at hlocal
        refine ⟨?_, hok⟩
        let p := (⟨r, hr⟩ : {s : Fin k // s ≠ 0})
        cases hres : decoded p with
        | none => rw [hres] at hlocal; cases hlocal
        | some rs =>
          have hd := hdecoded p
          cases hslot : reserved p with
          | none => rw [hslot, hres] at hd; cases hd
          | some slot =>
            rcases slot with ⟨S, inst, model, sink⟩
            rw [hslot] at hd
            obtain ⟨_, _, _, _, hmodel, _⟩ := hd
            have he := (hmodel rs hres).1
            rw [hbytes p, hModel] at he
            exact he.symm
      · exact hok

/-- Staged refinement of `named_mpi::scan_file_bounded` (`named_mpi.rs:674-773`),
composing `MPI_File_get_size` + `scan_agree`, `agree_file_size_value`, `usize::try_from`,
rank-0 `NamedScanRootRefinement.scanRoot_final` + `NamedCatalogCodecRefinement.encodeCatalog_final`,
report encode/broadcast/decode + `decode_named_failure_status`, `valid_named_catalog_report` +
non-root `receive.try_reserve_exact` + `scan_agree`, `catalog_chunk_count` chunked broadcast,
and non-root `NamedCatalogCodecRefinement.decodeCatalog_final` + `scan_agree`, binding the exact
scanned `(records, tail, size)` to the continuation `onOk`. -/
def MpiScanStage (sem : MpiSemantics k) (r : Fin k) (max_records : Std.Usize)
    (onErr : MpiScanError → Prop)
    (onOk : List NamedScan.Record → Std.Usize → Std.Usize → Prop) : Prop :=
  ∀ (getSizeOk : Fin k → Bool),
    ∃ wSz : Fin k → Std.I32,
      (∀ s, MpiProtocolKernel.phase_word (getSizeOk s) = ok (wSz s)) ∧
      ∀ redSz : Std.I32,
        [redSz.val] = sem.allreduceMin (fun s => [(wSz s).val]) r →
        ∃ allSz, MpiProtocolKernel.phase_passed redSz = ok allSz ∧
          if !allSz then
            onErr (.getSizeFailed (!getSizeOk r))
          else
            ∀ (nativeSize : Fin k → Std.I64) (localSize : Fin k → Slice Std.U64),
              (∀ s, wireU64 (localSize s) = [scanSizeWord (nativeSize s)]) →
              ∀ minSz maxSz : Slice Std.U64,
                wireU64 minSz = sem.allreduceMin (fun s => wireU64 (localSize s)) r →
                wireU64 maxSz = sem.allreduceMax (fun s => wireU64 (localSize s)) r →
                ∃ szEq, MpiProtocolKernel.values_equal_u64 minSz maxSz = ok szEq ∧
                  if !szEq then
                    onErr .fileSizeDisagreed
                  else
                    ∀ (bcastReportOk : Bool),
                      if !bcastReportOk then
                        onErr .reportBcastFailed
                      else
                        match scanSizeUsize (nativeSize r) with
                        | none =>
                            ∃ st : Std.U64,
                              st = MpiProtocolKernel.STATUS_CONTAINER_SIZE ∧
                              onErr (.statusError st)
                        | some size =>
                            ∀ {H : Type} (inst : MpiProtocolKernel.NamedScanHost H)
                              {c : NamedScan.Container}
                              (model : ScanHostModel inst c SchemaKernel.COMMIT_MARKER)
                              (host : H),
                              size.val = c.size → model.accepted host = [] →
                              ∃ scanRes host',
                                MpiProtocolKernel.named_scan_root inst host size max_records
                                  SchemaKernel.COMMIT_MARKER = ok (scanRes, host') ∧
                                match scanRes with
                                | .Err st =>
                                    ∃ dec, MpiProtocolKernel.decode_named_failure_status st = ok dec ∧
                                      onErr (.statusError st)
                                | .Ok tail =>
                                    NamedScan.scanRoot (containerForUsize c) max_records.val =
                                      .ok (model.accepted host', tail.val) ∧
                                    ∀ {R : Type} (rinst : MpiProtocolKernel.CatalogRecords R)
                                      (recs : R) (recCount : Std.Usize),
                                      recCount.val = (model.accepted host').length →
                                      CatalogRecordsView rinst recs (model.accepted host') →
                                      (∀ rec ∈ model.accepted host',
                                        rec.fields.global.length + rec.fields.extra.length ≤ Usize.max) →
                                      ∃ lenRes,
                                        MpiProtocolKernel.named_catalog_len rinst recs recCount =
                                          ok lenRes ∧
                                        match lenRes with
                                        | .Err _ =>
                                            onErr (.statusError MpiProtocolKernel.STATUS_CATALOG_BYTES)
                                        | .Ok catLen =>
                                            ∀ reserved : CatalogWriteReservation,
                                              match reserved with
                                              | none => onErr (.statusError MpiProtocolKernel.STATUS_CATALOG_ENCODING)
                                              | some ⟨_, inst, sinkModel, ⟨out, _⟩⟩ =>
                                                ∃ out',
                                                  MpiProtocolKernel.write_named_catalog inst rinst out recs recCount =
                                                    ok out' ∧
                                                  (sinkModel.bytesOf out').length = catLen.val ∧
                                                  ∀ (reportFields : Array Std.U64 5#usize),
                                                      reportFields.val =
                                                        [0#u64, UScalar.cast .U64 catLen,
                                                         UScalar.cast .U64 recCount,
                                                         UScalar.cast .U64 tail,
                                                         UScalar.cast .U64 size] →
                                                      ∃ wireReport : Array Std.U8 40#usize,
                                                        MpiProtocolKernel.encode_named_report reportFields =
                                                          ok wireReport ∧
                                                        MpiProtocolKernel.decode_named_report wireReport =
                                                          ok reportFields ∧
                                                      ∃ repValid : Bool,
                                                        MpiProtocolKernel.valid_named_catalog_report
                                                          reportFields size max_records = ok repValid ∧
                                                        ∀ (recvAllocOk : Fin k → Bool),
                                                          let prepFlag : Fin k → Bool := fun s =>
                                                            repValid && recvAllocOk s
                                                          ∃ wPrep : Fin k → Std.I32,
                                                            (∀ s, MpiProtocolKernel.phase_word
                                                              (prepFlag s) = ok (wPrep s)) ∧
                                                            ∀ redPrep : Std.I32,
                                                              [redPrep.val] = sem.allreduceMin
                                                                (fun s => [(wPrep s).val]) r →
                                                              ∃ allPrep,
                                                                MpiProtocolKernel.phase_passed redPrep =
                                                                  ok allPrep ∧
                                                                if !allPrep then
                                                                  onErr .prepFailed
                                                                else
                                                                  ∀ (chunk : Std.Usize),
                                                                    0 < chunk.val →
                                                                    ∃ nChunks,
                                                                      MpiProtocolKernel.catalog_chunk_count
                                                                        catLen chunk = ok nChunks ∧
                                                                      ∀ (catBcastOk : Bool),
                                                                        if !catBcastOk then
                                                                          onErr .catalogBcastFailed
                                                                        else
                                                                          CatalogDecodeStage sem r (model.accepted host')
                                                                            (sinkModel.bytesOf out')
                                                                            recCount tail size (onErr .decodeFailed)
                                                                            (fun rs => onOk rs tail size)

private lemma mpiScanStage_holds (sem : MpiSemantics k) (r : Fin k) (max_records : Std.Usize)
    {onErr : MpiScanError → Prop}
    {onOk : List NamedScan.Record → Std.Usize → Std.Usize → Prop}
    (herr : ∀ e, onErr e)
    (hok : ∀ rs tail size, onOk rs tail size) :
    MpiScanStage sem r max_records onErr onOk := by
  intro getSizeOk
  obtain ⟨wSz, hwSz, hphSz⟩ := phase_final sem getSizeOk r
  refine ⟨wSz, hwSz, fun redSz hredSz => ⟨Agreement.phase getSizeOk, hphSz redSz hredSz, ?_⟩⟩
  cases Agreement.phase getSizeOk with
  | false => exact herr _
  | true =>
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    intro nativeSize localSize hwire minSz maxSz hminSz hmaxSz
    have hlen (s : Fin k) : (localSize s).length = 1 := by
      have h := congrArg List.length (hwire s)
      simpa [wireU64, Slice.length] using h
    have hveq := valuesEqual_final (K := 1) sem localSize hlen r minSz maxSz hminSz hmaxSz
    refine ⟨_, hveq, ?_⟩
    cases decide (Agreement.valuesEqual fun s (i : Fin 1) => ((localSize s).val[i.val]!).val) with
    | false => exact herr _
    | true =>
      simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      intro bcastReportOk
      cases bcastReportOk with
      | false => exact herr _
      | true =>
        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
        cases scanSizeUsize (nativeSize r) with
        | none => exact ⟨MpiProtocolKernel.STATUS_CONTAINER_SIZE, rfl, herr _⟩
        | some size =>
          intro H inst c model host hsize hempty
          obtain ⟨scanRes, host', hscan, hscanPost⟩ :=
            scanRoot_final inst model host size max_records hsize hempty
          refine ⟨scanRes, host', hscan, ?_⟩
          cases scanRes with
          | Err st =>
            obtain ⟨dec, hdec, _⟩ := decode_named_failure_status_refines_spec st
            exact ⟨dec, hdec, herr _⟩
          | Ok tail =>
            refine ⟨hscanPost.1, fun rinst recs recCount hrc hview hranks => ?_⟩
            obtain ⟨lenRes, hlenRes, hencPost⟩ :=
              encodeCatalog_final rinst recs (model.accepted host') recCount hrc hview hranks
            refine ⟨lenRes, hlenRes, ?_⟩
            cases lenRes with
            | Err _ => exact herr _
            | Ok catLen =>
              intro reserved
              cases reserved with
              | none => exact herr _
              | some pack =>
                obtain ⟨W, instW, sinkModel, sink⟩ := pack
                obtain ⟨_, out', hwrite, _, hlength, hencode⟩ :=
                  hencPost.2.2 (some ⟨W, instW, sinkModel, sink⟩)
                refine ⟨out', hwrite, hlength, fun reportFields _ => ?_⟩
                obtain ⟨wireReport, henc, _⟩ :=
                  wp_spec_to_exists (encode_named_report_spec reportFields)
                have hdec := decode_encode_named_report_roundTrip reportFields
                simp only [henc, bind_ok] at hdec
                refine ⟨wireReport, henc, hdec, ?_⟩
                obtain ⟨repValid, hrv⟩ : ∃ b, MpiProtocolKernel.valid_named_catalog_report
                    reportFields size max_records = ok b :=
                  ⟨_, valid_named_catalog_report_spec reportFields size max_records⟩
                refine ⟨repValid, hrv, fun recvAllocOk => ?_⟩
                let prepFlag : Fin k → Bool := fun s => repValid && recvAllocOk s
                obtain ⟨wPrep, hwPrep, hphPrep⟩ := phase_final sem prepFlag r
                refine ⟨wPrep, hwPrep, fun redPrep hredPrep =>
                  ⟨Agreement.phase prepFlag, hphPrep redPrep hredPrep, ?_⟩⟩
                cases Agreement.phase prepFlag with
                | false => exact herr _
                | true =>
                  simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
                  intro chunk hchunk
                  obtain ⟨nChunks, hnChunks, _⟩ := chunks_final catLen chunk hchunk
                  refine ⟨nChunks, hnChunks, fun catBcastOk => ?_⟩
                  cases catBcastOk with
                  | false => exact herr _
                  | true =>
                    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
                    apply catalogDecodeStage_holds
                    · have hdec := NamedScan.decodeCatalog_encodeCatalog_of_scanRoot hscanPost.1 hencode
                      rw [hrc, hsize]
                      exact hdec
                    · exact herr _
                    · exact hok (model.accepted host') tail size

/-! ## 5. `NamedCollections.mpiWrite` (`collections.rs::named_write_collection`) -/

/-- The collection calls pass `None` for the local close error. Native close failures
fail-stop earlier; the post-cleanup MAX still sees the root-only injected error.
`true` identifies its owner, which sees the injected error rather than the peer precondition. -/
def MpiPostCleanupStage (sem : MpiSemantics k) (r : Fin k)
    (onResult : Option Bool → Prop) : Prop :=
  ∀ (inject : Fin k → Bool) (reduced : ℤ),
    let failed : Fin k → Bool := fun t => inject t && decide (t = 0)
    [reduced] = sem.allreduceMax (fun t => [if failed t then (1 : ℤ) else 0]) r →
    onResult (if reduced = 0 then none else some (failed r))

def mpiCleanupProjection (result : Option Bool) : Except Failure Unit :=
  if result.isSome then .error .collectivePrecondition else .ok ()

/-- Exact runtime outcome of `collections.rs::named_write_collection` (`named_mpi.rs::write_named`),
distinguishing `CollectionIoError::Incompatible { index }`, `MpiScanError`, exact create/append
container-size overflow, and `finish_record_commit`'s `IoError::CommitUncertain { stage }`
(which constructs `CommitUncertain` rather than returning the raw cleanup error `ce`). -/
inductive MpiWriteOutcome where
  | incompatible (index : ℕ)
  | headerMismatch
  | empty
  | invalidName
  | nameLengthMismatch
  | nameSizeLimit
  | nameBytesMismatch
  | prepError (err : PreAgreementError)
  | infoError (err : EntryError)
  | openFailed
  | handlerFailed
  | scanFailed (err : MpiScanError)
  | invalidTail
  | duplicateName
  | containerSizeLimit
  | primary (err : Failure)
  | commitUncertain (stage : String)
  | cleanup (injectedHere : Bool)
  | committed
  deriving DecidableEq

/-- Exact `i64` / `usize` container-end bound checked by `named_mpi.rs:1244-1248`:
`offset.checked_add(record_len).filter(|&n| i64::try_from(n).is_ok())`. -/
def containerEndFits (offset recordLen : ℕ) : Prop :=
  offset + recordLen ≤ Usize.max ∧ offset + recordLen ≤ I64.max

def MpiWriteFinishStage (sem : MpiSemantics k) (r : Fin k) (s : Steps)
    (model : Steps → Prop)
    (decideCommit : Bool → Bool → Bool → Result MpiProtocolKernel.RecordCommitOutcome :=
      MpiProtocolKernel.record_commit_outcome) : Prop :=
  ∀ markerAttempted : Bool,
    MpiPostCleanupStage sem r fun cleanup =>
      let steps := { s with cleanup := mpiCleanupProjection cleanup }
      ∃ outcome out,
        decideCommit (!s.transfer.isOk) cleanup.isSome
          markerAttempted = ok outcome ∧ model steps ∧
        match outcome with
        | .Committed => out = MpiWriteOutcome.committed ∧ steps.finish = .ok ()
        | .Primary => ∃ e, s.transfer = .error e ∧ out = MpiWriteOutcome.primary e ∧
            steps.finish = .error (.io e)
        | .Cleanup => ∃ owner, s.transfer = .ok () ∧ cleanup = some owner ∧
            markerAttempted = false ∧ out = MpiWriteOutcome.cleanup owner ∧
            steps.finish = .error (.io .collectivePrecondition)
        | .CommitUncertain => s.transfer = .ok () ∧ markerAttempted = true ∧
            out = MpiWriteOutcome.commitUncertain "named commit or cleanup" ∧
            cleanup.isSome = true ∧ steps.finish = .error (.io .collectivePrecondition)

private theorem mpiWriteFinishStage_holds (sem : MpiSemantics k) (r : Fin k) (s : Steps)
    (model : Steps → Prop) (hm : ∀ cleanup, model {s with cleanup := mpiCleanupProjection cleanup}) :
    MpiWriteFinishStage sem r s model := by
  intro ma inject reduced
  dsimp only
  intro _
  generalize (if reduced = 0 then none else some (inject r && decide (r = 0))) = cleanup
  have hmodel := hm cleanup
  clear hm
  cases ht : s.transfer with
  | error e =>
    rw [ht] at hmodel
    exact ⟨.Primary, .primary e, by cases cleanup <;> cases ma <;> rfl, hmodel,
      e, rfl, rfl, rfl⟩
  | ok _ =>
    rw [ht] at hmodel
    cases cleanup with
    | none => exact ⟨.Committed, .committed, by cases ma <;> rfl, hmodel, rfl, rfl⟩
    | some owner =>
      cases ma with
      | false => exact ⟨.Cleanup, .cleanup owner, rfl, hmodel, owner, rfl, rfl, rfl, rfl, rfl⟩
      | true => exact ⟨.CommitUncertain, .commitUncertain "named commit or cleanup", rfl,
          hmodel, rfl, rfl, rfl, rfl, rfl⟩

/-- **`NamedCollections.mpiWrite`** (`collections.rs::named_write_collection`), staged in exact
Rust execution order under `MpiSemantics` on `domain = all`:
1. `header` (`prepare_final`: `collection_fixed_header` + `values_equal_u64` + `collection_is_empty`);
2. `agree_name` (`agreeName_final`: `valid_named_key_structure` + `valid_utf8` + `agree_phase`,
   length `values_equal_u64`, `allgather_total`, chunked `agree_byte_content`);
3. `agree_options` (`ControlsStage` via `agreeControls_final`);
4. Full nonempty `prepare` (`CollectionPrepStage` with `preflight = true` composing
   `prepare_final` nonempty handoff + `prepareMembers_final` member MIN/index ->
   `CollectionIoError::Incompatible { index }` + MPI `agree_prepared` + `descriptor_agreement` +
   `agree_decomposition` + `stage_collection` `StagingStage`);
5. Pre-open target preparation (`preflight_path` + `prepare_write_payload` + `record` producing
   `recordLen`, plus `InfoGuard::new` `InfoStage`);
6. `open_named` (`nativeOpen (mpiFlags (if append then .update else .write))`);
7. Inside `scope.run_with_handler`:
   - on `append = false` (create): NO append scan; `offset = 32` (`NAMED_CONTAINER_BYTES`), checks
     exact `containerEndFits 32 recordLen.val`;
   - on `append = true` (append): stages `MpiScanStage`, binds scanned `(records, tail, size)`,
     runs `MpiProtocolKernel.check_append_target` (`InvalidTail` / `DuplicateName` / `Ok ()`
     setting `offset = size`), checks exact `containerEndFits size.val recordLen.val`;
8. `finish_record_commit` (`MpiProtocolKernel.record_commit_outcome`):
   - `.Primary` -> primary error;
   - `.CommitUncertain` -> constructs **`MpiWriteOutcome.commitUncertain`**
     (`IoError::CommitUncertain { stage: "named commit or cleanup" }`), distinct from raw cleanup
     error `ce` (while recording `s.finish = .error (.io ce)` in the abstract model);
   - `.Cleanup` -> cleanup error;
   - `.Committed` -> `.committed`. -/
theorem mpiWrite_final {α : Type} {N M : ℕ} (sem : MpiSemantics k) (ranks : Std.U64)
    (hranks : ranks.val = k) (op : Fin k → Std.U64) (count : Fin k → Std.Usize)
    (names : Fin k → Slice Std.U8) (keys : Fin k → String)
    (hkeys : ∀ s, toBytes (names s) = (keys s).toUTF8.data.toList)
    (append : Bool) (value : α) (s : Steps) (before : Option (MpiFile α)) (r : Fin k) :
    ∃ fixed : Fin k → Array Std.U64 5#usize,
      (∀ t, MpiProtocolKernel.collection_fixed_header (op t) (count t) = ok (fixed t)) ∧
      ∀ minHdr maxHdr : Slice Std.U64,
        wireU64 minHdr = sem.allreduceMin (fun t => wireU64 (fixed t).to_slice) r →
        wireU64 maxHdr = sem.allreduceMax (fun t => wireU64 (fixed t).to_slice) r →
        ∃ hdrEq, MpiProtocolKernel.values_equal_u64 minHdr maxHdr = ok hdrEq ∧
          if !hdrEq then
            ∃ out : MpiWriteOutcome, out = .headerMismatch ∧
              (mpiWrite (count r).val append (keys r) value { s with headerOk := false }).run before =
                (.error (.io .collectiveDescriptorMismatch), before)
          else
            (∀ t, (op t).val = (op r).val ∧ (count t).val = (count r).val) ∧
            ∃ isEmpty, MpiProtocolKernel.collection_is_empty (count r) = ok isEmpty ∧
              if isEmpty then
                (count r).val = 0 ∧
                ∃ out : MpiWriteOutcome, out = .empty ∧
                  (mpiWrite (count r).val append (keys r) value { s with headerOk := true }).run before =
                    (.error .empty, before)
              else
                ∃ hpos : 0 < (count r).val,
                  haveI : NeZero (count r).val := ⟨Nat.ne_of_gt hpos⟩
                  ∃ (valid : Fin k → Bool) (wValid : Fin k → Std.I32),
                    (∀ t,
                      (∃ b, MpiProtocolKernel.valid_named_key_structure (names t) = ok b ∧
                        if b then MpiProtocolKernel.valid_utf8 (names t) = ok (valid t)
                        else valid t = false) ∧
                      MpiProtocolKernel.phase_word (valid t) = ok (wValid t)) ∧
                    ∀ redValid : Std.I32,
                      [redValid.val] = sem.allreduceMin (fun t => [(wValid t).val]) r →
                      ∃ allValid, MpiProtocolKernel.phase_passed redValid = ok allValid ∧
                        if !allValid then
                          ∃ out : MpiWriteOutcome, out = .invalidName ∧
                            Agreement.agreeName (fun t => toBytes (names t)) r = .error .invalidName ∧
                            (valid r = false →
                              (mpiWrite (count r).val append (keys r) value
                                { s with headerOk := true }).run before =
                                (.error .invalidName, before))
                        else
                          checkName (keys r) = .ok () ∧
                          ∀ lenSlice : Fin k → Slice Std.U64,
                            (∀ t, wireU64 (lenSlice t) = [((names t).length : ℤ)]) →
                            ∀ minLen maxLen : Slice Std.U64,
                              wireU64 minLen = sem.allreduceMin (fun t => wireU64 (lenSlice t)) r →
                              wireU64 maxLen = sem.allreduceMax (fun t => wireU64 (lenSlice t)) r →
                              ∃ lenEq, MpiProtocolKernel.values_equal_u64 minLen maxLen = ok lenEq ∧
                                if !lenEq then
                                  ∃ out : MpiWriteOutcome, out = .nameLengthMismatch ∧
                                    Agreement.agreeName (fun t => toBytes (names t)) r =
                                      .error (.io .collectiveDescriptorMismatch) ∧
                                    (mpiWrite (count r).val append (keys r) value
                                      { s with headerOk := true, prepared := .error .collectiveDescriptorMismatch }).run before =
                                      (.error (.io .collectiveDescriptorMismatch), before)
                                else
                                  (∀ t, (names t).length = (names r).length) ∧
                                  ∃ lim, MpiProtocolKernel.allgather_total (names r).len ranks = ok lim ∧
                                    match lim with
                                    | .Err _ =>
                                        ∃ out : MpiWriteOutcome, out = .nameSizeLimit ∧
                                          Agreement.agreeName (fun t => toBytes (names t)) r =
                                            .error (.io .sizeLimit) ∧
                                          (mpiWrite (count r).val append (keys r) value
                                            { s with headerOk := true, prepared := .error .sizeLimit }).run before =
                                            (.error (.io .sizeLimit), before)
                                    | .Ok _ =>
                                        ∃ chunkCount,
                                          MpiProtocolKernel.agreement_chunk_count (names r).len =
                                            ok chunkCount ∧
                                          (∀ c : Std.Usize, c.val < chunkCount.val →
                                            (∀ j < c.val,
                                              chunkAgrees (fun t => toBytes (names t)) (names r).length j) →
                                            ∃ start stop,
                                              MpiProtocolKernel.agreement_chunk_bounds (names r).len c =
                                                ok (start, stop) ∧
                                              ∀ chunk : Fin k → Slice Std.U8,
                                                (∀ t, toBytes (chunk t) =
                                                  ((toBytes (names t)).drop start.val).take (stop.val - start.val)) →
                                                ∀ minBuf maxBuf : Slice Std.U8,
                                                  wireU8 minBuf = sem.allreduceMin (fun t => wireU8 (chunk t)) r →
                                                  wireU8 maxBuf = sem.allreduceMax (fun t => wireU8 (chunk t)) r →
                                                  ∃ eq, MpiProtocolKernel.bytes_equal_u8 minBuf maxBuf = ok eq ∧
                                                    (eq = true ↔
                                                      chunkAgrees (fun t => toBytes (names t)) (names r).length c.val) ∧
                                                    (eq = false →
                                                      ∃ out : MpiWriteOutcome, out = .nameBytesMismatch ∧
                                                        Agreement.agreeName (fun t => toBytes (names t)) r =
                                                          .error (.io .collectivePrecondition) ∧
                                                        (mpiWrite (count r).val append (keys r) value
                                                          { s with headerOk := true, prepared := .error .collectivePrecondition }).run before =
                                                          (.error (.io .collectivePrecondition), before))) ∧
                                          ((∀ c < chunkCount.val,
                                              chunkAgrees (fun t => toBytes (names t)) (names r).length c) →
                                            Agreement.agreeName (fun t => toBytes (names t)) r = .ok () ∧
                                            ∀ (opts : Fin k → Agreement.Controls)
                                              (calls : Fin k → Collections.Call N M (count r).val)
                                              (colStaging targetPath : Fin k → Option PreAgreementError)
                                              (payloadPrep : Fin k → Option AgreementEntry.LocalError)
                                              (infoOk : Fin k → Bool),
                                              ControlsStage sem ranks opts r
                                                (fun e => ∃ out : MpiWriteOutcome, out = .prepError e)
                                                (Collections.prepare true calls r =
                                                    Collections.prepareMembers true calls r ∧
                                                  CollectionPrepStage sem ranks (count r) true calls
                                                    colStaging r
                                                    (fun idx => ∃ out : MpiWriteOutcome,
                                                      out = .incompatible idx)
                                                    (fun e => ∃ out : MpiWriteOutcome, out = .prepError e)
                                                    (fun _dims =>
                                                      StagingStage sem targetPath r
                                                        (fun e => ∃ out : MpiWriteOutcome, out = .prepError e)
                                                        (PreparedStage sem payloadPrep r
                                                          (fun e => ∃ out : MpiWriteOutcome, out = .prepError e)
                                                          (InfoStage sem infoOk r
                                                            (fun e => ∃ out : MpiWriteOutcome, out = .infoError e)
                                                            (match nativeOpen
                                                                (mpiFlags (if append then .update else .write))
                                                                (⟨[], false⟩ : MpiFile α) s.opens before with
                                                             | (some file, true) =>
                                                                 ∀ (recordLen : Std.Usize) (handlerOk : Bool),
                                                                   if !handlerOk then
                                                                     ∃ out : MpiWriteOutcome,
                                                                       out = .handlerFailed
                                                                   else if append then
                                                                     MpiScanStage sem r (core.num.Usize.MAX)
                                                                       (fun se => ∃ out : MpiWriteOutcome,
                                                                         out = .scanFailed se)
                                                                       (fun scanned tail size =>
                                                                         ∀ {RN : Type}
                                                                           (inst : MpiProtocolKernel.RecordNames RN)
                                                                           (rn : RN) (recCount : Std.Usize),
                                                                           recCount.val = scanned.length →
                                                                           (∀ (i : Std.Usize) (hi : i.val < scanned.length),
                                                                             inst.matches rn i =
                                                                               ok ((scanned[i.val]'hi).fields.name ==
                                                                                 (keys r).toUTF8.data.toList)) →
                                                                           ∃ tgt,
                                                                             MpiProtocolKernel.check_append_target
                                                                               inst tail size rn recCount none = ok tgt ∧
                                                                             match tgt with
                                                                             | .Err .InvalidTail =>
                                                                                 ∃ out : MpiWriteOutcome,
                                                                                   out = .invalidTail ∧
                                                                                   (file.tail = (tail.val != size.val) →
                                                                                     (mpiWrite (count r).val true (keys r) value
                                                                                       { s with headerOk := true, prepared := .ok () }).run before =
                                                                                       (.error .invalidTail, some file))
                                                                             | .Err .DuplicateName =>
                                                                                 ∃ out : MpiWriteOutcome,
                                                                                   out = .duplicateName ∧
                                                                                   (file.tail = (tail.val != size.val) →
                                                                                     file.entries.map (·.1) =
                                                                                       scanned.map (fun rec =>
                                                                                         String.fromUTF8! ⟨rec.fields.name.toArray⟩) →
                                                                                     (∀ rec ∈ scanned,
                                                                                       (String.fromUTF8! ⟨rec.fields.name.toArray⟩).toUTF8.data.toList =
                                                                                         rec.fields.name) →
                                                                                     (mpiWrite (count r).val true (keys r) value
                                                                                       { s with headerOk := true, prepared := .ok () }).run before =
                                                                                       (.error .duplicateName, some file))
                                                                             | .Err .RecordLimit => False
                                                                             | .Ok _ =>
                                                                                 let matchesFile :=
                                                                                   file.tail = (tail.val != size.val) ∧
                                                                                   file.entries.map (·.1) =
                                                                                     scanned.map (fun rec =>
                                                                                       String.fromUTF8! ⟨rec.fields.name.toArray⟩) ∧
                                                                                   ∀ rec ∈ scanned,
                                                                                     (String.fromUTF8! ⟨rec.fields.name.toArray⟩).toUTF8.data.toList =
                                                                                       rec.fields.name
                                                                                 tail.val = size.val ∧
                                                                                 (¬ containerEndFits size.val recordLen.val →
                                                                                   ∃ out : MpiWriteOutcome,
                                                                                     out = .containerSizeLimit ∧
                                                                                     (matchesFile →
                                                                                       (mpiWrite (count r).val true (keys r) value
                                                                                         { s with headerOk := true, prepared := .ok (), transfer := .error .sizeLimit, image := .unchanged }).run before =
                                                                                         (.error (.io .sizeLimit), some file))) ∧
                                                                                 (containerEndFits size.val recordLen.val → matchesFile →
                                                                                   MpiWriteFinishStage sem r s (fun steps =>
                                                                                     (mpiWrite (count r).val true (keys r) value
                                                                                       { steps with headerOk := true, prepared := .ok () }).run before =
                                                                                       (steps.finish, some (file.write (keys r) value
                                                                                         (if s.transfer.isOk then .committed else s.image))))))
                                                                   else
                                                                     (¬ containerEndFits 32 recordLen.val →
                                                                       ∃ out : MpiWriteOutcome,
                                                                         out = .containerSizeLimit ∧
                                                                         (mpiWrite (count r).val false (keys r) value
                                                                           { s with headerOk := true, prepared := .ok (), transfer := .error .sizeLimit, image := .unchanged }).run before =
                                                                           (.error (.io .sizeLimit), some file)) ∧
                                                                     (containerEndFits 32 recordLen.val →
                                                                       MpiWriteFinishStage sem r s fun steps =>
                                                                         (mpiWrite (count r).val false (keys r) value
                                                                           { steps with headerOk := true, prepared := .ok () }).run before =
                                                                           (steps.finish, some (file.write (keys r) value
                                                                             (if s.transfer.isOk then .committed else s.image))))
                                                             | (file, _) =>
                                                                 ∃ out : MpiWriteOutcome, out = .openFailed ∧
                                                                   (mpiWrite (count r).val append (keys r) value
                                                                     { s with headerOk := true, prepared := .ok () }).run before =
                                                                     (.error (.io .collectivePrecondition), file))))))) := by
  obtain ⟨fixed, hfix, hprep⟩ := prepare_final (N := N) (M := M) sem op count r
  refine ⟨fixed, hfix, fun minHdr maxHdr hminHdr hmaxHdr => ?_⟩
  obtain ⟨hdrEq, hveq, hhdr⟩ := hprep minHdr maxHdr hminHdr hmaxHdr
  refine ⟨hdrEq, hveq, ?_⟩
  cases hdrEq with
  | false =>
    simp only [Bool.not_false, ↓reduceIte]
    exact ⟨.headerMismatch, rfl, by rw [mpiWrite_run]; rfl⟩
  | true =>
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hhdr ⊢
    obtain ⟨hsameHdr, isEmpty, hempty, hrest⟩ := hhdr
    refine ⟨hsameHdr, isEmpty, hempty, ?_⟩
    cases isEmpty with
    | true =>
      simp only [↓reduceIte] at hrest ⊢
      exact ⟨hrest.1, .empty, rfl, by rw [mpiWrite_run]; simp [hrest.1]⟩
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte] at hrest ⊢
      obtain ⟨hpos, _, hprepCont⟩ := hrest
      have hne0 : (count r).val ≠ 0 := Nat.ne_of_gt hpos
      haveI : NeZero (count r).val := ⟨hne0⟩
      refine ⟨hpos, ?_⟩
      obtain ⟨valid, wValid, hvalAndWord, hagreeCont⟩ := agreeName_final sem ranks hranks names r
      refine ⟨valid, wValid, hvalAndWord, fun redValid hredValid => ?_⟩
      obtain ⟨allValid, hphaseValid, hvalidBranch⟩ := hagreeCont redValid hredValid
      refine ⟨allValid, hphaseValid, ?_⟩
      cases allValid with
      | false =>
        simp only [Bool.not_false, ↓reduceIte] at hvalidBranch ⊢
        refine ⟨.invalidName, rfl, hvalidBranch, fun hvr => ?_⟩
        have hvn : IoSession.NamedScan.validName (keys r).toUTF8.data.toList = false := by
          rw [← hvr]; exact validName_of_key_check (names r) (keys r) (valid r) (hkeys r) (hvalAndWord r).1
        rw [mpiWrite_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, checkName, hvn]
      | true =>
        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hvalidBranch ⊢
        have hvrTrue : valid r = true :=
          valid_of_phase_true sem valid wValid r redValid (fun t => (hvalAndWord t).2) hredValid hphaseValid
        have hstrTrue : MpiProtocolKernel.valid_named_key_structure (names r) = ok true := by
          obtain ⟨⟨b, hb, hbu⟩, _⟩ := hvalAndWord r
          cases b with
          | true => exact hb
          | false => simp only [Bool.false_eq_true, ↓reduceIte] at hbu; rw [hvrTrue] at hbu; cases hbu
        have hchkOk : checkName (keys r) = .ok () := by
          obtain ⟨okN, hokN, _, hokT⟩ := hexLink_final (keys r) (names r) (hkeys r) true
          exact (hokT (ok_inj (hokN.symm.trans hstrTrue))).1
        refine ⟨hchkOk, fun lenSlice hlenSlice minLen maxLen hminLen hmaxLen => ?_⟩
        obtain ⟨lenEq, hlenVeq, hlenBranch⟩ :=
          hvalidBranch lenSlice hlenSlice minLen maxLen hminLen hmaxLen
        refine ⟨lenEq, hlenVeq, ?_⟩
        cases lenEq with
        | false =>
          simp only [Bool.not_false, ↓reduceIte] at hlenBranch ⊢
          exact ⟨.nameLengthMismatch, rfl, hlenBranch, by
            rw [mpiWrite_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]⟩
        | true =>
          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hlenBranch ⊢
          obtain ⟨hsameLen, lim, hlim, hlimBranch⟩ := hlenBranch
          refine ⟨hsameLen, lim, hlim, ?_⟩
          cases lim with
          | Err _ =>
            exact ⟨.nameSizeLimit, rfl, hlimBranch, by
              rw [mpiWrite_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]⟩
          | Ok _ =>
            obtain ⟨_, chunkCount, hcc, _, hchunkStep, hchunkAll⟩ := hlimBranch
            refine ⟨chunkCount, hcc, ?_, ?_⟩
            · intro c hc hprev
              obtain ⟨start, stop, hbounds, _, _, _, hcb⟩ := hchunkStep c hc hprev
              refine ⟨start, stop, hbounds, fun chunk hchunk minBuf maxBuf hminB hmaxB => ?_⟩
              obtain ⟨eq, heq, hiff, hfail⟩ := hcb chunk hchunk minBuf maxBuf hminB hmaxB
              refine ⟨eq, heq, hiff, fun hf => ⟨.nameBytesMismatch, rfl, hfail hf, ?_⟩⟩
              rw [mpiWrite_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]
            · intro hallChunks
              refine ⟨hchunkAll hallChunks, fun opts calls colStaging targetPath payloadPrep infoOk => ?_⟩
              apply controlsStage_of_agreeControls' sem ranks hranks opts r (fun e _ => ⟨.prepError e, rfl⟩)
              intro _
              refine ⟨(hprepCont true calls).2, ?_⟩
              apply collectionPrepStage_of_prepareMembers sem ranks hranks (count r) true calls colStaging r
                (fun idx _ => ⟨.incompatible idx, rfl⟩)
                (fun e _ => ⟨.prepError e, rfl⟩)
                (fun _ e _ _ => ⟨.prepError e, rfl⟩)
              intro _dims _ _
              apply stagingStage_of_agreeLocal' sem targetPath r (fun e _ => ⟨.prepError e, rfl⟩)
              intro _
              apply preparedStage_of_agreePrepared' sem payloadPrep r (fun e _ => ⟨.prepError e, rfl⟩)
              intro _
              apply infoStage_of_phase' sem infoOk r (fun e _ => ⟨.infoError e, rfl⟩)
              intro _
              cases hopen : nativeOpen (mpiFlags (if append then .update else .write))
                  (⟨[], false⟩ : MpiFile α) s.opens before with
              | mk mfile succ =>
                cases mfile with
                | none =>
                  exact ⟨.openFailed, rfl, by
                    rw [mpiWrite_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen]⟩
                | some file =>
                  cases succ with
                  | false =>
                    exact ⟨.openFailed, rfl, by
                      rw [mpiWrite_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen]⟩
                  | true =>
                    intro recordLen handlerOk
                    cases handlerOk with
                    | false => exact ⟨.handlerFailed, rfl⟩
                    | true =>
                      simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
                      cases append with
                      | true =>
                        simp only [↓reduceIte] at hopen ⊢
                        apply mpiScanStage_holds sem r _ (fun se => ⟨.scanFailed se, rfl⟩)
                        intro scanned tail size RN inst rn recCount hrc hmatch
                        obtain ⟨tgt, htgt, htgtRes⟩ :=
                          checkAppendTarget_final inst rn scanned (keys r).toUTF8.data.toList
                            tail size recCount none hrc hmatch
                        refine ⟨tgt, htgt, ?_⟩
                        unfold IoSession.ScanContracts.checkAppendTarget IoSession.ScanContracts.ensureCompleteTail at htgtRes
                        simp only [Option.map_none, Option.any_none, Bool.false_eq_true, ↓reduceIte] at htgtRes
                        cases tgt with
                        | Err e =>
                          cases e with
                          | InvalidTail =>
                            refine ⟨.invalidTail, rfl, fun htail => ?_⟩
                            have hne : tail.val ≠ size.val := by
                              intro heq
                              simp only [heq, ↓reduceIte, Option.none_or] at htgtRes
                              split_ifs at htgtRes <;> cases htgtRes
                            have hft : file.tail = true := by rw [htail]; exact bne_iff_ne.mpr hne
                            have hct : file.checkTarget true (keys r) = .error .invalidTail := by
                              unfold MpiFile.checkTarget; simp [hft]
                            rw [mpiWrite_run]
                            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen, hct]
                          | DuplicateName =>
                            refine ⟨.duplicateName, rfl, fun htail hnames hutf => ?_⟩
                            by_cases hts : tail.val = size.val
                            · simp only [hts, ↓reduceIte, Option.none_or] at htgtRes
                              have hft : file.tail = false := by rw [htail]; exact bne_eq_false_iff_eq.mpr hts
                              cases hanyScan : scanned.any (fun rec => rec.fields.name == (keys r).toUTF8.data.toList) with
                              | false => simp only [hanyScan, Bool.false_eq_true, ↓reduceIte] at htgtRes; cases htgtRes
                              | true =>
                                obtain ⟨rec, hrecMem, hrecName⟩ := List.any_eq_true.mp hanyScan
                                have hkeyIn : keys r ∈ file.entries.map (·.1) := by
                                  rw [hnames]
                                  refine List.mem_map.mpr ⟨rec, hrecMem, ?_⟩
                                  exact (string_eq_iff_utf8 _ _).mp ((hutf rec hrecMem).trans (beq_iff_eq.mp hrecName))
                                have hany : (file.entries.any fun e => e.1 == keys r) = true := by
                                  obtain ⟨e, he, hkeyE⟩ := List.mem_map.mp hkeyIn
                                  exact List.any_eq_true.mpr ⟨e, he, beq_iff_eq.mpr hkeyE⟩
                                have hct : file.checkTarget true (keys r) = .error .duplicateName := by
                                  unfold MpiFile.checkTarget; simp [hft, hany]
                                rw [mpiWrite_run]
                                simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen, hct]
                            · simp only [hts, ↓reduceIte, Option.some_or] at htgtRes; cases htgtRes
                          | RecordLimit =>
                            by_cases hts : tail.val = size.val
                            · simp only [hts, ↓reduceIte, Option.none_or] at htgtRes
                              split_ifs at htgtRes <;> cases htgtRes
                            · simp only [hts, ↓reduceIte, Option.some_or] at htgtRes; cases htgtRes
                        | Ok _ =>
                          have hts : tail.val = size.val := by
                            by_contra hne
                            simp only [hne, ↓reduceIte, Option.some_or] at htgtRes
                            cases htgtRes
                          have hscan : scanned.any (fun rec => rec.fields.name == (keys r).toUTF8.data.toList) = false := by
                            simp only [hts, ↓reduceIte, Option.none_or] at htgtRes
                            split_ifs at htgtRes with hdup
                            exact Bool.eq_false_iff.mpr hdup
                          dsimp only
                          have htarget (htail : file.tail = (tail.val != size.val))
                              (hnames : file.entries.map (·.1) = scanned.map (fun rec =>
                                String.fromUTF8! ⟨rec.fields.name.toArray⟩))
                              (hutf : ∀ rec ∈ scanned,
                                (String.fromUTF8! ⟨rec.fields.name.toArray⟩).toUTF8.data.toList = rec.fields.name) :
                              file.checkTarget true (keys r) = .ok () := by
                            have hft : file.tail = false := by simp [htail, hts]
                            have hnone : (file.entries.any fun e => e.1 == keys r) = false := by
                              apply Bool.eq_false_iff.mpr
                              intro hdup
                              obtain ⟨e, he, hk⟩ := List.any_eq_true.mp hdup
                              have hmem : keys r ∈ scanned.map (fun rec =>
                                  String.fromUTF8! ⟨rec.fields.name.toArray⟩) := by
                                rw [← hnames, ← beq_iff_eq.mp hk]
                                exact List.mem_map.mpr ⟨e, he, rfl⟩
                              obtain ⟨rec, hrec, hkey⟩ := List.mem_map.mp hmem
                              have hdupScan : scanned.any (fun rec => rec.fields.name == (keys r).toUTF8.data.toList) = true :=
                                List.any_eq_true.mpr ⟨rec, hrec,
                                  beq_iff_eq.mpr ((hutf rec hrec).symm.trans (congrArg (·.toUTF8.data.toList) hkey))⟩
                              rw [hscan] at hdupScan; cases hdupScan
                            simp [MpiFile.checkTarget, hft, hnone]
                          refine ⟨hts, fun _ => ⟨.containerSizeLimit, rfl, ?_⟩, ?_⟩
                          · rintro ⟨htail, hnames, hutf⟩
                            rw [mpiWrite_run]
                            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk,
                              hopen, htarget htail hnames hutf]; rfl
                          · rintro _ ⟨htail, hnames, hutf⟩
                            apply mpiWriteFinishStage_holds
                            intro cleanup
                            rw [mpiWrite_run]
                            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk,
                              hopen, htarget htail hnames hutf]; rfl
                      | false =>
                        simp only [Bool.false_eq_true, ↓reduceIte] at hopen ⊢
                        have hnonApp : file.checkTarget false (keys r) = .ok () := rfl
                        refine ⟨fun _ => ⟨.containerSizeLimit, rfl, ?_⟩, fun _ => ?_⟩
                        · rw [mpiWrite_run]
                          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen, hnonApp]; rfl
                        · apply mpiWriteFinishStage_holds
                          intro cleanup
                          rw [mpiWrite_run]
                          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen, hnonApp]; rfl

/-! ## 6. `NamedCollections.mpiRead` (`collections.rs::named_read_collection`) -/

/-- Exact runtime outcome of `collections.rs::named_read_collection` (`named_mpi.rs::read_named_inner`),
including `CollectionIoError::Incompatible { index }`, `MpiScanError`, `SINGLE_PROFILE.read_metadata = None`
direct metadata rejection, result/cleanup priority, and atomic `published` flag. -/
inductive MpiReadOutcome (α : Type) where
  | incompatible (index : ℕ)
  | headerMismatch
  | empty
  | invalidName
  | nameLengthMismatch
  | nameSizeLimit
  | nameBytesMismatch
  | prepError (err : PreAgreementError)
  | infoError (err : EntryError)
  | openFailed
  | handlerFailed
  | scanFailed (err : MpiScanError)
  | notFound
  | metadataMismatch
  | primary (err : Failure)
  | cleanup (injectedHere : Bool)
  | published (value : α)
  deriving DecidableEq

/-- **`NamedCollections.mpiRead`** (`collections.rs::named_read_collection`), staged in exact
Rust execution order under `MpiSemantics` on `domain = all`:
1. `header` (`prepare_final`), `agree_name` (`agreeName_final`), `agree_options` (`ControlsStage`),
   full nonempty `prepare_read` (`CollectionPrepStage` with `preflight = true` + `StagingStage`),
   `preflight_path` + `prepare_read_target` + `InfoGuard::new` (`InfoStage`);
2. `open_named(..., FileOpenMode::Read)` (`nativeOpen (mpiFlags .read)`);
3. `MpiScanStage` binding scanned `(records, tail, size)` from `scanRoot_final`/`encodeCatalog_final`/
   `decodeCatalog_final`;
4. `find_matching_record` with **`SINGLE_PROFILE.read_metadata = None`** (no extra metadata collective):
   - `MpiProtocolKernel.find_record_by_name`: `none` -> `.notFound` (`published = false`);
   - `some idx` -> binds selected `rec = scanned[idx.val]` and its exact `rec.payloadOffset`;
   - `MpiProtocolKernel.named_record_metadata_matches` on `rec`'s `(typ, width, global, extra)`:
     `false` -> `.metadataMismatch` directly (no collective, `published = false`);
     `true` -> passes exact `payloadOffset = rec.payloadOffset` to `read_record_payload`;
5. `post_cleanup_gate` + atomic publication (`let plan = result?; cleanup?; target.commit(...)`):
   - `result = .error e` -> `.primary e`, destinations untouched (`published = false`);
   - `result = .ok ()`, `cleanup = .error ce` -> `.cleanup ce`, destinations untouched (`published = false`);
   - `result = .ok ()`, `cleanup = .ok ()` -> `.published val` (`published = true`), matching
     `(mpiRead ...).run before = (.ok val, some file)`. -/
theorem mpiRead_final {α : Type} {N M : ℕ} (sem : MpiSemantics k) (ranks : Std.U64)
    (hranks : ranks.val = k) (op : Fin k → Std.U64) (count : Fin k → Std.Usize)
    (names : Fin k → Slice Std.U8) (keys : Fin k → String)
    (hkeys : ∀ s, toBytes (names s) = (keys s).toUTF8.data.toList)
    (s : Steps) (before : Option (MpiFile α)) (r : Fin k) :
    ∃ fixed : Fin k → Array Std.U64 5#usize,
      (∀ t, MpiProtocolKernel.collection_fixed_header (op t) (count t) = ok (fixed t)) ∧
      ∀ minHdr maxHdr : Slice Std.U64,
        wireU64 minHdr = sem.allreduceMin (fun t => wireU64 (fixed t).to_slice) r →
        wireU64 maxHdr = sem.allreduceMax (fun t => wireU64 (fixed t).to_slice) r →
        ∃ hdrEq, MpiProtocolKernel.values_equal_u64 minHdr maxHdr = ok hdrEq ∧
          if !hdrEq then
            ∃ out : MpiReadOutcome α, out = .headerMismatch ∧
              (mpiRead (count r).val (keys r) { s with headerOk := false }).run before =
                (.error (.io .collectiveDescriptorMismatch), before)
          else
            (∀ t, (op t).val = (op r).val ∧ (count t).val = (count r).val) ∧
            ∃ isEmpty, MpiProtocolKernel.collection_is_empty (count r) = ok isEmpty ∧
              if isEmpty then
                (count r).val = 0 ∧
                ∃ out : MpiReadOutcome α, out = .empty ∧
                  (mpiRead (count r).val (keys r) { s with headerOk := true }).run before =
                    (.error .empty, before)
              else
                ∃ hpos : 0 < (count r).val,
                  haveI : NeZero (count r).val := ⟨Nat.ne_of_gt hpos⟩
                  ∃ (valid : Fin k → Bool) (wValid : Fin k → Std.I32),
                    (∀ t,
                      (∃ b, MpiProtocolKernel.valid_named_key_structure (names t) = ok b ∧
                        if b then MpiProtocolKernel.valid_utf8 (names t) = ok (valid t)
                        else valid t = false) ∧
                      MpiProtocolKernel.phase_word (valid t) = ok (wValid t)) ∧
                    ∀ redValid : Std.I32,
                      [redValid.val] = sem.allreduceMin (fun t => [(wValid t).val]) r →
                      ∃ allValid, MpiProtocolKernel.phase_passed redValid = ok allValid ∧
                        if !allValid then
                          ∃ out : MpiReadOutcome α, out = .invalidName ∧
                            Agreement.agreeName (fun t => toBytes (names t)) r = .error .invalidName ∧
                            (valid r = false →
                              (mpiRead (count r).val (keys r)
                                { s with headerOk := true }).run before =
                                (.error .invalidName, before))
                        else
                          checkName (keys r) = .ok () ∧
                          ∀ lenSlice : Fin k → Slice Std.U64,
                            (∀ t, wireU64 (lenSlice t) = [((names t).length : ℤ)]) →
                            ∀ minLen maxLen : Slice Std.U64,
                              wireU64 minLen = sem.allreduceMin (fun t => wireU64 (lenSlice t)) r →
                              wireU64 maxLen = sem.allreduceMax (fun t => wireU64 (lenSlice t)) r →
                              ∃ lenEq, MpiProtocolKernel.values_equal_u64 minLen maxLen = ok lenEq ∧
                                if !lenEq then
                                  ∃ out : MpiReadOutcome α, out = .nameLengthMismatch ∧
                                    Agreement.agreeName (fun t => toBytes (names t)) r =
                                      .error (.io .collectiveDescriptorMismatch) ∧
                                    (mpiRead (count r).val (keys r)
                                      { s with headerOk := true, prepared := .error .collectiveDescriptorMismatch }).run before =
                                      (.error (.io .collectiveDescriptorMismatch), before)
                                else
                                  (∀ t, (names t).length = (names r).length) ∧
                                  ∃ lim, MpiProtocolKernel.allgather_total (names r).len ranks = ok lim ∧
                                    match lim with
                                    | .Err _ =>
                                        ∃ out : MpiReadOutcome α, out = .nameSizeLimit ∧
                                          Agreement.agreeName (fun t => toBytes (names t)) r =
                                            .error (.io .sizeLimit) ∧
                                          (mpiRead (count r).val (keys r)
                                            { s with headerOk := true, prepared := .error .sizeLimit }).run before =
                                            (.error (.io .sizeLimit), before)
                                    | .Ok _ =>
                                        ∃ chunkCount,
                                          MpiProtocolKernel.agreement_chunk_count (names r).len =
                                            ok chunkCount ∧
                                          (∀ c : Std.Usize, c.val < chunkCount.val →
                                            (∀ j < c.val,
                                              chunkAgrees (fun t => toBytes (names t)) (names r).length j) →
                                            ∃ start stop,
                                              MpiProtocolKernel.agreement_chunk_bounds (names r).len c =
                                                ok (start, stop) ∧
                                              ∀ chunk : Fin k → Slice Std.U8,
                                                (∀ t, toBytes (chunk t) =
                                                  ((toBytes (names t)).drop start.val).take (stop.val - start.val)) →
                                                ∀ minBuf maxBuf : Slice Std.U8,
                                                  wireU8 minBuf = sem.allreduceMin (fun t => wireU8 (chunk t)) r →
                                                  wireU8 maxBuf = sem.allreduceMax (fun t => wireU8 (chunk t)) r →
                                                  ∃ eq, MpiProtocolKernel.bytes_equal_u8 minBuf maxBuf = ok eq ∧
                                                    (eq = true ↔
                                                      chunkAgrees (fun t => toBytes (names t)) (names r).length c.val) ∧
                                                    (eq = false →
                                                      ∃ out : MpiReadOutcome α, out = .nameBytesMismatch ∧
                                                        Agreement.agreeName (fun t => toBytes (names t)) r =
                                                          .error (.io .collectivePrecondition) ∧
                                                        (mpiRead (count r).val (keys r)
                                                          { s with headerOk := true, prepared := .error .collectivePrecondition }).run before =
                                                          (.error (.io .collectivePrecondition), before))) ∧
                                          ((∀ c < chunkCount.val,
                                              chunkAgrees (fun t => toBytes (names t)) (names r).length c) →
                                            Agreement.agreeName (fun t => toBytes (names t)) r = .ok () ∧
                                            ∀ (opts : Fin k → Agreement.Controls)
                                              (calls : Fin k → Collections.Call N M (count r).val)
                                              (colStaging targetPath : Fin k → Option PreAgreementError)
                                              (readPrep : Fin k → Option AgreementEntry.LocalError)
                                              (infoOk : Fin k → Bool),
                                              ControlsStage sem ranks opts r
                                                (fun e => ∃ out : MpiReadOutcome α, out = .prepError e)
                                                (Collections.prepare true calls r =
                                                    Collections.prepareMembers true calls r ∧
                                                  CollectionPrepStage sem ranks (count r) true calls
                                                    colStaging r
                                                    (fun idx => ∃ out : MpiReadOutcome α,
                                                      out = .incompatible idx)
                                                    (fun e => ∃ out : MpiReadOutcome α, out = .prepError e)
                                                    (fun dims =>
                                                      StagingStage sem targetPath r
                                                        (fun e => ∃ out : MpiReadOutcome α, out = .prepError e)
                                                        (PreparedStage sem readPrep r
                                                          (fun e => ∃ out : MpiReadOutcome α, out = .prepError e)
                                                          (InfoStage sem infoOk r
                                                            (fun e => ∃ out : MpiReadOutcome α, out = .infoError e)
                                                            (match nativeOpen (mpiFlags .read)
                                                                (⟨[], false⟩ : MpiFile α) s.opens before with
                                                             | (some file, true) =>
                                                                 ∀ (handlerOk : Bool),
                                                                   if !handlerOk then
                                                                     ∃ out : MpiReadOutcome α,
                                                                       out = .handlerFailed
                                                                   else
                                                                     MpiScanStage sem r (core.num.Usize.MAX)
                                                                       (fun se => ∃ out : MpiReadOutcome α,
                                                                         out = .scanFailed se)
                                                                       (fun scanned _tail _size =>
                                                                         ∀ {RN : Type}
                                                                           (inst : MpiProtocolKernel.RecordNames RN)
                                                                           (rn : RN) (recCount : Std.Usize),
                                                                           recCount.val = scanned.length →
                                                                           (∀ (i : Std.Usize) (hi : i.val < scanned.length),
                                                                             inst.matches rn i =
                                                                               ok ((scanned[i.val]'hi).fields.name ==
                                                                                 (keys r).toUTF8.data.toList)) →
                                                                           ∃ foundIdx,
                                                                             MpiProtocolKernel.find_record_by_name
                                                                               inst rn recCount = ok foundIdx ∧
                                                                             match foundIdx with
                                                                             | none =>
                                                                                 MpiPostCleanupStage sem r fun cleanup =>
                                                                                   let steps := { s with cleanup := mpiCleanupProjection cleanup }
                                                                                   ∃ out : MpiReadOutcome α,
                                                                                     out = .notFound ∧
                                                                                     (∀ rec ∈ scanned,
                                                                                       rec.fields.name ≠ (keys r).toUTF8.data.toList) ∧
                                                                                     (file.find (keys r) = .error .notFound →
                                                                                       (mpiRead (count r).val (keys r)
                                                                                         { steps with headerOk := true, prepared := .ok () }).run before =
                                                                                         (.error .notFound, some file))
                                                                             | some idx =>
                                                                                 ∃ hlt : idx.val < scanned.length,
                                                                                   let entry := scanned[idx.val]'hlt
                                                                                   entry.fields.name = (keys r).toUTF8.data.toList ∧
                                                                                   ∀ (recTyp expTyp : Std.U64)
                                                                                     (recWidth expWidth : Std.Usize)
                                                                                     (recGlobal recExtra expGlobal expExtra : Slice Std.Usize),
                                                                                     recTyp.val = entry.fields.typ →
                                                                                     recWidth.val = entry.fields.width →
                                                                                     vals recGlobal = entry.fields.global →
                                                                                     vals recExtra = entry.fields.extra →
                                                                                     expTyp.val = (calls r).typeCode →
                                                                                     expWidth.val = (calls r).width →
                                                                                     vals expGlobal = (calls r).primary.shape →
                                                                                     vals expExtra = dims →
                                                                                     ∃ metaOk,
                                                                                       MpiProtocolKernel.named_record_metadata_matches
                                                                                         recTyp recWidth recGlobal recExtra
                                                                                         expTyp expWidth expGlobal expExtra = ok metaOk ∧
                                                                                       if !metaOk then
                                                                                         -- SINGLE_PROFILE.read_metadata = None: direct MetadataMismatch, no collective
                                                                                         ∃ out : MpiReadOutcome α,
                                                                                           out = .metadataMismatch ∧
                                                                                           (∀ val, file.find (keys r) = .ok val →
                                                                                             (mpiRead (count r).val (keys r)
                                                                                               { s with headerOk := true, prepared := .ok (), transfer := .error .metadataMismatch }).run before =
                                                                                               (.error (.io .metadataMismatch), some file))
                                                                                       else
                                                                                         entry.fields.typ = expTyp.val ∧
                                                                                         entry.fields.width = expWidth.val ∧
                                                                                         entry.fields.global = vals expGlobal ∧
                                                                                         entry.fields.extra = dims ∧
                                                                                         ∀ (payloadOffset : ℕ),
                                                                                           payloadOffset = entry.payloadOffset →
                                                                                           ∀ (val : α),
                                                                                             file.find (keys r) = .ok val →
                                                                                             MpiPostCleanupStage sem r fun cleanup =>
                                                                                               let steps := { s with cleanup := mpiCleanupProjection cleanup }
                                                                                               ∃ (out : MpiReadOutcome α) (published : Bool),
                                                                                                 match s.transfer, cleanup with
                                                                                                 | .error e, _ =>
                                                                                                     out = .primary e ∧ published = false ∧
                                                                                                     (mpiRead (count r).val (keys r)
                                                                                                       { steps with headerOk := true, prepared := .ok () }).run before =
                                                                                                       (.error (.io e), some file)
                                                                                                 | .ok (), some owner =>
                                                                                                     out = .cleanup owner ∧ published = false ∧
                                                                                                     (mpiRead (count r).val (keys r)
                                                                                                       { steps with headerOk := true, prepared := .ok () }).run before =
                                                                                                       (.error (.io .collectivePrecondition), some file)
                                                                                                 | .ok (), none =>
                                                                                                     out = .published val ∧ published = true ∧
                                                                                                     (mpiRead (count r).val (keys r)
                                                                                                       { steps with headerOk := true, prepared := .ok () }).run before =
                                                                                                       (.ok val, some file))
                                                             | (file, _) =>
                                                                 ∃ out : MpiReadOutcome α, out = .openFailed ∧
                                                                   (mpiRead (count r).val (keys r)
                                                                     { s with headerOk := true, prepared := .ok () }).run before =
                                                                     (.error (.io .collectivePrecondition), file))))))) := by
  obtain ⟨fixed, hfix, hprep⟩ := prepare_final (N := N) (M := M) sem op count r
  refine ⟨fixed, hfix, fun minHdr maxHdr hminHdr hmaxHdr => ?_⟩
  obtain ⟨hdrEq, hveq, hhdr⟩ := hprep minHdr maxHdr hminHdr hmaxHdr
  refine ⟨hdrEq, hveq, ?_⟩
  cases hdrEq with
  | false =>
    simp only [Bool.not_false, ↓reduceIte]
    exact ⟨.headerMismatch, rfl, by rw [mpiRead_run]; rfl⟩
  | true =>
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hhdr ⊢
    obtain ⟨hsameHdr, isEmpty, hempty, hrest⟩ := hhdr
    refine ⟨hsameHdr, isEmpty, hempty, ?_⟩
    cases isEmpty with
    | true =>
      simp only [↓reduceIte] at hrest ⊢
      exact ⟨hrest.1, .empty, rfl, by rw [mpiRead_run]; simp [hrest.1]⟩
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte] at hrest ⊢
      obtain ⟨hpos, _, hprepCont⟩ := hrest
      have hne0 : (count r).val ≠ 0 := Nat.ne_of_gt hpos
      haveI : NeZero (count r).val := ⟨hne0⟩
      refine ⟨hpos, ?_⟩
      obtain ⟨valid, wValid, hvalAndWord, hagreeCont⟩ := agreeName_final sem ranks hranks names r
      refine ⟨valid, wValid, hvalAndWord, fun redValid hredValid => ?_⟩
      obtain ⟨allValid, hphaseValid, hvalidBranch⟩ := hagreeCont redValid hredValid
      refine ⟨allValid, hphaseValid, ?_⟩
      cases allValid with
      | false =>
        simp only [Bool.not_false, ↓reduceIte] at hvalidBranch ⊢
        refine ⟨.invalidName, rfl, hvalidBranch, fun hvr => ?_⟩
        have hvn : IoSession.NamedScan.validName (keys r).toUTF8.data.toList = false := by
          rw [← hvr]; exact validName_of_key_check (names r) (keys r) (valid r) (hkeys r) (hvalAndWord r).1
        rw [mpiRead_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, checkName, hvn]
      | true =>
        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hvalidBranch ⊢
        have hvrTrue : valid r = true :=
          valid_of_phase_true sem valid wValid r redValid (fun t => (hvalAndWord t).2) hredValid hphaseValid
        have hstrTrue : MpiProtocolKernel.valid_named_key_structure (names r) = ok true := by
          obtain ⟨⟨b, hb, hbu⟩, _⟩ := hvalAndWord r
          cases b with
          | true => exact hb
          | false => simp only [Bool.false_eq_true, ↓reduceIte] at hbu; rw [hvrTrue] at hbu; cases hbu
        have hchkOk : checkName (keys r) = .ok () := by
          obtain ⟨okN, hokN, _, hokT⟩ := hexLink_final (keys r) (names r) (hkeys r) true
          exact (hokT (ok_inj (hokN.symm.trans hstrTrue))).1
        refine ⟨hchkOk, fun lenSlice hlenSlice minLen maxLen hminLen hmaxLen => ?_⟩
        obtain ⟨lenEq, hlenVeq, hlenBranch⟩ :=
          hvalidBranch lenSlice hlenSlice minLen maxLen hminLen hmaxLen
        refine ⟨lenEq, hlenVeq, ?_⟩
        cases lenEq with
        | false =>
          simp only [Bool.not_false, ↓reduceIte] at hlenBranch ⊢
          exact ⟨.nameLengthMismatch, rfl, hlenBranch, by
            rw [mpiRead_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]⟩
        | true =>
          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hlenBranch ⊢
          obtain ⟨hsameLen, lim, hlim, hlimBranch⟩ := hlenBranch
          refine ⟨hsameLen, lim, hlim, ?_⟩
          cases lim with
          | Err _ =>
            exact ⟨.nameSizeLimit, rfl, hlimBranch, by
              rw [mpiRead_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]⟩
          | Ok _ =>
            obtain ⟨_, chunkCount, hcc, _, hchunkStep, hchunkAll⟩ := hlimBranch
            refine ⟨chunkCount, hcc, ?_, ?_⟩
            · intro c hc hprev
              obtain ⟨start, stop, hbounds, _, _, _, hcb⟩ := hchunkStep c hc hprev
              refine ⟨start, stop, hbounds, fun chunk hchunk minBuf maxBuf hminB hmaxB => ?_⟩
              obtain ⟨eq, heq, hiff, hfail⟩ := hcb chunk hchunk minBuf maxBuf hminB hmaxB
              refine ⟨eq, heq, hiff, fun hf => ⟨.nameBytesMismatch, rfl, hfail hf, ?_⟩⟩
              rw [mpiRead_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]
            · intro hallChunks
              refine ⟨hchunkAll hallChunks, fun opts calls colStaging targetPath readPrep infoOk => ?_⟩
              apply controlsStage_of_agreeControls' sem ranks hranks opts r (fun e _ => ⟨.prepError e, rfl⟩)
              intro _
              refine ⟨(hprepCont true calls).2, ?_⟩
              apply collectionPrepStage_of_prepareMembers sem ranks hranks (count r) true calls colStaging r
                (fun idx _ => ⟨.incompatible idx, rfl⟩)
                (fun e _ => ⟨.prepError e, rfl⟩)
                (fun _ e _ _ => ⟨.prepError e, rfl⟩)
              intro _dims _ _
              apply stagingStage_of_agreeLocal' sem targetPath r (fun e _ => ⟨.prepError e, rfl⟩)
              intro _
              apply preparedStage_of_agreePrepared' sem readPrep r (fun e _ => ⟨.prepError e, rfl⟩)
              intro _
              apply infoStage_of_phase' sem infoOk r (fun e _ => ⟨.infoError e, rfl⟩)
              intro _
              cases hopen : nativeOpen (mpiFlags .read) (⟨[], false⟩ : MpiFile α) s.opens before with
              | mk mfile succ =>
                cases mfile with
                | none =>
                  exact ⟨.openFailed, rfl, by
                    rw [mpiRead_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen]⟩
                | some file =>
                  cases succ with
                  | false =>
                    exact ⟨.openFailed, rfl, by
                      rw [mpiRead_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen]⟩
                  | true =>
                    intro handlerOk
                    cases handlerOk with
                    | false => exact ⟨.handlerFailed, rfl⟩
                    | true =>
                      simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
                      apply mpiScanStage_holds sem r _ (fun se => ⟨.scanFailed se, rfl⟩)
                      intro scanned _tail _size RN inst rn recCount hrc hmatch
                      have hfindSpec : MpiProtocolKernel.find_record_by_name inst rn recCount ⦃ res =>
                          match res with
                          | none => ∀ rec ∈ scanned, rec.fields.name ≠ (keys r).toUTF8.data.toList
                          | some idx => ∃ hlt : idx.val < scanned.length,
                              (scanned[idx.val]'hlt).fields.name = (keys r).toUTF8.data.toList ⦄ := by
                        unfold MpiProtocolKernel.find_record_by_name MpiProtocolKernel.find_record_by_name_loop
                        apply loop.spec_decr_nat (fun i : Std.Usize => recCount.val - i.val)
                          (fun i => ∃ hi : i.val ≤ scanned.length,
                            ∀ j (hj : j < i.val), (scanned[j]'(by omega)).fields.name ≠ (keys r).toUTF8.data.toList)
                        · intro i ⟨hi, hprev⟩
                          unfold MpiProtocolKernel.find_record_by_name_loop.body
                          by_cases hlt : i.val < scanned.length
                          · have hlt' : i < recCount := by scalar_tac
                            rw [ite_eq_left hlt']
                            rw [hmatch i hlt, bind_ok]
                            by_cases heq : (scanned[i.val]'hlt).fields.name = (keys r).toUTF8.data.toList
                            · simp only [beq_iff_eq.mpr heq, ↓reduceIte, WP.spec_ok]
                              exact ⟨hlt, heq⟩
                            · simp only [beq_eq_false_iff_ne.mpr heq, Bool.false_eq_true, ↓reduceIte]
                              apply WP.spec_bind (add_one_val_spec i (by
                                have := usize_val_le_max recCount; omega))
                              intro i1 hi1
                              rw [WP.spec_ok]
                              refine ⟨⟨by omega, fun j hj => ?_⟩, by omega⟩
                              by_cases hji : j < i.val
                              · exact hprev j hji
                              · have hjeq : j = i.val := by omega
                                subst hjeq; exact heq
                          · have hlt' : ¬ i < recCount := by scalar_tac
                            rw [ite_eq_right hlt', WP.spec_ok]
                            intro rec hrec
                            obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hrec
                            exact hprev j (by omega)
                        · exact ⟨Nat.zero_le _, fun _ hj => (Nat.not_lt_zero _ hj).elim⟩
                      obtain ⟨foundIdx, hfoundIdx, hfoundPost⟩ := wp_spec_to_exists hfindSpec
                      refine ⟨foundIdx, hfoundIdx, ?_⟩
                      cases foundIdx with
                      | none =>
                        intro inject reduced _ _
                        refine ⟨.notFound, rfl, hfoundPost, fun hnf => ?_⟩
                        rw [mpiRead_run]
                        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen, hnf]
                      | some idx =>
                        obtain ⟨hlt, hnameEq⟩ := hfoundPost
                        refine ⟨hlt, hnameEq, fun recTyp expTyp recWidth expWidth
                          recGlobal recExtra expGlobal expExtra hrt hrw hrg hre _ _ _ hextra => ?_⟩
                        refine ⟨_, named_record_metadata_matches_spec recTyp recWidth recGlobal recExtra
                          expTyp expWidth expGlobal expExtra, ?_⟩
                        by_cases hmatchMeta : recTyp.val = expTyp.val ∧ recWidth.val = expWidth.val ∧
                            vals recGlobal = vals expGlobal ∧ vals recExtra = vals expExtra
                        · simp only [hmatchMeta, decide_true, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
                          refine ⟨hrt.symm.trans hmatchMeta.1, hrw.symm.trans hmatchMeta.2.1,
                            hrg.symm.trans hmatchMeta.2.2.1, hre.symm.trans (hmatchMeta.2.2.2.trans hextra),
                            fun _ _ val hfv => ?_⟩
                          intro inject reduced
                          dsimp only
                          intro _
                          generalize (if reduced = 0 then none else some (inject r && decide (r = 0))) = cleanup
                          cases ht : s.transfer with
                          | error e =>
                            refine ⟨.primary e, false, rfl, rfl, ?_⟩
                            rw [mpiRead_run]
                            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk,
                              hopen, hfv, Steps.finish, ht]; rfl
                          | ok _ =>
                            cases cleanup with
                            | some owner =>
                              refine ⟨.cleanup owner, false, rfl, rfl, ?_⟩
                              rw [mpiRead_run]
                              simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk,
                                hopen, hfv, Steps.finish, ht, mpiCleanupProjection]; rfl
                            | none =>
                              refine ⟨.published val, true, rfl, rfl, ?_⟩
                              rw [mpiRead_run]
                              simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk,
                                hopen, hfv, Steps.finish, ht, mpiCleanupProjection]; rfl
                        · simp only [hmatchMeta, decide_false, Bool.not_false, ↓reduceIte]
                          refine ⟨.metadataMismatch, rfl, fun val hfv => ?_⟩
                          rw [mpiRead_run]
                          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk,
                            hopen, hfv, Steps.finish]; rfl

/-! ## 7. `NamedCollections.hdf5Write` (`collections.rs::hdf5_named_write`) -/

/-- Exact runtime outcome of `collections.rs::hdf5_named_write` (`hdf5_io.rs::write_named_impl`
+ `check_named_absent` + `write_hdf5_inner`), preserving:
- `CollectionIoError::Incompatible { index }` from `prepare_metadata` (`preflight = false`,
  HDF5 `agree_local`),
- staged `CheckAbsentOutcome` on `append = true` with first scope close BEFORE presence MIN/MAX,
- independent second open (`open2Works`, `open2Mixed`) AFTER `write_hdf5_inner`'s preflight! -/
inductive Hdf5WriteOutcome where
  | incompatible (index : ℕ)
  | headerMismatch
  | empty
  | invalidName
  | nameLengthMismatch
  | nameSizeLimit
  | nameBytesMismatch
  | controlsError (err : PreAgreementError)
  | prepError (err : PreAgreementError)
  | linkAllocFailed
  | absentCheckFailed (out : CheckAbsentOutcome)
  | writePreflightFailed (err : PreAgreementError)
  | openPreconditionFailed
  | nativeOpenError (operation : String) (code : ℤ)
  | failStop
  | primary (err : Failure)
  | cleanup (err : Failure)
  | committed
  deriving DecidableEq

/-- **`NamedCollections.hdf5Write`** (`collections.rs::hdf5_named_write`), staged in exact
Rust execution order under `MpiSemantics` on `domain = all`:
1. `header` (`prepare_final`), `agree_name` (`agreeName_final`), `validate_controls`,
   full nonempty `prepare` (`CollectionPrepStage` with `preflight = false`, HDF5 `agree_local`,
   member MIN/index -> `.incompatible idx`, `descriptor_agreement`, `agree_decomposition`,
   `stage_collection` `StagingStage`);
2. `named_link_component` (`hexLink_final`: `valid_named_key_structure` + `reserve_cap_agreed` +
   `Hdf5ControlKernel.push_hex_link`);
3. On `append = true`: composes the full `checkAbsent_final` (`CheckAbsentOutcome`, including
   path error, missing-file `H5Fopen -1`, group/query error, **first scope close BEFORE presence
   MIN/MAX**, `classify_named_link_absence` -> `.mixedPresence` / `.duplicateName` / `.ok`);
4. `write_hdf5_inner` write preflight (`descriptor_path` + `prepare_write` via `agree_local`);
5. **Independent second open** (`open2Works`, `open2Mixed`, `open2PreOk`, `open2FaplCloseOk` —
   NOT derived from the first open in `check_named_absent`!), followed by `writeDataset`,
   second scope `finish_hdf5` close (`close2Ok` -> `.failStop`), and `post_marker_cleanup`. -/
theorem hdf5Write_final {α : Type} {N M : ℕ} (sem : MpiSemantics k) (ranks : Std.U64)
    (hranks : ranks.val = k) (op : Fin k → Std.U64) (count : Fin k → Std.Usize)
    (names : Fin k → Slice Std.U8) (keys : Fin k → String)
    (hkeys : ∀ s, toBytes (names s) = (keys s).toUTF8.data.toList)
    (append : Bool) (value : α) (s : Steps) (before : Option (Hdf5File α)) (r : Fin k) :
    ∃ fixed : Fin k → Array Std.U64 5#usize,
      (∀ t, MpiProtocolKernel.collection_fixed_header (op t) (count t) = ok (fixed t)) ∧
      ∀ minHdr maxHdr : Slice Std.U64,
        wireU64 minHdr = sem.allreduceMin (fun t => wireU64 (fixed t).to_slice) r →
        wireU64 maxHdr = sem.allreduceMax (fun t => wireU64 (fixed t).to_slice) r →
        ∃ hdrEq, MpiProtocolKernel.values_equal_u64 minHdr maxHdr = ok hdrEq ∧
          if !hdrEq then
            ∃ out : Hdf5WriteOutcome, out = .headerMismatch ∧
              (hdf5Write (count r).val append (keys r) value { s with headerOk := false }).run before =
                (.error (.io .collectiveDescriptorMismatch), before)
          else
            (∀ t, (op t).val = (op r).val ∧ (count t).val = (count r).val) ∧
            ∃ isEmpty, MpiProtocolKernel.collection_is_empty (count r) = ok isEmpty ∧
              if isEmpty then
                (count r).val = 0 ∧
                ∃ out : Hdf5WriteOutcome, out = .empty ∧
                  (hdf5Write (count r).val append (keys r) value { s with headerOk := true }).run before =
                    (.error .empty, before)
              else
                ∃ hpos : 0 < (count r).val,
                  haveI : NeZero (count r).val := ⟨Nat.ne_of_gt hpos⟩
                  ∃ (valid : Fin k → Bool) (wValid : Fin k → Std.I32),
                    (∀ t,
                      (∃ b, MpiProtocolKernel.valid_named_key_structure (names t) = ok b ∧
                        if b then MpiProtocolKernel.valid_utf8 (names t) = ok (valid t)
                        else valid t = false) ∧
                      MpiProtocolKernel.phase_word (valid t) = ok (wValid t)) ∧
                    ∀ redValid : Std.I32,
                      [redValid.val] = sem.allreduceMin (fun t => [(wValid t).val]) r →
                      ∃ allValid, MpiProtocolKernel.phase_passed redValid = ok allValid ∧
                        if !allValid then
                          ∃ out : Hdf5WriteOutcome, out = .invalidName ∧
                            Agreement.agreeName (fun t => toBytes (names t)) r = .error .invalidName ∧
                            (valid r = false →
                              (hdf5Write (count r).val append (keys r) value
                                { s with headerOk := true }).run before =
                                (.error .invalidName, before))
                        else
                          checkName (keys r) = .ok () ∧
                          ∀ lenSlice : Fin k → Slice Std.U64,
                            (∀ t, wireU64 (lenSlice t) = [((names t).length : ℤ)]) →
                            ∀ minLen maxLen : Slice Std.U64,
                              wireU64 minLen = sem.allreduceMin (fun t => wireU64 (lenSlice t)) r →
                              wireU64 maxLen = sem.allreduceMax (fun t => wireU64 (lenSlice t)) r →
                              ∃ lenEq, MpiProtocolKernel.values_equal_u64 minLen maxLen = ok lenEq ∧
                                if !lenEq then
                                  ∃ out : Hdf5WriteOutcome, out = .nameLengthMismatch ∧
                                    Agreement.agreeName (fun t => toBytes (names t)) r =
                                      .error (.io .collectiveDescriptorMismatch) ∧
                                    (hdf5Write (count r).val append (keys r) value
                                      { s with headerOk := true, prepared := .error .collectiveDescriptorMismatch }).run before =
                                      (.error (.io .collectiveDescriptorMismatch), before)
                                else
                                  (∀ t, (names t).length = (names r).length) ∧
                                  ∃ lim, MpiProtocolKernel.allgather_total (names r).len ranks = ok lim ∧
                                    match lim with
                                    | .Err _ =>
                                        ∃ out : Hdf5WriteOutcome, out = .nameSizeLimit ∧
                                          Agreement.agreeName (fun t => toBytes (names t)) r =
                                            .error (.io .sizeLimit) ∧
                                          (hdf5Write (count r).val append (keys r) value
                                            { s with headerOk := true, prepared := .error .sizeLimit }).run before =
                                            (.error (.io .sizeLimit), before)
                                    | .Ok _ =>
                                        ∃ chunkCount,
                                          MpiProtocolKernel.agreement_chunk_count (names r).len =
                                            ok chunkCount ∧
                                          (∀ c : Std.Usize, c.val < chunkCount.val →
                                            (∀ j < c.val,
                                              chunkAgrees (fun t => toBytes (names t)) (names r).length j) →
                                            ∃ start stop,
                                              MpiProtocolKernel.agreement_chunk_bounds (names r).len c =
                                                ok (start, stop) ∧
                                              ∀ chunk : Fin k → Slice Std.U8,
                                                (∀ t, toBytes (chunk t) =
                                                  ((toBytes (names t)).drop start.val).take (stop.val - start.val)) →
                                                ∀ minBuf maxBuf : Slice Std.U8,
                                                  wireU8 minBuf = sem.allreduceMin (fun t => wireU8 (chunk t)) r →
                                                  wireU8 maxBuf = sem.allreduceMax (fun t => wireU8 (chunk t)) r →
                                                  ∃ eq, MpiProtocolKernel.bytes_equal_u8 minBuf maxBuf = ok eq ∧
                                                    (eq = true ↔
                                                      chunkAgrees (fun t => toBytes (names t)) (names r).length c.val) ∧
                                                    (eq = false →
                                                      ∃ out : Hdf5WriteOutcome, out = .nameBytesMismatch ∧
                                                        Agreement.agreeName (fun t => toBytes (names t)) r =
                                                          .error (.io .collectivePrecondition) ∧
                                                        (hdf5Write (count r).val append (keys r) value
                                                          { s with headerOk := true, prepared := .error .collectivePrecondition }).run before =
                                                          (.error (.io .collectivePrecondition), before))) ∧
                                          ((∀ c < chunkCount.val,
                                              chunkAgrees (fun t => toBytes (names t)) (names r).length c) →
                                            Agreement.agreeName (fun t => toBytes (names t)) r = .ok () ∧
                                            ∀ (controlsRes : Except PreAgreementError Unit)
                                              (calls : Fin k → Collections.Call N M (count r).val)
                                              (colStaging : Fin k → Option PreAgreementError),
                                              match controlsRes with
                                              | .error e =>
                                                  ∃ out : Hdf5WriteOutcome, out = .controlsError e
                                              | .ok () =>
                                                  Collections.prepare false calls r =
                                                    Collections.prepareMembers false calls r ∧
                                                  CollectionPrepStage sem ranks (count r) false calls
                                                    colStaging r
                                                    (fun idx => ∃ out : Hdf5WriteOutcome,
                                                      out = .incompatible idx)
                                                    (fun e => ∃ out : Hdf5WriteOutcome, out = .prepError e)
                                                    (fun _dims =>
                                                      ∀ (linkAllocOk : Bool),
                                                        if !linkAllocOk then
                                                          ∃ out : Hdf5WriteOutcome, out = .linkAllocFailed
                                                        else
                                                          ∀ outBuf : alloc.vec.Vec Std.U8, outBuf.length = 0 →
                                                            ∃ out', Hdf5ControlKernel.push_hex_link (names r) outBuf = ok out' ∧
                                                              vecBytes out' = hexLink (keys r) ∧
                                                              (∀ b ∈ vecBytes out', b ≠ 0) ∧
                                                              let afterAbsence (app : Bool) (st : Option (Hdf5File α))
                                                                  (_hchkOk : (checkAbsent app (keys r) s.opens).run before = (.ok (), st)) : Prop :=
                                                                ∀ (writePreflight : Fin k → Option PreAgreementError),
                                                                  StagingStage sem writePreflight r
                                                                    (fun e => ∃ out : Hdf5WriteOutcome,
                                                                      out = .writePreflightFailed e)
                                                                    -- Independent second open (`open2Works` separate from `s.opens`)
                                                                    (∀ (open2Works open2Mixed : Bool)
                                                                      (open2PreOk open2FaplCloseOk : Fin k → Bool),
                                                                      if ¬ (∀ t, open2PreOk t = true) then
                                                                        ∃ out : Hdf5WriteOutcome, out = .openPreconditionFailed
                                                                      else if open2Mixed ∨ ¬ (∀ t, open2FaplCloseOk t = true) then
                                                                        ∃ out : Hdf5WriteOutcome, out = .failStop
                                                                      else
                                                                        match nativeOpen
                                                                            (if app then mpiFlags .update else hdf5CreateFlags)
                                                                            ([] : Hdf5File α) open2Works st with
                                                                        | (some file2, true) =>
                                                                            ∀ (close2Ok : Fin k → Bool),
                                                                              if ¬ (∀ t, close2Ok t = true) then
                                                                                ∃ out : Hdf5WriteOutcome, out = .failStop
                                                                              else
                                                                                ∃ out : Hdf5WriteOutcome,
                                                                                  (match s.transfer, s.cleanup with
                                                                                   | .error e, _ => out = .primary e
                                                                                   | .ok (), .error ce => out = .cleanup ce
                                                                                   | .ok (), .ok () => out = .committed) ∧
                                                                                  (open2Works = s.opens →
                                                                                    (hdf5Write (count r).val app (keys r) value
                                                                                      { s with headerOk := true, prepared := .ok () }).run before =
                                                                                      (s.finish,
                                                                                        some (writeDataset file2 (keys r) value
                                                                                          (if s.transfer.isOk then .committed else s.image))))
                                                                        | (file2, _) =>
                                                                            ∀ commCloseOk : Fin k → Bool,
                                                                              if ¬ (∀ t, commCloseOk t = true) then
                                                                                ∃ out : Hdf5WriteOutcome, out = .failStop
                                                                              else
                                                                              ∀ code : ℤ, ∃ out : Hdf5WriteOutcome,
                                                                                out = .nativeOpenError (if app then "H5Fopen" else "H5Fcreate") code ∧
                                                                              (open2Works = s.opens →
                                                                                (hdf5Write (count r).val app (keys r) value
                                                                                  { s with headerOk := true, prepared := .ok () }).run before =
                                                                                  (.error (.io .collectivePrecondition), file2)))
                                                              if append then
                                                                -- Full staged `check_named_absent` (with first scope close BEFORE presence MIN/MAX)
                                                                ∀ (absPathOk : Fin k → Bool),
                                                                  ∃ wPath : Fin k → Std.I32,
                                                                    (∀ t, MpiProtocolKernel.phase_word (absPathOk t) = ok (wPath t)) ∧
                                                                    ∀ redPath : Std.I32,
                                                                      [redPath.val] = sem.allreduceMin (fun t => [(wPath t).val]) r →
                                                                      ∃ allPath, MpiProtocolKernel.phase_passed redPath = ok allPath ∧
                                                                        (allPath = false →
                                                                          ∃ out : Hdf5WriteOutcome,
                                                                            out = .absentCheckFailed (.pathError (!absPathOk r))) ∧
                                                                        (allPath = true →
                                                                          ∀ (open1Mixed : Bool) (pre1Ok fapl1CloseOk : Fin k → Bool),
                                                                            if ¬ (∀ t, pre1Ok t = true) then
                                                                              ∃ out : Hdf5WriteOutcome,
                                                                                out = .absentCheckFailed .openPreconditionFailed
                                                                            else if open1Mixed ∨ ¬ (∀ t, fapl1CloseOk t = true) then
                                                                              ∃ out : Hdf5WriteOutcome,
                                                                                out = .absentCheckFailed .failStop
                                                                            else
                                                                              match nativeOpen (mpiFlags .update)
                                                                                  ([] : Hdf5File α) s.opens before with
                                                                              | (some file1, true) =>
                                                                                  ∀ (grp1Ok : Fin k → Bool),
                                                                                    if (∃ s1 t1, grp1Ok s1 ≠ grp1Ok t1) then
                                                                                      ∃ out : Hdf5WriteOutcome,
                                                                                        out = .absentCheckFailed .failStop
                                                                                    else if (∀ t, grp1Ok t = false) then
                                                                                      ∀ scopeCloseOk : Fin k → Bool,
                                                                                        ∃ out : Hdf5WriteOutcome,
                                                                                          out = .absentCheckFailed
                                                                                            (if (∀ t, scopeCloseOk t = true) then .groupOpenFailed
                                                                                              else .failStop)
                                                                                    else
                                                                                      ∀ (q1Ok : Fin k → Bool),
                                                                                        ∃ wQ1 : Fin k → Std.I32,
                                                                                          (∀ t, MpiProtocolKernel.phase_word (q1Ok t) = ok (wQ1 t)) ∧
                                                                                          ∀ redQ1 : Std.I32,
                                                                                            [redQ1.val] = sem.allreduceMin (fun t => [(wQ1 t).val]) r →
                                                                                            ∃ allQ1, MpiProtocolKernel.phase_passed redQ1 = ok allQ1 ∧
                                                                                              (allQ1 = false →
                                                                                                ∀ scopeCloseOk : Fin k → Bool,
                                                                                                  ∃ out : Hdf5WriteOutcome,
                                                                                                    out = .absentCheckFailed
                                                                                                      (if (∀ t, scopeCloseOk t = true) then .linkQueryFailed
                                                                                                        else .failStop)) ∧
                                                                                              (allQ1 = true →
                                                                                                -- First scope closes BEFORE presence MIN/MAX
                                                                                                ∀ (scope1CloseOk : Fin k → Bool),
                                                                                                  if ¬ (∀ t, scope1CloseOk t = true) then
                                                                                                    ∃ out : Hdf5WriteOutcome,
                                                                                                      out = .absentCheckFailed .failStop
                                                                                                  else
                                                                                                    ∀ existsFlag : Fin k → Bool,
                                                                                                      ∀ minEx maxEx : ℤ,
                                                                                                        [minEx] = sem.allreduceMin
                                                                                                          (fun t => [if existsFlag t then (1 : ℤ) else 0]) r →
                                                                                                        [maxEx] = sem.allreduceMax
                                                                                                          (fun t => [if existsFlag t then (1 : ℤ) else 0]) r →
                                                                                                        ∃ cls,
                                                                                                          Hdf5ControlKernel.classify_named_link_absence
                                                                                                            (decide (minEx = 1))
                                                                                                            (decide (maxEx = 1 ∧ minEx = 0)) = ok cls ∧
                                                                                                          match cls with
                                                                                                          | .Mixed =>
                                                                                                              ∃ out : Hdf5WriteOutcome,
                                                                                                                out = .absentCheckFailed .mixedPresence ∧
                                                                                                                ∃ s1 t1, existsFlag s1 ≠ existsFlag t1
                                                                                                          | .Duplicate =>
                                                                                                              ∃ out : Hdf5WriteOutcome,
                                                                                                                out = .absentCheckFailed .duplicateName ∧
                                                                                                                ((∀ t, existsFlag t =
                                                                                                                    file1.any (fun d => d.link == hexLink (keys r))) →
                                                                                                                  (hdf5Write (count r).val true (keys r) value
                                                                                                                    { s with headerOk := true, prepared := .ok () }).run before =
                                                                                                                    (.error .duplicateName, some file1))
                                                                                                          | .Absent =>
                                                                                                              (∀ t, existsFlag t =
                                                                                                                  file1.any (fun d => d.link == hexLink (keys r))) →
                                                                                                              ∃ hok1 : (checkAbsent true (keys r) s.opens).run before =
                                                                                                                  (.ok (), some file1),
                                                                                                                afterAbsence true (some file1) hok1)
                                                                              | (file1, _) =>
                                                                                  ∀ commCloseOk : Fin k → Bool,
                                                                                    if ¬ (∀ t, commCloseOk t = true) then
                                                                                      ∃ out : Hdf5WriteOutcome, out = .absentCheckFailed .failStop
                                                                                    else
                                                                                    ∀ code : ℤ, ∃ out : Hdf5WriteOutcome,
                                                                                      out = .absentCheckFailed (.nativeError "H5Fopen" code) ∧
                                                                                    (hdf5Write (count r).val true (keys r) value
                                                                                      { s with headerOk := true, prepared := .ok () }).run before =
                                                                                      (.error (.io .collectivePrecondition), file1))
                                                              else
                                                                afterAbsence false before rfl)) := by
  obtain ⟨fixed, hfix, hprep⟩ := prepare_final (N := N) (M := M) sem op count r
  refine ⟨fixed, hfix, fun minHdr maxHdr hminHdr hmaxHdr => ?_⟩
  obtain ⟨hdrEq, hveq, hhdr⟩ := hprep minHdr maxHdr hminHdr hmaxHdr
  refine ⟨hdrEq, hveq, ?_⟩
  cases hdrEq with
  | false =>
    simp only [Bool.not_false, ↓reduceIte]
    exact ⟨.headerMismatch, rfl, by rw [hdf5Write_run]; rfl⟩
  | true =>
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hhdr ⊢
    obtain ⟨hsameHdr, isEmpty, hempty, hrest⟩ := hhdr
    refine ⟨hsameHdr, isEmpty, hempty, ?_⟩
    cases isEmpty with
    | true =>
      simp only [↓reduceIte] at hrest ⊢
      exact ⟨hrest.1, .empty, rfl, by rw [hdf5Write_run]; simp [hrest.1]⟩
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte] at hrest ⊢
      obtain ⟨hpos, _, hprepCont⟩ := hrest
      have hne0 : (count r).val ≠ 0 := Nat.ne_of_gt hpos
      haveI : NeZero (count r).val := ⟨hne0⟩
      refine ⟨hpos, ?_⟩
      obtain ⟨valid, wValid, hvalAndWord, hagreeCont⟩ := agreeName_final sem ranks hranks names r
      refine ⟨valid, wValid, hvalAndWord, fun redValid hredValid => ?_⟩
      obtain ⟨allValid, hphaseValid, hvalidBranch⟩ := hagreeCont redValid hredValid
      refine ⟨allValid, hphaseValid, ?_⟩
      cases allValid with
      | false =>
        simp only [Bool.not_false, ↓reduceIte] at hvalidBranch ⊢
        refine ⟨.invalidName, rfl, hvalidBranch, fun hvr => ?_⟩
        have hvn : IoSession.NamedScan.validName (keys r).toUTF8.data.toList = false := by
          rw [← hvr]; exact validName_of_key_check (names r) (keys r) (valid r) (hkeys r) (hvalAndWord r).1
        rw [hdf5Write_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, checkName, hvn]
      | true =>
        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hvalidBranch ⊢
        have hvrTrue : valid r = true :=
          valid_of_phase_true sem valid wValid r redValid (fun t => (hvalAndWord t).2) hredValid hphaseValid
        have hstrTrue : MpiProtocolKernel.valid_named_key_structure (names r) = ok true := by
          obtain ⟨⟨b, hb, hbu⟩, _⟩ := hvalAndWord r
          cases b with
          | true => exact hb
          | false => simp only [Bool.false_eq_true, ↓reduceIte] at hbu; rw [hvrTrue] at hbu; cases hbu
        have hchkOk : checkName (keys r) = .ok () := by
          obtain ⟨okN, hokN, _, hokT⟩ := hexLink_final (keys r) (names r) (hkeys r) true
          exact (hokT (ok_inj (hokN.symm.trans hstrTrue))).1
        refine ⟨hchkOk, fun lenSlice hlenSlice minLen maxLen hminLen hmaxLen => ?_⟩
        obtain ⟨lenEq, hlenVeq, hlenBranch⟩ :=
          hvalidBranch lenSlice hlenSlice minLen maxLen hminLen hmaxLen
        refine ⟨lenEq, hlenVeq, ?_⟩
        cases lenEq with
        | false =>
          simp only [Bool.not_false, ↓reduceIte] at hlenBranch ⊢
          exact ⟨.nameLengthMismatch, rfl, hlenBranch, by
            rw [hdf5Write_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]⟩
        | true =>
          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hlenBranch ⊢
          obtain ⟨hsameLen, lim, hlim, hlimBranch⟩ := hlenBranch
          refine ⟨hsameLen, lim, hlim, ?_⟩
          cases lim with
          | Err _ =>
            exact ⟨.nameSizeLimit, rfl, hlimBranch, by
              rw [hdf5Write_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]⟩
          | Ok _ =>
            obtain ⟨_, chunkCount, hcc, _, hchunkStep, hchunkAll⟩ := hlimBranch
            refine ⟨chunkCount, hcc, ?_, ?_⟩
            · intro c hc hprev
              obtain ⟨start, stop, hbounds, _, _, _, hcb⟩ := hchunkStep c hc hprev
              refine ⟨start, stop, hbounds, fun chunk hchunk minBuf maxBuf hminB hmaxB => ?_⟩
              obtain ⟨eq, heq, hiff, hfail⟩ := hcb chunk hchunk minBuf maxBuf hminB hmaxB
              refine ⟨eq, heq, hiff, fun hf => ⟨.nameBytesMismatch, rfl, hfail hf, ?_⟩⟩
              rw [hdf5Write_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]
            · intro hallChunks
              refine ⟨hchunkAll hallChunks, fun controlsRes calls colStaging => ?_⟩
              cases controlsRes with
              | error e => exact ⟨.controlsError e, rfl⟩
              | ok _ =>
                refine ⟨(hprepCont false calls).2, ?_⟩
                apply collectionPrepStage_of_prepareMembers sem ranks hranks (count r) false calls colStaging r
                  (fun idx _ => ⟨.incompatible idx, rfl⟩)
                  (fun e _ => ⟨.prepError e, rfl⟩)
                  (fun _ e _ _ => ⟨.prepError e, rfl⟩)
                intro _dims _ _ linkAllocOk
                cases linkAllocOk with
                | false => exact ⟨.linkAllocFailed, rfl⟩
                | true =>
                  simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
                  intro outBuf houtBuf
                  obtain ⟨okN, hokN, _, hokT⟩ := hexLink_final (keys r) (names r) (hkeys r) true
                  obtain ⟨_, _, _, _, hpushAll⟩ := hokT (ok_inj (hokN.symm.trans hstrTrue))
                  obtain ⟨out', hpush, _, _, hvec, hnz⟩ := hpushAll rfl outBuf houtBuf
                  refine ⟨out', hpush, hvec, fun b hb h0 => hnz (h0 ▸ hb), ?_⟩
                  have hafterAbs : ∀ (app : Bool) (st : Option (Hdf5File α))
                      (hchkAbs : (checkAbsent app (keys r) s.opens).run before = (.ok (), st))
                      (writePreflight : Fin k → Option PreAgreementError),
                      StagingStage sem writePreflight r
                        (fun e => ∃ out : Hdf5WriteOutcome, out = .writePreflightFailed e)
                        (∀ (open2Works open2Mixed : Bool)
                          (open2PreOk open2FaplCloseOk : Fin k → Bool),
                          if ¬ (∀ t, open2PreOk t = true) then
                            ∃ out : Hdf5WriteOutcome, out = .openPreconditionFailed
                          else if open2Mixed ∨ ¬ (∀ t, open2FaplCloseOk t = true) then
                            ∃ out : Hdf5WriteOutcome, out = .failStop
                          else
                            match nativeOpen
                                (if app then mpiFlags .update else hdf5CreateFlags)
                                ([] : Hdf5File α) open2Works st with
                            | (some file2, true) =>
                                ∀ (close2Ok : Fin k → Bool),
                                  if ¬ (∀ t, close2Ok t = true) then
                                    ∃ out : Hdf5WriteOutcome, out = .failStop
                                  else
                                    ∃ out : Hdf5WriteOutcome,
                                      (match s.transfer, s.cleanup with
                                       | .error e, _ => out = .primary e
                                       | .ok (), .error ce => out = .cleanup ce
                                       | .ok (), .ok () => out = .committed) ∧
                                      (open2Works = s.opens →
                                        (hdf5Write (count r).val app (keys r) value
                                          { s with headerOk := true, prepared := .ok () }).run before =
                                          (s.finish,
                                            some (writeDataset file2 (keys r) value
                                              (if s.transfer.isOk then .committed else s.image))))
                            | (file2, _) =>
                                ∀ commCloseOk : Fin k → Bool,
                                  if ¬ (∀ t, commCloseOk t = true) then
                                    ∃ out : Hdf5WriteOutcome, out = .failStop
                                  else
                                  ∀ code : ℤ, ∃ out : Hdf5WriteOutcome,
                                    out = .nativeOpenError (if app then "H5Fopen" else "H5Fcreate") code ∧
                                  (open2Works = s.opens →
                                    (hdf5Write (count r).val app (keys r) value
                                      { s with headerOk := true, prepared := .ok () }).run before =
                                      (.error (.io .collectivePrecondition), file2))) := by
                    intro app st hchkAbs writePreflight
                    apply stagingStage_of_agreeLocal' sem writePreflight r
                      (fun e _ => ⟨.writePreflightFailed e, rfl⟩)
                    intro _ open2Works open2Mixed open2PreOk open2FaplCloseOk
                    by_cases hp2 : ¬ (∀ t, open2PreOk t = true)
                    · rw [ite_eq_left hp2]; exact ⟨.openPreconditionFailed, rfl⟩
                    rw [ite_eq_right hp2]
                    by_cases hs2 : open2Mixed = true ∨ ¬ (∀ t, open2FaplCloseOk t = true)
                    · rw [ite_eq_left hs2]; exact ⟨.failStop, rfl⟩
                    rw [ite_eq_right hs2]
                    cases hop2 : nativeOpen
                        (if app then mpiFlags .update else hdf5CreateFlags)
                        ([] : Hdf5File α) open2Works st with
                    | mk mf2 succ2 =>
                      cases mf2 with
                      | none =>
                        intro commCloseOk
                        by_cases hc : ¬ (∀ t, commCloseOk t = true)
                        · rw [ite_eq_left hc]; exact ⟨.failStop, rfl⟩
                        rw [ite_eq_right hc]
                        intro code
                        refine ⟨.nativeOpenError (if app then "H5Fopen" else "H5Fcreate") code, rfl, fun heq => ?_⟩
                        subst heq
                        rw [hdf5Write_run]
                        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hchkAbs, hop2]
                      | some file2 =>
                        cases succ2 with
                        | false =>
                          intro commCloseOk
                          by_cases hc : ¬ (∀ t, commCloseOk t = true)
                          · rw [ite_eq_left hc]; exact ⟨.failStop, rfl⟩
                          rw [ite_eq_right hc]
                          intro code
                          refine ⟨.nativeOpenError (if app then "H5Fopen" else "H5Fcreate") code, rfl, fun heq => ?_⟩
                          subst heq
                          rw [hdf5Write_run]
                          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hchkAbs, hop2]
                        | true =>
                          intro close2Ok
                          by_cases hc2 : ¬ (∀ t, close2Ok t = true)
                          · rw [ite_eq_left hc2]; exact ⟨.failStop, rfl⟩
                          rw [ite_eq_right hc2]
                          have hmod : open2Works = s.opens →
                              (hdf5Write (count r).val app (keys r) value
                                { s with headerOk := true, prepared := .ok () }).run before =
                                (s.finish, some (writeDataset file2 (keys r) value
                                  (if s.transfer.isOk then .committed else s.image))) := by
                            intro heq; subst heq
                            rw [hdf5Write_run]
                            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hchkAbs, hop2]; rfl
                          cases ht : s.transfer with
                          | error e => exact ⟨.primary e, rfl, by simpa [ht] using hmod⟩
                          | ok _ =>
                            cases hc : s.cleanup with
                            | error ce => exact ⟨.cleanup ce, rfl, by simpa [ht, hc] using hmod⟩
                            | ok _ => exact ⟨.committed, rfl, by simpa [ht, hc] using hmod⟩
                  cases append with
                  | false =>
                    simp only [Bool.false_eq_true, ↓reduceIte]
                    exact hafterAbs false before rfl
                  | true =>
                    simp only [↓reduceIte]
                    intro absPathOk
                    obtain ⟨_, wPath, hwPath, hcaPath⟩ :=
                      checkAbsent_final sem (keys r) s.opens before absPathOk r
                    refine ⟨wPath, hwPath, fun redPath hredPath => ?_⟩
                    obtain ⟨allPath, hallPath, hpathF, hpathT⟩ := hcaPath redPath hredPath
                    refine ⟨allPath, hallPath, fun hf => ⟨_, rfl⟩, fun ht => ?_⟩
                    intro open1Mixed pre1Ok fapl1CloseOk
                    have hca1 := hpathT ht open1Mixed pre1Ok fapl1CloseOk
                    by_cases hp1 : ¬ (∀ t, pre1Ok t = true)
                    · rw [ite_eq_left hp1]; exact ⟨_, rfl⟩
                    rw [ite_eq_right hp1]
                    rw [ite_eq_right hp1] at hca1
                    by_cases hs1 : open1Mixed = true ∨ ¬ (∀ t, fapl1CloseOk t = true)
                    · rw [ite_eq_left hs1]; exact ⟨_, rfl⟩
                    rw [ite_eq_right hs1]
                    rw [ite_eq_right hs1] at hca1
                    cases hop1 : nativeOpen (mpiFlags .update) ([] : Hdf5File α) s.opens before with
                    | mk mf1 succ1 =>
                      rw [hop1] at hca1
                      cases mf1 with
                      | none =>
                        intro commCloseOk
                        have hclose := hca1 commCloseOk
                        by_cases hc : ¬ (∀ t, commCloseOk t = true)
                        · rw [ite_eq_left hc]; exact ⟨.absentCheckFailed .failStop, rfl⟩
                        rw [ite_eq_right hc] at hclose ⊢
                        intro code
                        obtain ⟨_, _, hcaErr⟩ := hclose code
                        refine ⟨.absentCheckFailed (.nativeError "H5Fopen" code), rfl, ?_⟩
                        rw [hdf5Write_run]
                        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hcaErr]
                      | some file1 =>
                        cases succ1 with
                        | false =>
                          intro commCloseOk
                          have hclose := hca1 commCloseOk
                          by_cases hc : ¬ (∀ t, commCloseOk t = true)
                          · rw [ite_eq_left hc]; exact ⟨.absentCheckFailed .failStop, rfl⟩
                          rw [ite_eq_right hc] at hclose ⊢
                          intro code
                          obtain ⟨_, _, hcaErr⟩ := hclose code
                          refine ⟨.absentCheckFailed (.nativeError "H5Fopen" code), rfl, ?_⟩
                          rw [hdf5Write_run]
                          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hcaErr]
                        | true =>
                          intro grp1Ok
                          have hca2 := hca1 grp1Ok
                          by_cases hgm : ∃ s1 t1, grp1Ok s1 ≠ grp1Ok t1
                          · rw [ite_eq_left hgm]; exact ⟨_, rfl⟩
                          rw [ite_eq_right hgm]
                          rw [ite_eq_right hgm] at hca2
                          by_cases hgf : ∀ t, grp1Ok t = false
                          · rw [ite_eq_left hgf]; exact fun _ => ⟨_, rfl⟩
                          rw [ite_eq_right hgf]
                          rw [ite_eq_right hgf] at hca2
                          intro q1Ok
                          obtain ⟨wQ1, hwQ1, hq1Rest⟩ := hca2 q1Ok
                          refine ⟨wQ1, hwQ1, fun redQ1 hredQ1 => ?_⟩
                          obtain ⟨allQ1, hallQ1, hq1F, hq1T⟩ := hq1Rest redQ1 hredQ1
                          refine ⟨allQ1, hallQ1, fun _ _ => ⟨_, rfl⟩, fun ht1 => ?_⟩
                          intro scope1CloseOk
                          have hca3 := hq1T ht1 scope1CloseOk
                          by_cases hsc1 : ¬ (∀ t, scope1CloseOk t = true)
                          · rw [ite_eq_left hsc1]; exact ⟨_, rfl⟩
                          rw [ite_eq_right hsc1]
                          rw [ite_eq_right hsc1] at hca3
                          intro existsFlag minEx maxEx hminEx hmaxEx
                          obtain ⟨cls, out1, hcls, hclsPost⟩ :=
                            hca3 existsFlag minEx maxEx hminEx hmaxEx
                          refine ⟨cls, hcls, ?_⟩
                          cases cls with
                          | Mixed => exact ⟨.absentCheckFailed .mixedPresence, rfl, hclsPost.2⟩
                          | Duplicate =>
                            refine ⟨.absentCheckFailed .duplicateName, rfl, fun hcons => ?_⟩
                            have hcaDup := hclsPost.2.2 hcons
                            rw [hdf5Write_run]
                            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hcaDup]
                          | Absent =>
                            intro hcons
                            have hcaOk := hclsPost.2.2 hcons
                            exact ⟨hcaOk, hafterAbs true (some file1) hcaOk⟩

/-! ## 8. `NamedCollections.hdf5Read` (`collections.rs::hdf5_named_read`) -/

/-- Exact runtime outcome of `collections.rs::hdf5_named_read` (`hdf5_io.rs::read_named_impl`
+ `read_hdf5_inner`), composing `CollectionPrepStage` (`preflight = false`), `hexLink_final`,
read preflight, `open_hdf5_mode`, full `findDataset_final` (with general `linkQueryOk`),
payload read, scope close, `post_read_cleanup`, and atomic `published` flag. -/
inductive Hdf5ReadOutcome (α : Type) where
  | incompatible (index : ℕ)
  | headerMismatch
  | empty
  | invalidName
  | nameLengthMismatch
  | nameSizeLimit
  | nameBytesMismatch
  | controlsError (err : PreAgreementError)
  | prepError (err : PreAgreementError)
  | linkAllocFailed
  | readPreflightFailed (err : PreAgreementError)
  | openFailed (isNative : Bool)
  | failStop
  | findFailed (out : FindDatasetOutcome α)
  | primary (err : Failure)
  | cleanup (err : Failure)
  | published (value : α)
  deriving DecidableEq

/-- **`NamedCollections.hdf5Read`** (`collections.rs::hdf5_named_read`), staged in exact Rust
execution order under `MpiSemantics` on `domain = all`:
1. `header` (`prepare_final`), `agree_name` (`agreeName_final`), `validate_controls`,
   full nonempty `prepare_read` (`CollectionPrepStage` with `preflight = false`, HDF5
   `agree_local`, member MIN/index -> `.incompatible idx`, `descriptor_agreement`,
   `agree_decomposition`, `stage_collection` `StagingStage`);
2. `named_link_component` (`hexLink_final`: `Hdf5ControlKernel.push_hex_link`);
3. `read_hdf5_inner` read preflight (`descriptor_path` + `prepare_read_staging` via `agree_local`);
4. `open_hdf5_mode` (`nativeOpen (mpiFlags .read)`, preserving mixed fail-stop and native open failure);
5. Full `findDataset_final` with **general `groupOpenOk` and `linkQueryOk`** (never specialized to
   `fun _ => true`!), raw original-name read (`named_bytes_equal`), sequential `Version -> Commit ->
   Rank -> TypeCode -> retired check -> Width -> ExtraRank` with parallel `ParallelAttrReadError`,
   scalar short-circuit + `rank_in_range` + `commit_state` + `metadata_gate` (including F18/N5
   precedence), and `Hdf5ShapeAndDatasetStage`;
6. Payload read + `finish_hdf5` close (`closeOk` -> `.failStop`) + `post_read_cleanup` + atomic
   publication (`published = true` iff both transfer and cleanup succeed). -/
theorem hdf5Read_final {α : Type} {N M : ℕ} (sem : MpiSemantics k) (ranks : Std.U64)
    (hranks : ranks.val = k) (op : Fin k → Std.U64) (count : Fin k → Std.Usize)
    (names : Fin k → Slice Std.U8) (keys : Fin k → String)
    (hkeys : ∀ s, toBytes (names s) = (keys s).toUTF8.data.toList)
    (s : Steps) (before : Option (Hdf5File α)) (r : Fin k) :
    ∃ fixed : Fin k → Array Std.U64 5#usize,
      (∀ t, MpiProtocolKernel.collection_fixed_header (op t) (count t) = ok (fixed t)) ∧
      ∀ minHdr maxHdr : Slice Std.U64,
        wireU64 minHdr = sem.allreduceMin (fun t => wireU64 (fixed t).to_slice) r →
        wireU64 maxHdr = sem.allreduceMax (fun t => wireU64 (fixed t).to_slice) r →
        ∃ hdrEq, MpiProtocolKernel.values_equal_u64 minHdr maxHdr = ok hdrEq ∧
          if !hdrEq then
            ∃ out : Hdf5ReadOutcome α, out = .headerMismatch ∧
              (hdf5Read (count r).val (keys r) { s with headerOk := false }).run before =
                (.error (.io .collectiveDescriptorMismatch), before)
          else
            (∀ t, (op t).val = (op r).val ∧ (count t).val = (count r).val) ∧
            ∃ isEmpty, MpiProtocolKernel.collection_is_empty (count r) = ok isEmpty ∧
              if isEmpty then
                (count r).val = 0 ∧
                ∃ out : Hdf5ReadOutcome α, out = .empty ∧
                  (hdf5Read (count r).val (keys r) { s with headerOk := true }).run before =
                    (.error .empty, before)
              else
                ∃ hpos : 0 < (count r).val,
                  haveI : NeZero (count r).val := ⟨Nat.ne_of_gt hpos⟩
                  ∃ (valid : Fin k → Bool) (wValid : Fin k → Std.I32),
                    (∀ t,
                      (∃ b, MpiProtocolKernel.valid_named_key_structure (names t) = ok b ∧
                        if b then MpiProtocolKernel.valid_utf8 (names t) = ok (valid t)
                        else valid t = false) ∧
                      MpiProtocolKernel.phase_word (valid t) = ok (wValid t)) ∧
                    ∀ redValid : Std.I32,
                      [redValid.val] = sem.allreduceMin (fun t => [(wValid t).val]) r →
                      ∃ allValid, MpiProtocolKernel.phase_passed redValid = ok allValid ∧
                        if !allValid then
                          ∃ out : Hdf5ReadOutcome α, out = .invalidName ∧
                            Agreement.agreeName (fun t => toBytes (names t)) r = .error .invalidName ∧
                            (valid r = false →
                              (hdf5Read (count r).val (keys r)
                                { s with headerOk := true }).run before =
                                (.error .invalidName, before))
                        else
                          checkName (keys r) = .ok () ∧
                          ∀ lenSlice : Fin k → Slice Std.U64,
                            (∀ t, wireU64 (lenSlice t) = [((names t).length : ℤ)]) →
                            ∀ minLen maxLen : Slice Std.U64,
                              wireU64 minLen = sem.allreduceMin (fun t => wireU64 (lenSlice t)) r →
                              wireU64 maxLen = sem.allreduceMax (fun t => wireU64 (lenSlice t)) r →
                              ∃ lenEq, MpiProtocolKernel.values_equal_u64 minLen maxLen = ok lenEq ∧
                                if !lenEq then
                                  ∃ out : Hdf5ReadOutcome α, out = .nameLengthMismatch ∧
                                    Agreement.agreeName (fun t => toBytes (names t)) r =
                                      .error (.io .collectiveDescriptorMismatch) ∧
                                    (hdf5Read (count r).val (keys r)
                                      { s with headerOk := true, prepared := .error .collectiveDescriptorMismatch }).run before =
                                      (.error (.io .collectiveDescriptorMismatch), before)
                                else
                                  (∀ t, (names t).length = (names r).length) ∧
                                  ∃ lim, MpiProtocolKernel.allgather_total (names r).len ranks = ok lim ∧
                                    match lim with
                                    | .Err _ =>
                                        ∃ out : Hdf5ReadOutcome α, out = .nameSizeLimit ∧
                                          Agreement.agreeName (fun t => toBytes (names t)) r =
                                            .error (.io .sizeLimit) ∧
                                          (hdf5Read (count r).val (keys r)
                                            { s with headerOk := true, prepared := .error .sizeLimit }).run before =
                                            (.error (.io .sizeLimit), before)
                                    | .Ok _ =>
                                        ∃ chunkCount,
                                          MpiProtocolKernel.agreement_chunk_count (names r).len =
                                            ok chunkCount ∧
                                          (∀ c : Std.Usize, c.val < chunkCount.val →
                                            (∀ j < c.val,
                                              chunkAgrees (fun t => toBytes (names t)) (names r).length j) →
                                            ∃ start stop,
                                              MpiProtocolKernel.agreement_chunk_bounds (names r).len c =
                                                ok (start, stop) ∧
                                              ∀ chunk : Fin k → Slice Std.U8,
                                                (∀ t, toBytes (chunk t) =
                                                  ((toBytes (names t)).drop start.val).take (stop.val - start.val)) →
                                                ∀ minBuf maxBuf : Slice Std.U8,
                                                  wireU8 minBuf = sem.allreduceMin (fun t => wireU8 (chunk t)) r →
                                                  wireU8 maxBuf = sem.allreduceMax (fun t => wireU8 (chunk t)) r →
                                                  ∃ eq, MpiProtocolKernel.bytes_equal_u8 minBuf maxBuf = ok eq ∧
                                                    (eq = true ↔
                                                      chunkAgrees (fun t => toBytes (names t)) (names r).length c.val) ∧
                                                    (eq = false →
                                                      ∃ out : Hdf5ReadOutcome α, out = .nameBytesMismatch ∧
                                                        Agreement.agreeName (fun t => toBytes (names t)) r =
                                                          .error (.io .collectivePrecondition) ∧
                                                        (hdf5Read (count r).val (keys r)
                                                          { s with headerOk := true, prepared := .error .collectivePrecondition }).run before =
                                                          (.error (.io .collectivePrecondition), before))) ∧
                                          ((∀ c < chunkCount.val,
                                              chunkAgrees (fun t => toBytes (names t)) (names r).length c) →
                                            Agreement.agreeName (fun t => toBytes (names t)) r = .ok () ∧
                                            ∀ (controlsRes : Except PreAgreementError Unit)
                                              (calls : Fin k → Collections.Call N M (count r).val)
                                              (colStaging : Fin k → Option PreAgreementError),
                                              match controlsRes with
                                              | .error e =>
                                                  ∃ out : Hdf5ReadOutcome α, out = .controlsError e
                                              | .ok () =>
                                                  Collections.prepare false calls r =
                                                    Collections.prepareMembers false calls r ∧
                                                  CollectionPrepStage sem ranks (count r) false calls
                                                    colStaging r
                                                    (fun idx => ∃ out : Hdf5ReadOutcome α,
                                                      out = .incompatible idx)
                                                    (fun e => ∃ out : Hdf5ReadOutcome α, out = .prepError e)
                                                    (fun _dims =>
                                                      ∀ (linkAllocOk : Bool),
                                                        if !linkAllocOk then
                                                          ∃ out : Hdf5ReadOutcome α, out = .linkAllocFailed
                                                        else
                                                          ∀ outBuf : alloc.vec.Vec Std.U8, outBuf.length = 0 →
                                                            ∃ out', Hdf5ControlKernel.push_hex_link (names r) outBuf = ok out' ∧
                                                              vecBytes out' = hexLink (keys r) ∧
                                                              (∀ b ∈ vecBytes out', b ≠ 0) ∧
                                                              ∀ (readPreflight : Fin k → Option PreAgreementError),
                                                                StagingStage sem readPreflight r
                                                                  (fun e => ∃ out : Hdf5ReadOutcome α,
                                                                    out = .readPreflightFailed e)
                                                                  (∀ (openMixed : Bool)
                                                                    (preOpenOk faplCloseOk : Fin k → Bool),
                                                                    if ¬ (∀ t, preOpenOk t = true) then
                                                                      ∃ out : Hdf5ReadOutcome α,
                                                                        out = .openFailed false
                                                                    else if openMixed ∨ ¬ (∀ t, faplCloseOk t = true) then
                                                                      ∃ out : Hdf5ReadOutcome α,
                                                                        out = .failStop
                                                                    else
                                                                      match nativeOpen (mpiFlags .read)
                                                                          ([] : Hdf5File α) s.opens before with
                                                                      | (some file, true) =>
                                                                          -- General `groupOpenOk` and `linkQueryOk`
                                                                          ∀ (groupOpenOk linkQueryOk : Fin k → Bool),
                                                                            if (∃ s1 t1, groupOpenOk s1 ≠ groupOpenOk t1) then
                                                                              ∃ out : Hdf5ReadOutcome α,
                                                                                out = .failStop
                                                                            else if (∀ t, groupOpenOk t = false) then
                                                                              ∃ out : Hdf5ReadOutcome α,
                                                                                out = .findFailed .groupOpenFailed
                                                                            else
                                                                              ∃ wQuery : Fin k → Std.I32,
                                                                                (∀ t, MpiProtocolKernel.phase_word (linkQueryOk t) = ok (wQuery t)) ∧
                                                                                ∀ redQuery : Std.I32,
                                                                                  [redQuery.val] = sem.allreduceMin
                                                                                    (fun t => [(wQuery t).val]) r →
                                                                                  ∃ allQuery, MpiProtocolKernel.phase_passed redQuery = ok allQuery ∧
                                                                                    (allQuery = false →
                                                                                      ∃ out : Hdf5ReadOutcome α,
                                                                                        out = .findFailed .linkQueryFailed) ∧
                                                                                    (allQuery = true →
                                                                                      ∀ present : Fin k → Bool,
                                                                                        ∀ minPres maxPres : ℤ,
                                                                                          [minPres] = sem.allreduceMin
                                                                                            (fun t => [if present t then (1 : ℤ) else 0]) r →
                                                                                          [maxPres] = sem.allreduceMax
                                                                                            (fun t => [if present t then (1 : ℤ) else 0]) r →
                                                                                          if !decide (minPres = 1) then
                                                                                            ∃ out : Hdf5ReadOutcome α,
                                                                                              out = .findFailed .notFound ∧
                                                                                              ((∀ t, present t =
                                                                                                  (file.find? fun d => d.link == hexLink (keys r)).isSome) →
                                                                                                (hdf5Read (count r).val (keys r)
                                                                                                  { s with headerOk := true, prepared := .ok () }).run before =
                                                                                                  (.error .notFound, some file))
                                                                                          else
                                                                                            ∀ (datasetOpenOk : Fin k → Bool),
                                                                                              if (∃ s1 t1, datasetOpenOk s1 ≠ datasetOpenOk t1) then
                                                                                                ∃ out : Hdf5ReadOutcome α, out = .failStop
                                                                                              else if (∀ t, datasetOpenOk t = false) then
                                                                                                ∃ out : Hdf5ReadOutcome α,
                                                                                                  out = .findFailed .datasetOpenFailed
                                                                                              else
                                                                                                ∀ (d : Dataset α),
                                                                                                  file.find? (fun e => e.link == hexLink (keys r)) = some d →
                                                                                                  ∀ (original : Fin k → OriginalNameInput)
                                                                                                    (expected : Slice Std.U8),
                                                                                                    toBytes expected = (keys r).toUTF8.data.toList →
                                                                                                    match parallelOriginalNameRead sem original r with
                                                                                                    | .error err =>
                                                                                                        ∃ out : Hdf5ReadOutcome α,
                                                                                                          out = .findFailed (.originalNameReadError err)
                                                                                                    | .ok rawName =>
                                                                                                        ∀ actual : Fin k → Slice Std.U8,
                                                                                                          (∀ t, (actual t).val = rawName t) →
                                                                                                        ∃ nameEq : Fin k → Bool,
                                                                                                          (∀ t, Hdf5ControlKernel.named_bytes_equal (actual t) expected = ok (nameEq t)) ∧
                                                                                                          ∀ minNm maxNm : ℤ,
                                                                                                            [minNm] = sem.allreduceMin
                                                                                                              (fun t => [if nameEq t then (1 : ℤ) else 0]) r →
                                                                                                            [maxNm] = sem.allreduceMax
                                                                                                              (fun t => [if nameEq t then (1 : ℤ) else 0]) r →
                                                                                                            if !decide (minNm = 1) then
                                                                                                              ∃ out : Hdf5ReadOutcome α,
                                                                                                                out = .findFailed .originalNameMismatch ∧
                                                                                                                ((∀ t, toBytes (actual t) = d.name.toUTF8.data.toList) →
                                                                                                                  (hdf5Read (count r).val (keys r)
                                                                                                                    { s with headerOk := true, prepared := .ok () }).run before =
                                                                                                                    (.error (.io .metadataMismatch), some file))
                                                                                                            else
                                                                                                                ParallelScalarAttrStage (α := α) sem r .version
                                                                                                                  (fun o => ∃ out : Hdf5ReadOutcome α, out = .findFailed o)
                                                                                                                  fun version ver =>
                                                                                                                ParallelScalarAttrStage (α := α) sem r .commit
                                                                                                                  (fun o => ∃ out : Hdf5ReadOutcome α, out = .findFailed o)
                                                                                                                  fun _commit cm =>
                                                                                                                ParallelScalarAttrStage (α := α) sem r .rank
                                                                                                                  (fun o => ∃ out : Hdf5ReadOutcome α, out = .findFailed o)
                                                                                                                  fun rank _rv =>
                                                                                                                ParallelScalarAttrStage (α := α) sem r .typeCode
                                                                                                                  (fun o => ∃ out : Hdf5ReadOutcome α, out = .findFailed o)
                                                                                                                  fun code cv =>
                                                                                                                  ∃ retW retRes,
                                                                                                                    FormatKernel.retired_scalar_width cv = ok retW ∧
                                                                                                                    SerialLayoutKernel.check_retired_scalar version retW.isSome = ok retRes ∧
                                                                                                                    match retRes with
                                                                                                                    | .Err _ =>
                                                                                                                        ∃ out : Hdf5ReadOutcome α,
                                                                                                                          out = .findFailed (.unsupportedScalar cv.val) ∧
                                                                                                                          ver.val = 4 ∧ retW.isSome = true
                                                                                                                    | .Ok _ =>
                                                                                                                          ParallelScalarAttrStage (α := α) sem r .width
                                                                                                                            (fun o => ∃ out : Hdf5ReadOutcome α, out = .findFailed o)
                                                                                                                            fun width _wv =>
                                                                                                                          ParallelScalarAttrStage (α := α) sem r .extraRank
                                                                                                                            (fun o => ∃ out : Hdf5ReadOutcome α, out = .findFailed o)
                                                                                                                            fun extraRank ev =>
                                                                                                                            ∀ (vglobal vextra : Fin k → Slice Std.Usize)
                                                                                                                              (vcode : Fin k → Std.U64)
                                                                                                                              (vwidth : Fin k → Std.Usize),
                                                                                                                              ∃ (vOk rOk cOk wOk eOk : Fin k → Bool)
                                                                                                                                (erOk : Bool)
                                                                                                                                (cs : SchemaKernel.CommitStateKernel),
                                                                                                                                (∀ t,
                                                                                                                                  SerialLayoutKernel.scalar_matches version 4#u64 = ok (vOk t) ∧
                                                                                                                                  SerialLayoutKernel.scalar_matches rank (UScalar.cast .U64 (vglobal t).len) = ok (rOk t) ∧
                                                                                                                                  SerialLayoutKernel.scalar_matches code (vcode t) = ok (cOk t) ∧
                                                                                                                                  SerialLayoutKernel.scalar_matches width (UScalar.cast .U64 (vwidth t)) = ok (wOk t) ∧
                                                                                                                                  SerialLayoutKernel.scalar_matches extraRank (UScalar.cast .U64 (vextra t).len) = ok (eOk t)) ∧
                                                                                                                                SchemaKernel.rank_in_range ev = ok erOk ∧
                                                                                                                                SchemaKernel.commit_state cm = ok cs ∧
                                                                                                                                let metaOk : Fin k → Bool := fun t =>
                                                                                                                                  vOk t && rOk t && cOk t && wOk t && eOk t && erOk
                                                                                                                                let gateOk : Fin k → Bool := fun t =>
                                                                                                                                  metaOk t && (match cs with | .Complete => true | _ => false)
                                                                                                                                ∀ minG maxG : ℤ,
                                                                                                                                  [minG] = sem.allreduceMin
                                                                                                                                    (fun t => [if gateOk t then (1 : ℤ) else 0]) r →
                                                                                                                                  [maxG] = sem.allreduceMax
                                                                                                                                    (fun t => [if gateOk t then (1 : ℤ) else 0]) r →
                                                                                                                                  if !decide (minG = 1) then
                                                                                                                                    if decide (maxG = 1 ∧ minG = 0) then
                                                                                                                                      ∃ out : Hdf5ReadOutcome α,
                                                                                                                                        out = .findFailed .scalarMetadataMismatch
                                                                                                                                    else if !metaOk r then
                                                                                                                                      ∃ out : Hdf5ReadOutcome α,
                                                                                                                                        out = .findFailed .scalarMetadataMismatch ∧
                                                                                                                                        ((∀ t, toBytes (actual t) = d.name.toUTF8.data.toList) →
                                                                                                                                          (d.committed = false →
                                                                                                                                            (hdf5Read (count r).val (keys r)
                                                                                                                                              { s with headerOk := true, prepared := .ok () }).run before =
                                                                                                                                              (.error (.io .incompleteFile), some file)) ∧
                                                                                                                                          (d.committed = true →
                                                                                                                                            (hdf5Read (count r).val (keys r)
                                                                                                                                              { s with headerOk := true, prepared := .ok (), transfer := .error .metadataMismatch }).run before =
                                                                                                                                              (.error (.io .metadataMismatch), some file)))
                                                                                                                                    else
                                                                                                                                      match cs with
                                                                                                                                      | .Incomplete =>
                                                                                                                                          ∃ out : Hdf5ReadOutcome α,
                                                                                                                                            out = .findFailed .incompleteFile ∧
                                                                                                                                            ((∀ t, toBytes (actual t) = d.name.toUTF8.data.toList) →
                                                                                                                                              d.committed = false →
                                                                                                                                              (hdf5Read (count r).val (keys r)
                                                                                                                                                { s with headerOk := true, prepared := .ok () }).run before =
                                                                                                                                                (.error (.io .incompleteFile), some file))
                                                                                                                                      | .Invalid =>
                                                                                                                                          ∃ out : Hdf5ReadOutcome α,
                                                                                                                                            out = .findFailed .invalidCommit
                                                                                                                                      | .Complete => False
                                                                                                                                  else
                                                                                                                                    cs = .Complete ∧
                                                                                                                                    Hdf5ShapeAndDatasetStage sem r
                                                                                                                                      (vglobal r) (vextra r) (vwidth r) ev
                                                                                                                                      (fun o =>
                                                                                                                                        match o with
                                                                                                                                        | .found val =>
                                                                                                                                            ∀ (closeOk : Fin k → Bool),
                                                                                                                                              if ¬ (∀ t, closeOk t = true) then
                                                                                                                                                ∃ out : Hdf5ReadOutcome α,
                                                                                                                                                  out = .failStop
                                                                                                                                              else
                                                                                                                                                ∃ (out : Hdf5ReadOutcome α) (published : Bool),
                                                                                                                                                  ((∀ t, toBytes (actual t) = d.name.toUTF8.data.toList) →
                                                                                                                                                    d.committed = true →
                                                                                                                                                    match s.transfer, s.cleanup with
                                                                                                                                                    | .error e, _ =>
                                                                                                                                                        out = .primary e ∧ published = false ∧
                                                                                                                                                        (hdf5Read (count r).val (keys r)
                                                                                                                                                          { s with headerOk := true, prepared := .ok () }).run before =
                                                                                                                                                          (.error (.io e), some file)
                                                                                                                                                    | .ok (), .error ce =>
                                                                                                                                                        out = .cleanup ce ∧ published = false ∧
                                                                                                                                                        (hdf5Read (count r).val (keys r)
                                                                                                                                                          { s with headerOk := true, prepared := .ok () }).run before =
                                                                                                                                                          (.error (.io ce), some file)
                                                                                                                                                    | .ok (), .ok () =>
                                                                                                                                                        out = .published val ∧ published = true ∧
                                                                                                                                                        (hdf5Read (count r).val (keys r)
                                                                                                                                                          { s with headerOk := true, prepared := .ok () }).run before =
                                                                                                                                                          (.ok val, some file))
                                                                                                                                        | other =>
                                                                                                                                            ∃ out : Hdf5ReadOutcome α,
                                                                                                                                              out = .findFailed other)
                                                                                                                                      d.value)
                                                                      | (file, _) =>
                                                                          ∃ out : Hdf5ReadOutcome α,
                                                                            out = .openFailed true ∧
                                                                            (hdf5Read (count r).val (keys r)
                                                                              { s with headerOk := true, prepared := .ok () }).run before =
                                                                              (.error (.io .collectivePrecondition), file)))) := by
  obtain ⟨fixed, hfix, hprep⟩ := prepare_final (N := N) (M := M) sem op count r
  refine ⟨fixed, hfix, fun minHdr maxHdr hminHdr hmaxHdr => ?_⟩
  obtain ⟨hdrEq, hveq, hhdr⟩ := hprep minHdr maxHdr hminHdr hmaxHdr
  refine ⟨hdrEq, hveq, ?_⟩
  cases hdrEq with
  | false =>
    simp only [Bool.not_false, ↓reduceIte]
    exact ⟨.headerMismatch, rfl, by rw [hdf5Read_run]; rfl⟩
  | true =>
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hhdr ⊢
    obtain ⟨hsameHdr, isEmpty, hempty, hrest⟩ := hhdr
    refine ⟨hsameHdr, isEmpty, hempty, ?_⟩
    cases isEmpty with
    | true =>
      simp only [↓reduceIte] at hrest ⊢
      exact ⟨hrest.1, .empty, rfl, by rw [hdf5Read_run]; simp [hrest.1]⟩
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte] at hrest ⊢
      obtain ⟨hpos, _, hprepCont⟩ := hrest
      have hne0 : (count r).val ≠ 0 := Nat.ne_of_gt hpos
      haveI : NeZero (count r).val := ⟨hne0⟩
      refine ⟨hpos, ?_⟩
      obtain ⟨valid, wValid, hvalAndWord, hagreeCont⟩ := agreeName_final sem ranks hranks names r
      refine ⟨valid, wValid, hvalAndWord, fun redValid hredValid => ?_⟩
      obtain ⟨allValid, hphaseValid, hvalidBranch⟩ := hagreeCont redValid hredValid
      refine ⟨allValid, hphaseValid, ?_⟩
      cases allValid with
      | false =>
        simp only [Bool.not_false, ↓reduceIte] at hvalidBranch ⊢
        refine ⟨.invalidName, rfl, hvalidBranch, fun hvr => ?_⟩
        have hvn : IoSession.NamedScan.validName (keys r).toUTF8.data.toList = false := by
          rw [← hvr]; exact validName_of_key_check (names r) (keys r) (valid r) (hkeys r) (hvalAndWord r).1
        rw [hdf5Read_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, checkName, hvn]
      | true =>
        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hvalidBranch ⊢
        have hvrTrue : valid r = true :=
          valid_of_phase_true sem valid wValid r redValid (fun t => (hvalAndWord t).2) hredValid hphaseValid
        have hstrTrue : MpiProtocolKernel.valid_named_key_structure (names r) = ok true := by
          obtain ⟨⟨b, hb, hbu⟩, _⟩ := hvalAndWord r
          cases b with
          | true => exact hb
          | false => simp only [Bool.false_eq_true, ↓reduceIte] at hbu; rw [hvrTrue] at hbu; cases hbu
        have hchkOk : checkName (keys r) = .ok () := by
          obtain ⟨okN, hokN, _, hokT⟩ := hexLink_final (keys r) (names r) (hkeys r) true
          exact (hokT (ok_inj (hokN.symm.trans hstrTrue))).1
        refine ⟨hchkOk, fun lenSlice hlenSlice minLen maxLen hminLen hmaxLen => ?_⟩
        obtain ⟨lenEq, hlenVeq, hlenBranch⟩ :=
          hvalidBranch lenSlice hlenSlice minLen maxLen hminLen hmaxLen
        refine ⟨lenEq, hlenVeq, ?_⟩
        cases lenEq with
        | false =>
          simp only [Bool.not_false, ↓reduceIte] at hlenBranch ⊢
          exact ⟨.nameLengthMismatch, rfl, hlenBranch, by
            rw [hdf5Read_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]⟩
        | true =>
          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hlenBranch ⊢
          obtain ⟨hsameLen, lim, hlim, hlimBranch⟩ := hlenBranch
          refine ⟨hsameLen, lim, hlim, ?_⟩
          cases lim with
          | Err _ =>
            exact ⟨.nameSizeLimit, rfl, hlimBranch, by
              rw [hdf5Read_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]⟩
          | Ok _ =>
            obtain ⟨_, chunkCount, hcc, _, hchunkStep, hchunkAll⟩ := hlimBranch
            refine ⟨chunkCount, hcc, ?_, ?_⟩
            · intro c hc hprev
              obtain ⟨start, stop, hbounds, _, _, _, hcb⟩ := hchunkStep c hc hprev
              refine ⟨start, stop, hbounds, fun chunk hchunk minBuf maxBuf hminB hmaxB => ?_⟩
              obtain ⟨eq, heq, hiff, hfail⟩ := hcb chunk hchunk minBuf maxBuf hminB hmaxB
              refine ⟨eq, heq, hiff, fun hf => ⟨.nameBytesMismatch, rfl, hfail hf, ?_⟩⟩
              rw [hdf5Read_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]
            · intro hallChunks
              refine ⟨hchunkAll hallChunks, fun controlsRes calls colStaging => ?_⟩
              cases controlsRes with
              | error e => exact ⟨.controlsError e, rfl⟩
              | ok _ =>
                refine ⟨(hprepCont false calls).2, ?_⟩
                apply collectionPrepStage_of_prepareMembers sem ranks hranks (count r) false calls colStaging r
                  (fun idx _ => ⟨.incompatible idx, rfl⟩)
                  (fun e _ => ⟨.prepError e, rfl⟩)
                  (fun _ e _ _ => ⟨.prepError e, rfl⟩)
                intro _dims _ _ linkAllocOk
                cases linkAllocOk with
                | false => exact ⟨.linkAllocFailed, rfl⟩
                | true =>
                  simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
                  intro outBuf houtBuf
                  obtain ⟨okN, hokN, _, hokT⟩ := hexLink_final (keys r) (names r) (hkeys r) true
                  obtain ⟨_, _, _, _, hpushAll⟩ := hokT (ok_inj (hokN.symm.trans hstrTrue))
                  obtain ⟨out', hpush, _, _, hvec, hnz⟩ := hpushAll rfl outBuf houtBuf
                  refine ⟨out', hpush, hvec, fun b hb h0 => hnz (h0 ▸ hb), fun readPreflight => ?_⟩
                  apply stagingStage_of_agreeLocal' sem readPreflight r
                    (fun e _ => ⟨.readPreflightFailed e, rfl⟩)
                  intro _ openMixed preOpenOk faplCloseOk
                  by_cases hp : ¬ (∀ t, preOpenOk t = true)
                  · rw [ite_eq_left hp]; exact ⟨.openFailed false, rfl⟩
                  rw [ite_eq_right hp]
                  by_cases hs : openMixed = true ∨ ¬ (∀ t, faplCloseOk t = true)
                  · rw [ite_eq_left hs]; exact ⟨.failStop, rfl⟩
                  rw [ite_eq_right hs]
                  cases hopen : nativeOpen (mpiFlags .read) ([] : Hdf5File α) s.opens before with
                    | mk mf succ =>
                      cases mf with
                      | none =>
                        exact ⟨.openFailed true, rfl, by
                          rw [hdf5Read_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen]⟩
                      | some file =>
                        cases succ with
                        | false =>
                          exact ⟨.openFailed true, rfl, by
                            rw [hdf5Read_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen]⟩
                        | true =>
                          intro groupOpenOk linkQueryOk
                          have hfd := findDataset_final sem file (keys r) groupOpenOk linkQueryOk r
                          by_cases hgm : ∃ s1 t1, groupOpenOk s1 ≠ groupOpenOk t1
                          · rw [ite_eq_left hgm]; exact ⟨.failStop, rfl⟩
                          rw [ite_eq_right hgm]; rw [ite_eq_right hgm] at hfd
                          by_cases hgf : ∀ t, groupOpenOk t = false
                          · rw [ite_eq_left hgf]; exact ⟨.findFailed .groupOpenFailed, rfl⟩
                          rw [ite_eq_right hgf]; rw [ite_eq_right hgf] at hfd
                          obtain ⟨wQuery, hwQuery, hqRest⟩ := hfd
                          refine ⟨wQuery, hwQuery, fun redQuery hredQuery => ?_⟩
                          obtain ⟨allQuery, hallQuery, hqF, hqT⟩ := hqRest redQuery hredQuery
                          refine ⟨allQuery, hallQuery, fun hf => ⟨_, rfl⟩, fun ht => ?_⟩
                          intro present minPres maxPres hminPres hmaxPres
                          have hpres := hqT ht present minPres maxPres hminPres hmaxPres
                          cases hp1 : decide (minPres = 1) with
                          | false =>
                            simp only [hp1, Bool.not_false, ↓reduceIte] at hpres ⊢
                            obtain ⟨_, _, _, hnf⟩ := hpres
                            refine ⟨.findFailed .notFound, rfl, fun hcons => ?_⟩
                            have hnf' := hnf hcons
                            rw [hdf5Read_run]
                            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen, hnf']
                          | true =>
                            simp only [hp1, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hpres ⊢
                            intro datasetOpenOk
                            have hds := hpres.2 datasetOpenOk
                            by_cases hdm : ∃ s1 t1, datasetOpenOk s1 ≠ datasetOpenOk t1
                            · rw [ite_eq_left hdm]; exact ⟨.failStop, rfl⟩
                            rw [ite_eq_right hdm]; rw [ite_eq_right hdm] at hds
                            by_cases hdf : ∀ t, datasetOpenOk t = false
                            · rw [ite_eq_left hdf]; exact ⟨.findFailed .datasetOpenFailed, rfl⟩
                            rw [ite_eq_right hdf]; rw [ite_eq_right hdf] at hds
                            intro d hfind original expected hexp
                            have hon := hds d hfind original expected hexp
                            cases hname : parallelOriginalNameRead sem original r with
                            | error err => exact ⟨.findFailed (.originalNameReadError err), rfl⟩
                            | ok rawName =>
                              intro actual hactual
                              rw [hname] at hon
                              obtain ⟨nameEq, hnameEq, hnmRest⟩ := hon actual hactual
                              refine ⟨nameEq, hnameEq, fun minNm maxNm hminNm hmaxNm => ?_⟩
                              have hnm := hnmRest minNm maxNm hminNm hmaxNm
                              cases hn1 : decide (minNm = 1) with
                              | false =>
                                simp only [hn1, Bool.not_false, ↓reduceIte] at hnm ⊢
                                obtain ⟨_, _, _, hmm⟩ := hnm
                                refine ⟨.findFailed .originalNameMismatch, rfl, fun hact => ?_⟩
                                have hmm' := (hmm hact).2
                                rw [hdf5Read_run]
                                simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen, hmm']
                              | true =>
                                simp only [hn1, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hnm ⊢
                                obtain ⟨_, hdEqOf, hscAttrs⟩ := hnm
                                refine parallelScalarAttrStage_mono hscAttrs (fun o _ => ⟨.findFailed o, rfl⟩) ?_
                                intro version vv hsc
                                refine parallelScalarAttrStage_mono hsc (fun o _ => ⟨.findFailed o, rfl⟩) ?_
                                intro _commit cm hsc
                                refine parallelScalarAttrStage_mono hsc (fun o _ => ⟨.findFailed o, rfl⟩) ?_
                                intro rank rv hsc
                                refine parallelScalarAttrStage_mono hsc (fun o _ => ⟨.findFailed o, rfl⟩) ?_
                                intro code cv hsc
                                obtain ⟨retW, retRes, hretW, hretRes, hretCont⟩ := hsc
                                refine ⟨retW, retRes, hretW, hretRes, ?_⟩
                                cases retRes with
                                | Err _ =>
                                  obtain ⟨_, _, hv4, hretS⟩ := hretCont
                                  exact ⟨.findFailed (.unsupportedScalar cv.val), rfl, hv4, hretS⟩
                                | Ok _ =>
                                  refine parallelScalarAttrStage_mono hretCont.2
                                    (fun o _ => ⟨.findFailed o, rfl⟩) ?_
                                  intro width wv hsc
                                  refine parallelScalarAttrStage_mono hsc
                                    (fun o _ => ⟨.findFailed o, rfl⟩) ?_
                                  intro extraRank ev hsc vglobal vextra vcode vwidth
                                  obtain ⟨vOk, rOk, cOk, wOk, eOk, erOk, cs,
                                    hsm, her, hcs, hgate⟩ :=
                                    hsc vglobal vextra vcode vwidth
                                  refine ⟨vOk, rOk, cOk, wOk, eOk, erOk, cs, hsm, her, hcs, ?_⟩
                                  intro minG maxG hminG hmaxG
                                  have hg := hgate minG maxG hminG hmaxG
                                  cases hg1 : decide (minG = 1) with
                                  | false =>
                                    simp only [hg1, Bool.not_false, ↓reduceIte] at hg ⊢
                                    cases hmx : decide (maxG = 1 ∧ minG = 0) with
                                    | true =>
                                      simp only [hmx, ↓reduceIte] at hg ⊢
                                      exact ⟨.findFailed .scalarMetadataMismatch, rfl⟩
                                    | false =>
                                      simp only [hmx, Bool.false_eq_true, ↓reduceIte] at hg ⊢
                                      by_cases hmr : (vOk r && rOk r && cOk r && wOk r && eOk r && erOk) = true
                                      · simp only [hmr, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hg ⊢
                                        cases cs with
                                        | Incomplete =>
                                          obtain ⟨_, _, _, hinc⟩ := hg
                                          refine ⟨.findFailed .incompleteFile, rfl, fun hact hunc => ?_⟩
                                          have hinc' := hinc hact hunc
                                          rw [hdf5Read_run]
                                          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen, hinc']
                                        | Invalid =>
                                          exact ⟨.findFailed .invalidCommit, rfl⟩
                                        | Complete => exact hg
                                      · have hmrF : (vOk r && rOk r && cOk r && wOk r && eOk r && erOk) = false :=
                                          Bool.eq_false_iff.mpr hmr
                                        simp only [hmrF, Bool.not_false, ↓reduceIte] at hg ⊢
                                        obtain ⟨_, _, hrel⟩ := hg
                                        refine ⟨.findFailed .scalarMetadataMismatch, rfl, fun hact => ⟨fun hunc => ?_, fun hcom => ?_⟩⟩
                                        · have hinc := (hrel hact).1 hunc
                                          rw [hdf5Read_run]
                                          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen, hinc]
                                        · have hok := (hrel hact).2 hcom
                                          rw [hdf5Read_run]
                                          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen, hok, Steps.finish]; rfl
                                  | true =>
                                    simp only [hg1, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hg ⊢
                                    obtain ⟨_, hcsEq, _, hfdOk, _⟩ := hg
                                    refine ⟨hcsEq, ?_⟩
                                    apply hdf5ShapeAndDatasetStage_holds sem r

                                      (vglobal r) (vextra r) (vwidth r) ev d.value

                                    · intro o hneFound

                                      cases o with

                                      | found v => exact absurd rfl (hneFound v)

                                      | _ => exact ⟨_, rfl⟩

                                    · intro closeOk

                                      by_cases hcl : ¬ (∀ t, closeOk t = true)

                                      · rw [ite_eq_left hcl]; exact ⟨.failStop, rfl⟩

                                      rw [ite_eq_right hcl]

                                      cases ht1 : s.transfer with

                                      | error e =>

                                        refine ⟨.primary e, false, fun hact hcom => ⟨rfl, rfl, ?_⟩⟩

                                        have hfok := hfdOk hact hcom

                                        rw [hdf5Read_run]

                                        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen, hfok, Steps.finish, ht1]; rfl

                                      | ok _ =>

                                        cases hc1 : s.cleanup with

                                        | error ce =>

                                          refine ⟨.cleanup ce, false, fun hact hcom => ⟨rfl, rfl, ?_⟩⟩

                                          have hfok := hfdOk hact hcom

                                          rw [hdf5Read_run]

                                          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen, hfok, Steps.finish, ht1, hc1]; rfl

                                        | ok _ =>

                                          refine ⟨.published d.value, true, fun hact hcom => ⟨rfl, rfl, ?_⟩⟩

                                          have hfok := hfdOk hact hcom

                                          rw [hdf5Read_run]

                                          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen, hfok, Steps.finish, ht1, hc1]; rfl

end PencilSpec.Impl.Io.NamedCollectionsProtocolRefinement
