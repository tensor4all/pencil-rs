import Aeneas
import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Io.Agreement
import PencilSpec.Algorithm.Io.Collections
import PencilSpec.Algorithm.Io.HeaderDecisions
import PencilSpec.Algorithm.Io.IoFormat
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
import PencilSpec.Impl.Io.Hdf5NamedRefinement
import PencilSpec.Impl.Io.MpiOptionsAndCatalogRefinement
import PencilSpec.Impl.Io.NamedRecordRefinement
import PencilSpec.Impl.Io.NamedCatalogCodecRefinement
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
- `findDataset_final` (`hdf5_io.rs::read_hdf5_inner`: `NamedCollections.findDataset`, including
  the F18/N5 scalar-before-commit precedence and all reachable Rust errors)
- `mpiWrite_final` (`collections.rs::named_write_collection`: `NamedCollections.mpiWrite`)
- `mpiRead_final` (`collections.rs::named_read_collection`: `NamedCollections.mpiRead`)
- `hdf5Write_final` (`collections.rs::hdf5_named_write`: `NamedCollections.hdf5Write`)
- `hdf5Read_final` (`collections.rs::hdf5_named_read`: `NamedCollections.hdf5Read`)
-/

namespace PencilSpec.Impl.Io.NamedCollectionsProtocolRefinement

open Aeneas Aeneas.Std Result ControlFlow
open Finset
open PencilSpec.Spec.Io.IoPersistence
open PencilSpec.Algorithm
open PencilSpec.Algorithm.Io
open PencilSpec.Algorithm.Io.NamedCollections
open PencilSpec.Impl
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.Io.IoCommon
open PencilSpec.Impl.Io.IoDecisionsRefinement
open PencilSpec.Impl.Io.IntegerCodecRefinement
open PencilSpec.Impl.Io.Hdf5NamedRefinement
open PencilSpec.Impl.Io.NamedCatalogCodecRefinement
open PencilSpec.Impl.Io.AgreementLocalRefinement
open PencilSpec.Impl.Io.AgreementProtocolRefinement
open PencilSpec.Impl.Io.AgreementEntryRefinement
open PencilSpec.Impl.Io.CollectionsProtocolRefinement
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

/-- `MpiProtocolKernel.usize_slices_equal` equals exact `vals` list equality. -/
theorem usize_slices_equal_spec (a b : Slice Std.Usize) :
    MpiProtocolKernel.usize_slices_equal a b = ok (decide (vals a = vals b)) := by
  unfold MpiProtocolKernel.usize_slices_equal
  by_cases hlen : a.length = b.length
  · have heq : ¬ (Slice.len a != Slice.len b) := by
      simp only [bne_iff_ne, ne_eq, not_not]
      exact UScalar.eq_of_val_eq (by simpa [Slice.len_val] using hlen)
    rw [ite_eq_right heq]
    have hwp : MpiProtocolKernel.usize_slices_equal_loop a b 0#usize ⦃ res =>
        res = decide (vals a = vals b) ⦄ := by
      unfold MpiProtocolKernel.usize_slices_equal_loop
      apply loop.spec_decr_nat (fun i : Std.Usize => a.length - i.val)
        (fun i => i.val ≤ a.length ∧ (vals a).take i.val = (vals b).take i.val)
      · intro i ⟨hi, htake⟩
        unfold MpiProtocolKernel.usize_slices_equal_loop.body
        have ha_len : a.val.length = a.length := rfl
        have hb_len : b.val.length = b.length := rfl
        by_cases hlt : i.val < a.length
        · have hlt' : i < Slice.len a := by scalar_tac
          rw [ite_eq_left hlt']
          have ha : Slice.index_usize a i = ok (a.val[i.val]'hlt) := slice_index_ok a i hlt
          have hb : Slice.index_usize b i = ok (b.val[i.val]'(by omega)) :=
            slice_index_ok b i (by omega)
          rw [ha, bind_ok, hb, bind_ok]
          by_cases hne : a.val[i.val]'hlt ≠ b.val[i.val]'(by omega)
          · have hne' : (a.val[i.val]'hlt != b.val[i.val]'(by omega)) = true := by simp [hne]
            rw [ite_eq_left hne', WP.spec_ok]
            have hneq : vals a ≠ vals b := by
              intro hEq
              have hidx := congrArg (fun l => l[i.val]?) hEq
              simp only [vals, List.getElem?_map,
                List.getElem?_eq_getElem (show i.val < a.val.length by omega),
                List.getElem?_eq_getElem (show i.val < b.val.length by omega),
                Option.map_some, Option.some.injEq] at hidx
              exact hne (UScalar.eq_of_val_eq hidx)
            simp [hneq]
          · push Not at hne
            have hne' : ¬ (a.val[i.val]'hlt != b.val[i.val]'(by omega)) := by simp [hne]
            rw [ite_eq_right hne']
            apply WP.spec_bind (add_one_val_spec i (by have := usize_val_le_max (Slice.len a); rw [Slice.len_val] at this; omega))
            intro i1 hi1
            rw [WP.spec_ok]
            refine ⟨⟨by omega, ?_⟩, by omega⟩
            rw [hi1, List.take_add_one, List.take_add_one, htake]
            congr 1
            simp only [vals, List.getElem?_map]
            rw [List.getElem?_eq_getElem (show i.val < a.val.length by omega),
                List.getElem?_eq_getElem (show i.val < b.val.length by omega), hne]
        · have hlt' : ¬ i < Slice.len a := by scalar_tac
          rw [ite_eq_right hlt', WP.spec_ok]
          have heqi : i.val = a.length := by omega
          have hva : (vals a).length = a.length := by simp [vals, Slice.length]
          have hvb : (vals b).length = b.length := by simp [vals, Slice.length]
          rw [heqi, List.take_of_length_le (by omega), List.take_of_length_le (by omega)] at htake
          simp [htake]
      · exact ⟨Nat.zero_le _, by simp⟩
    obtain ⟨res, hres, hval⟩ := wp_spec_to_exists hwp
    rw [hres, hval]
  · have hne : (Slice.len a != Slice.len b) = true := by
      simp only [bne_iff_ne, ne_eq]
      intro h; apply hlen
      have := congrArg UScalar.val h
      simpa [Slice.len_val] using this
    rw [ite_eq_left hne]
    have hneq : vals a ≠ vals b := fun h => by
      have := congrArg List.length h
      simp only [vals, List.length_map] at this
      exact hlen this
    simp [hneq]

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
      rw [ite_eq_left hw', usize_slices_equal_spec, bind_ok]
      by_cases hg : vals recGlobal = vals expGlobal
      · simp only [hg, decide_true, ↓reduceIte, usize_slices_equal_spec, ht, hw, true_and]
      · simp [ht, hw, hg]
    · have hw' : recWidth ≠ expWidth := fun h => hw (by rw [h])
      rw [ite_eq_right hw']; simp [hw]
  · have ht' : recTyp ≠ expTyp := fun h => ht (by rw [h])
    rw [ite_eq_right ht']; simp [ht]

/-- String equality matches UTF-8 byte-list equality. -/
private lemma string_eq_iff_utf8 (a b : String) :
    a.toUTF8.data.toList = b.toUTF8.data.toList ↔ a = b :=
  ⟨fun h => String.toByteArray_inj.mp (ByteArray.ext (Array.toList_inj.mp h)),
   fun h => by rw [h]⟩

private lemma slice_one_matches (s : Slice Std.U64) (x e : Std.U64) (hs : s.val = [x]) :
    SerialLayoutKernel.scalar_matches s e = ok (x.val == e.val) := by
  rw [scalar_matches_spec, hs]
  congr 1
  by_cases h : x.val = e.val
  · simp [(UScalar.eq_of_val_eq h : x = e)]
  · simp [h, show x ≠ e from fun he => h (by rw [he])]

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

/-! ## 1. `NamedCollections.checkAbsent` (`hdf5_io.rs::check_named_absent`) -/

/-- **`NamedCollections.checkAbsent`** (`hdf5_io.rs::check_named_absent`, called from
`write_named_impl` only when `append = true`):
- when `append = false`, `write_named_impl` skips `check_named_absent`, matching
  `(checkAbsent false key works).run before = (.ok (), before)`;
- when `append = true`, `check_named_absent` stages in exact Rust order:
  1. `descriptor_path` (`agree_local` -> `phase_word` + `MPI_Allreduce(MIN)` + `phase_passed`);
  2. `with_open_hdf5(..., write = false, update = true)` (`openFile (mpiFlags .update)`) and
     `group_open(NAMED_GROUP)` (open failure returns `CollectivePrecondition`, leaving `before`
     unchanged, matching `checkAbsent true key works`);
  3. `agree_phase(exists_result.is_ok())` (`phase_word` + `MPI_Allreduce(MIN)` + `phase_passed`);
  4. `collective_state(comm, exists)` (`MPI_Allreduce(MIN)` then `MPI_Allreduce(MAX)`) and
     `Hdf5ControlKernel.classify_named_link_absence`:
     - `.Mixed` (`∃ s t, existsFlag s ≠ existsFlag t`) returns `CollectiveDescriptorMismatch`;
     - `.Duplicate` (`∀ s, existsFlag s = true`) returns `DuplicateName`, matching
       `(checkAbsent true key true).run (some file)` when `existsFlag` reflects `file`'s links;
     - `.Absent` (`∀ s, existsFlag s = false`) returns `Ok ()`, matching
       `(checkAbsent true key true).run (some file)` when `existsFlag` reflects `file`'s links. -/
theorem checkAbsent_final {α : Type} (sem : MpiSemantics k) (key : String) (works : Bool)
    (before : Option (Hdf5File α)) (pathOk : Fin k → Bool) (r : Fin k) :
    (checkAbsent false key works).run before = (.ok (), before) ∧
    ∃ wPath : Fin k → Std.I32,
      (∀ s, MpiProtocolKernel.phase_word (pathOk s) = ok (wPath s)) ∧
      ∀ redPath : Std.I32,
        [redPath.val] = sem.allreduceMin (fun s => [(wPath s).val]) r →
        ∃ allPath, MpiProtocolKernel.phase_passed redPath = ok allPath ∧
          (allPath = false → (∃ s, pathOk s = false)) ∧
          (allPath = true →
            match nativeOpen (mpiFlags .update) ([] : Hdf5File α) works before with
            | (some file, true) =>
              ∀ queryOk : Fin k → Bool,
                ∃ wQuery : Fin k → Std.I32,
                  (∀ s, MpiProtocolKernel.phase_word (queryOk s) = ok (wQuery s)) ∧
                  ∀ redQuery : Std.I32,
                    [redQuery.val] = sem.allreduceMin (fun s => [(wQuery s).val]) r →
                    ∃ allQuery, MpiProtocolKernel.phase_passed redQuery = ok allQuery ∧
                      (allQuery = false → (∃ s, queryOk s = false)) ∧
                      (allQuery = true →
                        ∀ existsFlag : Fin k → Bool,
                          ∀ minEx maxEx : ℤ,
                            [minEx] = sem.allreduceMin (fun s => [if existsFlag s then (1 : ℤ) else 0]) r →
                            [maxEx] = sem.allreduceMax (fun s => [if existsFlag s then (1 : ℤ) else 0]) r →
                            ∃ cls,
                              Hdf5ControlKernel.classify_named_link_absence
                                (decide (minEx = 1)) (decide (maxEx = 1 ∧ minEx = 0)) = ok cls ∧
                              match cls with
                              | .Mixed => ∃ s t, existsFlag s ≠ existsFlag t
                              | .Duplicate => (∀ s, existsFlag s = true) ∧
                                  ((∀ s, existsFlag s = file.any (fun d => d.link == hexLink key)) →
                                    (checkAbsent true key works).run before =
                                      (.error .duplicateName, some file))
                              | .Absent => (∀ s, existsFlag s = false) ∧
                                  ((∀ s, existsFlag s = file.any (fun d => d.link == hexLink key)) →
                                    (checkAbsent true key works).run before =
                                      (.ok (), some file)))
            | (file, _) =>
              (checkAbsent true key works).run before =
                (.error (.io .collectivePrecondition), file)) := by
  refine ⟨rfl, ?_⟩
  obtain ⟨wPath, hwPath, hPhasePath⟩ := phase_final sem pathOk r
  refine ⟨wPath, hwPath, fun redPath hredPath => ?_⟩
  refine ⟨Agreement.phase pathOk, hPhasePath redPath hredPath, ?_, ?_⟩
  · intro hf
    have hnt : ¬ ∀ s, pathOk s = true := fun h => by rw [(Agreement.phase_iff pathOk).mpr h] at hf; cases hf
    push Not at hnt
    obtain ⟨s, hs⟩ := hnt
    exact ⟨s, Bool.eq_false_iff.mpr hs⟩
  · intro _
    cases hopen : nativeOpen (mpiFlags .update) ([] : Hdf5File α) works before with
    | mk mfile success =>
    cases mfile with
    | none =>
      exact run_error (openFile_error hopen (.inl rfl))
    | some file =>
      cases success with
      | false =>
        exact run_error (openFile_error hopen (.inr rfl))
      | true =>
        intro queryOk
        obtain ⟨wQuery, hwQuery, hPhaseQuery⟩ := phase_final sem queryOk r
        refine ⟨wQuery, hwQuery, fun redQuery hredQuery => ?_⟩
        refine ⟨Agreement.phase queryOk, hPhaseQuery redQuery hredQuery, ?_, ?_⟩
        · intro hf
          have hnt : ¬ ∀ s, queryOk s = true := fun h => by rw [(Agreement.phase_iff queryOk).mpr h] at hf; cases hf
          push Not at hnt
          obtain ⟨s, hs⟩ := hnt
          exact ⟨s, Bool.eq_false_iff.mpr hs⟩
        · intro _ existsFlag minEx maxEx hminEx hmaxEx
          obtain ⟨hallT, hmix, hallF⟩ := collective_state_spec sem existsFlag r minEx maxEx hminEx hmaxEx
          refine ⟨_, classify_named_link_absence_spec _ _, ?_⟩
          cases hm : decide (maxEx = 1 ∧ minEx = 0) with
          | true =>
            simp only [↓reduceIte]
            exact hmix.mp hm
          | false =>
            simp only [Bool.false_eq_true, ↓reduceIte]
            cases ha : decide (minEx = 1) with
            | true =>
              simp only [↓reduceIte]
              refine ⟨hallT.mp ha, fun hcons => ?_⟩
              have hany : file.any (fun d => d.link == hexLink key) = true := by
                rw [← hcons 0]; exact hallT.mp ha 0
              have hrun : (checkAbsent true key works).run before =
                  (check (if file.any (fun d => d.link == hexLink key) then .error .duplicateName
                    else .ok ())).run (some file) :=
                run_ok (openFile_ok hopen)
              rw [hrun, hany]; rfl
            | false =>
              simp only [Bool.false_eq_true, ↓reduceIte]
              refine ⟨hallF.mp ⟨ha, hm⟩, fun hcons => ?_⟩
              have hany : file.any (fun d => d.link == hexLink key) = false := by
                rw [← hcons 0]; exact hallF.mp ⟨ha, hm⟩ 0
              have hrun : (checkAbsent true key works).run before =
                  (check (if file.any (fun d => d.link == hexLink key) then .error .duplicateName
                    else .ok ())).run (some file) :=
                run_ok (openFile_ok hopen)
              rw [hrun, hany]; rfl

/-! ## 2. `NamedCollections.findDataset` (`hdf5_io.rs::read_hdf5_inner`) -/

/-- Exact runtime classification of the named lookup, original-name check, scalar-attribute
validation, and commit-marker check inside `hdf5_io.rs::read_hdf5_inner` (with
`read_named_impl`'s `"named dataset missing" -> NamedIoError::NotFound` mapping). -/
inductive FindDatasetOutcome (α : Type) where
  | notFound
  | originalNameMismatch
  | unsupportedScalar
  | scalarMetadataMismatch
  | incompleteFile
  | invalidCommit
  | found (value : α)
  deriving DecidableEq

/-- **`NamedCollections.findDataset`** (`hdf5_io.rs::read_hdf5_inner`, called from
`read_named_impl` with `expected_name = Some(key.as_bytes())` and `dataset_name = hexLink key`),
staged in exact Rust execution order across all reachable branches on `domain = all`:
1. `link_exists` query agreement (`agree_phase`: `phase_word` + `MPI_Allreduce(MIN)` +
   `phase_passed`) followed by `metadata_gate(comm, present, None, "named dataset missing")`:
   when `present` is `false` on any rank (all-absent or mixed), returns `NotFound` — matching
   `findDataset file key = .error .notFound` when `file` has no `hexLink key` dataset.
2. When `file.find? (fun d => d.link == hexLink key) = some d` and all ranks observe `present`,
   `validate_and_open_dataset` reads `actual` (`d.name`) and runs
   `Hdf5ControlKernel.named_bytes_equal actual expected` + `metadata_gate`:
   `false` (`d.name ≠ key`) returns `MetadataMismatch`, matching
   `findDataset file key = .error (.io .metadataMismatch)`.
3. When `d.name = key`, `read_schema_metadata` (`SchemaReadMode::Read`) runs:
   - `Metadata::check_retired_scalar` (`FormatKernel.retired_scalar_width` +
     `SerialLayoutKernel.check_retired_scalar`): if retired at v4, returns `UnsupportedScalar`;
   - `Metadata::matches_view` (`SerialLayoutKernel.scalar_matches` in short-circuit order
     `Version, Rank, TypeCode, Width, ExtraRank`) and `SchemaKernel.rank_in_range` for
     `metadata_ok`, plus `accept_commit` (`SchemaKernel.commit_state`) for the commit marker;
   - `metadata_gate(comm, metadata_ok && commit_result.is_ok(), metadata_ok.then(|| commit_result.err()).flatten(), ...)`:
     - **F18/N5 order deviation**: when `metadata_ok = false`, Rust returns `MetadataMismatch`
       regardless of `commit_state` (including when `d.committed = false`, where
       `findDataset file key = .error (.io .incompleteFile)`);
     - when `metadata_ok = true`:
       - `CommitStateKernel.Incomplete` (`d.committed = false`) returns `IncompleteFile`, matching
         `findDataset file key = .error (.io .incompleteFile)`;
       - `CommitStateKernel.Invalid` returns `InvalidFile` (third corrupt commit word);
       - `CommitStateKernel.Complete` (`d.committed = true`) passes to shape/payload transfer,
         matching `findDataset file key = .ok d.value`. -/
theorem findDataset_final {α : Type} (sem : MpiSemantics k) (file : Hdf5File α) (key : String)
    (linkQueryOk : Fin k → Bool) (r : Fin k) :
    ∃ wQuery : Fin k → Std.I32,
      (∀ s, MpiProtocolKernel.phase_word (linkQueryOk s) = ok (wQuery s)) ∧
      ∀ redQuery : Std.I32,
        [redQuery.val] = sem.allreduceMin (fun s => [(wQuery s).val]) r →
        ∃ allQuery, MpiProtocolKernel.phase_passed redQuery = ok allQuery ∧
          (allQuery = false → (∃ s, linkQueryOk s = false)) ∧
          (allQuery = true →
            ∀ present : Fin k → Bool,
              ∀ minPres maxPres : ℤ,
                [minPres] = sem.allreduceMin (fun s => [if present s then (1 : ℤ) else 0]) r →
                [maxPres] = sem.allreduceMax (fun s => [if present s then (1 : ℤ) else 0]) r →
                if !decide (minPres = 1) then
                  (∃ s, present s = false) ∧
                  ((∀ s, present s = (file.find? fun d => d.link == hexLink key).isSome) →
                    findDataset file key = .error .notFound)
                else
                  (∀ s, present s = true) ∧
                  ∀ d : Dataset α,
                    file.find? (fun e => e.link == hexLink key) = some d →
                    ∀ actual expected : Slice Std.U8,
                      toBytes actual = d.name.toUTF8.data.toList →
                      toBytes expected = key.toUTF8.data.toList →
                      ∃ nameEq, Hdf5ControlKernel.named_bytes_equal actual expected = ok nameEq ∧
                        if !nameEq then
                          d.name ≠ key ∧
                          findDataset file key = .error (.io .metadataMismatch)
                        else
                          d.name = key ∧
                          ∀ (version rank code width extraRank : Slice Std.U64)
                            (ver rv cv wv ev cm : Std.U64)
                            (vglobal vextra : Slice Std.Usize) (vcode : Std.U64) (vwidth : Std.Usize),
                            version.val = [ver] → rank.val = [rv] → code.val = [cv] →
                            width.val = [wv] → extraRank.val = [ev] →
                            ∃ retW retRes,
                              FormatKernel.retired_scalar_width cv = ok retW ∧
                              SerialLayoutKernel.check_retired_scalar version retW.isSome = ok retRes ∧
                              match retRes with
                              | .Err _ =>
                                  IoFormat.hdf5Retired ver.val cv.val = true
                              | .Ok _ =>
                                  IoFormat.hdf5Retired ver.val cv.val = false ∧
                                  ∃ vOk rOk cOk wOk eOk erOk cs,
                                    SerialLayoutKernel.scalar_matches version 4#u64 = ok vOk ∧
                                    SerialLayoutKernel.scalar_matches rank (UScalar.cast .U64 vglobal.len) = ok rOk ∧
                                    SerialLayoutKernel.scalar_matches code vcode = ok cOk ∧
                                    SerialLayoutKernel.scalar_matches width (UScalar.cast .U64 vwidth) = ok wOk ∧
                                    SerialLayoutKernel.scalar_matches extraRank (UScalar.cast .U64 vextra.len) = ok eOk ∧
                                    SchemaKernel.rank_in_range ev = ok erOk ∧
                                    SchemaKernel.commit_state cm = ok cs ∧
                                    let metadataOk := vOk && rOk && cOk && wOk && eOk && erOk;
                                    (metadataOk = false →
                                      (HeaderDecisions.Attributes.matchesView
                                          ⟨ver.val, cm.val, rv.val, cv.val, wv.val, ev.val, true⟩
                                          (requestedOf vglobal vextra vcode vwidth) = false ∨
                                        1024 < ev.val) ∧
                                      -- F18/N5: scalar mismatch overrides commit marker
                                      (d.committed = false →
                                        findDataset file key = .error (.io .incompleteFile))) ∧
                                    (metadataOk = true →
                                      HeaderDecisions.Attributes.matchesView
                                        ⟨ver.val, cm.val, rv.val, cv.val, wv.val, ev.val, true⟩
                                        (requestedOf vglobal vextra vcode vwidth) = true ∧
                                      ev.val ≤ 1024 ∧
                                      match cs with
                                      | .Incomplete =>
                                          HeaderDecisions.acceptCommit cm.val =
                                            .error (.failed .incompleteFile) ∧
                                          (d.committed = false →
                                            findDataset file key = .error (.io .incompleteFile))
                                      | .Invalid =>
                                          HeaderDecisions.acceptCommit cm.val =
                                            .error (.failed .invalidFile)
                                      | .Complete =>
                                          HeaderDecisions.acceptCommit cm.val = .ok () ∧
                                          (d.committed = true →
                                            findDataset file key = .ok d.value))) := by
  obtain ⟨wQuery, hwQuery, hPhaseQuery⟩ := phase_final sem linkQueryOk r
  refine ⟨wQuery, hwQuery, fun redQuery hredQuery => ?_⟩
  refine ⟨Agreement.phase linkQueryOk, hPhaseQuery redQuery hredQuery, ?_, ?_⟩
  · intro hf
    have hnt : ¬ ∀ s, linkQueryOk s = true := fun h => by rw [(Agreement.phase_iff linkQueryOk).mpr h] at hf; cases hf
    push Not at hnt
    obtain ⟨s, hs⟩ := hnt
    exact ⟨s, Bool.eq_false_iff.mpr hs⟩
  · intro _ present minPres maxPres hminPres hmaxPres
    obtain ⟨hallT, _, _⟩ := collective_state_spec sem present r minPres maxPres hminPres hmaxPres
    cases hp : decide (minPres = 1) with
    | false =>
      simp only [Bool.not_false, ↓reduceIte]
      have hnt : ¬ ∀ s, present s = true := fun h => by rw [hallT.mpr h] at hp; cases hp
      push Not at hnt
      obtain ⟨s0, hs0⟩ := hnt
      refine ⟨⟨s0, Bool.eq_false_iff.mpr hs0⟩, fun hcons => ?_⟩
      have hnone : file.find? (fun d => d.link == hexLink key) = none := by
        cases hfd : file.find? (fun d => d.link == hexLink key) with
        | none => rfl
        | some d =>
          have := hcons s0
          rw [hfd] at this
          exact absurd this hs0
      unfold findDataset
      rw [hnone]
    | true =>
      simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      refine ⟨hallT.mp hp, fun d hfind actual expected hact hexp => ?_⟩
      refine ⟨decide (toBytes actual = toBytes expected), named_bytes_equal_spec actual expected, ?_⟩
      cases hnm : decide (toBytes actual = toBytes expected) with
      | false =>
        simp only [Bool.not_false, ↓reduceIte]
        have hne : d.name ≠ key := fun h => by
          have : toBytes actual = toBytes expected := by rw [hact, hexp, h]
          rw [decide_eq_true_eq.mpr this] at hnm; cases hnm
        refine ⟨hne, ?_⟩
        unfold findDataset
        rw [hfind]; simp [hne]
      | true =>
        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
        have hnameEq : d.name = key :=
          (string_eq_iff_utf8 d.name key).mp (by rw [← hact, ← hexp]; exact of_decide_eq_true hnm)
        refine ⟨hnameEq, fun version rank code width extraRank ver rv cv wv ev cm
            vglobal vextra vcode vwidth hver hrv hcv hwv hev => ?_⟩
        obtain ⟨retW, retRes, hretW, hretRes, hretEq⟩ := hdf5Retired_final version cv
        refine ⟨retW, retRes, hretW, hretRes, ?_⟩
        rw [hver] at hretEq
        dsimp only at hretEq
        cases retRes with
        | Err err =>
          cases hret : IoFormat.hdf5Retired ver.val cv.val with
          | true => rfl
          | false => rw [hret] at hretEq; simp at hretEq
        | Ok _ =>
          have hnotRet : IoFormat.hdf5Retired ver.val cv.val = false := by
            cases hret : IoFormat.hdf5Retired ver.val cv.val with
            | false => rfl
            | true => rw [hret] at hretEq; simp at hretEq
          refine ⟨hnotRet, ?_⟩
          have hvOk := slice_one_matches version ver 4#u64 hver
          have hrOk : SerialLayoutKernel.scalar_matches rank (UScalar.cast .U64 vglobal.len) =
              ok (rv.val == vglobal.length) := by
            simpa [cast_u64_val, Slice.len_val] using
              slice_one_matches rank rv (UScalar.cast .U64 vglobal.len) hrv
          have hcOk := slice_one_matches code cv vcode hcv
          have hwOk : SerialLayoutKernel.scalar_matches width (UScalar.cast .U64 vwidth) =
              ok (wv.val == vwidth.val) := by
            simpa [cast_u64_val] using slice_one_matches width wv (UScalar.cast .U64 vwidth) hwv
          have heOk : SerialLayoutKernel.scalar_matches extraRank (UScalar.cast .U64 vextra.len) =
              ok (ev.val == vextra.length) := by
            simpa [cast_u64_val, Slice.len_val] using
              slice_one_matches extraRank ev (UScalar.cast .U64 vextra.len) hev
          have herOk : SchemaKernel.rank_in_range ev = ok (decide (ev.val ≤ 1024)) :=
            (SchemaKernelRefinement.combined_rank_in_range_iff ev 0#u64).1
          obtain ⟨cs, hcs, hacc⟩ := acceptCommit_hdf5_final cm
          refine ⟨_, _, _, _, _, _, cs, hvOk, hrOk, hcOk, hwOk, heOk, herOk, hcs, ?_, ?_⟩
          · intro hmetaFalse
            constructor
            · by_cases her : ev.val ≤ 1024
              · left
                have : ((ver.val == 4) && (rv.val == vglobal.length) && (cv.val == vcode.val) &&
                    (wv.val == vwidth.val) && (ev.val == vextra.length)) = false := by
                  simpa [her] using hmetaFalse
                simpa [HeaderDecisions.Attributes.matchesView, requestedOf, Slice.length] using this
              · right; omega
            · intro hunc
              unfold findDataset
              rw [hfind]; simp [hnameEq, hunc]
          · intro hmetaTrue
            simp only [Bool.and_eq_true, decide_eq_true_eq] at hmetaTrue
            obtain ⟨⟨⟨⟨⟨hv4, hrv'⟩, hcv'⟩, hwv'⟩, hev'⟩, her'⟩ := hmetaTrue
            refine ⟨?_, her', ?_⟩
            · unfold HeaderDecisions.Attributes.matchesView requestedOf
              simp only [List.length_map]
              change ((ver.val == 4) && (rv.val == vglobal.length) && (cv.val == vcode.val) && (wv.val == vwidth.val) && (ev.val == vextra.length)) = true
              have hv4' : (ver.val == 4) = true := hv4
              rw [hv4', hrv', hcv', hwv', hev']
              rfl
            · cases cs with
              | Incomplete =>
                refine ⟨hacc, fun hunc => ?_⟩
                unfold findDataset
                rw [hfind]; simp [hnameEq, hunc]
              | Invalid => exact hacc
              | Complete =>
                refine ⟨hacc, fun hcom => ?_⟩
                unfold findDataset
                rw [hfind]; simp [hnameEq, hcom]

/-! ## 3. `NamedCollections.mpiWrite` (`collections.rs::named_write_collection`) -/

/-- **`NamedCollections.mpiWrite`** (`collections.rs::named_write_collection`, covering both
`write_mpi_named_collection` with `append = false` and `append_mpi_named_collection` with
`append = true`), staged in exact Rust execution order under `MpiSemantics`:
1. `header`: `collection_fixed_header` + `values_equal_u64` (`!hdrEq` returns
   `CollectiveDescriptorMismatch`), then `collection_is_empty` (`count = 0` returns `Empty`);
2. `agree_name`: `valid_named_key_structure` + `valid_utf8` + `agree_phase` (`phase_word`,
   `phase_passed`: `!allValid` returns `InvalidName`), then length `values_equal_u64`,
   `allgather_total`, and `agree_byte_content` (`agreement_chunk_count`,
   `agreement_chunk_bounds`, `bytes_equal_u8`);
3. Remaining prepared steps (`agree_options`, `prepare`, `preflight_path`,
   `prepare_write_payload`, `record`, modeled by `s.prepared`);
4. `open_named_ready` (`nativeOpen (mpiFlags (if append then .update else .write))`);
5. On `append = true`, `check_append_target` (`MpiProtocolKernel.check_append_target`) after
   `scan_file`, then `end` offset representability (`offset + record_len ≤ i64::MAX`);
6. `append_record` (`MpiFile.write`) + `post_cleanup_gate` + `finish_record_commit`
   (`MpiProtocolKernel.record_commit_outcome`), matching `(mpiWrite ...).run before` across every
   stage and matching `s.finish` on every arm (`Committed`, `Primary`, `Cleanup`, and `CommitUncertain`
   when `transfer = .ok () ∧ cleanup = .error _ ∧ markerAttempted = true`). -/
theorem mpiWrite_final {α : Type} (sem : MpiSemantics k) (ranks : Std.U64) (hranks : ranks.val = k)
    (op : Fin k → Std.U64) (count : Fin k → Std.Usize)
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
            (mpiWrite (count r).val append (keys r) value { s with headerOk := false }).run before =
              (.error (.io .collectiveDescriptorMismatch), before)
          else
            (∀ t, (op t).val = (op r).val ∧ (count t).val = (count r).val) ∧
            ∃ isEmpty, MpiProtocolKernel.collection_is_empty (count r) = ok isEmpty ∧
              if isEmpty then
                (count r).val = 0 ∧
                (mpiWrite (count r).val append (keys r) value { s with headerOk := true }).run before =
                  (.error .empty, before)
              else
                0 < (count r).val ∧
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
                        Agreement.agreeName (fun t => toBytes (names t)) r = .error .invalidName ∧
                        (valid r = false →
                          (mpiWrite (count r).val append (keys r) value
                            { s with headerOk := true }).run before = (.error .invalidName, before))
                      else
                        checkName (keys r) = .ok () ∧
                        ∀ lenSlice : Fin k → Slice Std.U64,
                          (∀ t, wireU64 (lenSlice t) = [((names t).length : ℤ)]) →
                          ∀ minLen maxLen : Slice Std.U64,
                            wireU64 minLen = sem.allreduceMin (fun t => wireU64 (lenSlice t)) r →
                            wireU64 maxLen = sem.allreduceMax (fun t => wireU64 (lenSlice t)) r →
                            ∃ lenEq, MpiProtocolKernel.values_equal_u64 minLen maxLen = ok lenEq ∧
                              if !lenEq then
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
                                      Agreement.agreeName (fun t => toBytes (names t)) r =
                                        .error (.io .sizeLimit) ∧
                                      (mpiWrite (count r).val append (keys r) value
                                        { s with headerOk := true, prepared := .error .sizeLimit }).run before =
                                        (.error (.io .sizeLimit), before)
                                  | .Ok _ =>
                                      ∃ chunkCount,
                                        MpiProtocolKernel.agreement_chunk_count (names r).len = ok chunkCount ∧
                                        (∀ c : Std.Usize, c.val < chunkCount.val →
                                          (∀ j < c.val,
                                            chunkAgrees (fun t => toBytes (names t)) (names r).length j) →
                                          ∃ start stop,
                                            MpiProtocolKernel.agreement_chunk_bounds (names r).len c =
                                              ok (start, stop) ∧
                                            ∀ chunk : Fin k → Slice Std.U8,
                                              (∀ t, toBytes (chunk t) =
                                                ((toBytes (names t)).drop start.val).take
                                                  (stop.val - start.val)) →
                                              ∀ minBuf maxBuf : Slice Std.U8,
                                                wireU8 minBuf = sem.allreduceMin (fun t => wireU8 (chunk t)) r →
                                                wireU8 maxBuf = sem.allreduceMax (fun t => wireU8 (chunk t)) r →
                                                ∃ eq, MpiProtocolKernel.bytes_equal_u8 minBuf maxBuf = ok eq ∧
                                                  (eq = true ↔
                                                    chunkAgrees (fun t => toBytes (names t)) (names r).length c.val) ∧
                                                  (eq = false →
                                                    Agreement.agreeName (fun t => toBytes (names t)) r =
                                                      .error (.io .collectivePrecondition) ∧
                                                    (mpiWrite (count r).val append (keys r) value
                                                      { s with headerOk := true, prepared := .error .collectivePrecondition }).run before =
                                                      (.error (.io .collectivePrecondition), before))) ∧
                                        ((∀ c < chunkCount.val,
                                            chunkAgrees (fun t => toBytes (names t)) (names r).length c) →
                                          Agreement.agreeName (fun t => toBytes (names t)) r = .ok () ∧
                                          match s.prepared with
                                          | .error e =>
                                              (mpiWrite (count r).val append (keys r) value
                                                { s with headerOk := true }).run before =
                                                (.error (.io e), before)
                                          | .ok () =>
                                              match nativeOpen
                                                (mpiFlags (if append then .update else .write))
                                                ⟨[], false⟩ s.opens before with
                                              | (some file, true) =>
                                                  ∀ {N : Type} (inst : MpiProtocolKernel.RecordNames N)
                                                    (namesRef : N) (tail size recCount : Std.Usize),
                                                    file.tail = decide (tail.val ≠ size.val) →
                                                    recCount.val = file.entries.length →
                                                    (∀ (i : Std.Usize) (h : i.val < file.entries.length),
                                                      inst.«matches» namesRef i =
                                                        ok (file.entries[i.val].1 == keys r)) →
                                                    ∃ tgt,
                                                      MpiProtocolKernel.check_append_target
                                                        inst tail size namesRef recCount none = ok tgt ∧
                                                      if append then
                                                        match tgt with
                                                        | .Err .InvalidTail =>
                                                            (mpiWrite (count r).val true (keys r) value
                                                              { s with headerOk := true }).run before =
                                                              (.error .invalidTail, some file)
                                                        | .Err .DuplicateName =>
                                                            (mpiWrite (count r).val true (keys r) value
                                                              { s with headerOk := true }).run before =
                                                              (.error .duplicateName, some file)
                                                        | .Err .RecordLimit => False
                                                        | .Ok () =>
                                                            ∀ (endFits markerAttempted : Bool),
                                                              (endFits = false →
                                                                (mpiWrite (count r).val true (keys r) value
                                                                  { s with headerOk := true, transfer := .error .sizeLimit, image := .unchanged }).run before =
                                                                  (.error (.io .sizeLimit), some file)) ∧
                                                              (endFits = true →
                                                                ∃ outcome,
                                                                  MpiProtocolKernel.record_commit_outcome
                                                                    (!s.transfer.isOk) (!s.cleanup.isOk)
                                                                    markerAttempted = ok outcome ∧
                                                                  let nextFile := file.write (keys r) value (if s.transfer.isOk then .committed else s.image);
                                                                  (mpiWrite (count r).val true (keys r) value
                                                                    { s with headerOk := true }).run before =
                                                                    (s.finish, some nextFile) ∧
                                                                  match outcome with
                                                                  | .Committed => s.finish = .ok ()
                                                                  | .Primary => ∃ e, s.transfer = .error e ∧
                                                                      s.finish = .error (.io e)
                                                                  | .Cleanup => ∃ e, s.transfer = .ok () ∧
                                                                      s.cleanup = .error e ∧ s.finish = .error (.io e)
                                                                  | .CommitUncertain =>
                                                                      s.transfer = .ok () ∧ markerAttempted = true ∧
                                                                      ∃ e, s.cleanup = .error e ∧ s.finish = .error (.io e))
                                                      else
                                                        ∀ (endFits markerAttempted : Bool),
                                                          (endFits = false →
                                                            (mpiWrite (count r).val false (keys r) value
                                                              { s with headerOk := true, transfer := .error .sizeLimit, image := .unchanged }).run before =
                                                              (.error (.io .sizeLimit), some file)) ∧
                                                          (endFits = true →
                                                            ∃ outcome,
                                                              MpiProtocolKernel.record_commit_outcome
                                                                (!s.transfer.isOk) (!s.cleanup.isOk)
                                                                markerAttempted = ok outcome ∧
                                                              let nextFile := file.write (keys r) value (if s.transfer.isOk then .committed else s.image);
                                                              (mpiWrite (count r).val false (keys r) value
                                                                { s with headerOk := true }).run before =
                                                                (s.finish, some nextFile) ∧
                                                              match outcome with
                                                              | .Committed => s.finish = .ok ()
                                                              | .Primary => ∃ e, s.transfer = .error e ∧
                                                                  s.finish = .error (.io e)
                                                              | .Cleanup => ∃ e, s.transfer = .ok () ∧
                                                                  s.cleanup = .error e ∧ s.finish = .error (.io e)
                                                              | .CommitUncertain =>
                                                                  s.transfer = .ok () ∧ markerAttempted = true ∧
                                                                  ∃ e, s.cleanup = .error e ∧ s.finish = .error (.io e))
                                              | (file, _) =>
                                                  (mpiWrite (count r).val append (keys r) value
                                                    { s with headerOk := true }).run before =
                                                    (.error (.io .collectivePrecondition), file)) := by
  obtain ⟨fixed, hfix, hprep⟩ := prepare_final (N := 1) (M := 0) sem op count r
  refine ⟨fixed, hfix, fun minHdr maxHdr hminHdr hmaxHdr => ?_⟩
  obtain ⟨hdrEq, hveq, hhdr⟩ := hprep minHdr maxHdr hminHdr hmaxHdr
  refine ⟨hdrEq, hveq, ?_⟩
  cases hdrEq with
  | false =>
    simp only [Bool.not_false, ↓reduceIte]
    rw [mpiWrite_run]; rfl
  | true =>
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hhdr ⊢
    obtain ⟨hsameHdr, isEmpty, hempty, hrest⟩ := hhdr
    refine ⟨hsameHdr, isEmpty, hempty, ?_⟩
    cases isEmpty with
    | true =>
      simp only [↓reduceIte] at hrest ⊢
      refine ⟨hrest.1, ?_⟩
      rw [mpiWrite_run]; simp [hrest.1]
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte] at hrest ⊢
      obtain ⟨hpos, _, _⟩ := hrest
      have hne0 : (count r).val ≠ 0 := Nat.ne_of_gt hpos
      refine ⟨hpos, ?_⟩
      obtain ⟨valid, wValid, hvalAndWord, hagreeCont⟩ := agreeName_final sem ranks hranks names r
      refine ⟨valid, wValid, hvalAndWord, fun redValid hredValid => ?_⟩
      obtain ⟨allValid, hphaseValid, hvalidBranch⟩ := hagreeCont redValid hredValid
      refine ⟨allValid, hphaseValid, ?_⟩
      cases allValid with
      | false =>
        simp only [Bool.not_false, ↓reduceIte] at hvalidBranch ⊢
        refine ⟨hvalidBranch, fun hvr => ?_⟩
        have hvn : IoSession.NamedScan.validName (keys r).toUTF8.data.toList = false := by
          rw [← hvr]; exact validName_of_key_check (names r) (keys r) (valid r) (hkeys r) (hvalAndWord r).1
        rw [mpiWrite_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, checkName, hvn]
      | true =>
        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hvalidBranch ⊢
        have hvrTrue : valid r = true :=
          valid_of_phase_true sem valid wValid r redValid (fun t => (hvalAndWord t).2) hredValid hphaseValid
        have hchkOk : checkName (keys r) = .ok () := by
          have hvTrue : IoSession.NamedScan.validName (keys r).toUTF8.data.toList = true := by
            rw [← hvrTrue]; exact validName_of_key_check (names r) (keys r) (valid r) (hkeys r) (hvalAndWord r).1
          unfold checkName; rw [hvTrue]; rfl
        refine ⟨hchkOk, fun lenSlice hlenSlice minLen maxLen hminLen hmaxLen => ?_⟩
        obtain ⟨lenEq, hlenVeq, hlenBranch⟩ :=
          hvalidBranch lenSlice hlenSlice minLen maxLen hminLen hmaxLen
        refine ⟨lenEq, hlenVeq, ?_⟩
        cases lenEq with
        | false =>
          simp only [Bool.not_false, ↓reduceIte] at hlenBranch ⊢
          refine ⟨hlenBranch, ?_⟩
          rw [mpiWrite_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]
        | true =>
          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hlenBranch ⊢
          obtain ⟨hsameLen, lim, hlim, hlimBranch⟩ := hlenBranch
          refine ⟨hsameLen, lim, hlim, ?_⟩
          cases lim with
          | Err err =>
            refine ⟨hlimBranch, ?_⟩
            rw [mpiWrite_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]
          | Ok total =>
            obtain ⟨_, chunkCount, hcc, _, hchunkStep, hchunkAll⟩ := hlimBranch
            refine ⟨chunkCount, hcc, ?_, ?_⟩
            · intro c hc hprev
              obtain ⟨start, stop, hbounds, _, _, _, hcb⟩ := hchunkStep c hc hprev
              refine ⟨start, stop, hbounds, fun chunk hchunk minBuf maxBuf hminB hmaxB => ?_⟩
              obtain ⟨eq, heq, hiff, hfail⟩ := hcb chunk hchunk minBuf maxBuf hminB hmaxB
              refine ⟨eq, heq, hiff, fun hf => ⟨hfail hf, ?_⟩⟩
              rw [mpiWrite_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]
            · intro hallChunks
              refine ⟨hchunkAll hallChunks, ?_⟩
              cases hprepS : s.prepared with
              | error e =>
                rw [mpiWrite_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]
              | ok u =>
                cases hopen : nativeOpen (mpiFlags (if append then .update else .write))
                    (⟨[], false⟩ : MpiFile α) s.opens before with
                | mk mfile success =>
                cases mfile with
                | none =>
                  rw [mpiWrite_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen]
                | some file =>
                  cases success with
                  | false =>
                    rw [mpiWrite_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen]
                  | true =>
                    intro N inst namesRef tail size recCount htail hrecCount hname
                    obtain ⟨hnonApp, tgt, htgt, htgtRes⟩ :=
                      mpiFileCheckTarget_final inst namesRef file (keys r) tail size recCount
                        htail hrecCount hname
                    refine ⟨tgt, htgt, ?_⟩
                    have hfinishOutcome : ∀ markerAttempted : Bool,
                        ∃ outcome, MpiProtocolKernel.record_commit_outcome
                          (!s.transfer.isOk) (!s.cleanup.isOk) markerAttempted = ok outcome ∧
                        match outcome with
                        | .Committed => s.finish = .ok ()
                        | .Primary => ∃ e, s.transfer = .error e ∧ s.finish = .error (.io e)
                        | .Cleanup => ∃ e, s.transfer = .ok () ∧ s.cleanup = .error e ∧
                            s.finish = .error (.io e)
                        | .CommitUncertain => s.transfer = .ok () ∧ markerAttempted = true ∧
                            ∃ e, s.cleanup = .error e ∧ s.finish = .error (.io e) := by
                      intro ma
                      cases ht : s.transfer with
                      | ok _ =>
                        cases hc : s.cleanup with
                        | ok _ =>
                          cases ma <;>
                            exact ⟨.Committed, rfl, by unfold Steps.finish; rw [ht, hc]; rfl⟩
                        | error ce =>
                          cases ma with
                          | false =>
                            exact ⟨.Cleanup, rfl, ⟨ce, rfl, rfl, by unfold Steps.finish; rw [ht, hc]; rfl⟩⟩
                          | true =>
                            exact ⟨.CommitUncertain, rfl, ⟨rfl, rfl, ce, rfl, by unfold Steps.finish; rw [ht, hc]; rfl⟩⟩
                      | error te =>
                        cases hc : s.cleanup with
                        | ok _ =>
                          cases ma <;>
                            exact ⟨.Primary, rfl, ⟨te, rfl, by unfold Steps.finish; rw [ht]; rfl⟩⟩
                        | error ce =>
                          cases ma <;>
                            exact ⟨.Primary, rfl, ⟨te, rfl, by unfold Steps.finish; rw [ht]; rfl⟩⟩
                    cases append with
                    | true =>
                      simp only [↓reduceIte] at hopen ⊢
                      cases tgt with
                      | Err err =>
                        cases err with
                        | InvalidTail =>
                          rw [mpiWrite_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen, htgtRes]
                        | DuplicateName =>
                          rw [mpiWrite_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen, htgtRes]
                        | RecordLimit => exact htgtRes
                      | Ok _ =>
                        intro endFits markerAttempted
                        refine ⟨fun _ => ?_, fun _ => ?_⟩
                        · rw [mpiWrite_run]
                          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen, htgtRes, Steps.finish, MpiFile.write]
                          rfl
                        · obtain ⟨outcome, hout, hmatch⟩ := hfinishOutcome markerAttempted
                          refine ⟨outcome, hout, ?_, hmatch⟩
                          rw [mpiWrite_run]
                          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen, htgtRes]
                          rfl
                    | false =>
                      simp only [Bool.false_eq_true, ↓reduceIte] at hopen ⊢
                      intro endFits markerAttempted
                      refine ⟨fun _ => ?_, fun _ => ?_⟩
                      · rw [mpiWrite_run]
                        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen, hnonApp, Steps.finish, MpiFile.write]
                        rfl
                      · obtain ⟨outcome, hout, hmatch⟩ := hfinishOutcome markerAttempted
                        refine ⟨outcome, hout, ?_, hmatch⟩
                        rw [mpiWrite_run]
                        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen, hnonApp]
                        rfl

/-! ## 4. `NamedCollections.mpiRead` (`collections.rs::named_read_collection`) -/

/-- **`NamedCollections.mpiRead`** (`collections.rs::named_read_collection`), staged in exact Rust
execution order under `MpiSemantics`:
1. `header`: `collection_fixed_header` + `values_equal_u64` + `collection_is_empty`;
2. `agree_name`: `valid_named_key_structure` + `valid_utf8` + `agree_phase` (`phase_word`,
   `phase_passed`), length `values_equal_u64`, `allgather_total`, and `agree_byte_content`
   (`agreement_chunk_count`, `agreement_chunk_bounds`, `bytes_equal_u8`);
3. Remaining prepared steps (`agree_options`, `prepare_read`, `preflight_path`,
   `prepare_read_target`, modeled by `s.prepared`);
4. `open_named_ready(..., FileOpenMode::Read)` (`nativeOpen (mpiFlags .read)`);
5. `find_matching_record` (`find_record` -> `MpiProtocolKernel.find_record_by_name`, then
   `MpiProtocolKernel.named_record_metadata_matches` for type/width/global/extra):
   - missing name returns `NotFound`, matching `(mpiRead ...).run before`;
   - mismatched record metadata returns `MetadataMismatch` (before payload read), matching
     `mpiRead` with `transfer := .error .metadataMismatch`;
   - matching record proceeds to `read_record_payload` (`s.transfer`) + `post_cleanup_gate`
     (`s.cleanup`), returning `s.finish.map (fun () => val)` and leaving `some file` unchanged. -/
theorem mpiRead_final {α : Type} (sem : MpiSemantics k) (ranks : Std.U64) (hranks : ranks.val = k)
    (op : Fin k → Std.U64) (count : Fin k → Std.Usize)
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
            (mpiRead (count r).val (keys r) { s with headerOk := false }).run before =
              (.error (.io .collectiveDescriptorMismatch), before)
          else
            (∀ t, (op t).val = (op r).val ∧ (count t).val = (count r).val) ∧
            ∃ isEmpty, MpiProtocolKernel.collection_is_empty (count r) = ok isEmpty ∧
              if isEmpty then
                (count r).val = 0 ∧
                (mpiRead (count r).val (keys r) { s with headerOk := true }).run before =
                  (.error .empty, before)
              else
                0 < (count r).val ∧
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
                        Agreement.agreeName (fun t => toBytes (names t)) r = .error .invalidName ∧
                        (valid r = false →
                          (mpiRead (count r).val (keys r) { s with headerOk := true }).run before =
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
                                      Agreement.agreeName (fun t => toBytes (names t)) r =
                                        .error (.io .sizeLimit) ∧
                                      (mpiRead (count r).val (keys r)
                                        { s with headerOk := true, prepared := .error .sizeLimit }).run before =
                                        (.error (.io .sizeLimit), before)
                                  | .Ok _ =>
                                      ∃ chunkCount,
                                        MpiProtocolKernel.agreement_chunk_count (names r).len = ok chunkCount ∧
                                        (∀ c : Std.Usize, c.val < chunkCount.val →
                                          (∀ j < c.val,
                                            chunkAgrees (fun t => toBytes (names t)) (names r).length j) →
                                          ∃ start stop,
                                            MpiProtocolKernel.agreement_chunk_bounds (names r).len c =
                                              ok (start, stop) ∧
                                            ∀ chunk : Fin k → Slice Std.U8,
                                              (∀ t, toBytes (chunk t) =
                                                ((toBytes (names t)).drop start.val).take
                                                  (stop.val - start.val)) →
                                              ∀ minBuf maxBuf : Slice Std.U8,
                                                wireU8 minBuf = sem.allreduceMin (fun t => wireU8 (chunk t)) r →
                                                wireU8 maxBuf = sem.allreduceMax (fun t => wireU8 (chunk t)) r →
                                                ∃ eq, MpiProtocolKernel.bytes_equal_u8 minBuf maxBuf = ok eq ∧
                                                  (eq = true ↔
                                                    chunkAgrees (fun t => toBytes (names t)) (names r).length c.val) ∧
                                                  (eq = false →
                                                    Agreement.agreeName (fun t => toBytes (names t)) r =
                                                      .error (.io .collectivePrecondition) ∧
                                                    (mpiRead (count r).val (keys r)
                                                      { s with headerOk := true, prepared := .error .collectivePrecondition }).run before =
                                                      (.error (.io .collectivePrecondition), before))) ∧
                                        ((∀ c < chunkCount.val,
                                            chunkAgrees (fun t => toBytes (names t)) (names r).length c) →
                                          Agreement.agreeName (fun t => toBytes (names t)) r = .ok () ∧
                                          match s.prepared with
                                          | .error e =>
                                              (mpiRead (count r).val (keys r)
                                                { s with headerOk := true }).run before =
                                                (.error (.io e), before)
                                          | .ok () =>
                                              match nativeOpen (mpiFlags .read) ⟨[], false⟩ s.opens before with
                                              | (some file, true) =>
                                                  ∀ {N : Type} (inst : MpiProtocolKernel.RecordNames N)
                                                    (namesRef : N) (recCount : Std.Usize),
                                                    recCount.val = file.entries.length →
                                                    (∀ (i : Std.Usize) (h : i.val < file.entries.length),
                                                      inst.«matches» namesRef i =
                                                        ok ((file.entries[i.val]'h).1 == keys r)) →
                                                    ∃ idx,
                                                      MpiProtocolKernel.find_record_by_name
                                                        inst namesRef recCount = ok idx ∧
                                                      match idx with
                                                      | none =>
                                                          (mpiRead (count r).val (keys r)
                                                            { s with headerOk := true }).run before =
                                                            (.error .notFound, some file)
                                                      | some i =>
                                                          ∃ hi : i.val < file.entries.length,
                                                            ∀ (recTyp expTyp : Std.U64)
                                                              (recWidth expWidth : Std.Usize)
                                                              (recGlobal expGlobal recExtra expExtra : Slice Std.Usize),
                                                              ∃ metaOk,
                                                                MpiProtocolKernel.named_record_metadata_matches
                                                                  recTyp recWidth recGlobal recExtra
                                                                  expTyp expWidth expGlobal expExtra =
                                                                  ok metaOk ∧
                                                                if !metaOk then
                                                                  (mpiRead (count r).val (keys r)
                                                                    { s with headerOk := true, transfer := .error .metadataMismatch }).run before =
                                                                    (.error (.io .metadataMismatch), some file)
                                                                else
                                                                  (recTyp.val = expTyp.val ∧
                                                                    recWidth.val = expWidth.val ∧
                                                                    vals recGlobal = vals expGlobal ∧
                                                                    vals recExtra = vals expExtra) ∧
                                                                  (mpiRead (count r).val (keys r)
                                                                    { s with headerOk := true }).run before =
                                                                    (match s.finish with
                                                                      | .error e => .error e
                                                                      | .ok _ => .ok (file.entries[i.val]'hi).2,
                                                                     some file)
                                              | (file, _) =>
                                                  (mpiRead (count r).val (keys r)
                                                    { s with headerOk := true }).run before =
                                                    (.error (.io .collectivePrecondition), file)) := by
  obtain ⟨fixed, hfix, hprep⟩ := prepare_final (N := 1) (M := 0) sem op count r
  refine ⟨fixed, hfix, fun minHdr maxHdr hminHdr hmaxHdr => ?_⟩
  obtain ⟨hdrEq, hveq, hhdr⟩ := hprep minHdr maxHdr hminHdr hmaxHdr
  refine ⟨hdrEq, hveq, ?_⟩
  cases hdrEq with
  | false =>
    simp only [Bool.not_false, ↓reduceIte]
    rw [mpiRead_run]; rfl
  | true =>
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hhdr ⊢
    obtain ⟨hsameHdr, isEmpty, hempty, hrest⟩ := hhdr
    refine ⟨hsameHdr, isEmpty, hempty, ?_⟩
    cases isEmpty with
    | true =>
      simp only [↓reduceIte] at hrest ⊢
      refine ⟨hrest.1, ?_⟩
      rw [mpiRead_run]; simp [hrest.1]
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte] at hrest ⊢
      obtain ⟨hpos, _, _⟩ := hrest
      have hne0 : (count r).val ≠ 0 := Nat.ne_of_gt hpos
      refine ⟨hpos, ?_⟩
      obtain ⟨valid, wValid, hvalAndWord, hagreeCont⟩ := agreeName_final sem ranks hranks names r
      refine ⟨valid, wValid, hvalAndWord, fun redValid hredValid => ?_⟩
      obtain ⟨allValid, hphaseValid, hvalidBranch⟩ := hagreeCont redValid hredValid
      refine ⟨allValid, hphaseValid, ?_⟩
      cases allValid with
      | false =>
        simp only [Bool.not_false, ↓reduceIte] at hvalidBranch ⊢
        refine ⟨hvalidBranch, fun hvr => ?_⟩
        have hvn : IoSession.NamedScan.validName (keys r).toUTF8.data.toList = false := by
          rw [← hvr]; exact validName_of_key_check (names r) (keys r) (valid r) (hkeys r) (hvalAndWord r).1
        rw [mpiRead_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, checkName, hvn]
      | true =>
        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hvalidBranch ⊢
        have hvrTrue : valid r = true :=
          valid_of_phase_true sem valid wValid r redValid (fun t => (hvalAndWord t).2) hredValid hphaseValid
        have hchkOk : checkName (keys r) = .ok () := by
          have hvTrue : IoSession.NamedScan.validName (keys r).toUTF8.data.toList = true := by
            rw [← hvrTrue]; exact validName_of_key_check (names r) (keys r) (valid r) (hkeys r) (hvalAndWord r).1
          unfold checkName; rw [hvTrue]; rfl
        refine ⟨hchkOk, fun lenSlice hlenSlice minLen maxLen hminLen hmaxLen => ?_⟩
        obtain ⟨lenEq, hlenVeq, hlenBranch⟩ :=
          hvalidBranch lenSlice hlenSlice minLen maxLen hminLen hmaxLen
        refine ⟨lenEq, hlenVeq, ?_⟩
        cases lenEq with
        | false =>
          simp only [Bool.not_false, ↓reduceIte] at hlenBranch ⊢
          refine ⟨hlenBranch, ?_⟩
          rw [mpiRead_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]
        | true =>
          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hlenBranch ⊢
          obtain ⟨hsameLen, lim, hlim, hlimBranch⟩ := hlenBranch
          refine ⟨hsameLen, lim, hlim, ?_⟩
          cases lim with
          | Err _ =>
            refine ⟨hlimBranch, ?_⟩
            rw [mpiRead_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]
          | Ok _ =>
            obtain ⟨_, chunkCount, hcc, _, hchunkStep, hchunkAll⟩ := hlimBranch
            refine ⟨chunkCount, hcc, ?_, ?_⟩
            · intro c hc hprev
              obtain ⟨start, stop, hbounds, _, _, _, hcb⟩ := hchunkStep c hc hprev
              refine ⟨start, stop, hbounds, fun chunk hchunk minBuf maxBuf hminB hmaxB => ?_⟩
              obtain ⟨eq, heq, hiff, hfail⟩ := hcb chunk hchunk minBuf maxBuf hminB hmaxB
              refine ⟨eq, heq, hiff, fun hf => ⟨hfail hf, ?_⟩⟩
              rw [mpiRead_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]
            · intro hallChunks
              refine ⟨hchunkAll hallChunks, ?_⟩
              cases hprepS : s.prepared with
              | error e =>
                rw [mpiRead_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]
              | ok _ =>
                cases hopen : nativeOpen (mpiFlags .read) (⟨[], false⟩ : MpiFile α) s.opens before with
                | mk mfile success =>
                cases mfile with
                | none =>
                  rw [mpiRead_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen]
                | some file =>
                  cases success with
                  | false =>
                    rw [mpiRead_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen]
                  | true =>
                    intro N inst namesRef recCount hrecCount hname
                    obtain ⟨idx, hidx, hfind⟩ :=
                      mpiFileFind_final inst namesRef file (keys r) recCount hrecCount hname
                    refine ⟨idx, hidx, ?_⟩
                    cases idx with
                    | none =>
                      rw [mpiRead_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen, hfind]
                    | some i =>
                      obtain ⟨hi, hfound⟩ := hfind
                      refine ⟨hi, fun recTyp expTyp recWidth expWidth recGlobal expGlobal recExtra expExtra => ?_⟩
                      refine ⟨_, named_record_metadata_matches_spec recTyp recWidth recGlobal recExtra
                        expTyp expWidth expGlobal expExtra, ?_⟩
                      cases hm : decide (recTyp.val = expTyp.val ∧ recWidth.val = expWidth.val ∧
                          vals recGlobal = vals expGlobal ∧ vals recExtra = vals expExtra) with
                      | false =>
                        simp only [Bool.not_false, ↓reduceIte]
                        rw [mpiRead_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen, hfound, Steps.finish]; rfl
                      | true =>
                        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
                        refine ⟨of_decide_eq_true hm, ?_⟩
                        rw [mpiRead_run]
                        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen, hfound]
                        change (match s.finish with | Except.error e => (Except.error e, some file) | Except.ok _ => (Except.ok _, some file)) = _
                        cases s.finish <;> rfl

/-! ## 5. `NamedCollections.hdf5Write` (`collections.rs::hdf5_named_write`) -/

/-- **`NamedCollections.hdf5Write`** (`collections.rs::hdf5_named_write`, covering both
`write_hdf5_named_collection` with `append = false` and `append_hdf5_named_collection` with
`append = true`), staged in exact Rust execution order under `MpiSemantics`:
1. `header` (`collection_fixed_header`, `values_equal_u64`, `collection_is_empty`);
2. `agree_name` (`valid_named_key_structure`, `valid_utf8`, `phase_word`, `phase_passed`, length
   `values_equal_u64`, `allgather_total`, `agreement_chunk_count`, `agreement_chunk_bounds`,
   `bytes_equal_u8`);
3. Prepared steps (`validate_controls`, `prepare`, `agree_filter_capability`, and
   `named_link_component` -> `Hdf5ControlKernel.push_hex_link` writing `hexLink key`);
4. When `append = true`, `check_named_absent` (`Hdf5ControlKernel.classify_named_link_absence`,
   composing `checkAbsent_final`);
5. `write_hdf5_inner`'s `preflight_hdf5` (`writePreflight`, staged right after `check_named_absent`
   where Rust runs it), then `with_open_hdf5` (`openFile (if append then mpiFlags .update else
   hdf5CreateFlags)`), `writeDataset`, and `s.finish`. -/
theorem hdf5Write_final {α : Type} (sem : MpiSemantics k) (ranks : Std.U64) (hranks : ranks.val = k)
    (op : Fin k → Std.U64) (count : Fin k → Std.Usize)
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
            (hdf5Write (count r).val append (keys r) value { s with headerOk := false }).run before =
              (.error (.io .collectiveDescriptorMismatch), before)
          else
            (∀ t, (op t).val = (op r).val ∧ (count t).val = (count r).val) ∧
            ∃ isEmpty, MpiProtocolKernel.collection_is_empty (count r) = ok isEmpty ∧
              if isEmpty then
                (count r).val = 0 ∧
                (hdf5Write (count r).val append (keys r) value { s with headerOk := true }).run before =
                  (.error .empty, before)
              else
                0 < (count r).val ∧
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
                        Agreement.agreeName (fun t => toBytes (names t)) r = .error .invalidName ∧
                        (valid r = false →
                          (hdf5Write (count r).val append (keys r) value
                            { s with headerOk := true }).run before = (.error .invalidName, before))
                      else
                        checkName (keys r) = .ok () ∧
                        ∀ lenSlice : Fin k → Slice Std.U64,
                          (∀ t, wireU64 (lenSlice t) = [((names t).length : ℤ)]) →
                          ∀ minLen maxLen : Slice Std.U64,
                            wireU64 minLen = sem.allreduceMin (fun t => wireU64 (lenSlice t)) r →
                            wireU64 maxLen = sem.allreduceMax (fun t => wireU64 (lenSlice t)) r →
                            ∃ lenEq, MpiProtocolKernel.values_equal_u64 minLen maxLen = ok lenEq ∧
                              if !lenEq then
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
                                      Agreement.agreeName (fun t => toBytes (names t)) r =
                                        .error (.io .sizeLimit) ∧
                                      (hdf5Write (count r).val append (keys r) value
                                        { s with headerOk := true, prepared := .error .sizeLimit }).run before =
                                        (.error (.io .sizeLimit), before)
                                  | .Ok _ =>
                                      ∃ chunkCount,
                                        MpiProtocolKernel.agreement_chunk_count (names r).len = ok chunkCount ∧
                                        (∀ c : Std.Usize, c.val < chunkCount.val →
                                          (∀ j < c.val,
                                            chunkAgrees (fun t => toBytes (names t)) (names r).length j) →
                                          ∃ start stop,
                                            MpiProtocolKernel.agreement_chunk_bounds (names r).len c =
                                              ok (start, stop) ∧
                                            ∀ chunk : Fin k → Slice Std.U8,
                                              (∀ t, toBytes (chunk t) =
                                                ((toBytes (names t)).drop start.val).take
                                                  (stop.val - start.val)) →
                                              ∀ minBuf maxBuf : Slice Std.U8,
                                                wireU8 minBuf = sem.allreduceMin (fun t => wireU8 (chunk t)) r →
                                                wireU8 maxBuf = sem.allreduceMax (fun t => wireU8 (chunk t)) r →
                                                ∃ eq, MpiProtocolKernel.bytes_equal_u8 minBuf maxBuf = ok eq ∧
                                                  (eq = true ↔
                                                    chunkAgrees (fun t => toBytes (names t)) (names r).length c.val) ∧
                                                  (eq = false →
                                                    Agreement.agreeName (fun t => toBytes (names t)) r =
                                                      .error (.io .collectivePrecondition) ∧
                                                    (hdf5Write (count r).val append (keys r) value
                                                      { s with headerOk := true, prepared := .error .collectivePrecondition }).run before =
                                                      (.error (.io .collectivePrecondition), before))) ∧
                                        ((∀ c < chunkCount.val,
                                            chunkAgrees (fun t => toBytes (names t)) (names r).length c) →
                                          Agreement.agreeName (fun t => toBytes (names t)) r = .ok () ∧
                                          match s.prepared with
                                          | .error e =>
                                              (hdf5Write (count r).val append (keys r) value
                                                { s with headerOk := true }).run before =
                                                (.error (.io e), before)
                                          | .ok () =>
                                              ∀ (out : alloc.vec.Vec Std.U8), out.length = 0 →
                                                ∃ out', Hdf5ControlKernel.push_hex_link (names r) out = ok out' ∧
                                                  vecBytes out' = hexLink (keys r) ∧
                                                  0 ∉ vecBytes out' ∧
                                                  if append then
                                                    match nativeOpen (mpiFlags .update) ([] : Hdf5File α) s.opens before with
                                                    | (some file, true) =>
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
                                                              | .Mixed => ∃ s1 s2, existsFlag s1 ≠ existsFlag s2
                                                              | .Duplicate =>
                                                                  ((∀ t, existsFlag t = file.any (fun d => d.link == hexLink (keys r))) →
                                                                    (hdf5Write (count r).val true (keys r) value
                                                                      { s with headerOk := true }).run before =
                                                                      (.error .duplicateName, some file))
                                                              | .Absent =>
                                                                  ((∀ t, existsFlag t = file.any (fun d => d.link == hexLink (keys r))) →
                                                                    ∀ writePreflight : Except Failure Unit,
                                                                      match writePreflight with
                                                                      | .error e =>
                                                                          (hdf5Write (count r).val true (keys r) value
                                                                            { s with headerOk := true, prepared := .error e }).run before =
                                                                            (.error (.io e), before)
                                                                      | .ok () =>
                                                                          (hdf5Write (count r).val true (keys r) value
                                                                            { s with headerOk := true }).run before =
                                                                            (s.finish,
                                                                              some (writeDataset file (keys r) value
                                                                                (if s.transfer.isOk then .committed else s.image))))
                                                    | (file, _) =>
                                                        (hdf5Write (count r).val true (keys r) value
                                                          { s with headerOk := true }).run before =
                                                          (.error (.io .collectivePrecondition), file)
                                                  else
                                                    ∀ writePreflight : Except Failure Unit,
                                                      match writePreflight with
                                                      | .error e =>
                                                          (hdf5Write (count r).val false (keys r) value
                                                            { s with headerOk := true, prepared := .error e }).run before =
                                                            (.error (.io e), before)
                                                      | .ok () =>
                                                          match nativeOpen hdf5CreateFlags ([] : Hdf5File α) s.opens before with
                                                          | (some file, true) =>
                                                              (hdf5Write (count r).val false (keys r) value
                                                                { s with headerOk := true }).run before =
                                                                (s.finish,
                                                                  some (writeDataset file (keys r) value
                                                                    (if s.transfer.isOk then .committed else s.image)))
                                                          | (file, _) =>
                                                              (hdf5Write (count r).val false (keys r) value
                                                                { s with headerOk := true }).run before =
                                                                (.error (.io .collectivePrecondition), file)) := by
  obtain ⟨fixed, hfix, hprep⟩ := prepare_final (N := 1) (M := 0) sem op count r
  refine ⟨fixed, hfix, fun minHdr maxHdr hminHdr hmaxHdr => ?_⟩
  obtain ⟨hdrEq, hveq, hhdr⟩ := hprep minHdr maxHdr hminHdr hmaxHdr
  refine ⟨hdrEq, hveq, ?_⟩
  cases hdrEq with
  | false =>
    simp only [Bool.not_false, ↓reduceIte]
    rw [hdf5Write_run]; rfl
  | true =>
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hhdr ⊢
    obtain ⟨hsameHdr, isEmpty, hempty, hrest⟩ := hhdr
    refine ⟨hsameHdr, isEmpty, hempty, ?_⟩
    cases isEmpty with
    | true =>
      simp only [↓reduceIte] at hrest ⊢
      refine ⟨hrest.1, ?_⟩
      rw [hdf5Write_run]; simp [hrest.1]
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte] at hrest ⊢
      obtain ⟨hpos, _, _⟩ := hrest
      have hne0 : (count r).val ≠ 0 := Nat.ne_of_gt hpos
      refine ⟨hpos, ?_⟩
      obtain ⟨valid, wValid, hvalAndWord, hagreeCont⟩ := agreeName_final sem ranks hranks names r
      refine ⟨valid, wValid, hvalAndWord, fun redValid hredValid => ?_⟩
      obtain ⟨allValid, hphaseValid, hvalidBranch⟩ := hagreeCont redValid hredValid
      refine ⟨allValid, hphaseValid, ?_⟩
      cases allValid with
      | false =>
        simp only [Bool.not_false, ↓reduceIte] at hvalidBranch ⊢
        refine ⟨hvalidBranch, fun hvr => ?_⟩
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
          have hteq : okN = true := ok_inj (hokN.symm.trans hstrTrue)
          exact (hokT hteq).1
        refine ⟨hchkOk, fun lenSlice hlenSlice minLen maxLen hminLen hmaxLen => ?_⟩
        obtain ⟨lenEq, hlenVeq, hlenBranch⟩ :=
          hvalidBranch lenSlice hlenSlice minLen maxLen hminLen hmaxLen
        refine ⟨lenEq, hlenVeq, ?_⟩
        cases lenEq with
        | false =>
          simp only [Bool.not_false, ↓reduceIte] at hlenBranch ⊢
          refine ⟨hlenBranch, ?_⟩
          rw [hdf5Write_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]
        | true =>
          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hlenBranch ⊢
          obtain ⟨hsameLen, lim, hlim, hlimBranch⟩ := hlenBranch
          refine ⟨hsameLen, lim, hlim, ?_⟩
          cases lim with
          | Err _ =>
            refine ⟨hlimBranch, ?_⟩
            rw [hdf5Write_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]
          | Ok _ =>
            obtain ⟨_, chunkCount, hcc, _, hchunkStep, hchunkAll⟩ := hlimBranch
            refine ⟨chunkCount, hcc, ?_, ?_⟩
            · intro c hc hprev
              obtain ⟨start, stop, hbounds, _, _, _, hcb⟩ := hchunkStep c hc hprev
              refine ⟨start, stop, hbounds, fun chunk hchunk minBuf maxBuf hminB hmaxB => ?_⟩
              obtain ⟨eq, heq, hiff, hfail⟩ := hcb chunk hchunk minBuf maxBuf hminB hmaxB
              refine ⟨eq, heq, hiff, fun hf => ⟨hfail hf, ?_⟩⟩
              rw [hdf5Write_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]
            · intro hallChunks
              refine ⟨hchunkAll hallChunks, ?_⟩
              cases hprepS : s.prepared with
              | error e =>
                rw [hdf5Write_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]
              | ok _ =>
                intro out hout
                obtain ⟨okN, hokN, _, hokT⟩ := hexLink_final (keys r) (names r) (hkeys r) true
                have hteq : okN = true := ok_inj (hokN.symm.trans hstrTrue)
                obtain ⟨_, _, _, _, hpushAll⟩ := hokT hteq
                obtain ⟨out', hpush, _, _, hvec, hnz⟩ := hpushAll rfl out hout
                refine ⟨out', hpush, hvec, hnz, ?_⟩
                cases append with
                | true =>
                  simp only [↓reduceIte]
                  cases hopen : nativeOpen (mpiFlags .update) ([] : Hdf5File α) s.opens before with
                  | mk mfile success =>
                  cases mfile with
                  | none =>
                    have hchkFail : (checkAbsent true (keys r) s.opens).run before =
                        (.error (.io .collectivePrecondition), none) :=
                      run_error (openFile_error hopen (.inl rfl))
                    rw [hdf5Write_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hchkFail]
                  | some file =>
                    cases success with
                    | false =>
                      have hchkFail : (checkAbsent true (keys r) s.opens).run before =
                          (.error (.io .collectivePrecondition), some file) :=
                        run_error (openFile_error hopen (.inr rfl))
                      rw [hdf5Write_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hchkFail]
                    | true =>
                      intro existsFlag minEx maxEx hminEx hmaxEx
                      obtain ⟨hallT, hmix, hallF⟩ :=
                        collective_state_spec sem existsFlag r minEx maxEx hminEx hmaxEx
                      refine ⟨_, classify_named_link_absence_spec _ _, ?_⟩
                      cases hm : decide (maxEx = 1 ∧ minEx = 0) with
                      | true =>
                        simp only [↓reduceIte]; exact hmix.mp hm
                      | false =>
                        simp only [Bool.false_eq_true, ↓reduceIte]
                        cases ha : decide (minEx = 1) with
                        | true =>
                          simp only [↓reduceIte]
                          intro hcons
                          have hany : file.any (fun d => d.link == hexLink (keys r)) = true := by
                            rw [← hcons 0]; exact hallT.mp ha 0
                          have hchkDup : (checkAbsent true (keys r) s.opens).run before =
                              (.error .duplicateName, some file) := by
                            have := run_ok (openFile_ok hopen) (f := fun f =>
                              check (if f.any (fun d => d.link == hexLink (keys r))
                                then .error .duplicateName else .ok ()))
                            change (openFile (mpiFlags .update) [] s.opens >>= _).run before = _
                            rw [this, hany]; rfl
                          rw [hdf5Write_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hchkDup]
                        | false =>
                          simp only [Bool.false_eq_true, ↓reduceIte]
                          intro hcons writePreflight
                          have hany : file.any (fun d => d.link == hexLink (keys r)) = false := by
                            rw [← hcons 0]; exact hallF.mp ⟨ha, hm⟩ 0
                          have hbf : before = some file := open_existing [] s.opens before file hopen
                          have hchkPass : (checkAbsent true (keys r) s.opens).run before =
                              (.ok (), some file) := by
                            have := run_ok (openFile_ok hopen) (f := fun f =>
                              check (if f.any (fun d => d.link == hexLink (keys r))
                                then .error .duplicateName else .ok ()))
                            change (openFile (mpiFlags .update) [] s.opens >>= _).run before = _
                            rw [this, hany]; rfl
                          cases writePreflight with
                          | error e =>
                            dsimp only
                            rw [hdf5Write_run]
                            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]
                          | ok _ =>
                            rw [hdf5Write_run]
                            have hopen2 : nativeOpen (mpiFlags .update) ([] : Hdf5File α) s.opens
                                (some file) = (some file, true) := by
                              simpa only [hbf] using hopen
                            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hchkPass, hopen2]
                            rfl
                | false =>
                  simp only [Bool.false_eq_true, ↓reduceIte]
                  intro writePreflight
                  cases writePreflight with
                  | error e =>
                    dsimp only
                    rw [hdf5Write_run]
                    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]
                  | ok _ =>
                    have hchkF : (checkAbsent false (keys r) s.opens).run before = (.ok (), before) := rfl
                    cases hopen : nativeOpen hdf5CreateFlags ([] : Hdf5File α) s.opens before with
                    | mk mfile success =>
                    cases mfile with
                    | none =>
                      rw [hdf5Write_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hchkF, hopen]
                    | some file =>
                      cases success with
                      | false =>
                        rw [hdf5Write_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hchkF, hopen]
                      | true =>
                        rw [hdf5Write_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hchkF, hopen]
                        rfl

/-! ## 6. `NamedCollections.hdf5Read` (`collections.rs::hdf5_named_read`) -/

/-- **`NamedCollections.hdf5Read`** (`collections.rs::hdf5_named_read`), staged in exact Rust
execution order under `MpiSemantics`:
1. `header` (`collection_fixed_header`, `values_equal_u64`, `collection_is_empty`);
2. `agree_name` (`valid_named_key_structure`, `valid_utf8`, `phase_word`, `phase_passed`, length
   `values_equal_u64`, `allgather_total`, `agreement_chunk_count`, `agreement_chunk_bounds`,
   `bytes_equal_u8`);
3. Prepared steps (`validate_controls`, `prepare_read`, `agree_filter_capability`,
   `named_link_component` -> `Hdf5ControlKernel.push_hex_link`, and `preflight_hdf5`, modeled by
   `s.prepared`);
4. `with_open_hdf5(..., write = false, update = false)` (`openFile (mpiFlags .read)`);
5. `read_hdf5_inner`'s lookup, original-name (`Hdf5ControlKernel.named_bytes_equal`), retired
   scalar (`FormatKernel.retired_scalar_width` + `SerialLayoutKernel.check_retired_scalar`),
   scalar attributes (`SerialLayoutKernel.scalar_matches` x5 + `SchemaKernel.rank_in_range`),
   and commit marker (`SchemaKernel.commit_state`) gates (composing `findDataset_final`, including
   F18/N5 precedence and `UnsupportedScalar` / `InvalidFile`), followed by payload transfer and
   `post_read_cleanup` (`s.finish`), matching `(hdf5Read ...).run before`. -/
theorem hdf5Read_final {α : Type} (sem : MpiSemantics k) (ranks : Std.U64) (hranks : ranks.val = k)
    (op : Fin k → Std.U64) (count : Fin k → Std.Usize)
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
            (hdf5Read (count r).val (keys r) { s with headerOk := false }).run before =
              (.error (.io .collectiveDescriptorMismatch), before)
          else
            (∀ t, (op t).val = (op r).val ∧ (count t).val = (count r).val) ∧
            ∃ isEmpty, MpiProtocolKernel.collection_is_empty (count r) = ok isEmpty ∧
              if isEmpty then
                (count r).val = 0 ∧
                (hdf5Read (count r).val (keys r) { s with headerOk := true }).run before =
                  (.error .empty, before)
              else
                0 < (count r).val ∧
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
                        Agreement.agreeName (fun t => toBytes (names t)) r = .error .invalidName ∧
                        (valid r = false →
                          (hdf5Read (count r).val (keys r) { s with headerOk := true }).run before =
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
                                      Agreement.agreeName (fun t => toBytes (names t)) r =
                                        .error (.io .sizeLimit) ∧
                                      (hdf5Read (count r).val (keys r)
                                        { s with headerOk := true, prepared := .error .sizeLimit }).run before =
                                        (.error (.io .sizeLimit), before)
                                  | .Ok _ =>
                                      ∃ chunkCount,
                                        MpiProtocolKernel.agreement_chunk_count (names r).len = ok chunkCount ∧
                                        (∀ c : Std.Usize, c.val < chunkCount.val →
                                          (∀ j < c.val,
                                            chunkAgrees (fun t => toBytes (names t)) (names r).length j) →
                                          ∃ start stop,
                                            MpiProtocolKernel.agreement_chunk_bounds (names r).len c =
                                              ok (start, stop) ∧
                                            ∀ chunk : Fin k → Slice Std.U8,
                                              (∀ t, toBytes (chunk t) =
                                                ((toBytes (names t)).drop start.val).take
                                                  (stop.val - start.val)) →
                                              ∀ minBuf maxBuf : Slice Std.U8,
                                                wireU8 minBuf = sem.allreduceMin (fun t => wireU8 (chunk t)) r →
                                                wireU8 maxBuf = sem.allreduceMax (fun t => wireU8 (chunk t)) r →
                                                ∃ eq, MpiProtocolKernel.bytes_equal_u8 minBuf maxBuf = ok eq ∧
                                                  (eq = true ↔
                                                    chunkAgrees (fun t => toBytes (names t)) (names r).length c.val) ∧
                                                  (eq = false →
                                                    Agreement.agreeName (fun t => toBytes (names t)) r =
                                                      .error (.io .collectivePrecondition) ∧
                                                    (hdf5Read (count r).val (keys r)
                                                      { s with headerOk := true, prepared := .error .collectivePrecondition }).run before =
                                                      (.error (.io .collectivePrecondition), before))) ∧
                                        ((∀ c < chunkCount.val,
                                            chunkAgrees (fun t => toBytes (names t)) (names r).length c) →
                                          Agreement.agreeName (fun t => toBytes (names t)) r = .ok () ∧
                                          match s.prepared with
                                          | .error e =>
                                              (hdf5Read (count r).val (keys r)
                                                { s with headerOk := true }).run before =
                                                (.error (.io e), before)
                                          | .ok () =>
                                              ∀ (out : alloc.vec.Vec Std.U8), out.length = 0 →
                                                ∃ out', Hdf5ControlKernel.push_hex_link (names r) out = ok out' ∧
                                                  vecBytes out' = hexLink (keys r) ∧
                                                  0 ∉ vecBytes out' ∧
                                                  match nativeOpen (mpiFlags .read) ([] : Hdf5File α) s.opens before with
                                                  | (some file, true) =>
                                                      ∀ present : Fin k → Bool,
                                                        ∀ minPres maxPres : ℤ,
                                                          [minPres] = sem.allreduceMin
                                                            (fun t => [if present t then (1 : ℤ) else 0]) r →
                                                          [maxPres] = sem.allreduceMax
                                                            (fun t => [if present t then (1 : ℤ) else 0]) r →
                                                          if !decide (minPres = 1) then
                                                            ((∀ t, present t =
                                                                (file.find? fun d => d.link == hexLink (keys r)).isSome) →
                                                              (hdf5Read (count r).val (keys r)
                                                                { s with headerOk := true }).run before =
                                                                (.error .notFound, some file))
                                                          else
                                                            ∀ d : Dataset α,
                                                              file.find? (fun e => e.link == hexLink (keys r)) = some d →
                                                              ∀ actual expected : Slice Std.U8,
                                                                toBytes actual = d.name.toUTF8.data.toList →
                                                                toBytes expected = (keys r).toUTF8.data.toList →
                                                                ∃ nameEq,
                                                                  Hdf5ControlKernel.named_bytes_equal actual expected = ok nameEq ∧
                                                                  if !nameEq then
                                                                    (hdf5Read (count r).val (keys r)
                                                                      { s with headerOk := true }).run before =
                                                                      (.error (.io .metadataMismatch), some file)
                                                                  else
                                                                    ∀ (version rank code width extraRank : Slice Std.U64)
                                                                      (ver rv cv wv ev cm : Std.U64)
                                                                      (vglobal vextra : Slice Std.Usize)
                                                                      (vcode : Std.U64) (vwidth : Std.Usize),
                                                                      version.val = [ver] → rank.val = [rv] →
                                                                      code.val = [cv] → width.val = [wv] →
                                                                      extraRank.val = [ev] →
                                                                      ∃ retW retRes,
                                                                        FormatKernel.retired_scalar_width cv = ok retW ∧
                                                                        SerialLayoutKernel.check_retired_scalar version retW.isSome = ok retRes ∧
                                                                        match retRes with
                                                                        | .Err _ =>
                                                                            IoFormat.hdf5Retired ver.val cv.val = true
                                                                        | .Ok _ =>
                                                                            ∃ vOk rOk cOk wOk eOk erOk cs,
                                                                              SerialLayoutKernel.scalar_matches version 4#u64 = ok vOk ∧
                                                                              SerialLayoutKernel.scalar_matches rank (UScalar.cast .U64 vglobal.len) = ok rOk ∧
                                                                              SerialLayoutKernel.scalar_matches code vcode = ok cOk ∧
                                                                              SerialLayoutKernel.scalar_matches width (UScalar.cast .U64 vwidth) = ok wOk ∧
                                                                              SerialLayoutKernel.scalar_matches extraRank (UScalar.cast .U64 vextra.len) = ok eOk ∧
                                                                              SchemaKernel.rank_in_range ev = ok erOk ∧
                                                                              SchemaKernel.commit_state cm = ok cs ∧
                                                                              let metadataOk := vOk && rOk && cOk && wOk && eOk && erOk;
                                                                              (metadataOk = false →
                                                                                (d.committed = false →
                                                                                  (hdf5Read (count r).val (keys r)
                                                                                    { s with headerOk := true }).run before =
                                                                                    (.error (.io .incompleteFile), some file)) ∧
                                                                                (d.committed = true →
                                                                                  (hdf5Read (count r).val (keys r)
                                                                                    { s with headerOk := true, transfer := .error .metadataMismatch }).run before =
                                                                                    (.error (.io .metadataMismatch), some file))) ∧
                                                                              (metadataOk = true →
                                                                                match cs with
                                                                                | .Incomplete =>
                                                                                    (d.committed = false →
                                                                                      (hdf5Read (count r).val (keys r)
                                                                                        { s with headerOk := true }).run before =
                                                                                        (.error (.io .incompleteFile), some file))
                                                                                | .Invalid =>
                                                                                    HeaderDecisions.acceptCommit cm.val =
                                                                                      .error (.failed .invalidFile)
                                                                                | .Complete =>
                                                                                    (d.committed = true →
                                                                                      (hdf5Read (count r).val (keys r)
                                                                                        { s with headerOk := true }).run before =
                                                                                        (match s.finish with
                                                                                          | .error e => .error e
                                                                                          | .ok _ => .ok d.value,
                                                                                         some file)))
                                                  | (file, _) =>
                                                      (hdf5Read (count r).val (keys r)
                                                        { s with headerOk := true }).run before =
                                                        (.error (.io .collectivePrecondition), file)) := by
  obtain ⟨fixed, hfix, hprep⟩ := prepare_final (N := 1) (M := 0) sem op count r
  refine ⟨fixed, hfix, fun minHdr maxHdr hminHdr hmaxHdr => ?_⟩
  obtain ⟨hdrEq, hveq, hhdr⟩ := hprep minHdr maxHdr hminHdr hmaxHdr
  refine ⟨hdrEq, hveq, ?_⟩
  cases hdrEq with
  | false =>
    simp only [Bool.not_false, ↓reduceIte]
    rw [hdf5Read_run]; rfl
  | true =>
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hhdr ⊢
    obtain ⟨hsameHdr, isEmpty, hempty, hrest⟩ := hhdr
    refine ⟨hsameHdr, isEmpty, hempty, ?_⟩
    cases isEmpty with
    | true =>
      simp only [↓reduceIte] at hrest ⊢
      refine ⟨hrest.1, ?_⟩
      rw [hdf5Read_run]; simp [hrest.1]
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte] at hrest ⊢
      obtain ⟨hpos, _, _⟩ := hrest
      have hne0 : (count r).val ≠ 0 := Nat.ne_of_gt hpos
      refine ⟨hpos, ?_⟩
      obtain ⟨valid, wValid, hvalAndWord, hagreeCont⟩ := agreeName_final sem ranks hranks names r
      refine ⟨valid, wValid, hvalAndWord, fun redValid hredValid => ?_⟩
      obtain ⟨allValid, hphaseValid, hvalidBranch⟩ := hagreeCont redValid hredValid
      refine ⟨allValid, hphaseValid, ?_⟩
      cases allValid with
      | false =>
        simp only [Bool.not_false, ↓reduceIte] at hvalidBranch ⊢
        refine ⟨hvalidBranch, fun hvr => ?_⟩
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
          have hteq : okN = true := ok_inj (hokN.symm.trans hstrTrue)
          exact (hokT hteq).1
        refine ⟨hchkOk, fun lenSlice hlenSlice minLen maxLen hminLen hmaxLen => ?_⟩
        obtain ⟨lenEq, hlenVeq, hlenBranch⟩ :=
          hvalidBranch lenSlice hlenSlice minLen maxLen hminLen hmaxLen
        refine ⟨lenEq, hlenVeq, ?_⟩
        cases lenEq with
        | false =>
          simp only [Bool.not_false, ↓reduceIte] at hlenBranch ⊢
          refine ⟨hlenBranch, ?_⟩
          rw [hdf5Read_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]
        | true =>
          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hlenBranch ⊢
          obtain ⟨hsameLen, lim, hlim, hlimBranch⟩ := hlenBranch
          refine ⟨hsameLen, lim, hlim, ?_⟩
          cases lim with
          | Err _ =>
            refine ⟨hlimBranch, ?_⟩
            rw [hdf5Read_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]
          | Ok _ =>
            obtain ⟨_, chunkCount, hcc, _, hchunkStep, hchunkAll⟩ := hlimBranch
            refine ⟨chunkCount, hcc, ?_, ?_⟩
            · intro c hc hprev
              obtain ⟨start, stop, hbounds, _, _, _, hcb⟩ := hchunkStep c hc hprev
              refine ⟨start, stop, hbounds, fun chunk hchunk minBuf maxBuf hminB hmaxB => ?_⟩
              obtain ⟨eq, heq, hiff, hfail⟩ := hcb chunk hchunk minBuf maxBuf hminB hmaxB
              refine ⟨eq, heq, hiff, fun hf => ⟨hfail hf, ?_⟩⟩
              rw [hdf5Read_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]
            · intro hallChunks
              refine ⟨hchunkAll hallChunks, ?_⟩
              cases hprepS : s.prepared with
              | error e =>
                rw [hdf5Read_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk]
              | ok _ =>
                intro out hout
                obtain ⟨okN, hokN, _, hokT⟩ := hexLink_final (keys r) (names r) (hkeys r) true
                have hteq : okN = true := ok_inj (hokN.symm.trans hstrTrue)
                obtain ⟨_, _, _, _, hpushAll⟩ := hokT hteq
                obtain ⟨out', hpush, _, _, hvec, hnz⟩ := hpushAll rfl out hout
                refine ⟨out', hpush, hvec, hnz, ?_⟩
                cases hopen : nativeOpen (mpiFlags .read) ([] : Hdf5File α) s.opens before with
                | mk mfile success =>
                cases mfile with
                | none =>
                  rw [hdf5Read_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen]
                | some file =>
                  cases success with
                  | false =>
                    rw [hdf5Read_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen]
                  | true =>
                    intro present minPres maxPres hminPres hmaxPres
                    obtain ⟨wQ, hwQ, hfd⟩ := findDataset_final sem file (keys r) (fun _ => true) r
                    have hred1 : [(1#i32).val] = sem.allreduceMin (fun t => [(wQ t).val]) r := by
                      have hw1 : ∀ t, (wQ t).val = (1 : ℤ) := fun t => by
                        obtain ⟨w1, hw1ok, hw1v⟩ := phase_word_spec true
                        have heq : wQ t = w1 := ok_inj ((hwQ t).symm.trans hw1ok)
                        rw [heq, hw1v]; rfl
                      rw [sem.allreduceMin_lanes 1 _ (fun _ => rfl) r]
                      simp only [List.ofFn_succ, List.ofFn_zero, List.cons.injEq, and_true]
                      have hfn : (fun t => ([(wQ t).val]).getD (0 : Fin 1).val 0) = fun _ => (1 : ℤ) := by
                        funext t; simp [hw1 t]
                      rw [hfn]; simp
                    obtain ⟨allQ, hallQ, _, hfdCont⟩ := hfd 1#i32 hred1
                    have hallQTrue : allQ = true := by
                      rw [phase_passed_spec] at hallQ
                      exact (ok_inj hallQ).symm
                    have hpres := hfdCont hallQTrue present minPres maxPres hminPres hmaxPres
                    cases hp : decide (minPres = 1) with
                    | false =>
                      simp only [hp, Bool.not_false, ↓reduceIte] at hpres ⊢
                      intro hcons
                      have hnf := hpres.2 hcons
                      rw [hdf5Read_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen, hnf]
                    | true =>
                      simp only [hp, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hpres ⊢
                      intro d hfind actual expected hact hexp
                      obtain ⟨nameEq, hnameEq, hnmCont⟩ := hpres.2 d hfind actual expected hact hexp
                      refine ⟨nameEq, hnameEq, ?_⟩
                      cases nameEq with
                      | false =>
                        simp only [Bool.not_false, ↓reduceIte] at hnmCont ⊢
                        rw [hdf5Read_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen, hnmCont.2]
                      | true =>
                        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hnmCont ⊢
                        intro version rank code width extraRank ver rv cv wv ev cm
                          vglobal vextra vcode vwidth hver hrv hcv hwv hev
                        obtain ⟨retW, retRes, hretW, hretRes, hretCont⟩ :=
                          hnmCont.2 version rank code width extraRank ver rv cv wv ev cm
                            vglobal vextra vcode vwidth hver hrv hcv hwv hev
                        refine ⟨retW, retRes, hretW, hretRes, ?_⟩
                        cases retRes with
                        | Err _ => exact hretCont
                        | Ok _ =>
                          obtain ⟨_, vOk, rOk, cOk, wOk, eOk, erOk, cs,
                            hvOk, hrOk, hcOk, hwOk, heOk, herOk, hcs, hmetaF, hmetaT⟩ := hretCont
                          refine ⟨vOk, rOk, cOk, wOk, eOk, erOk, cs,
                            hvOk, hrOk, hcOk, hwOk, heOk, herOk, hcs, ?_, ?_⟩
                          · intro hmf
                            refine ⟨fun hunc => ?_, fun hcom => ?_⟩
                            · have hfdInc := (hmetaF hmf).2 hunc
                              rw [hdf5Read_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen, hfdInc]
                            · have hfdOk : findDataset file (keys r) = .ok d.value := by
                                unfold findDataset
                                rw [hfind]; simp [hnmCont.1, hcom]
                              rw [hdf5Read_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen, hfdOk, Steps.finish]; rfl
                          · intro hmt
                            have hcsCont := (hmetaT hmt).2.2
                            cases cs with
                            | Incomplete =>
                              intro hunc
                              have hfdInc := hcsCont.2 hunc
                              rw [hdf5Read_run]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen, hfdInc]
                            | Invalid => exact hcsCont
                            | Complete =>
                              intro hcom
                              have hfdOk := hcsCont.2 hcom
                              rw [hdf5Read_run]
                              simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hne0, hchkOk, hopen, hfdOk]
                              change (match s.finish with | Except.error e => (Except.error e, some file) | Except.ok _ => (Except.ok _, some file)) = _
                              cases s.finish <;> rfl

end PencilSpec.Impl.Io.NamedCollectionsProtocolRefinement
