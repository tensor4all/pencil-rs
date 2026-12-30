import Aeneas
import PencilSpec.Algorithm.Array.LocalAccess
import PencilSpec.Impl.LayoutKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Array.Layout.Arithmetic
import PencilSpec.Impl.Array.Construction.Ranges
import PencilSpec.Impl.Array.Layout.GatherAndGrid
import PencilSpec.Impl.ArrayControlKernel

/-!
# View access: `permute_values`, `local_offset` and `local_indices`

- `permute_values_spec` / `memoryOrder_final`: `AxisPermutation::permute::<T>` writes
  `LocalAccess.memoryOrder` for every `T: Copy`.
- `local_offset_spec`: the kernel's outcome is the extra offset, then the spatial offset, then the
  two overflow checks of `View.localOffset`.
- `local_indices_spec`: `false` exactly when a global index leaves its range; otherwise the local
  indices.
- The view finals: `localOffset_final` (`get_local`), `globalOffset_final`, `getGlobal_final`
  (`get_global`), `setGlobal_final` (`get_global_mut`), `fromSlice_final` (`from_slice`) and
  `grid_final` (`local_grid`), for a view of the pencil model `P` on the rank with coordinates `c`
  whose stored local box, memory shape and local length `Pencil::new_permuted` produced
  (`PencilNew.pencilNew_final`).
-/
namespace PencilSpec.Impl.Array.Layout.ViewAccess

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Impl.LayoutKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.Array.Layout.Arithmetic (offsetOutcome column_major_offset_final)
open PencilSpec.Impl.Array.Construction.Ranges (rpairs rpairs_length)
open PencilSpec.Algorithm.Array.LocalAccess (OffsetError columnMajorOffset memoryOrder)

/-! ## `permute_values` -/

theorem permute_values_spec {T : Type} (inst : core.marker.Copy T) (axes : Slice Std.Usize)
    (logical memory : Slice T) (hm : memory.length ≤ axes.length)
    (hax : ∀ p < memory.length, (vals axes)[p]! < logical.length) :
    ∃ out, permute_values inst axes logical memory = ok out ∧ out.length = memory.length ∧
      ∀ p < memory.length, out.val[p]? = logical.val[(vals axes)[p]!]? := by
  suffices h : permute_values inst axes logical memory ⦃ out => out.length = memory.length ∧
      ∀ p < memory.length, out.val[p]? = logical.val[(vals axes)[p]!]? ⦄ by
    obtain ⟨out, h1, h2⟩ := wp_spec_to_exists h
    exact ⟨out, h1, h2⟩
  unfold permute_values
  have hmax := slice_len_le_max memory
  wp_slice_loop' permute_values_loop body permute_values_loop.body
    measure (fun st : Slice T × Std.Usize => memory.length - st.2.val)
    inv (fun st : Slice T × Std.Usize => st.2.val ≤ memory.length ∧ st.1.length = memory.length ∧
      ∀ p < st.2.val, st.1.val[p]? = logical.val[(vals axes)[p]!]?)
    as ⟨o, j⟩ ⟨hj, hol, hpre⟩ if hlt' | hge
  · have hjm : j.val < memory.length := by simp only [Slice.length] at hol hlt' ⊢; omega
    have hja : j.val < axes.length := by omega
    wp_idx axes j as x rfl
    have hx : (axes.val[j.val]'hja).val = (vals axes)[j.val]! := (vals_get axes j.val hja).symm
    have hxl : (axes.val[j.val]'hja).val < logical.length := hx ▸ hax j.val hjm
    wp_idx logical (axes.val[j.val]'hja) as y rfl
    wp_upd o j _ as o1 rfl
    wp_add_one j as j1 hj1'
    wp_ok
    refine ⟨⟨by omega, by simp only [Slice.length, Slice.set_val_eq, List.length_set] at hol ⊢; omega,
      fun p hp => ?_⟩, by omega⟩
    simp only [Slice.set_val_eq, List.getElem?_set]
    rcases Nat.lt_succ_iff_lt_or_eq.1 (hj1' ▸ hp) with hp | rfl
    · rw [ite_eq_right (by omega)]; exact hpre p hp
    · have hjo : j.val < o.val.length := by simp only [Slice.length] at hol hlt' ⊢; omega
      rw [ite_eq_left rfl, ← hx, List.getElem?_eq_getElem hxl]
      simp [hjo]
  · wp_ok ⟨hol, fun p hp => hpre p (by omega)⟩
  · exact ⟨by simp, rfl, fun p hp => by simp at hp⟩

/-- **`memoryOrder`** (`AxisPermutation::permute::<T>` for any `T: Copy`): with the permutation's
memory-order axes, the kernel writes `memoryOrder perm logical`. -/
theorem memoryOrder_final {T : Type} [Inhabited T] (inst : core.marker.Copy T) {N : ℕ}
    (perm : Equiv.Perm (Fin N)) (axes : Slice Std.Usize) (logical memory : Slice T)
    (hax : vals axes = List.ofFn fun p => (perm p).val) (hl : logical.length = N)
    (hm : memory.length = N) :
    ∃ out, permute_values inst axes logical memory = ok out ∧
      out.val = List.ofFn (memoryOrder perm fun a => logical.val[a.val]!) := by
  have hal : axes.length = N := by rw [← vals_length, hax, List.length_ofFn]
  have hget : ∀ p (hp : p < N), (vals axes)[p]! = (perm ⟨p, hp⟩).val := by
    intro p hp
    rw [hax, getElem!_pos _ p (by simpa using hp), List.getElem_ofFn]
  obtain ⟨out, hrun, hlen, hval⟩ := permute_values_spec inst axes logical memory
    (by omega) (fun p hp => by rw [hget p (by omega), hl]; exact (perm _).isLt)
  refine ⟨out, hrun, List.ext_getElem? fun p => ?_⟩
  by_cases hp : p < N
  · have hq := (perm ⟨p, hp⟩).isLt
    have hql : (perm ⟨p, hp⟩).val < logical.val.length := by
      simp only [Slice.length] at hl; omega
    rw [hval p (by omega), hget p hp, List.getElem?_eq_getElem hql, List.getElem?_ofFn]
    simp only [memoryOrder, hp, ↓reduceDIte, Option.some.injEq]
    exact (getElem!_pos logical.val _ hql).symm
  · rw [List.getElem?_eq_none (by simp only [Slice.length] at hlen hm; omega),
      List.getElem?_eq_none (by simp; omega)]

/-- `memoryOrder_final` on `usize` values, as slice words. -/
theorem memoryOrder_usize {N : ℕ} (perm : Equiv.Perm (Fin N)) (axes logical memory : Slice Std.Usize)
    (hax : vals axes = List.ofFn fun p => (perm p).val) (hl : logical.length = N)
    (hm : memory.length = N) :
    ∃ out, permute_values core.marker.CopyUsize axes logical memory = ok out ∧
      vals out = List.ofFn (memoryOrder perm fun a => (vals logical)[a.val]!) := by
  obtain ⟨out, hrun, hval⟩ := memoryOrder_final core.marker.CopyUsize perm axes logical memory hax hl hm
  refine ⟨out, hrun, ?_⟩
  rw [vals, hval, List.map_ofFn]
  congr 1; funext p
  simp only [Function.comp, memoryOrder]
  have hlt : (perm p).val < logical.val.length := by
    have := (perm p).isLt; simp only [Slice.length] at hl; omega
  rw [vals_get logical _ hlt, getElem!_pos logical.val (perm p).val hlt]

/-! ## `local_offset` -/

/-- `View.localOffset` after its rank check: the extra offset, the spatial offset, then the two
overflow checks. -/
def combineOffsets (extraShape extraIndices memoryShape memoryIndices : List ℕ) (localLen : ℕ) :
    Except OffsetError ℕ :=
  (columnMajorOffset Usize.max extraShape extraIndices).bind fun extraOffset =>
    (columnMajorOffset Usize.max memoryShape memoryIndices).bind fun spatialOffset =>
      if Usize.max < extraOffset * localLen then .error .overflow
      else if Usize.max < extraOffset * localLen + spatialOffset then .error .overflow
      else .ok (extraOffset * localLen + spatialOffset)

theorem local_offset_spec (es ei ms mi : Slice Std.Usize) (len : Std.Usize) :
    ∃ r, local_offset es ei ms mi len = ok r ∧
      offsetOutcome r = some (combineOffsets (vals es) (vals ei) (vals ms) (vals mi) len.val) := by
  suffices h : local_offset es ei ms mi len ⦃ r =>
      offsetOutcome r = some (combineOffsets (vals es) (vals ei) (vals ms) (vals mi) len.val) ⦄ from
    wp_spec_to_exists h
  obtain ⟨r1, h1, o1, -, -⟩ := column_major_offset_final es ei
  unfold local_offset combineOffsets
  rw [h1, bind_ok]
  rcases r1 with eo | e1
  · simp only [offsetOutcome, Option.some.injEq] at o1
    rw [← o1]
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok, Except.bind]
    obtain ⟨r2, h2, o2, -, -⟩ := column_major_offset_final ms mi
    rw [h2, bind_ok]
    rcases r2 with so | e2
    · simp only [offsetOutcome, Option.some.injEq] at o2
      rw [← o2]
      simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
      refine checked_mul_cases' eo len _ _ (fun hn => ?_) (fun z hz hle => ?_)
      · wp_ok
        rw [ite_eq_left (by omega)]; rfl
      · refine checked_add_cases' z so _ _ (fun hn => ?_) (fun w hw hle' => ?_)
        · wp_ok
          rw [ite_eq_right (by omega), ite_eq_left (by omega)]; rfl
        · wp_ok
          rw [ite_eq_right (by omega), ite_eq_right (by omega)]
          simp [offsetOutcome, hw, hz]
    · rcases e2 with ⟨x, y⟩ | ⟨x, y, z⟩ | ⟨x, y, z⟩ | _ | _ | _ | _ <;>
        simp only [offsetOutcome, reduceCtorEq] at o2 <;>
        · simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok,
            core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
            core.convert.FromSame.from]
          simp only [bind_tc_ok]
          wp_ok
          rw [← Option.some.inj o2]; rfl
  · rcases e1 with ⟨x, y⟩ | ⟨x, y, z⟩ | ⟨x, y, z⟩ | _ | _ | _ | _ <;>
      simp only [offsetOutcome, reduceCtorEq] at o1 <;>
      · simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok,
          core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
          core.convert.FromSame.from]
        simp only [bind_tc_ok]
        wp_ok
        rw [← Option.some.inj o1]; rfl

/-! ## `local_indices` -/

theorem local_indices_spec (ranges : Slice (core.ops.range.Range Std.Usize))
    (global loc : Slice Std.Usize) (hr : loc.length ≤ ranges.length)
    (hg : loc.length ≤ global.length) :
    ∃ b out, local_indices ranges global loc = ok (b, out) ∧ out.length = loc.length ∧
      (b = true ↔ ∀ a < loc.length,
        (rpairs ranges)[a]!.1 ≤ (vals global)[a]! ∧ (vals global)[a]! < (rpairs ranges)[a]!.2) ∧
      (b = true → ∀ a < loc.length, (vals out)[a]! = (vals global)[a]! - (rpairs ranges)[a]!.1) := by
  suffices h : local_indices ranges global loc ⦃ res => res.2.length = loc.length ∧
      (res.1 = true ↔ ∀ a < loc.length,
        (rpairs ranges)[a]!.1 ≤ (vals global)[a]! ∧ (vals global)[a]! < (rpairs ranges)[a]!.2) ∧
      (res.1 = true → ∀ a < loc.length,
        (vals res.2)[a]! = (vals global)[a]! - (rpairs ranges)[a]!.1) ⦄ by
    obtain ⟨⟨b, out⟩, h1, h2⟩ := wp_spec_to_exists h
    exact ⟨b, out, h1, h2⟩
  unfold local_indices
  have hmax := slice_len_le_max loc
  wp_slice_loop' local_indices_loop body local_indices_loop.body
    measure (fun st : Slice Std.Usize × Std.Usize => loc.length - st.2.val)
    inv (fun st : Slice Std.Usize × Std.Usize => st.2.val ≤ loc.length ∧ st.1.length = loc.length ∧
      (∀ a < st.2.val,
        (rpairs ranges)[a]!.1 ≤ (vals global)[a]! ∧ (vals global)[a]! < (rpairs ranges)[a]!.2) ∧
      ∀ a < st.2.val, (vals st.1)[a]! = (vals global)[a]! - (rpairs ranges)[a]!.1)
    as ⟨o, j⟩ ⟨hj, hol, hbox, hpre⟩ if hlt' | hge
  · have hjl : j.val < loc.length := by simp only [Slice.length] at hol hlt' ⊢; omega
    have hjg : j.val < global.length := by omega
    have hjr : j.val < ranges.length := by omega
    wp_idx global j as x rfl
    wp_idx ranges j as y rfl
    have hx : (global.val[j.val]'hjg).val = (vals global)[j.val]! := (vals_get global j.val hjg).symm
    have hy : ((ranges.val[j.val]'hjr).start.val, (ranges.val[j.val]'hjr).«end».val) =
        (rpairs ranges)[j.val]! := by
      rw [getElem!_pos _ _ (by simpa using hjr)]; simp [rpairs]
    by_cases hlo : global.val[j.val]'hjg < (ranges.val[j.val]'hjr).start
    · simp only [hlo, ↓reduceIte]
      wp_ok
      refine ⟨hol, ⟨fun h => absurd h (by simp), fun h => ?_⟩, fun h => absurd h (by simp)⟩
      have := (h j.val hjl).1
      rw [← hx, ← hy] at this
      exact absurd (UScalar.lt_equiv _ _ |>.mp hlo) (by simp only at this; omega)
    · simp only [hlo, ↓reduceIte]
      by_cases hhi : global.val[j.val]'hjg ≥ (ranges.val[j.val]'hjr).«end»
      · simp only [hhi, ↓reduceIte]
        wp_ok
        refine ⟨hol, ⟨fun h => absurd h (by simp), fun h => ?_⟩, fun h => absurd h (by simp)⟩
        have := (h j.val hjl).2
        rw [← hx, ← hy] at this
        exact absurd (UScalar.le_equiv _ _ |>.mp hhi) (by simp only at this; omega)
      · simp only [hhi, ↓reduceIte]
        have hlo' : (ranges.val[j.val]'hjr).start.val ≤ (global.val[j.val]'hjg).val := by
          have := (UScalar.lt_equiv _ _).not.mp hlo; omega
        have hhi' : (global.val[j.val]'hjg).val < (ranges.val[j.val]'hjr).«end».val := by
          have := (UScalar.le_equiv _ _).not.mp hhi; omega
        wp_bind (Usize.sub_spec hlo') => d hd
        wp_upd o j d as o1 rfl
        wp_add_one j as j1 hj1'
        wp_ok
        refine ⟨⟨by omega, by simp only [Slice.length, Slice.set_val_eq, List.length_set] at hol ⊢; omega,
          fun a ha => ?_, fun a ha => ?_⟩, by omega⟩
        · rcases Nat.lt_succ_iff_lt_or_eq.1 (hj1' ▸ ha) with ha | rfl
          · exact hbox a ha
          · rw [← hx, ← hy]; exact ⟨hlo', hhi'⟩
        · rw [vals_set, getElem!_set_eq (vals o) j.val a _ (by rw [vals_length, hol]; exact hjl)]
          rcases Nat.lt_succ_iff_lt_or_eq.1 (hj1' ▸ ha) with ha | rfl
          · rw [ite_eq_right (by omega)]; exact hpre a ha
          · rw [ite_eq_left rfl, hd.1, ← hx, ← hy]
  · wp_ok
    refine ⟨hol, ⟨fun _ a ha => hbox a (by omega), fun _ => rfl⟩, fun _ a ha => hpre a (by omega)⟩
  · exact ⟨by simp, rfl, fun a ha => by simp at ha, fun a ha => by simp at ha⟩

/-! ## View finals -/

section Finals
open PencilSpec.Algorithm.Array.LocalAccess (View fromSlice grid)
open PencilSpec.Algorithm.Array.Construction (checkedProduct checkedProduct_eq)
open PencilSpec.Algorithm.Array.TransposeDistributed (Pencil)
variable {N M : ℕ} {α : Type}

lemma localOffset_eq_combine (V : View N M α) (e : List ℕ) (index : Fin N → ℕ) :
    V.localOffset Usize.max e index = combineOffsets V.extra e
      (List.ofFn (memoryOrder V.pencil.perm (V.pencil.layout V.coord).ext))
      (List.ofFn (memoryOrder V.pencil.perm index)) (V.pencil.layout V.coord).localLen := by
  unfold View.localOffset combineOffsets
  by_cases h : e.length = V.extra.length
  · rw [ite_eq_right (not_not.mpr h)]
  · rw [ite_eq_left h]
    unfold columnMajorOffset
    rw [ite_eq_left (fun h' => h h'.symm)]
    rfl

/-- **`View.localOffset`** (`get_local`, `get_local_mut`): `permute` writes the memory-order
indices, then `local_offset` gives the model's outcome with its error kind. -/
theorem localOffset_final (V : View N M α) (index : Fin N → ℕ)
    (axes spatial memIn es ei ms : Slice Std.Usize) (len : Std.Usize)
    (hax : vals axes = List.ofFn fun p => (V.pencil.perm p).val)
    (hsp : vals spatial = List.ofFn index) (hmemIn : memIn.length = N) (hes : vals es = V.extra)
    (hms : vals ms = List.ofFn (V.pencil.layout V.coord).memExt)
    (hlen : len.val = (V.pencil.layout V.coord).localLen) :
    ∃ mi, permute_values core.marker.CopyUsize axes spatial memIn = ok mi ∧
      vals mi = List.ofFn (memoryOrder V.pencil.perm index) ∧
      ∃ r, local_offset es ei ms mi len = ok r ∧
        offsetOutcome r = some (V.localOffset Usize.max (vals ei) index) := by
  have hsl : spatial.length = N := by rw [← vals_length, hsp, List.length_ofFn]
  obtain ⟨mi, hmi, hval⟩ := memoryOrder_usize V.pencil.perm axes spatial memIn hax hsl hmemIn
  have hmi' : vals mi = List.ofFn (memoryOrder V.pencil.perm index) := by
    rw [hval]; congr 1; funext p
    simp only [memoryOrder, hsp]
    rw [getElem!_pos (List.ofFn index) _ (by simp), List.getElem_ofFn]
  obtain ⟨r, hr, hout⟩ := local_offset_spec es ei ms mi len
  refine ⟨mi, hmi, hmi', r, hr, ?_⟩
  rw [hout, localOffset_eq_combine, hes, hms, hmi', hlen]
  rfl

/-- **`View.globalOffset`** (`get_global`, `get_global_mut`): `local_indices` rejects a global
index outside the local box, else the local indices go through `localOffset_final`. -/
theorem globalOffset_final (V : View N M α) (g : Fin N → ℕ)
    (ranges : Slice (core.ops.range.Range Std.Usize)) (global loc axes memIn es ei ms : Slice Std.Usize)
    (len : Std.Usize)
    (hr : rpairs ranges = List.ofFn fun a =>
      ((V.pencil.layout V.coord).lo a, (V.pencil.layout V.coord).hi a))
    (hg : vals global = List.ofFn g) (hloc : loc.length = N)
    (hax : vals axes = List.ofFn fun p => (V.pencil.perm p).val) (hmemIn : memIn.length = N)
    (hes : vals es = V.extra) (hms : vals ms = List.ofFn (V.pencil.layout V.coord).memExt)
    (hlen : len.val = (V.pencil.layout V.coord).localLen) :
    ∃ b out, local_indices ranges global loc = ok (b, out) ∧
      (b = false → V.globalOffset Usize.max (vals ei) g = none) ∧
      (b = true → ∃ mi, permute_values core.marker.CopyUsize axes out memIn = ok mi ∧
        ∃ r, local_offset es ei ms mi len = ok r ∧
          (∀ o, r = .Ok o → V.globalOffset Usize.max (vals ei) g = some o.val) ∧
          (∀ e, r = .Err e → V.globalOffset Usize.max (vals ei) g = none)) := by
  set L := V.pencil.layout V.coord
  have hrl : ranges.length = N := by rw [← rpairs_length, hr, List.length_ofFn]
  have hgl : global.length = N := by rw [← vals_length, hg, List.length_ofFn]
  obtain ⟨b, out, hrun, hol, hiff, hval⟩ := local_indices_spec ranges global loc (by omega) (by omega)
  have hgr : ∀ a : Fin N, (vals global)[a.val]! = g a := fun a => by
    rw [hg, getElem!_pos _ _ (by simp), List.getElem_ofFn]
  have hrr : ∀ a : Fin N, (rpairs ranges)[a.val]! = (L.lo a, L.hi a) := fun a => by
    rw [hr, getElem!_pos _ _ (by simp), List.getElem_ofFn]
  have hbox : (∀ a < loc.length, (rpairs ranges)[a]!.1 ≤ (vals global)[a]! ∧
      (vals global)[a]! < (rpairs ranges)[a]!.2) ↔ ∀ a, L.lo a ≤ g a ∧ g a < L.hi a := by
    constructor
    · intro h a; have := h a.val (by omega); rwa [hgr, hrr] at this
    · intro h a ha
      have e1 := hgr ⟨a, by omega⟩
      have e2 := hrr ⟨a, by omega⟩
      simp only at e1 e2
      rw [e1, e2]; exact h ⟨a, by omega⟩
  refine ⟨b, out, hrun, fun hb => ?_, fun hb => ?_⟩
  · subst hb
    unfold View.globalOffset
    rw [ite_eq_right (fun h => absurd (hiff.mpr (hbox.mpr h)) (by simp))]
  · subst hb
    have hin := hbox.mp (hiff.mp rfl)
    have hout : vals out = List.ofFn fun a => g a - L.lo a := by
      refine List.ext_getElem (by simp [hol, hloc]) fun k h1 h2 => ?_
      have hk : k < N := by simpa using h2
      rw [← getElem!_pos (vals out) k h1, hval rfl k (by omega), hgr ⟨k, hk⟩, hrr ⟨k, hk⟩,
        List.getElem_ofFn]
    obtain ⟨mi, hmi, -, r, hr', hoff⟩ := localOffset_final V (fun a => g a - L.lo a) axes out memIn
      es ei ms len hax hout hmemIn hes hms hlen
    refine ⟨mi, hmi, r, hr', fun o ho => ?_, fun e he => ?_⟩
    · subst ho
      unfold View.globalOffset
      rw [ite_eq_left hin]
      simp only [offsetOutcome, Option.some.injEq] at hoff
      rw [← hoff]
    · subst he
      unfold View.globalOffset
      rw [ite_eq_left hin]
      cases h : V.localOffset Usize.max (vals ei) fun a => g a - L.lo a with
      | ok v => rw [h] at hoff; rcases e <;> simp [offsetOutcome] at hoff
      | error => rfl

/-- **`View.getGlobal`** (`get_global`): `globalOffset_final`, then `<[T]>::get` at the offset. -/
theorem getGlobal_final (V : View N M α) (g : Fin N → ℕ)
    (ranges : Slice (core.ops.range.Range Std.Usize)) (global loc axes memIn es ei ms : Slice Std.Usize)
    (len : Std.Usize)
    (hr : rpairs ranges = List.ofFn fun a =>
      ((V.pencil.layout V.coord).lo a, (V.pencil.layout V.coord).hi a))
    (hg : vals global = List.ofFn g) (hloc : loc.length = N)
    (hax : vals axes = List.ofFn fun p => (V.pencil.perm p).val) (hmemIn : memIn.length = N)
    (hes : vals es = V.extra) (hms : vals ms = List.ofFn (V.pencil.layout V.coord).memExt)
    (hlen : len.val = (V.pencil.layout V.coord).localLen) :
    ∃ b out, local_indices ranges global loc = ok (b, out) ∧
      (b = false → V.getGlobal Usize.max g (vals ei) = none) ∧
      (b = true → ∃ mi, permute_values core.marker.CopyUsize axes out memIn = ok mi ∧
        ∃ r, local_offset es ei ms mi len = ok r ∧
          (∀ o, r = .Ok o → V.getGlobal Usize.max g (vals ei) = V.storage[o.val]?) ∧
          (∀ e, r = .Err e → V.getGlobal Usize.max g (vals ei) = none)) := by
  obtain ⟨b, out, hrun, hf, ht⟩ := globalOffset_final V g ranges global loc axes memIn es ei ms len
    hr hg hloc hax hmemIn hes hms hlen
  refine ⟨b, out, hrun, fun hb => ?_, fun hb => ?_⟩
  · unfold View.getGlobal; rw [hf hb]; rfl
  · obtain ⟨mi, hmi, r, hr', hok, herr⟩ := ht hb
    refine ⟨mi, hmi, r, hr', fun o ho => ?_, fun e he => ?_⟩
    · unfold View.getGlobal; rw [hok o ho]; rfl
    · unfold View.getGlobal; rw [herr e he]; rfl

/-- **`View.setGlobal`** (`*get_global_mut(..)? = value`): `globalOffset_final`, then
`<[T]>::get_mut` at the offset, whose slot the caller overwrites. -/
theorem setGlobal_final (V : View N M α) (g : Fin N → ℕ) (value : α)
    (ranges : Slice (core.ops.range.Range Std.Usize)) (global loc axes memIn es ei ms : Slice Std.Usize)
    (len : Std.Usize)
    (hr : rpairs ranges = List.ofFn fun a =>
      ((V.pencil.layout V.coord).lo a, (V.pencil.layout V.coord).hi a))
    (hg : vals global = List.ofFn g) (hloc : loc.length = N)
    (hax : vals axes = List.ofFn fun p => (V.pencil.perm p).val) (hmemIn : memIn.length = N)
    (hes : vals es = V.extra) (hms : vals ms = List.ofFn (V.pencil.layout V.coord).memExt)
    (hlen : len.val = (V.pencil.layout V.coord).localLen) :
    ∃ b out, local_indices ranges global loc = ok (b, out) ∧
      (b = false → V.setGlobal Usize.max g (vals ei) value = none) ∧
      (b = true → ∃ mi, permute_values core.marker.CopyUsize axes out memIn = ok mi ∧
        ∃ r, local_offset es ei ms mi len = ok r ∧
          (∀ o, r = .Ok o → V.setGlobal Usize.max g (vals ei) value =
            if o.val < V.storage.length then some (V.storage.set o.val value) else none) ∧
          (∀ e, r = .Err e → V.setGlobal Usize.max g (vals ei) value = none)) := by
  obtain ⟨b, out, hrun, hf, ht⟩ := globalOffset_final V g ranges global loc axes memIn es ei ms len
    hr hg hloc hax hmemIn hes hms hlen
  refine ⟨b, out, hrun, fun hb => ?_, fun hb => ?_⟩
  · unfold View.setGlobal; rw [hf hb]; rfl
  · obtain ⟨mi, hmi, r, hr', hok, herr⟩ := ht hb
    refine ⟨mi, hmi, r, hr', fun o ho => ?_, fun e he => ?_⟩
    · unfold View.setGlobal; rw [hok o ho]; rfl
    · unfold View.setGlobal; rw [herr e he]; rfl

/-- **`fromSlice`** (`PencilArrayView::from_slice`): `pencil_storage_len` takes the checked product
of the local length and the extra element count, then `check_storage_len` compares the slice
length. -/
theorem fromSlice_final (P : Pencil N M) (c : Fin M → ℕ) (extra : List ℕ) (storage : List α)
    (pair : Slice Std.Usize) (len : Std.Usize)
    (hpair : vals pair = [(P.layout c).localLen, extra.prod]) (hlen : len.val = storage.length) :
    ∃ p, checked_product pair = ok p ∧
      match p with
      | .Err _ => fromSlice Usize.max P c extra storage = none
      | .Ok required => ∃ r, ArrayControlKernel.check_storage_len required len = ok r ∧
          fromSlice Usize.max P c extra storage =
            match r with
            | .Ok _ => some ⟨P, c, extra, storage⟩
            | .Err _ => none := by
  obtain ⟨p, hp, hpost⟩ := PencilSpec.Impl.Array.Layout.Arithmetic.checked_product_final pair
  refine ⟨p, hp, ?_⟩
  have hprod : checkedProduct Usize.max (vals pair) =
      if Usize.max < (P.layout c).localLen * extra.prod then none
      else some ((P.layout c).localLen * extra.prod) := by
    rw [checkedProduct_eq _ usize_max_pos, hpair]
    simp only [List.prod_cons, List.prod_nil, mul_one]
  unfold fromSlice
  rcases p with req | e
  · have hpost : checkedProduct Usize.max (vals pair) = some req.val := hpost
    rw [hprod] at hpost
    split_ifs at hpost with hbig
    obtain hreq := (Option.some.inj hpost).symm
    rw [ite_eq_right hbig]
    by_cases heq : len = req
    · have : storage.length = (P.layout c).localLen * extra.prod := by
        rw [← hlen, heq, hreq]
      refine ⟨.Ok (), by simp [ArrayControlKernel.check_storage_len, heq], ?_⟩
      simp [this]
    · have : storage.length ≠ (P.layout c).localLen * extra.prod := fun h =>
        heq (UScalar.eq_of_val_eq (by rw [hlen, h, hreq]))
      refine ⟨.Err (.StorageLengthMismatch req len),
        by simp [ArrayControlKernel.check_storage_len, heq], ?_⟩
      simp [this]
  · have hnone : checkedProduct Usize.max (vals pair) = none := hpost.2
    rw [hprod] at hnone
    split_ifs at hnone with hbig
    rw [ite_eq_left hbig]

/-- **`grid`** (`PencilArrayView::local_grid`): `LocalGrid::from_pencil` checks the coordinate
lengths with `first_length_mismatch` (`none` exactly at the first bad axis), then takes the
grid length as `checked_product` of the pencil's memory shape, the local length. On `some` the
entries are what `LocalGridIter` reads from the stored local coordinate slices at the `i`-th
memory-order state (`Layout.LocalGrid.grid_spec`). -/
theorem grid_final {β : Type} (P : Pencil N M) (c : Fin M → ℕ) (axes : Fin N → List β)
    (expected actual ms : Slice Std.Usize) (hexpLen : expected.length = N)
    (hactLen : actual.length = N) (hexp : ∀ a : Fin N, (expected.val[a.val]!).val = P.globalShape a)
    (hact : ∀ a : Fin N, (actual.val[a.val]!).val = (axes a).length)
    (hms : vals ms = List.ofFn (P.layout c).memExt) (fits : (P.layout c).localLen ≤ Usize.max) :
    ∃ o, first_length_mismatch expected actual = ok (.Ok o) ∧
      match o with
      | some axis => grid P c axes = none ∧
          ∃ a : Fin N, axis.val = a.val ∧ (axes a).length ≠ P.globalShape a ∧
            ∀ b : Fin N, b < a → (axes b).length = P.globalShape b
      | none => ∃ len : Std.Usize, checked_product ms = ok (.Ok len) ∧
          len.val = (P.layout c).localLen ∧
          grid P c axes = some fun i a => (axes a)[(P.layout c).lo a +
            (PencilSpec.Algorithm.Array.ArrayOps.GridAndGuards.stateAt (P.layout c)
              (fun a j => (axes a)[j]?) i.val).memIdx ((P.layout c).perm.symm a)]? := by
  obtain ⟨o, ho, hspec⟩ := PencilSpec.Impl.Array.Layout.GatherAndGrid.validateAxisLengths_final
    P.globalShape axes expected actual hexpLen hactLen hexp hact
  refine ⟨o, ho, ?_⟩
  match o, hspec with
  | some _, ⟨hbad, rest⟩ =>
    exact ⟨by simp [grid, hbad], rest⟩
  | none, hok =>
    obtain ⟨p, hp, hpost⟩ := PencilSpec.Impl.Array.Layout.Arithmetic.checked_product_final ms
    have hprod : (vals ms).prod = (P.layout c).localLen := by
      rw [hms, List.prod_ofFn, PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal.Layout.localLen_eq_memProd]
    rcases p with len | e
    · have hpost : checkedProduct Usize.max (vals ms) = some len.val := hpost
      rw [checkedProduct_eq _ usize_max_pos, hprod, ite_eq_right (by omega)] at hpost
      exact ⟨len, hp, (Option.some.inj hpost).symm, by simp [grid, hok]⟩
    · have hnone : checkedProduct Usize.max (vals ms) = none := hpost.2
      rw [checkedProduct_eq _ usize_max_pos, hprod, ite_eq_right (by omega)] at hnone
      cases hnone

end Finals

end PencilSpec.Impl.Array.Layout.ViewAccess
