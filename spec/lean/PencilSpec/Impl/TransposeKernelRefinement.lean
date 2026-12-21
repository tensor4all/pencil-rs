import Aeneas
import PencilSpec.Spec.IoPersistence
import PencilSpec.Spec.ArrayConstruction
import PencilSpec.Spec.Transpose
import PencilSpec.Algorithm.ArrayLayout
import PencilSpec.Algorithm.Transpose
import PencilSpec.Algorithm.TransposeDistributed
import PencilSpec.Algorithm.TransposeExchange
import PencilSpec.Algorithm.RegionWalk
import PencilSpec.Impl.TransposeKernel

/-!
# Refinement of the Aeneas-extracted `transpose_kernel.rs`

Every public kernel returns an outer `ok` on all inputs and both `usize` widths. The theorems
give the exact `Ok` values, `Err` variants and mutable-slice post-states:
- `validate_axes`, `invert_permutation`: acceptance exactly for duplicate-free in-range axes,
  the scratch flags at the first bad axis, and the inverse of a bijection.
- `validate_decomposition_rank`, `complete_axes`, `single_changed_axis`: exact results.
- `intersect_ranges`, `region_spatial_len`: `Algorithm.TransposeDistributed.Region.inter` and
  `Region.size`, and `Spec.IoPersistence.ZeroFirstCheckedProductSpec`.
- `peer_scaled`, `checked_mpi_count`, `checked_partition_count`, `plan_descriptor_len`: exact
  checked arithmetic.
- `validate_region_offsets`: early accepts, soundness and completeness against
  `Algorithm.Transpose.Layout.off`.
- `build_region_walk`, `advance_region_outer`: `Algorithm.RegionWalk.regionWalk` and
  `advanceOuter`, including length-1 outer axes with any stride.
- `local_transpose_offsets`: `Layout.off` of the decoded coordinate and
  `Algorithm.Transpose.localIndex`.
- `build_fused_transpose_plan`: `Algorithm.Transpose.fuseAxes`, `fusedSrcUnitAxis`,
  `dst_strides[0] = 1`, `src_unit_axis.isSome`, and `fusedOffsetPairs`.

Overflow errors after `build_region_walk` starts writing its outputs, and the
`PreparationFailed` paths of `local_transpose_offsets` past its input checks, are proven
unreachable under the layout hypotheses and panic-free in general; their partial output
contents are not described.
-/

namespace PencilSpec.Impl.TransposeKernelRefinement

open Aeneas Aeneas.Std Result
open PencilSpec.Algorithm.Transpose PencilSpec.Algorithm.TransposeDistributed
open PencilSpec.Algorithm.RegionWalk
open PencilSpec.Impl.TransposeKernel

/-! ## Slice contents as lists of naturals -/

/-- The natural-number contents of a `usize` slice. -/
def vals (s : Slice Std.Usize) : List ℕ := s.val.map (·.val)

/-- The `start` fields of an `AxisRange` slice. -/
def starts (s : Slice AxisRange) : List ℕ := s.val.map (·.start.val)

/-- The `end` fields of an `AxisRange` slice. -/
def ends (s : Slice AxisRange) : List ℕ := s.val.map (·.«end».val)

/-- The first index of `axes` that is out of range for `n` or repeats an earlier entry:
the index where `mark_axes` stops. -/
def firstBadAxis (n : ℕ) (axes : List ℕ) : Option ℕ :=
  (List.range axes.length).find? (fun i => decide (n ≤ axes[i]! ∨ axes[i]! ∈ axes.take i))

def validateAxesErrorToSpec (dimensions : ℕ) : TransposeKernelError →
    Option PencilSpec.Spec.ArrayConstruction.AxisValidationError
  | .OutOfBounds axis => some (.outOfBounds axis.val dimensions)
  | .Duplicate axis => some (.duplicate axis.val)
  | _ => none

def validateAxesResultToSpec (dimensions : ℕ)
    (result : core.result.Result Unit TransposeKernelError) :
    Option PencilSpec.Spec.ArrayConstruction.AxisValidationError :=
  match result with
  | .Ok _ => none
  | .Err error => validateAxesErrorToSpec dimensions error

/-- The first index of `axes` that is not below `bound`: where `axes_below` stops. -/
def firstAxisNotBelow (bound : ℕ) (axes : List ℕ) : Option ℕ :=
  (List.range axes.length).find? (fun i => decide (bound ≤ axes[i]!))

/-- `perm_axes` holds a layout's permutation: entry `p` is the logical axis at memory
position `p`. -/
def permVals {N : ℕ} (perm : Equiv.Perm (Fin N)) : List ℕ := List.ofFn (fun p => (perm p).val)


/-! ## Axes: `validate_axes`, `invert_permutation`, `validate_decomposition_rank`,
`complete_axes`, `single_changed_axis` -/

private lemma pa_wp_spec_to_exists {α : Type} {m : Result α} {P : α → Prop} (h : m ⦃ P ⦄) :
    ∃ v, m = ok v ∧ P v := by
  cases hm : m with
  | ret v =>
    rw [hm] at h
    exact ⟨v, rfl, (WP.spec_ok v).1 h⟩
  | vis e k =>
    rw [hm, WP.spec_vis] at h
    exact False.elim h
  | div =>
    rw [hm, WP.spec_div] at h
    exact False.elim h

private lemma pa_bne_true {x y : Std.Usize} (h : x.val ≠ y.val) : (x != y) = true := by
  simp only [bne_iff_ne, ne_eq]
  exact fun e => h (by rw [e])

private lemma pa_bne_false {x y : Std.Usize} (h : x.val = y.val) : (x != y) = false := by
  have e : x = y := UScalar.eq_of_val_eq h
  simp [e]

@[simp] private lemma pa_vals_length (s : Slice Std.Usize) : (vals s).length = s.length := by
  simp [vals]

private lemma pa_vals_get! (s : Slice Std.Usize) (i : ℕ) (hi : i < s.length) :
    (vals s)[i]! = (s.val[i]'hi).val := by
  simp [vals, hi]

private lemma pa_add_one_spec {α : Type} (s : Slice α) (i : Std.Usize) (hi : i.val < s.length) :
    (i + 1#usize) ⦃ j => j.val = i.val + 1 ⦄ := by
  have hmax : i.val + (1#usize : Std.Usize).val ≤ Usize.max := by
    have : s.length ≤ Usize.max := Slice.length_ineq s
    simp; omega
  apply WP.spec_mono (Usize.add_spec hmax)
  intro j hj
  simpa using hj

/-! ### `validate_axes` -/

private def pa_bad (n : ℕ) (l : List ℕ) (i : ℕ) : Prop := n ≤ l[i]! ∨ l[i]! ∈ l.take i

private lemma pa_fba_some (n : ℕ) (l : List ℕ) (k : ℕ) (hk : k < l.length)
    (hbad : pa_bad n l k) (hgood : ∀ t < k, ¬ pa_bad n l t) : firstBadAxis n l = some k := by
  unfold firstBadAxis
  rw [List.find?_range_eq_some]
  refine ⟨by simpa [pa_bad] using hbad, by simpa using hk, fun j hj => ?_⟩
  simpa [pa_bad] using hgood j hj

private lemma pa_fba_none (n : ℕ) (l : List ℕ) (hgood : ∀ t < l.length, ¬ pa_bad n l t) :
    firstBadAxis n l = none := by
  unfold firstBadAxis
  rw [List.find?_range_eq_none]
  intro i hi
  simpa [pa_bad] using hgood i hi

private lemma pa_fba_none_iff (n : ℕ) (l : List ℕ) :
    firstBadAxis n l = none ↔ (∀ a ∈ l, a < n) ∧ l.Nodup := by
  unfold firstBadAxis
  rw [List.find?_range_eq_none]
  constructor
  · intro hg
    have hg' : ∀ i (hi : i < l.length), l[i] < n ∧ l[i] ∉ l.take i := by
      intro i hi
      have := hg i hi
      simp only [Bool.not_eq_true', decide_eq_false_iff_not, not_or, not_le, getElem!_pos l i hi]
        at this
      exact this
    refine ⟨fun a ha => ?_, ?_⟩
    · obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.1 ha
      exact (hg' i hi).1
    · rw [List.nodup_iff_getElem?_ne_getElem?]
      intro i j hij hj he
      rw [List.getElem?_eq_getElem (by omega), List.getElem?_eq_getElem hj, Option.some_inj] at he
      apply (hg' j hj).2
      rw [← he, List.mem_take_iff_getElem]
      exact ⟨i, by omega, rfl⟩
  · rintro ⟨hb, hnd⟩ i hi
    simp only [Bool.not_eq_true', decide_eq_false_iff_not, not_or, not_le, getElem!_pos l i hi]
    refine ⟨hb _ (List.getElem_mem hi), fun hm => ?_⟩
    obtain ⟨j, hj, he⟩ := List.mem_take_iff_getElem.1 hm
    have := (List.Nodup.getElem_inj_iff hnd).1 he
    omega

private lemma pa_bad_take_eq (n : ℕ) (axes : List ℕ) (k i : ℕ) (hik : i < k) :
    pa_bad n (axes.take k) i = pa_bad n axes i := by
  simp only [pa_bad, List.getElem!_take_of_lt k i axes hik,
    List.take_take, Nat.min_eq_left (Nat.le_of_lt hik)]

private lemma pa_fba_take_none (n : ℕ) (axes : List ℕ) (k : ℕ)
    (hk : k < axes.length) (hgood : ∀ i, i < k → ¬ pa_bad n axes i) :
    firstBadAxis n (axes.take k) = none := by
  have hkLenTake : (axes.take k).length = k := by
    simp [List.length_take, Nat.min_eq_left (Nat.le_of_lt hk)]
  apply pa_fba_none
  intro i hi
  have hik : i < k := by rw [hkLenTake] at hi; exact hi
  rw [pa_bad_take_eq n axes k i hik]
  exact hgood i hik

private def pa_va_post (dims : Std.Usize) (axes : Slice Std.Usize) :
    core.result.Result Unit TransposeKernelError × Slice Bool → Prop
  | (r, seen') => seen'.length = dims.val ∧
      match firstBadAxis dims.val (vals axes) with
      | none => r = .Ok () ∧ ∀ i < dims.val, seen'.val[i]! = decide (i ∈ vals axes)
      | some k =>
        (∃ a : Std.Usize, axes.val[k]? = some a ∧
          r = .Err (if dims.val ≤ a.val then .OutOfBounds a else .Duplicate a)) ∧
        ∀ i < dims.val, seen'.val[i]! = decide (i ∈ (vals axes).take k)

private lemma pa_clear_flags_spec (seen : Slice Bool) :
    clear_flags seen ⦃ s => s.length = seen.length ∧ ∀ x < seen.length, s.val[x]! = false ⦄ := by
  unfold clear_flags clear_flags_loop
  apply loop.spec_decr_nat (measure := fun st : Slice Bool × Std.Usize => seen.length - st.2.val)
    (inv := fun st : Slice Bool × Std.Usize => st.1.length = seen.length ∧
      st.2.val ≤ seen.length ∧ ∀ x < st.2.val, st.1.val[x]! = false)
  · rintro ⟨s, j⟩ ⟨hl, hj, hv⟩
    dsimp only at hl hj hv
    unfold clear_flags_loop.body
    by_cases hlt : j < Slice.len s
    · have hlt' : j.val < s.length := by simpa using hlt
      simp only [hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.update_spec s j false hlt')
      rintro s2 rfl
      apply WP.spec_bind (pa_add_one_spec s j hlt')
      intro j1 hj1
      simp only [WP.spec_ok]
      refine ⟨⟨by simp [hl], by omega, ?_⟩, by omega⟩
      intro x hx
      by_cases hxj : x = j.val
      · subst hxj
        simp [hlt']
      · have := hv x (by omega)
        simp only [List.getElem!_eq_getElem?_getD, Slice.set_val_eq] at this ⊢
        rw [List.getElem?_set_ne (Ne.symm hxj), this]
    · have hge : s.length ≤ j.val := by simpa using hlt
      simp only [hlt, ↓reduceIte, WP.spec_ok]
      exact ⟨hl, fun x hx => hv x (by omega)⟩
  · exact ⟨rfl, by simp, by simp⟩

private lemma pa_mark_axes_spec (dims : Std.Usize) (axes : Slice Std.Usize) (seen : Slice Bool)
    (hl : seen.length = dims.val) (hf : ∀ x < dims.val, seen.val[x]! = false) :
    mark_axes axes seen ⦃ pa_va_post dims axes ⦄ := by
  unfold mark_axes mark_axes_loop
  apply loop.spec_decr_nat
    (measure := fun st : Slice Bool × Std.Usize => axes.length - st.2.val)
    (inv := fun st : Slice Bool × Std.Usize => st.1.length = dims.val ∧
      st.2.val ≤ axes.length ∧ (∀ t < st.2.val, ¬ pa_bad dims.val (vals axes) t) ∧
      ∀ x < dims.val, st.1.val[x]! = decide (x ∈ (vals axes).take st.2.val))
  · rintro ⟨s, j⟩ ⟨hs, hj, hg, hv⟩
    dsimp only at hs hj hg hv
    unfold mark_axes_loop.body
    by_cases hlt : j < Slice.len axes
    · have hlt' : j.val < axes.length := by simpa using hlt
      simp only [hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec axes j hlt')
      rintro axis rfl
      have hax : (vals axes)[j.val]! = (axes.val[j.val]).val := pa_vals_get! axes j.val hlt'
      have hsome : axes.val[j.val]? = some axes.val[j.val] := List.getElem?_eq_getElem _
      by_cases hge : axes.val[j.val] >= Slice.len s
      · have hge' : dims.val ≤ (axes.val[j.val]).val := by
          have := hge; simp only [ge_iff_le, UScalar.le_equiv, Slice.len_val] at this; omega
        simp only [hge, ↓reduceIte, WP.spec_ok, pa_va_post]
        rw [pa_fba_some _ _ j.val (by simpa using hlt') (Or.inl (by omega)) hg]
        exact ⟨hs, ⟨_, hsome, by simp [hge']⟩, hv⟩
      · have hlt2 : (axes.val[j.val]).val < dims.val := by
          have := hge; simp only [ge_iff_le, UScalar.le_equiv, Slice.len_val, not_le] at this
          omega
        have hlt3 : (axes.val[j.val]).val < s.val.length := by
          have := hs; simp only [Slice.length] at this; omega
        simp only [hge, ↓reduceIte]
        apply WP.spec_bind (Slice.index_usize_spec s _ hlt3)
        rintro b rfl
        have hb : s.val[(axes.val[j.val]).val] =
            decide ((axes.val[j.val]).val ∈ (vals axes).take j.val) := by
          rw [← hv _ hlt2, getElem!_pos]
        by_cases hdup : (axes.val[j.val]).val ∈ (vals axes).take j.val
        · simp only [hb, hdup, decide_true, ↓reduceIte, WP.spec_ok, pa_va_post]
          rw [pa_fba_some _ _ j.val (by simpa using hlt') (Or.inr (by rw [hax]; exact hdup)) hg]
          exact ⟨hs, ⟨_, hsome, by simp [Nat.not_le.2 hlt2]⟩, hv⟩
        · simp only [hb, hdup, decide_false, Bool.false_eq_true, ↓reduceIte]
          apply WP.spec_bind (Slice.update_spec s _ true (by omega))
          rintro s2 rfl
          apply WP.spec_bind (pa_add_one_spec axes j hlt')
          intro j1 hj1
          simp only [WP.spec_ok]
          have htake : (vals axes).take (j.val + 1) =
              (vals axes).take j.val ++ [(axes.val[j.val]).val] := by
            rw [List.take_add_one, List.getElem?_eq_getElem (by simpa using hlt')]
            simp [vals]
          refine ⟨⟨by simp [hs], by omega, ?_, ?_⟩, by omega⟩
          · intro t ht
            rw [hj1] at ht
            rcases Nat.lt_succ_iff_lt_or_eq.1 ht with ht | rfl
            · exact hg t ht
            · rintro (h | h)
              · rw [hax] at h; omega
              · rw [hax] at h; exact hdup h
          · intro x hx
            rw [hj1, htake]
            by_cases hxa : x = (axes.val[j.val]).val
            · subst hxa
              simp [hs, hlt2]
            · have := hv x hx
              simp only [List.getElem!_eq_getElem?_getD, Slice.set_val_eq] at this ⊢
              rw [List.getElem?_set_ne (Ne.symm hxa), this]
              simp [hxa]
    · have hge : axes.length ≤ j.val := by simpa using hlt
      simp only [hlt, ↓reduceIte, WP.spec_ok, pa_va_post]
      have hj' : j.val = axes.length := by omega
      rw [pa_fba_none _ _ (by simpa [hj'] using hg)]
      refine ⟨hs, trivial, fun x hx => ?_⟩
      rw [hv x hx, hj', ← pa_vals_length, List.take_length]
  · exact ⟨hl, by simp, fun t ht => absurd ht (by simp), fun x hx => by simp [hf x hx]⟩

private lemma pa_validate_axes_spec (dims : Std.Usize) (axes : Slice Std.Usize)
    (seen : Slice Bool) (h : seen.length = dims.val) :
    validate_axes dims axes seen ⦃ pa_va_post dims axes ⦄ := by
  unfold validate_axes
  have h' : seen.val.length = dims.val := h
  simp only [pa_bne_false (x := Slice.len seen) (y := dims) (by simpa using h'),
    Bool.false_eq_true, ↓reduceIte]
  apply WP.spec_bind (pa_clear_flags_spec seen)
  rintro s ⟨hl, hf⟩
  exact pa_mark_axes_spec dims axes s (by omega) (fun x hx => hf x (by omega))

private lemma pa_va_post_ok (dims : Std.Usize) (axes : Slice Std.Usize)
    (r : core.result.Result Unit TransposeKernelError) (s' : Slice Bool)
    (hp : pa_va_post dims axes (r, s')) :
    (∃ u, r = .Ok u) ↔ (∀ a ∈ vals axes, a < dims.val) ∧ (vals axes).Nodup := by
  rw [← pa_fba_none_iff]
  obtain ⟨-, hp⟩ := hp
  revert hp
  cases firstBadAxis dims.val (vals axes) with
  | none => rintro ⟨rfl, -⟩; simp
  | some k =>
    rintro ⟨⟨a, -, rfl⟩, -⟩
    simp

/-! ### `invert_permutation` -/

private lemma pa_vals_set (o : Slice Std.Usize) (j x : Std.Usize) :
    vals (o.set j x) = (vals o).set j.val x.val := by
  simp [vals, List.map_set]

private lemma pa_write_inverse_spec (axes inverse : Slice Std.Usize)
    (hb : ∀ a ∈ vals axes, a < inverse.length) (hnd : (vals axes).Nodup) :
    write_inverse axes inverse ⦃ inv' => inv'.length = inverse.length ∧
      ∀ p < axes.length, (vals inv')[(vals axes)[p]!]! = p ⦄ := by
  unfold write_inverse write_inverse_loop
  apply loop.spec_decr_nat
    (measure := fun st : Slice Std.Usize × Std.Usize => axes.length - st.2.val)
    (inv := fun st : Slice Std.Usize × Std.Usize => st.1.length = inverse.length ∧
      st.2.val ≤ axes.length ∧ ∀ p < st.2.val, (vals st.1)[(vals axes)[p]!]! = p)
  · rintro ⟨v, j⟩ ⟨hl, hj, hv⟩
    dsimp only at hl hj hv
    unfold write_inverse_loop.body
    by_cases hlt : j < Slice.len axes
    · have hlt' : j.val < axes.length := by simpa using hlt
      simp only [hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec axes j hlt')
      rintro axis rfl
      have hax : (vals axes)[j.val]! = (axes.val[j.val]).val := pa_vals_get! axes j.val hlt'
      have hin : (axes.val[j.val]).val < v.length := by
        rw [hl, ← hax]
        apply hb
        rw [getElem!_pos (vals axes) j.val (by simpa using hlt')]
        exact List.getElem_mem _
      have hin' : axes.val[j.val] < Slice.len v := by simpa using hin
      simp only [hin', ↓reduceIte]
      apply WP.spec_bind (Slice.update_spec v _ j hin)
      rintro v2 rfl
      apply WP.spec_bind (pa_add_one_spec axes j hlt')
      intro j1 hj1
      simp only [WP.spec_ok]
      refine ⟨⟨by simp [hl], by omega, ?_⟩, by omega⟩
      intro p hp
      rw [hj1] at hp
      rw [pa_vals_set, List.getElem!_eq_getElem?_getD]
      rcases Nat.lt_succ_iff_lt_or_eq.1 hp with hp | rfl
      · have hne : (vals axes)[p]! ≠ (axes.val[j.val]).val := by
          rw [← hax, getElem!_pos (vals axes) p (by rw [pa_vals_length]; omega),
            getElem!_pos (vals axes) j.val (by simpa using hlt')]
          intro he
          have := (List.Nodup.getElem_inj_iff hnd).1 he
          omega
        rw [List.getElem?_set_ne (Ne.symm hne), ← List.getElem!_eq_getElem?_getD]
        exact hv p hp
      · rw [hax, List.getElem?_set_self (by simpa using hin)]
        rfl
    · have hge : axes.length ≤ j.val := by simpa using hlt
      simp only [hlt, ↓reduceIte, WP.spec_ok]
      exact ⟨hl, fun p hp => hv p (by omega)⟩
  · exact ⟨rfl, by simp, fun p hp => absurd hp (by simp)⟩

private lemma pa_mem_of_nodup (l : List ℕ) (hb : ∀ a ∈ l, a < l.length) (hnd : l.Nodup) (a : ℕ)
    (ha : a < l.length) : a ∈ l := by
  have hsub : l.toFinset ⊆ Finset.range l.length := fun x hx =>
    Finset.mem_range.2 (hb x (List.mem_toFinset.1 hx))
  have heq := Finset.eq_of_subset_of_card_le hsub (by simp [List.toFinset_card_of_nodup hnd])
  exact List.mem_toFinset.1 (heq ▸ Finset.mem_range.2 ha)

theorem validate_axes_length_mismatch (dims : Std.Usize) (axes : Slice Std.Usize)
    (seen : Slice Bool) (h : seen.length ≠ dims.val) :
    validate_axes dims axes seen = ok (.Err .LengthMismatch, seen) := by
  have h' : seen.val.length ≠ dims.val := h
  unfold validate_axes
  simp [h']

/-- Exact result: `seen'` marks the axes scanned before the first bad one, and the error names
that axis. -/
theorem validate_axes_exact (dims : Std.Usize) (axes : Slice Std.Usize) (seen : Slice Bool)
    (h : seen.length = dims.val) :
    ∃ r seen', validate_axes dims axes seen = ok (r, seen') ∧ seen'.length = dims.val ∧
      match firstBadAxis dims.val (vals axes) with
      | none => r = .Ok () ∧ ∀ i < dims.val, seen'.val[i]! = decide (i ∈ vals axes)
      | some k =>
        (∃ a : Std.Usize, axes.val[k]? = some a ∧
          r = .Err (if dims.val ≤ a.val then .OutOfBounds a else .Duplicate a)) ∧
        ∀ i < dims.val, seen'.val[i]! = decide (i ∈ (vals axes).take k) := by
  obtain ⟨⟨r, seen'⟩, hr, hp⟩ := pa_wp_spec_to_exists (pa_validate_axes_spec dims axes seen h)
  exact ⟨r, seen', hr, hp⟩

/-- `validate_axes` accepts exactly the duplicate-free axis lists inside `0 ..< dims`. -/
theorem validate_axes_refines_nodup (dims : Std.Usize) (axes : Slice Std.Usize)
    (seen : Slice Bool) (h : seen.length = dims.val) :
    ∃ r seen', validate_axes dims axes seen = ok (r, seen') ∧
      ((∃ u, r = .Ok u) ↔ (∀ a ∈ vals axes, a < dims.val) ∧ (vals axes).Nodup) := by
  obtain ⟨⟨r, seen'⟩, hr, hp⟩ := pa_wp_spec_to_exists (pa_validate_axes_spec dims axes seen h)
  exact ⟨r, seen', hr, pa_va_post_ok dims axes r seen' hp⟩

theorem validate_axes_exact_refines_array_construction (dims : Std.Usize)
    (axes : Slice Std.Usize) (seen : Slice Bool) (h : seen.length = dims.val) :
    ∃ r seen', validate_axes dims axes seen = ok (r, seen') ∧
      ((∃ u, r = .Ok u) ↔
        PencilSpec.Spec.ArrayConstruction.firstAxisError dims.val (vals axes) = none) ∧
      PencilSpec.Spec.ArrayConstruction.firstAxisError dims.val (vals axes) =
        validateAxesResultToSpec dims.val r ∧
      (match firstBadAxis dims.val (vals axes) with
      | none => r = .Ok () ∧ ∀ i < dims.val, seen'.val[i]! = decide (i ∈ vals axes)
      | some k =>
        (∃ a : Std.Usize, axes.val[k]? = some a ∧
          r = .Err (if dims.val ≤ a.val then .OutOfBounds a else .Duplicate a)) ∧
        ∀ i < dims.val, seen'.val[i]! = decide (i ∈ (vals axes).take k)) := by
  obtain ⟨r, seen', hExact, hLen, hScan⟩ := validate_axes_exact dims axes seen h
  obtain ⟨other, seenOther, hOther, hAccept⟩ := validate_axes_refines_nodup dims axes seen h
  have hpair : (r, seen') = (other, seenOther) := Result.ok_injective (hExact.symm.trans hOther)
  have hr : r = other := congrArg Prod.fst hpair
  have hSpec := PencilSpec.Spec.ArrayConstruction.firstAxisError_none_iff dims.val (vals axes)
  have hExactOutcome :
      PencilSpec.Spec.ArrayConstruction.firstAxisError dims.val (vals axes) =
        validateAxesResultToSpec dims.val r := by
    cases hbadAxis : firstBadAxis dims.val (vals axes) with
    | none =>
        have hprops := (pa_fba_none_iff dims.val (vals axes)).1 hbadAxis
        have hSpecNone := hSpec.2 hprops
        have hScanNone := hScan
        simp [hbadAxis] at hScanNone
        rcases hScanNone with ⟨hok, _⟩
        rw [hSpecNone, hok]
        rfl
    | some index =>
        have hScanSome := hScan
        simp [hbadAxis] at hScanSome
        obtain ⟨⟨axis, hAxisAt, hKernelError⟩, _⟩ := hScanSome
        have hfirst : firstBadAxis dims.val (vals axes) = some index := hbadAxis
        unfold firstBadAxis at hfirst
        rw [List.find?_range_eq_some] at hfirst
        obtain ⟨hBadAt, hIndex, hGoodBefore⟩ := hfirst
        have hIndexVal : index < (vals axes).length := by simpa using hIndex
        have hIndexSlice : index < axes.length := by simpa [pa_vals_length] using hIndexVal
        have hbad : pa_bad dims.val (vals axes) index := by simpa [pa_bad] using hBadAt
        have hgood : ∀ i, i < index → ¬ pa_bad dims.val (vals axes) i := by
          intro i hi
          simpa [pa_bad] using hGoodBefore i hi
        have hprefixNone := pa_fba_take_none dims.val (vals axes) index hIndexVal hgood
        have hprefixProps := (pa_fba_none_iff dims.val ((vals axes).take index)).1 hprefixNone
        have hSpecBad := PencilSpec.Spec.ArrayConstruction.firstAxisError_eq_at_bad_index
          dims.val (vals axes) index hIndexVal hprefixProps.1 hprefixProps.2 hbad
        have hvalsAxis : (vals axes)[index]! = axis.val := by
          have hvalsGet := pa_vals_get! axes index hIndexSlice
          have haxisGet : axes.val[index]'hIndexSlice = axis := by
            have hoption := hAxisAt
            rw [List.getElem?_eq_getElem hIndexSlice] at hoption
            exact Option.some.inj hoption
          rw [hvalsGet, haxisGet]
        rw [hSpecBad, hKernelError]
        by_cases hbound : dims.val ≤ axis.val <;>
          simp [validateAxesResultToSpec, validateAxesErrorToSpec, hvalsAxis, hbound]
  refine ⟨r, seen', hExact, ?_, hExactOutcome, hScan⟩
  rw [hSpec]
  simpa [hr] using hAccept

theorem invert_permutation_length_mismatch (axes : Slice Std.Usize) (seen : Slice Bool)
    (inverse : Slice Std.Usize) (h : seen.length ≠ axes.length ∨ inverse.length ≠ axes.length) :
    invert_permutation axes seen inverse = ok (.Err .LengthMismatch, seen, inverse) := by
  unfold invert_permutation
  rcases h with h | h
  · have h' : seen.val.length ≠ axes.val.length := h
    simp [h']
  · have h' : inverse.val.length ≠ axes.val.length := h
    simp [h']

/-- A failed validation is returned as is, with `inverse` untouched. -/
theorem invert_permutation_validate_err (axes : Slice Std.Usize) (seen : Slice Bool)
    (inverse : Slice Std.Usize) (hs : seen.length = axes.length)
    (hi : inverse.length = axes.length) {e : TransposeKernelError} {seen' : Slice Bool}
    (hv : validate_axes (Slice.len axes) axes seen = ok (.Err e, seen')) :
    invert_permutation axes seen inverse = ok (.Err e, seen', inverse) := by
  unfold invert_permutation
  simp only [pa_bne_false (x := Slice.len seen) (y := Slice.len axes) (by simpa using hs),
    pa_bne_false (x := Slice.len inverse) (y := Slice.len axes) (by simpa using hi),
    Bool.false_eq_true, ↓reduceIte, hv]
  simp [core.result.Result.Insts.CoreOpsTry.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual]

/-- `invert_permutation` succeeds iff `axes` is a bijection on `0 ..< n`, and then `inverse'`
is its inverse. -/
theorem invert_permutation_bijection (axes : Slice Std.Usize) (seen : Slice Bool)
    (inverse : Slice Std.Usize) (hs : seen.length = axes.length)
    (hi : inverse.length = axes.length) :
    ∃ r seen' inverse', invert_permutation axes seen inverse = ok (r, seen', inverse') ∧
      inverse'.length = axes.length ∧
      ((∃ u, r = .Ok u) ↔ (∀ a ∈ vals axes, a < axes.length) ∧ (vals axes).Nodup) ∧
      ((∃ u, r = .Ok u) →
        (∀ p < axes.length, (vals inverse')[(vals axes)[p]!]! = p) ∧
        (∀ a < axes.length, (vals axes)[(vals inverse')[a]!]! = a)) := by
  suffices hsp : invert_permutation axes seen inverse ⦃ x => x.2.2.length = axes.length ∧
      ((∃ u, x.1 = .Ok u) ↔ (∀ a ∈ vals axes, a < axes.length) ∧ (vals axes).Nodup) ∧
      ((∃ u, x.1 = .Ok u) →
        (∀ p < axes.length, (vals x.2.2)[(vals axes)[p]!]! = p) ∧
        (∀ a < axes.length, (vals axes)[(vals x.2.2)[a]!]! = a)) ⦄ by
    obtain ⟨⟨r, s', i'⟩, h1, h2⟩ := pa_wp_spec_to_exists hsp
    exact ⟨r, s', i', h1, h2⟩
  unfold invert_permutation
  simp only [pa_bne_false (x := Slice.len seen) (y := Slice.len axes) (by simpa using hs),
    pa_bne_false (x := Slice.len inverse) (y := Slice.len axes) (by simpa using hi),
    Bool.false_eq_true, ↓reduceIte]
  apply WP.spec_bind (pa_validate_axes_spec (Slice.len axes) axes seen (by simpa using hs))
  rintro ⟨r, seen1⟩ hp
  have hiff := pa_va_post_ok _ _ r seen1 hp
  simp only [Slice.len_val] at hiff
  cases r with
  | Ok u =>
    obtain ⟨hb, hnd⟩ := hiff.1 ⟨u, rfl⟩
    apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Ok.spec u)
    rintro cf rfl
    apply WP.spec_bind (pa_write_inverse_spec axes inverse (fun a ha => by
      have := hb a ha; omega) hnd)
    rintro inv' ⟨hl, hv⟩
    simp only [WP.spec_ok]
    refine ⟨by omega, ⟨fun _ => ⟨hb, hnd⟩, fun _ => ⟨u, trivial⟩⟩, fun _ => ⟨hv, fun a ha => ?_⟩⟩
    obtain ⟨p, hp, rfl⟩ := List.mem_iff_getElem.1
      (pa_mem_of_nodup (vals axes) (by simpa using hb) hnd a (by simpa using ha))
    have hp' : p < axes.length := by simpa using hp
    have := hv p hp'
    rw [getElem!_pos (vals axes) p hp] at this
    rw [this, getElem!_pos (vals axes) p hp]
  | Err e =>
    apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Err.spec e)
    rintro cf rfl
    apply WP.spec_bind
      (core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual_Err.spec
        Unit (core.convert.FromSame TransposeKernelError) e e rfl)
    rintro r1 rfl
    simp only [WP.spec_ok]
    refine ⟨hi, ?_, fun ⟨_, h⟩ => absurd h (by simp)⟩
    rw [← hiff]

theorem invert_permutation_bijection_refines_array_construction (axes : Slice Std.Usize)
    (seen : Slice Bool) (inverse : Slice Std.Usize)
    (hSeen : seen.length = axes.length) (hInverse : inverse.length = axes.length) :
    ∃ r seen' inverse', invert_permutation axes seen inverse = ok (r, seen', inverse') ∧
      inverse'.length = axes.length ∧
      ((∃ u, r = .Ok u) ↔
        (PencilSpec.Spec.ArrayConstruction.validatePermutation axes.length (vals axes)
          (by simp [pa_vals_length])).isOk = true) ∧
      ((∃ u, r = .Ok u) →
        (∀ position < axes.length,
          (vals inverse')[(vals axes)[position]!]! = position) ∧
        (∀ axis < axes.length,
          (vals axes)[(vals inverse')[axis]!]! = axis)) := by
  obtain ⟨r, seen', inverse', hrun, hlen, haccept, hinverse⟩ :=
    invert_permutation_bijection axes seen inverse hSeen hInverse
  have hSpecValid :
      (PencilSpec.Spec.ArrayConstruction.validatePermutation axes.length (vals axes)
        (by simp [pa_vals_length])).isOk = true ↔
        (∀ axis ∈ vals axes, axis < axes.length) ∧ (vals axes).Nodup := by
    rw [PencilSpec.Spec.ArrayConstruction.validatePermutation_isOk_iff,
      PencilSpec.Spec.ArrayConstruction.firstAxisError_none_iff]
  exact ⟨r, seen', inverse', hrun, hlen, haccept.trans hSpecValid.symm, hinverse⟩

theorem validate_decomposition_rank_spec (n m : Std.Usize) :
    validate_decomposition_rank n m =
      ok (if m.val = 0 ∨ n.val < m.val then .Err .InvalidDecompositionRank else .Ok ()) := by
  unfold validate_decomposition_rank
  by_cases h0 : m.val = 0
  · have : m = 0#usize := UScalar.eq_of_val_eq (by simpa using h0)
    simp [this]
  · have : m ≠ 0#usize := fun e => h0 (by simp [e])
    by_cases hlt : n.val < m.val <;> simp [this, h0, hlt]

theorem validate_decomposition_rank_refines_array_construction (n m : Std.Usize) :
    validate_decomposition_rank n m = ok
      (if (PencilSpec.Spec.ArrayConstruction.validateDecompositionRank n.val m.val).isSome
        then .Err .InvalidDecompositionRank else .Ok ()) := by
  rw [validate_decomposition_rank_spec]
  by_cases hbad : m.val = 0 ∨ n.val < m.val <;>
    simp [PencilSpec.Spec.ArrayConstruction.validateDecompositionRank, hbad]

/-! ### `complete_axes` -/

private def pa_ab_post (axes : Slice Std.Usize) (bound : Std.Usize)
    (r : core.result.Result Unit TransposeKernelError) : Prop :=
  (r = .Ok () ∧ firstAxisNotBelow bound.val (vals axes) = none) ∨
    ∃ k a, axes.val[k]? = some a ∧ firstAxisNotBelow bound.val (vals axes) = some k ∧
      r = .Err (.OutOfBounds a)

private lemma pa_axes_below_spec (axes : Slice Std.Usize) (bound : Std.Usize) :
    axes_below axes bound ⦃ pa_ab_post axes bound ⦄ := by
  unfold axes_below axes_below_loop
  apply loop.spec_decr_nat (measure := fun j : Std.Usize => axes.length - j.val)
    (inv := fun j : Std.Usize => j.val ≤ axes.length ∧
      ∀ t < j.val, (vals axes)[t]! < bound.val)
  · rintro j ⟨hj, hg⟩
    unfold axes_below_loop.body
    by_cases hlt : j < Slice.len axes
    · have hlt' : j.val < axes.length := by simpa using hlt
      simp only [hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec axes j hlt')
      rintro axis rfl
      have hax : (vals axes)[j.val]! = (axes.val[j.val]).val := pa_vals_get! axes j.val hlt'
      by_cases hge : axes.val[j.val] >= bound
      · have hge' : bound.val ≤ (axes.val[j.val]).val := by simpa using hge
        simp only [hge, ↓reduceIte, WP.spec_ok, pa_ab_post]
        refine Or.inr ⟨j.val, _, List.getElem?_eq_getElem _, ?_, rfl⟩
        unfold firstAxisNotBelow
        rw [List.find?_range_eq_some]
        exact ⟨by simp [hax, hge'], by simpa using hlt', fun t ht => by simpa using hg t ht⟩
      · have hlt2 : (axes.val[j.val]).val < bound.val := by simpa using hge
        simp only [hge, ↓reduceIte]
        apply WP.spec_bind (pa_add_one_spec axes j hlt')
        intro j1 hj1
        simp only [WP.spec_ok]
        refine ⟨⟨by omega, fun t ht => ?_⟩, by omega⟩
        rw [hj1] at ht
        rcases Nat.lt_succ_iff_lt_or_eq.1 ht with ht | rfl
        · exact hg t ht
        · rw [hax]; exact hlt2
    · have hge : axes.length ≤ j.val := by simpa using hlt
      simp only [hlt, ↓reduceIte, WP.spec_ok, pa_ab_post]
      refine Or.inl ⟨trivial, ?_⟩
      unfold firstAxisNotBelow
      rw [List.find?_range_eq_none]
      intro t ht
      simpa using hg t (by rw [pa_vals_length] at ht; omega)
  · exact ⟨by simp, fun t ht => absurd ht (by simp)⟩

private lemma pa_set_step (E O : List ℕ) (j x : ℕ) (hj : j < E.length) (hO : j < O.length)
    (hx : x = E[j]) : (E.take j ++ O.drop j).set j x = E.take (j + 1) ++ O.drop (j + 1) := by
  rw [List.set_append_right _ _ (by simp), List.drop_eq_getElem_cons hO, List.length_take,
    Nat.min_eq_left hj.le, Nat.sub_self, List.set_cons_zero, hx, List.take_add_one,
    List.getElem?_eq_getElem hj]
  simp only [Option.toList_some, List.append_assoc, List.singleton_append]

private lemma pa_fill_spec (out : Slice Std.Usize) (d : Std.Usize) :
    fill out d ⦃ o => o.length = out.length ∧ vals o = List.replicate out.length d.val ⦄ := by
  unfold fill fill_loop
  apply loop.spec_decr_nat
    (measure := fun st : Slice Std.Usize × Std.Usize => out.length - st.2.val)
    (inv := fun st : Slice Std.Usize × Std.Usize => st.1.length = out.length ∧
      st.2.val ≤ out.length ∧
      vals st.1 = (List.replicate out.length d.val).take st.2.val ++ (vals out).drop st.2.val)
  · rintro ⟨o, j⟩ ⟨hl, hj, hv⟩
    dsimp only at hl hj hv
    unfold fill_loop.body
    by_cases hlt : j < Slice.len o
    · have hlt' : j.val < o.length := by simpa using hlt
      simp only [hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.update_spec o j d hlt')
      rintro o2 rfl
      apply WP.spec_bind (pa_add_one_spec o j hlt')
      intro j1 hj1
      simp only [WP.spec_ok]
      refine ⟨⟨by simp [hl], by omega, ?_⟩, by omega⟩
      rw [pa_vals_set, hv, hj1]
      exact pa_set_step _ _ _ _ (by rw [List.length_replicate]; omega)
        (by rw [pa_vals_length]; omega) (by simp)
    · have hge : o.length ≤ j.val := by simpa using hlt
      simp only [hlt, ↓reduceIte, WP.spec_ok]
      refine ⟨hl, ?_⟩
      rw [hv, List.take_of_length_le (by rw [List.length_replicate]; omega),
        List.drop_of_length_le (by rw [pa_vals_length]; omega), List.append_nil]
  · exact ⟨rfl, by simp, by simp⟩

private lemma pa_scatter_spec (axes values o0 : Slice Std.Usize)
    (h : axes.length = values.length) (hb : ∀ a ∈ vals axes, a < o0.length) :
    scatter axes values o0 ⦃ o => vals o = ((vals axes).zip (vals values)).foldl
      (fun acc p => acc.set p.1 p.2) (vals o0) ⦄ := by
  unfold scatter scatter_loop
  apply loop.spec_decr_nat
    (measure := fun st : Slice Std.Usize × Std.Usize => axes.length - st.2.val)
    (inv := fun st : Slice Std.Usize × Std.Usize => st.1.length = o0.length ∧
      st.2.val ≤ axes.length ∧ vals st.1 =
        (((vals axes).zip (vals values)).take st.2.val).foldl
          (fun acc p => acc.set p.1 p.2) (vals o0))
  · rintro ⟨o, j⟩ ⟨hl, hj, hv⟩
    dsimp only at hl hj hv
    unfold scatter_loop.body
    by_cases hlt : j < Slice.len axes
    · have hlt' : j.val < axes.length := by simpa using hlt
      have hltv' : j.val < values.length := by omega
      have hltv : j < Slice.len values := by simpa using hltv'
      simp only [hlt, hltv, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec axes j hlt')
      rintro axis rfl
      have hax : (vals axes)[j.val]! = (axes.val[j.val]).val := pa_vals_get! axes j.val hlt'
      have hin : (axes.val[j.val]).val < o.length := by
        rw [hl, ← hax]
        apply hb
        rw [getElem!_pos (vals axes) j.val (by simpa using hlt')]
        exact List.getElem_mem _
      have hin' : axes.val[j.val] < Slice.len o := by simpa using hin
      simp only [hin', ↓reduceIte]
      apply WP.spec_bind (Pₘ := fun o2 : Slice Std.Usize =>
        o2 = o.set axes.val[j.val] values.val[j.val])
      · apply WP.spec_bind (Slice.index_usize_spec values j hltv')
        rintro x rfl
        exact Slice.update_spec o _ _ hin
      · rintro o2 rfl
        apply WP.spec_bind (pa_add_one_spec axes j hlt')
        intro j1 hj1
        simp only [WP.spec_ok]
        refine ⟨⟨by simp [hl], by omega, ?_⟩, by omega⟩
        rw [pa_vals_set, hv, hj1, List.take_add_one, List.foldl_append]
        have hz : ((vals axes).zip (vals values))[j.val]? =
            some ((axes.val[j.val]).val, (values.val[j.val]).val) := by
          simp [vals, hlt', hltv']
          rfl
        rw [hz]
        rfl
    · have hge : axes.length ≤ j.val := by simpa using hlt
      simp only [hlt, ↓reduceIte, WP.spec_ok]
      rw [hv, List.take_of_length_le (by simp only [List.length_zip, pa_vals_length]; omega)]
  · exact ⟨rfl, by simp, by simp⟩

private lemma pa_foldl_set_length (ps : List (ℕ × ℕ)) (init : List ℕ) :
    (ps.foldl (fun acc p => acc.set p.1 p.2) init).length = init.length := by
  induction ps generalizing init with
  | nil => rfl
  | cons p ps ih => simp [ih]

private lemma pa_foldl_set_not_mem (ps : List (ℕ × ℕ)) (init : List ℕ) (a : ℕ)
    (ha : a ∉ ps.map Prod.fst) :
    (ps.foldl (fun acc p => acc.set p.1 p.2) init)[a]? = init[a]? := by
  induction ps generalizing init with
  | nil => rfl
  | cons p ps ih =>
    simp only [List.map_cons, List.mem_cons, not_or] at ha
    rw [List.foldl_cons, ih _ ha.2, List.getElem?_set_ne (Ne.symm ha.1)]

private lemma pa_foldl_set_mem (ps : List (ℕ × ℕ)) (init : List ℕ)
    (hnd : (ps.map Prod.fst).Nodup) (k v : ℕ) (hk : (k, v) ∈ ps) (hlt : k < init.length) :
    (ps.foldl (fun acc p => acc.set p.1 p.2) init)[k]? = some v := by
  induction ps generalizing init with
  | nil => simp at hk
  | cons p ps ih =>
    rw [List.map_cons, List.nodup_cons] at hnd
    rw [List.foldl_cons]
    rcases List.mem_cons.1 hk with rfl | hk
    · rw [pa_foldl_set_not_mem _ _ _ hnd.1, List.getElem?_set_self hlt]
    · exact ih _ hnd.2 hk (by simpa using hlt)

theorem complete_axes_length_mismatch (axes values : Slice Std.Usize) (d : Std.Usize)
    (out : Slice Std.Usize) (h : axes.length ≠ values.length) :
    complete_axes axes values d out = ok (.Err .LengthMismatch, out) := by
  have h' : axes.val.length ≠ values.val.length := h
  unfold complete_axes
  simp [h']

/-- The first axis outside `out` is reported before `out` is touched. -/
theorem complete_axes_out_of_bounds (axes values : Slice Std.Usize) (d : Std.Usize)
    (out : Slice Std.Usize) (h : axes.length = values.length) (k : ℕ)
    (hk : firstAxisNotBelow out.length (vals axes) = some k) :
    ∃ a : Std.Usize, axes.val[k]? = some a ∧
      complete_axes axes values d out = ok (.Err (.OutOfBounds a), out) := by
  have h' := pa_bne_false (x := Slice.len axes) (y := Slice.len values) (by simpa using h)
  obtain ⟨r, hr, hp⟩ := pa_wp_spec_to_exists (pa_axes_below_spec axes (Slice.len out))
  have hk' : firstAxisNotBelow (Slice.len out).val (vals axes) = some k := by simpa using hk
  rcases hp with ⟨rfl, hn⟩ | ⟨k', a, ha, hk2, rfl⟩
  · rw [hn] at hk'
    cases hk'
  · rw [hk'] at hk2
    cases hk2
    refine ⟨a, ha, ?_⟩
    unfold complete_axes
    simp only [h', Bool.false_eq_true, ↓reduceIte]
    rw [hr]
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual]

/-- Exact result: `out` filled with `d`, then each `(axis, value)` pair written in order. -/
theorem complete_axes_exact (axes values : Slice Std.Usize) (d : Std.Usize)
    (out : Slice Std.Usize) (h : axes.length = values.length)
    (hb : ∀ a ∈ vals axes, a < out.length) :
    ∃ out', complete_axes axes values d out = ok (.Ok (), out') ∧
      vals out' = ((vals axes).zip (vals values)).foldl (fun acc p => acc.set p.1 p.2)
        (List.replicate out.length d.val) := by
  suffices hsp : complete_axes axes values d out ⦃ x => x.1 = .Ok () ∧
      vals x.2 = ((vals axes).zip (vals values)).foldl (fun acc p => acc.set p.1 p.2)
        (List.replicate out.length d.val) ⦄ by
    obtain ⟨⟨r, o⟩, h1, rfl, h3⟩ := pa_wp_spec_to_exists hsp
    exact ⟨o, h1, h3⟩
  have h' := pa_bne_false (x := Slice.len axes) (y := Slice.len values) (by simpa using h)
  unfold complete_axes
  simp only [h', Bool.false_eq_true, ↓reduceIte]
  apply WP.spec_bind (pa_axes_below_spec axes (Slice.len out))
  intro r hp
  have hnone : firstAxisNotBelow (Slice.len out).val (vals axes) = none := by
    unfold firstAxisNotBelow
    rw [List.find?_range_eq_none]
    intro t ht
    have ht' : t < (vals axes).length := by simpa using ht
    have := hb _ (List.getElem_mem ht')
    simpa [getElem!_pos (vals axes) t ht'] using this
  rcases hp with ⟨rfl, -⟩ | ⟨k, a, -, hk, -⟩
  · apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Ok.spec ())
    rintro cf rfl
    apply WP.spec_bind (pa_fill_spec out d)
    rintro o1 ⟨hl1, hv1⟩
    apply WP.spec_bind (pa_scatter_spec axes values o1 h (by rw [hl1]; exact hb))
    intro o2 hv2
    simp only [WP.spec_ok]
    exact ⟨trivial, by rw [hv2, hv1]⟩
  · rw [hnone] at hk
    cases hk

theorem complete_axes_refines_spec (axes values : Slice Std.Usize) (d : Std.Usize)
    (out : Slice Std.Usize) (h : axes.length = values.length)
    (hb : ∀ a ∈ vals axes, a < out.length) (hinj : (vals axes).Nodup) :
    ∃ out', complete_axes axes values d out = ok (.Ok (), out') ∧ out'.length = out.length ∧
      (∀ i < axes.length, (vals out')[(vals axes)[i]!]! = (vals values)[i]!) ∧
      (∀ a < out.length, a ∉ vals axes → (vals out')[a]! = d.val) := by
  obtain ⟨o, h1, h2⟩ := complete_axes_exact axes values d out h hb
  have hl : (vals o).length = out.length := by rw [h2, pa_foldl_set_length]; simp
  rw [pa_vals_length] at hl
  have hfst : ((vals axes).zip (vals values)).map Prod.fst = vals axes :=
    List.map_fst_zip (by simp [h])
  refine ⟨o, h1, hl, fun i hi => ?_, fun a ha hna => ?_⟩
  · have hi' : i < (vals axes).length := by rw [pa_vals_length]; exact hi
    have hiv : i < (vals values).length := by rw [pa_vals_length]; omega
    have hmem : ((vals axes)[i], (vals values)[i]) ∈ (vals axes).zip (vals values) := by
      have := List.getElem_mem (l := (vals axes).zip (vals values)) (n := i)
        (by rw [List.length_zip]; omega)
      rw [← List.getElem_zip (l := vals axes) (l' := vals values)
        (h := by rw [List.length_zip]; omega)]
      exact this
    rw [h2, getElem!_pos (vals axes) i hi', getElem!_pos (vals values) i hiv,
      List.getElem!_eq_getElem?_getD,
      pa_foldl_set_mem _ _ (by rw [hfst]; exact hinj) _ _ hmem
        (by rw [List.length_replicate]; exact hb _ (List.getElem_mem hi'))]
    rfl
  · rw [h2, List.getElem!_eq_getElem?_getD,
      pa_foldl_set_not_mem _ _ _ (by rw [hfst]; exact hna)]
    simp [ha]

theorem complete_axes_refines_array_construction (axes values : Slice Std.Usize)
    (default : Std.Usize) (out : Slice Std.Usize)
    (hLen : axes.length = values.length)
    (hBound : ∀ axis ∈ vals axes, axis < out.length) (hNodup : (vals axes).Nodup) :
    let decomp : Fin axes.length → Fin out.length := fun t =>
      ⟨(vals axes)[t.val]'(by simp), hBound _ (List.getElem_mem (by simp))⟩
    let coordsAt : Fin axes.length → Nat := fun t =>
      (vals values)[t.val]'(by rw [pa_vals_length, ← hLen]; exact t.isLt)
    ∃ output, complete_axes axes values default out = ok (.Ok (), output) ∧
      output.length = out.length ∧
      ∀ t, (vals output)[(decomp t).val]! =
        PencilSpec.Spec.ArrayConstruction.completeProcessCoords decomp coordsAt (decomp t) := by
  let decomp : Fin axes.length → Fin out.length := fun t =>
    ⟨(vals axes)[t.val]'(by simp), hBound _ (List.getElem_mem (by simp))⟩
  let coordsAt : Fin axes.length → Nat := fun t =>
    (vals values)[t.val]'(by rw [pa_vals_length, ← hLen]; exact t.isLt)
  have hdecompInjective : Function.Injective decomp := by
    intro i j hij
    apply Fin.ext
    have hvalues : (vals axes)[i.val]'(by simp) =
        (vals axes)[j.val]'(by simp) := congrArg Fin.val hij
    exact (List.Nodup.getElem_inj_iff hNodup).1 hvalues
  obtain ⟨output, hrun, houtLen, hvalues, _⟩ :=
    complete_axes_refines_spec axes values default out hLen hBound hNodup
  refine ⟨output, hrun, houtLen, fun t => ?_⟩
  have haxis : (decomp t).val = (vals axes)[t.val]! := by
    dsimp [decomp]
    exact (getElem!_pos (vals axes) t.val (by simp)).symm
  have hwritten := hvalues t.val (by simp)
  have hcoords : coordsAt t = (vals values)[t.val]! := by
    dsimp [coordsAt]
    exact (getElem!_pos (vals values) t.val
      (by rw [pa_vals_length, ← hLen]; exact t.isLt)).symm
  calc
    (vals output)[(decomp t).val]! = (vals output)[(vals axes)[t.val]!]! := by rw [haxis]
    _ = (vals values)[t.val]! := hwritten
    _ = coordsAt t := hcoords.symm
    _ = PencilSpec.Spec.ArrayConstruction.completeProcessCoords decomp coordsAt (decomp t) :=
      (PencilSpec.Spec.ArrayConstruction.completeProcessCoords_on_decomposed_axis
        decomp hdecompInjective coordsAt t).symm

/-! ### `single_changed_axis` -/

private lemma pa_fsc_spec (src dst : Slice Std.Usize) (h : src.length = dst.length) :
    find_single_change src dst ⦃ o => ∀ k, (∃ u : Std.Usize, o = some u ∧ u.val = k) ↔
        (k < src.length ∧ (vals src)[k]! ≠ (vals dst)[k]! ∧
          ∀ j < src.length, (vals src)[j]! ≠ (vals dst)[j]! → j = k) ⦄ := by
  unfold find_single_change find_single_change_loop
  apply loop.spec_decr_nat
    (measure := fun st : Option Std.Usize × Std.Usize => src.length - st.2.val)
    (inv := fun st : Option Std.Usize × Std.Usize => st.2.val ≤ src.length ∧
      (∀ j < st.2.val, (vals src)[j]! ≠ (vals dst)[j]! → ∃ u, st.1 = some u ∧ u.val = j) ∧
      (∀ u, st.1 = some u → u.val < st.2.val ∧ (vals src)[u.val]! ≠ (vals dst)[u.val]!))
  · rintro ⟨c, j⟩ ⟨hj, hall, hc⟩
    dsimp only at hj hall hc
    unfold find_single_change_loop.body
    by_cases hlt : j < Slice.len src
    · have hlt' : j.val < src.length := by simpa using hlt
      have hltd : j.val < dst.length := by omega
      simp only [hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec src j hlt')
      rintro x rfl
      apply WP.spec_bind (Slice.index_usize_spec dst j hltd)
      rintro y rfl
      have hs := pa_vals_get! src j.val hlt'
      have hd := pa_vals_get! dst j.val hltd
      by_cases hne : (src.val[j.val]).val = (dst.val[j.val]).val
      · simp only [pa_bne_false hne, Bool.false_eq_true, ↓reduceIte]
        apply WP.spec_bind (pa_add_one_spec src j hlt')
        intro j1 hj1
        simp only [WP.spec_ok]
        refine ⟨⟨by omega, fun t ht hdiff => ?_, fun u hu => ?_⟩, by omega⟩
        · rcases Nat.lt_succ_iff_lt_or_eq.1 (hj1 ▸ ht) with ht | rfl
          · exact hall t ht hdiff
          · exact absurd (by rw [hs, hd, hne]) hdiff
        · obtain ⟨h1, h2⟩ := hc u hu
          exact ⟨by omega, h2⟩
      · have hdiff : (vals src)[j.val]! ≠ (vals dst)[j.val]! := by rw [hs, hd]; exact hne
        simp only [pa_bne_true hne, ↓reduceIte]
        cases c with
        | some u =>
          simp only [core.option.Option.is_some, Option.isSome_some, ↓reduceIte, WP.spec_ok]
          intro k
          simp only [reduceCtorEq, false_and, exists_false, false_iff]
          rintro ⟨-, -, huniq⟩
          obtain ⟨hu1, hu2⟩ := hc u rfl
          have e1 := huniq j.val hlt' hdiff
          have e2 := huniq u.val (by omega) hu2
          omega
        | none =>
          simp only [core.option.Option.is_some, Option.isSome_none, Bool.false_eq_true,
            ↓reduceIte]
          apply WP.spec_bind (pa_add_one_spec src j hlt')
          intro j1 hj1
          simp only [WP.spec_ok]
          refine ⟨⟨by omega, fun t ht hd' => ?_, fun u hu => ?_⟩, by omega⟩
          · rcases Nat.lt_succ_iff_lt_or_eq.1 (hj1 ▸ ht) with ht | rfl
            · obtain ⟨u, hu, -⟩ := hall t ht hd'
              cases hu
            · exact ⟨j, rfl, rfl⟩
          · cases hu
            exact ⟨by omega, hdiff⟩
    · have hge : src.length ≤ j.val := by simpa using hlt
      simp only [hlt, ↓reduceIte, WP.spec_ok]
      intro k
      constructor
      · rintro ⟨u, rfl, rfl⟩
        obtain ⟨h1, h2⟩ := hc u rfl
        refine ⟨by omega, h2, fun t ht hd' => ?_⟩
        obtain ⟨u', hu', rfl⟩ := hall t (by omega) hd'
        cases hu'
        rfl
      · rintro ⟨hk, hdk, -⟩
        exact hall k (by omega) hdk
  · exact ⟨by simp, fun t ht => absurd ht (by simp), fun u hu => by cases hu⟩

theorem single_changed_axis_length_mismatch (src dst : Slice Std.Usize)
    (h : src.length ≠ dst.length) : single_changed_axis src dst = ok (.Err .LengthMismatch) := by
  have h' : src.val.length ≠ dst.val.length := h
  unfold single_changed_axis
  simp [h']

/-- `Ok (some k)` exactly when `k` is the unique index where the decompositions differ;
otherwise `Ok none`. -/
theorem single_changed_axis_refines_spec (src dst : Slice Std.Usize)
    (h : src.length = dst.length) :
    ∃ o, single_changed_axis src dst = ok (.Ok o) ∧
      ∀ k, (∃ u : Std.Usize, o = some u ∧ u.val = k) ↔
        (k < src.length ∧ (vals src)[k]! ≠ (vals dst)[k]! ∧
          ∀ j < src.length, (vals src)[j]! ≠ (vals dst)[j]! → j = k) := by
  have h' := pa_bne_false (x := Slice.len src) (y := Slice.len dst) (by simpa using h)
  unfold single_changed_axis
  simp only [h', Bool.false_eq_true, ↓reduceIte]
  obtain ⟨o, ho, hp⟩ := pa_wp_spec_to_exists (pa_fsc_spec src dst h)
  rw [ho]
  exact ⟨o, by simp, hp⟩

/-! ## Regions and counts: `intersect_ranges`, `region_spatial_len`, `peer_scaled`,
`checked_mpi_count`, `checked_partition_count`, `plan_descriptor_len` -/

private lemma pb_wp_spec_to_exists {α : Type} {m : Result α} {P : α → Prop} (h : m ⦃ P ⦄) :
    ∃ v, m = ok v ∧ P v := by
  cases hm : m with
  | ret v =>
    rw [hm] at h
    exact ⟨v, rfl, (WP.spec_ok v).1 h⟩
  | vis e k =>
    rw [hm, WP.spec_vis] at h
    exact False.elim h
  | div =>
    rw [hm, WP.spec_div] at h
    exact False.elim h

private lemma pb_starts_get (s : Slice AxisRange) (a : ℕ) (h : a < s.length) :
    (starts s)[a]! = (s.val[a]'h).start.val := by
  simp [starts, Slice.length] at h ⊢
  simp [h]

private lemma pb_ends_get (s : Slice AxisRange) (a : ℕ) (h : a < s.length) :
    (ends s)[a]! = (s.val[a]'h).«end».val := by
  simp [ends, Slice.length] at h ⊢
  simp [h]

private lemma pb_lift_spec {α : Type} (x : α) : lift x ⦃ y => y = x ⦄ := by
  simp [lift, WP.spec_ok]

private lemma pb_ite_spec {α : Type} (c : Prop) [Decidable c] (a b : α) :
    (if c then ok a else ok b) ⦃ v => v = if c then a else b ⦄ := by
  split <;> simp [WP.spec_ok]

private lemma pb_starts_set (o : Slice AxisRange) (j : Std.Usize) (x : AxisRange) (a : ℕ) :
    (starts (o.set j x))[a]! =
      if a = j.val ∧ a < o.length then x.start.val else (starts o)[a]! := by
  simp only [starts, Slice.set_val_eq, List.map_set, List.getElem!_eq_getElem?_getD,
    List.getElem?_set]
  by_cases h1 : a = j.val <;> by_cases h2 : a < o.length <;>
    simp_all [Slice.length] <;> split_ifs <;> simp_all

private lemma pb_ends_set (o : Slice AxisRange) (j : Std.Usize) (x : AxisRange) (a : ℕ) :
    (ends (o.set j x))[a]! =
      if a = j.val ∧ a < o.length then x.«end».val else (ends o)[a]! := by
  simp only [ends, Slice.set_val_eq, List.map_set, List.getElem!_eq_getElem?_getD,
    List.getElem?_set]
  by_cases h1 : a = j.val <;> by_cases h2 : a < o.length <;>
    simp_all [Slice.length] <;> split_ifs <;> simp_all

/-- The `start` and `end` that `write_intersections` writes at axis `a`. -/
private def pb_cell (left right out : Slice AxisRange) (a : ℕ) : Prop :=
  (starts out)[a]! = max (starts left)[a]! (starts right)[a]! ∧
  (ends out)[a]! =
    if max (starts left)[a]! (starts right)[a]! < min (ends left)[a]! (ends right)[a]!
    then min (ends left)[a]! (ends right)[a]!
    else max (starts left)[a]! (starts right)[a]!

private lemma pb_write_intersections_spec (left right out : Slice AxisRange)
    (h1 : left.length = right.length) (h2 : out.length = left.length) :
    write_intersections left right out ⦃ o =>
      o.length = left.length ∧ ∀ a < left.length, pb_cell left right o a ⦄ := by
  unfold write_intersections write_intersections_loop
  apply loop.spec_decr_nat
    (measure := fun st : Slice AxisRange × Std.Usize => left.length - st.2.val)
    (inv := fun st : Slice AxisRange × Std.Usize =>
      st.1.length = left.length ∧ st.2.val ≤ left.length ∧
        ∀ a < st.2.val, pb_cell left right st.1 a)
  · rintro ⟨o, j⟩ ⟨hlen, hj, hcell⟩
    dsimp only at hlen hj hcell
    unfold write_intersections_loop.body
    by_cases hlt : j < Slice.len left
    · have hlt' : j.val < left.length := by simpa using hlt
      simp only [hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec left j hlt')
      rintro x rfl
      apply WP.spec_bind (Slice.index_usize_spec right j (by omega))
      rintro y rfl
      apply WP.spec_bind (pb_lift_spec _)
      rintro st rfl
      apply WP.spec_bind (pb_lift_spec _)
      rintro en rfl
      apply WP.spec_bind (pb_ite_spec _ _ _)
      rintro e1 rfl
      apply WP.spec_bind (Slice.update_spec o j _ (by omega))
      rintro o' rfl
      have hmax : j.val + (1#usize : Std.Usize).val ≤ Usize.max := by
        have := Slice.length_ineq left; simp [Slice.length] at hlt' ⊢; omega
      apply WP.spec_bind (Usize.add_spec hmax)
      intro j1 hj1
      have hj1' : j1.val = j.val + 1 := by simpa using hj1
      simp only [WP.spec_ok]
      refine ⟨⟨by simp [Slice.length, hlen], by omega, fun a ha => ?_⟩, by omega⟩
      unfold pb_cell
      rw [pb_starts_set, pb_ends_set]
      by_cases haj : a = j.val
      · subst haj
        rw [pb_starts_get left _ hlt', pb_starts_get right _ (by omega), pb_ends_get left _ hlt',
          pb_ends_get right _ (by omega)]
        simp only [hlen, hlt', and_self, ↓reduceIte, core.cmp.impls.OrdUsize.max_val]
        refine ⟨trivial, ?_⟩
        split_ifs with hc1 hc2 hc2 <;> simp_all
      · have hc := hcell a (by omega)
        simp only [haj, false_and, ↓reduceIte]
        exact hc
    · have hge : left.length ≤ j.val := by simpa using hlt
      simp only [hlt, ↓reduceIte, WP.spec_ok]
      exact ⟨hlen, fun a ha => hcell a (by omega)⟩
  · exact ⟨h2, by simp, fun a ha => by simp at ha⟩

theorem intersect_ranges_length_mismatch (left right out : Slice AxisRange)
    (h : left.length ≠ right.length ∨ out.length ≠ left.length) :
    intersect_ranges left right out = ok (.Err .LengthMismatch, out) := by
  unfold intersect_ranges
  rcases h with h | h
  · simp [h]
  · simp [h]

theorem intersect_ranges_exact (left right out : Slice AxisRange)
    (h1 : left.length = right.length) (h2 : out.length = left.length) :
    ∃ out', intersect_ranges left right out = ok (.Ok (), out') ∧ out'.length = left.length ∧
      ∀ a < left.length,
        (starts out')[a]! = max (starts left)[a]! (starts right)[a]! ∧
        (ends out')[a]! =
          if max (starts left)[a]! (starts right)[a]! < min (ends left)[a]! (ends right)[a]!
          then min (ends left)[a]! (ends right)[a]!
          else max (starts left)[a]! (starts right)[a]! := by
  obtain ⟨o, ho, hlen, hc⟩ :=
    pb_wp_spec_to_exists (pb_write_intersections_spec left right out h1 h2)
  refine ⟨o, ?_, hlen, hc⟩
  unfold intersect_ranges
  simp [h1, h2, ho]

private lemma pb_eq_ofFn {N : ℕ} (l : List ℕ) (hl : l.length = N) :
    l = List.ofFn (fun a : Fin N => l[a.val]!) := by
  apply List.ext_getElem (by simp [hl])
  intro i h1 h2
  simp [h1]

private lemma pb_ofFn_get {N : ℕ} (f : Fin N → ℕ) (a : Fin N) : (List.ofFn f)[a.val]! = f a := by
  simp

private lemma pb_starts_length (s : Slice AxisRange) : (starts s).length = s.length := by
  simp [starts, Slice.length]

private lemma pb_ends_length (s : Slice AxisRange) : (ends s).length = s.length := by
  simp [ends, Slice.length]

/-- The output region has the extents and coordinates of `Region.inter`; a disjoint axis is
normalized to `start..start`. -/
theorem intersect_ranges_refines_region {N : ℕ} (left right out : Slice AxisRange)
    (rl rr : Region N) (hls : starts left = List.ofFn rl.lo) (hle : ends left = List.ofFn rl.hi)
    (hrs : starts right = List.ofFn rr.lo) (hre : ends right = List.ofFn rr.hi)
    (ho : out.length = N) :
    ∃ out', intersect_ranges left right out = ok (.Ok (), out') ∧
      ∃ ro : Region N, starts out' = List.ofFn ro.lo ∧ ends out' = List.ofFn ro.hi ∧
        (∀ a, ro.lo a ≤ ro.hi a) ∧ (∀ a, ro.ext a = (rl.inter rr).ext a) ∧
        ro.toSet = (rl.inter rr).toSet := by
  have hl : left.length = N := by rw [← pb_starts_length, hls, List.length_ofFn]
  have hr : right.length = N := by rw [← pb_starts_length, hrs, List.length_ofFn]
  obtain ⟨o, hint, hlen, hc⟩ := intersect_ranges_exact left right out (by omega) (by omega)
  refine ⟨o, hint, ⟨fun a => (starts o)[a.val]!, fun a => (ends o)[a.val]!⟩,
    pb_eq_ofFn _ (by rw [pb_starts_length]; omega), pb_eq_ofFn _ (by rw [pb_ends_length]; omega),
    ?_⟩
  have hax : ∀ a : Fin N, (starts o)[a.val]! = max (rl.lo a) (rr.lo a) ∧
      (ends o)[a.val]! = if max (rl.lo a) (rr.lo a) < min (rl.hi a) (rr.hi a)
        then min (rl.hi a) (rr.hi a) else max (rl.lo a) (rr.lo a) := by
    intro a
    have h := hc a.val (by omega)
    rwa [hls, hle, hrs, hre, pb_ofFn_get, pb_ofFn_get, pb_ofFn_get, pb_ofFn_get] at h
  refine ⟨fun a => ?_, fun a => ?_, ?_⟩
  · obtain ⟨h1, h2⟩ := hax a
    dsimp only
    rw [h1, h2]
    split_ifs <;> omega
  · obtain ⟨h1, h2⟩ := hax a
    simp only [Region.ext, Region.inter]
    rw [h1, h2]
    split_ifs <;> omega
  · ext g
    simp only [Region.toSet, Region.inter, Set.mem_ofPred_eq]
    refine forall_congr' fun a => ?_
    obtain ⟨h1, h2⟩ := hax a
    rw [h1, h2]
    split_ifs <;> omega

/-- What `region_has_zero_loop` returns from axis `j` with accumulator `h`. -/
private def pb_hz (region : Slice AxisRange) (h : Bool) (j : ℕ) :
    core.result.Result Bool TransposeKernelError :=
  if (region.val.drop j).any (fun x => decide (x.«end».val < x.start.val)) then
    .Err .PreparationFailed
  else .Ok (h || (region.val.drop j).any (fun x => decide (x.«end».val = x.start.val)))

private lemma pb_has_zero_loop_spec (region : Slice AxisRange) (h : Bool) (j : Std.Usize) :
    region_has_zero_loop region h j ⦃ r => r = pb_hz region h j.val ⦄ := by
  unfold region_has_zero_loop
  apply loop.spec_decr_nat
    (measure := fun st : Bool × Std.Usize => region.length - st.2.val)
    (inv := fun st : Bool × Std.Usize => pb_hz region st.1 st.2.val = pb_hz region h j.val)
  · rintro ⟨h', k⟩ hk
    dsimp only at hk
    unfold region_has_zero_loop.body
    by_cases hlt : k < Slice.len region
    · have hlt' : k.val < region.length := by simpa using hlt
      simp only [hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec region k hlt')
      rintro x rfl
      have hdrop := List.drop_eq_getElem_cons (l := region.val) (i := k.val) hlt'
      by_cases hinv : region.val[k.val].«end» < region.val[k.val].start
      · simp only [hinv, ↓reduceIte, WP.spec_ok]
        rw [← hk]
        unfold pb_hz
        rw [hdrop, List.any_cons]
        have hinv' : region.val[k.val].«end».val < region.val[k.val].start.val := hinv
        simp [hinv']
      · simp only [hinv, ↓reduceIte]
        apply WP.spec_bind (pb_ite_spec _ _ _)
        rintro h1 rfl
        have hmax : k.val + (1#usize : Std.Usize).val ≤ Usize.max := by
          have := Slice.length_ineq region; simp [Slice.length] at hlt' ⊢; omega
        apply WP.spec_bind (Usize.add_spec hmax)
        intro k1 hk1
        have hk1' : k1.val = k.val + 1 := by simpa using hk1
        simp only [WP.spec_ok]
        refine ⟨?_, by omega⟩
        rw [← hk, hk1']
        unfold pb_hz
        rw [hdrop, List.any_cons, List.any_cons]
        have hinv' : ¬ region.val[k.val].«end».val < region.val[k.val].start.val := hinv
        by_cases heq : region.val[k.val].«end» = region.val[k.val].start
        · simp [heq]
        · have heq' : region.val[k.val].«end».val ≠ region.val[k.val].start.val :=
            fun e => heq (UScalar.eq_of_val_eq e)
          simp [heq', hinv']
    · have hge : region.length ≤ k.val := by simpa using hlt
      simp only [hlt, ↓reduceIte, WP.spec_ok]
      rw [← hk]
      unfold pb_hz
      rw [List.drop_of_length_le (by simpa [Slice.length] using hge)]
      simp
  · rfl

private lemma pb_region_has_zero_spec (region : Slice AxisRange) :
    region_has_zero region = ok (pb_hz region false 0) := by
  obtain ⟨v, hv, rfl⟩ := pb_wp_spec_to_exists (pb_has_zero_loop_spec region false 0#usize)
  exact hv

theorem region_spatial_len_inverted (region : Slice AxisRange)
    (h : ∃ a < region.length, (ends region)[a]! < (starts region)[a]!) :
    region_spatial_len region = ok (.Err .PreparationFailed) := by
  obtain ⟨a, ha, hlt⟩ := h
  rw [pb_ends_get region a ha, pb_starts_get region a ha] at hlt
  have hany : (region.val.drop 0).any (fun x => decide (x.«end».val < x.start.val)) = true :=
    List.any_eq_true.2 ⟨_, List.getElem_mem (by simpa [Slice.length] using ha), by simpa using hlt⟩
  unfold region_spatial_len
  rw [pb_region_has_zero_spec]
  unfold pb_hz
  rw [ite_eq_left hany]
  simp

/-- The extents `end - start` of an `AxisRange` slice. -/
private def pb_exts (region : Slice AxisRange) : List ℕ :=
  region.val.map (fun x => x.«end».val - x.start.val)

private lemma pb_prod_take_le_of_no_zero (l : List ℕ) (h : 0 ∉ l) (k : ℕ) :
    (l.take k).prod ≤ l.prod := by
  rw [← List.prod_take_mul_prod_drop l k]
  have hpos : 0 < (l.drop k).prod :=
    List.prod_pos fun a ha => Nat.pos_of_ne_zero fun h0 => h (h0 ▸ List.mem_of_mem_drop ha)
  exact Nat.le_mul_of_pos_right _ hpos

private lemma pb_usize_val_le_max (x : Std.Usize) : x.val ≤ Usize.max := by
  have h : x.val < 2 ^ System.Platform.numBits := x.hBounds
  simp only [Usize.max, Usize.numBits, UScalarTy.Usize_numBits_eq]
  omega

private lemma pb_region_product_loop_spec (region : Slice AxisRange) (product i : Std.Usize)
    (hle : ∀ x ∈ region.val, x.start.val ≤ x.«end».val) (hnz : 0 ∉ pb_exts region)
    (hp : product.val = ((pb_exts region).take i.val).prod) :
    region_product_loop region product i ⦃ r =>
      match r with
      | .Ok p => (pb_exts region).prod ≤ Usize.max ∧ p.val = (pb_exts region).prod
      | .Err e => Usize.max < (pb_exts region).prod ∧ e = .PreparationFailed ⦄ := by
  unfold region_product_loop
  apply loop.spec_decr_nat
    (measure := fun st : Std.Usize × Std.Usize => region.length - st.2.val)
    (inv := fun st : Std.Usize × Std.Usize => st.1.val = ((pb_exts region).take st.2.val).prod)
  · rintro ⟨q, j⟩ hq
    dsimp only at hq
    unfold region_product_loop.body
    by_cases hlt : j < Slice.len region
    · have hlt' : j.val < region.length := by simpa using hlt
      simp only [hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec region j hlt')
      rintro x rfl
      have hle' := hle _ (List.getElem_mem hlt')
      apply WP.spec_bind (pb_lift_spec _)
      rintro o rfl
      have hsub := Usize.checked_sub_bv_spec (region.val[j.val]).«end» (region.val[j.val]).start
      cases hs : Usize.checked_sub (region.val[j.val]).«end» (region.val[j.val]).start with
      | none =>
        rw [hs] at hsub
        omega
      | some d =>
        rw [hs] at hsub
        obtain ⟨-, hd, -⟩ := hsub
        have hlenE : j.val < (pb_exts region).length := by simpa [pb_exts] using hlt'
        have htake : ((pb_exts region).take (j.val + 1)).prod = q.val * d.val := by
          rw [List.prod_take_succ _ _ hlenE, hq, hd]
          simp [pb_exts]
        apply WP.spec_bind (pb_lift_spec _)
        rintro o rfl
        have hchk := Usize.checked_mul_bv_spec q d
        cases ho : Usize.checked_mul q d with
        | none =>
          rw [ho] at hchk
          simp only [WP.spec_ok]
          have := pb_prod_take_le_of_no_zero (pb_exts region) hnz (j.val + 1)
          exact ⟨by omega, trivial⟩
        | some z =>
          rw [ho] at hchk
          obtain ⟨-, hz, -⟩ := hchk
          have hmax : j.val + (1#usize : Std.Usize).val ≤ Usize.max := by
            have := Slice.length_ineq region; simp [Slice.length] at hlt' ⊢; omega
          apply WP.spec_bind (Usize.add_spec hmax)
          intro j1 hj1
          have hj1' : j1.val = j.val + 1 := by simpa using hj1
          simp only [WP.spec_ok]
          refine ⟨?_, by omega⟩
          rw [hj1', htake, hz]
    · have hge : region.length ≤ j.val := by simpa using hlt
      simp only [hlt, ↓reduceIte, WP.spec_ok]
      rw [List.take_of_length_le (by simpa [pb_exts] using hge)] at hq
      exact ⟨hq ▸ pb_usize_val_le_max q, hq⟩
  · exact hp

private lemma pb_ofFn_get_nat {N : ℕ} (f : Fin N → ℕ) (i : ℕ) (h : i < N) :
    (List.ofFn f)[i]! = f ⟨i, h⟩ := by
  simp [h]

/-- After the inverted-range check, `region_spatial_len` is the zero-first checked product of
the extents, and its value is `Region.size`. -/
theorem region_spatial_len_refines_spec {N : ℕ} (region : Slice AxisRange) (r : Region N)
    (hs : starts region = List.ofFn r.lo) (he : ends region = List.ofFn r.hi)
    (hle : ∀ a, r.lo a ≤ r.hi a) :
    ∃ res, region_spatial_len region = ok res ∧
      PencilSpec.Spec.IoPersistence.ZeroFirstCheckedProductSpec Usize.max (List.ofFn r.ext)
        (match res with
         | .Ok v => some v.val
         | .Err _ => none) ∧
      (∀ e, res = .Err e → e = .PreparationFailed) ∧
      (∀ v, res = .Ok v → v.val = r.size) := by
  have hl : region.length = N := by rw [← pb_starts_length, hs, List.length_ofFn]
  have hget : ∀ (i : ℕ) (hi : i < region.val.length),
      (region.val[i]).start.val = r.lo ⟨i, by simp [Slice.length] at hl; omega⟩ ∧
      (region.val[i]).«end».val = r.hi ⟨i, by simp [Slice.length] at hl; omega⟩ := by
    intro i hi
    have h1 := pb_starts_get region i hi
    have h2 := pb_ends_get region i hi
    have hN : i < N := hl ▸ hi
    rw [hs, pb_ofFn_get_nat _ _ hN] at h1
    rw [he, pb_ofFn_get_nat _ _ hN] at h2
    exact ⟨h1.symm, h2.symm⟩
  have hle' : ∀ x ∈ region.val, x.start.val ≤ x.«end».val := by
    intro x hx
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hx
    rw [(hget i hi).1, (hget i hi).2]
    exact hle _
  have hexts : pb_exts region = List.ofFn r.ext := by
    apply List.ext_getElem (by simp [pb_exts, ← hl, Slice.length])
    intro i h1 _
    have h1' : i < region.val.length := by simpa [pb_exts] using h1
    simp only [pb_exts, List.getElem_map, List.getElem_ofFn, Region.ext]
    rw [(hget i h1').1, (hget i h1').2]
  have hsize : r.size = (pb_exts region).prod := by
    rw [hexts, Fin.prod_ofFn]
    rfl
  have hnoinv : (region.val.drop 0).any (fun x => decide (x.«end».val < x.start.val)) = false := by
    simp only [List.drop_zero, List.any_eq_false, decide_eq_true_eq, not_lt]
    exact hle'
  have hzero : (region.val.drop 0).any (fun x => decide (x.«end».val = x.start.val)) =
      decide (0 ∈ pb_exts region) := by
    rw [Bool.eq_iff_iff]
    simp only [List.drop_zero, List.any_eq_true, decide_eq_true_eq, pb_exts, List.mem_map]
    constructor
    · rintro ⟨x, hx, he⟩
      exact ⟨x, hx, by omega⟩
    · rintro ⟨x, hx, he⟩
      exact ⟨x, hx, by have := hle' x hx; omega⟩
  unfold region_spatial_len
  rw [pb_region_has_zero_spec]
  unfold pb_hz
  rw [hnoinv, hzero]
  unfold PencilSpec.Spec.IoPersistence.ZeroFirstCheckedProductSpec
  rw [← hexts, hsize]
  by_cases hz : 0 ∈ pb_exts region
  · simp [hz, List.prod_eq_zero hz]
  · obtain ⟨v, hv, hpost⟩ := pb_wp_spec_to_exists
      (pb_region_product_loop_spec region 1#usize 0#usize hle' hz (by simp))
    simp only [hz, decide_false, Bool.false_eq_true, ↓reduceIte, Bool.false_or]
    refine ⟨v, by simpa using hv, ?_⟩
    cases v with
    | Ok p =>
      obtain ⟨h1, h2⟩ := hpost
      simp [h1, h2]
    | Err e =>
      obtain ⟨h1, h2⟩ := hpost
      simp [h2, Nat.not_le.2 h1]

theorem peer_scaled_spec (a b c d batch : Std.Usize) :
    ∃ res, peer_scaled a b c d batch = ok res ∧
      ((∃ v, res = .Ok v) ↔
        a.val * batch.val ≤ Usize.max ∧ b.val * batch.val ≤ Usize.max ∧
        c.val * batch.val ≤ Usize.max ∧ d.val * batch.val ≤ Usize.max) ∧
      (∀ w x y z, res = .Ok (w, x, y, z) →
        w.val = a.val * batch.val ∧ x.val = b.val * batch.val ∧
        y.val = c.val * batch.val ∧ z.val = d.val * batch.val) ∧
      (∀ e, res = .Err e → e = .CountOverflow) := by
  have ha := Usize.checked_mul_bv_spec a batch
  have hb := Usize.checked_mul_bv_spec b batch
  have hc := Usize.checked_mul_bv_spec c batch
  have hd := Usize.checked_mul_bv_spec d batch
  unfold peer_scaled
  cases h1 : Usize.checked_mul a batch <;> rw [h1] at ha <;>
  cases h2 : Usize.checked_mul b batch <;> rw [h2] at hb <;>
  cases h3 : Usize.checked_mul c batch <;> rw [h3] at hc <;>
  cases h4 : Usize.checked_mul d batch <;> rw [h4] at hd <;>
  simp only at ha hb hc hd <;> simp [lift] <;>
  first
  | omega
  | exact ⟨ha.1, hb.1, hc.1, hd.1, fun _ _ _ _ h1 h2 h3 h4 =>
      ⟨h1 ▸ ha.2.1, h2 ▸ hb.2.1, h3 ▸ hc.2.1, h4 ▸ hd.2.1⟩⟩

theorem checked_mpi_count_spec (count disp : Std.Usize) (chk : Bool) (cmax : Std.Usize) :
    checked_mpi_count count disp chk cmax =
      ok (if cmax.val < count.val ∨ (chk = true ∧ cmax.val < disp.val) ∨
            Usize.max < count.val + disp.val
          then .Err .CountOverflow else .Ok count) := by
  have hadd := Usize.checked_add_bv_spec count disp
  unfold checked_mpi_count
  cases h : Usize.checked_add count disp <;> rw [h] at hadd <;> cases chk <;>
    simp [lift, hadd] <;> split_ifs <;> simp_all <;> omega

theorem checked_partition_count_spec (count disp total : Std.Usize) (chk : Bool)
    (cmax : Std.Usize) :
    checked_partition_count count disp total chk cmax =
      ok (if cmax.val < count.val ∨ (chk = true ∧ cmax.val < disp.val) ∨
            Usize.max < count.val + disp.val
          then .Err .CountOverflow
          else if total.val < count.val + disp.val then .Err .PreparationFailed
          else .Ok count) := by
  have hadd := Usize.checked_add_bv_spec count disp
  unfold checked_partition_count
  rw [checked_mpi_count_spec]
  split_ifs with h1 h2
  · simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual]
  · cases h : Usize.checked_add count disp <;> rw [h] at hadd <;>
      simp [core.result.Result.Insts.CoreOpsTry.branch, lift] <;> omega
  · cases h : Usize.checked_add count disp <;> rw [h] at hadd <;>
      simp [core.result.Result.Insts.CoreOpsTry.branch, lift] <;> omega

theorem plan_descriptor_len_spec (n m : Std.Usize) :
    ∃ res, plan_descriptor_len n m = ok res ∧
      (6 + 4 * m.val + 4 * n.val ≤ Usize.max →
        ∃ v : Std.Usize, res = .Ok v ∧ v.val = 6 + 4 * m.val + 4 * n.val) ∧
      (Usize.max < 6 + 4 * m.val + 4 * n.val → res = .Err .CountOverflow) := by
  have h4 : (4#usize : Std.Usize).val = 4 := rfl
  have h6 : (6#usize : Std.Usize).val = 6 := rfl
  have hm := Usize.checked_mul_bv_spec m 4#usize
  have hn := Usize.checked_mul_bv_spec n 4#usize
  unfold plan_descriptor_len
  cases h1 : Usize.checked_mul m 4#usize <;> rw [h1] at hm <;> simp only [h4] at hm <;>
  cases h2 : Usize.checked_mul n 4#usize <;> rw [h2] at hn <;> simp only [h4] at hn <;>
    simp [lift]
  any_goals omega
  rename_i z1 z2
  obtain ⟨-, hz1, -⟩ := hm
  obtain ⟨-, hz2, -⟩ := hn
  have ha := Usize.checked_add_bv_spec 6#usize z1
  cases h3 : Usize.checked_add 6#usize z1 <;> rw [h3] at ha <;> simp only [h6] at ha
  · simp
    omega
  · rename_i z3
    obtain ⟨-, hz3, -⟩ := ha
    have hb := Usize.checked_add_bv_spec z3 z2
    cases h5 : Usize.checked_add z3 z2 <;> rw [h5] at hb <;> simp only at hb <;> simp [h5]
    · omega
    · omega

/-! ## The region walk: `build_region_walk` and `advance_region_outer` -/

/-! ### Part C helpers -/

private lemma pc_wp_exists {α : Type} {m : Result α} {P : α → Prop} (h : m ⦃ P ⦄) :
    ∃ v, m = ok v ∧ P v := by
  cases hm : m with
  | ret v =>
    rw [hm] at h
    exact ⟨v, rfl, (WP.spec_ok v).1 h⟩
  | vis e k =>
    rw [hm, WP.spec_vis] at h
    exact False.elim h
  | div =>
    rw [hm, WP.spec_div] at h
    exact False.elim h

private lemma pc_lift {α : Type} (x : α) : lift x ⦃ y => y = x ⦄ := by
  simp [lift, WP.spec_ok]

private lemma pc_usize_le (x : Std.Usize) : x.val ≤ Usize.max := by
  have h : x.val < 2 ^ System.Platform.numBits := x.hBounds
  simp only [Usize.max, Usize.numBits, UScalarTy.Usize_numBits_eq]
  omega

private lemma pc_len_le {α : Type} (s : Slice α) : s.length ≤ Usize.max :=
  Slice.length_ineq s

private lemma pc_lt_len {α : Type} (i : Std.Usize) (s : Slice α) :
    i < Slice.len s ↔ i.val < s.length := by
  simp

private lemma pc_vals_get (s : Slice Std.Usize) (i : ℕ) (h : i < s.length) :
    (vals s)[i]! = (s.val[i]'h).val := by
  simp [vals, h]

private lemma pc_vals_length (s : Slice Std.Usize) : (vals s).length = s.length := by
  simp [vals]

private lemma pc_vals_set (s : Slice Std.Usize) (j x : Std.Usize) :
    vals (s.set j x) = (vals s).set j.val x.val := by
  simp [vals, List.map_set]

private lemma pc_set_get (l : List ℕ) (k i x : ℕ) (hk : k < l.length) :
    (l.set k x)[i]! = if i = k then x else l[i]! := by
  by_cases hi : i < l.length
  · rw [getElem!_pos (l.set k x) i (by simpa using hi), getElem!_pos l i hi, List.getElem_set]
    split_ifs <;> first | rfl | omega
  · rw [getElem!_neg (l.set k x) i (by simpa using hi), getElem!_neg l i hi]
    split_ifs <;> first | rfl | omega

private lemma pc_len_eq {α β : Type} (a : Slice α) (b : Slice β) :
    Slice.len a = Slice.len b ↔ a.length = b.length := by
  constructor
  · intro h; simpa using congrArg UScalar.val h
  · intro h; exact UScalar.eq_of_val_eq (by simpa using h)

private lemma pc_len_bne {α β : Type} (a : Slice α) (b : Slice β) :
    (Slice.len a != Slice.len b) = true ↔ a.length ≠ b.length := by
  rw [bne_iff_ne, ne_eq, pc_len_eq]

private lemma pc_index_ok {α : Type} (v : Slice α) (i : Std.Usize) (h : i.val < v.length) :
    Slice.index_usize v i = ok (v.val[i.val]'h) := by
  obtain ⟨x, hx, rfl⟩ := pc_wp_exists (Slice.index_usize_spec v i h)
  exact hx

private lemma pc_update_ok {α : Type} (v : Slice α) (i : Std.Usize) (x : α)
    (h : i.val < v.length) : Slice.update v i x = ok (v.set i x) := by
  obtain ⟨y, hy, rfl⟩ := pc_wp_exists (Slice.update_spec v i x h)
  exact hy

private lemma pc_loop_step {α β : Type} (body : α → Result (ControlFlow α β)) (x : α)
    (P : β → Prop)
    (h : body x ⦃ r => match r with
      | .done y => P y
      | .cont x' => loop body x' ⦃ P ⦄ ⦄) :
    loop body x ⦃ P ⦄ := by
  rw [loop]
  apply WP.spec_bind h
  intro r hr
  cases r with
  | cont x' => exact hr
  | done y => exact (WP.spec_ok y).2 hr

/-! ### `build_region_walk` loops -/

private lemma pc_vals_get' (s : Slice Std.Usize) (i : ℕ) (h : i < (vals s).length) :
    (vals s)[i] = (s.val[i]'(by simpa [vals] using h)).val := by
  simp [vals]

private lemma pc_starts_get (s : Slice AxisRange) (i : ℕ) (h : i < s.length) :
    (starts s)[i]! = (s.val[i]'h).start.val := by
  simp [starts, h]

private lemma pc_ends_get (s : Slice AxisRange) (i : ℕ) (h : i < s.length) :
    (ends s)[i]! = (s.val[i]'h).«end».val := by
  simp [ends, h]

private lemma pc_starts_length (s : Slice AxisRange) : (starts s).length = s.length := by
  simp [starts]

private lemma pc_ends_length (s : Slice AxisRange) : (ends s).length = s.length := by
  simp [ends]

private lemma pc_ofFn_get {m : ℕ} (f : Fin m → ℕ) (i : ℕ) (h : i < m) :
    (List.ofFn f)[i]! = f ⟨i, h⟩ := by
  rw [getElem!_pos _ _ (by simpa using h)]
  simp

private lemma pc_spec_eq {α : Type} {m : Result α} {v : α} (h : m ⦃ x => x = v ⦄) : m = ok v := by
  obtain ⟨w, hw, rfl⟩ := pc_wp_exists h
  exact hw

private lemma pc_slice_len0 (a b : Slice Std.Usize) (ha : a.length = 0) (hb : b.length = 0) :
    a = b :=
  Slice.ext a b (by rw [List.eq_nil_of_length_eq_zero ha, List.eq_nil_of_length_eq_zero hb])

/-- `region_nonempty_inside`: `Ok` iff every axis lies in the local box and is nonempty. -/
private lemma pc_rni_spec (local_ranges region : Slice AxisRange)
    (hl : local_ranges.length = region.length) :
    region_nonempty_inside local_ranges region ⦃ r =>
      (r = .Ok () ∧ ∀ a < region.length, (starts local_ranges)[a]! ≤ (starts region)[a]! ∧
        (starts region)[a]! < (ends region)[a]! ∧ (ends region)[a]! ≤ (ends local_ranges)[a]!) ∨
      (r = .Err .PreparationFailed ∧ ∃ a < region.length, ¬((starts local_ranges)[a]! ≤
        (starts region)[a]! ∧ (starts region)[a]! < (ends region)[a]! ∧
        (ends region)[a]! ≤ (ends local_ranges)[a]!)) ⦄ := by
  unfold region_nonempty_inside region_nonempty_inside_loop
  apply loop.spec_decr_nat (measure := fun a : Std.Usize => region.length - a.val)
    (inv := fun a : Std.Usize => ∀ b < a.val, (starts local_ranges)[b]! ≤ (starts region)[b]! ∧
        (starts region)[b]! < (ends region)[b]! ∧ (ends region)[b]! ≤ (ends local_ranges)[b]!)
  · intro a ha
    unfold region_nonempty_inside_loop.body
    by_cases hlt : a.val < region.length
    · have hll : a.val < local_ranges.length := by omega
      simp only [show a < Slice.len region by rw [pc_lt_len]; exact hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec local_ranges a hll)
      rintro lo rfl
      apply WP.spec_bind (Slice.index_usize_spec region a hlt)
      rintro rq rfl
      have hLS := pc_starts_get local_ranges a.val hll
      have hLE := pc_ends_get local_ranges a.val hll
      have hRS := pc_starts_get region a.val hlt
      have hRE := pc_ends_get region a.val hlt
      split
      · rename_i h1
        have h1' : (region.val[a.val]).start.val < (local_ranges.val[a.val]).start.val := by
          simpa using h1
        exact (WP.spec_ok _).2 (Or.inr ⟨rfl, a.val, hlt, fun h => by omega⟩)
      · rename_i h1
        have h1' : (local_ranges.val[a.val]).start.val ≤ (region.val[a.val]).start.val := by
          simpa using h1
        split
        · rename_i h2
          have h2' : (region.val[a.val]).«end».val ≤ (region.val[a.val]).start.val := by
            simpa using h2
          exact (WP.spec_ok _).2 (Or.inr ⟨rfl, a.val, hlt, fun h => by omega⟩)
        · rename_i h2
          have h2' : (region.val[a.val]).start.val < (region.val[a.val]).«end».val := by
            simpa using h2
          split
          · rename_i h3
            have h3' : (local_ranges.val[a.val]).«end».val < (region.val[a.val]).«end».val := by
              simpa using h3
            exact (WP.spec_ok _).2 (Or.inr ⟨rfl, a.val, hlt, fun h => by omega⟩)
          · rename_i h3
            have h3' : (region.val[a.val]).«end».val ≤ (local_ranges.val[a.val]).«end».val := by
              simpa using h3
            have := pc_len_le region
            apply WP.spec_bind (Usize.add_spec (x := a) (y := 1#usize) (by simp; omega))
            intro a1 ha1
            apply (WP.spec_ok _).2
            have ha1' : a1.val = a.val + 1 := by simpa using ha1
            refine ⟨fun b hb => ?_, by omega⟩
            rcases Nat.lt_or_ge b a.val with hb' | hb'
            · exact ha b hb'
            · obtain rfl : b = a.val := by omega
              omega
    · simp only [show ¬ a < Slice.len region by rw [pc_lt_len]; exact hlt, ↓reduceIte]
      exact (WP.spec_ok _).2 (Or.inl ⟨rfl, fun b hb => ha b (by omega)⟩)
  · intro b hb
    simp at hb

/-- `axes_below`: `Ok` iff every entry is below `bound`. -/
private lemma pc_ab_spec (axes : Slice Std.Usize) (bound : Std.Usize) :
    axes_below axes bound ⦃ r =>
      (r = .Ok () ∧ ∀ i < axes.length, (vals axes)[i]! < bound.val) ∨
      ((∃ e, r = .Err e) ∧ ∃ i < axes.length, bound.val ≤ (vals axes)[i]!) ⦄ := by
  unfold axes_below axes_below_loop
  apply loop.spec_decr_nat (measure := fun i : Std.Usize => axes.length - i.val)
    (inv := fun i : Std.Usize => ∀ j < i.val, (vals axes)[j]! < bound.val)
  · intro i hi
    unfold axes_below_loop.body
    by_cases hlt : i.val < axes.length
    · simp only [show i < Slice.len axes by rw [pc_lt_len]; exact hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec axes i hlt)
      rintro x rfl
      have hx := pc_vals_get axes i.val hlt
      split
      · rename_i h1
        have h1' : bound.val ≤ (axes.val[i.val]).val := by simpa using h1
        exact (WP.spec_ok _).2 (Or.inr ⟨⟨_, rfl⟩, i.val, hlt, by omega⟩)
      · rename_i h1
        have h1' : (axes.val[i.val]).val < bound.val := by simpa using h1
        have := pc_len_le axes
        apply WP.spec_bind (Usize.add_spec (x := i) (y := 1#usize) (by simp; omega))
        intro i1 hi1
        apply (WP.spec_ok _).2
        have hi1' : i1.val = i.val + 1 := by simpa using hi1
        refine ⟨fun j hj => ?_, by omega⟩
        rcases Nat.lt_or_ge j i.val with hj' | hj'
        · exact hi j hj'
        · obtain rfl : j = i.val := by omega
          omega
    · simp only [show ¬ i < Slice.len axes by rw [pc_lt_len]; exact hlt, ↓reduceIte]
      exact (WP.spec_ok _).2 (Or.inl ⟨rfl, fun j hj => hi j (by omega)⟩)
  · intro j hj
    simp at hj

private lemma pc_fill_spec (out : Slice Std.Usize) (value : Std.Usize) :
    fill out value ⦃ o => o.length = out.length ∧ ∀ i < out.length, (vals o)[i]! = value.val ⦄ := by
  unfold fill fill_loop
  apply loop.spec_decr_nat
    (measure := fun st : Slice Std.Usize × Std.Usize => out.length - st.2.val)
    (inv := fun st => st.1.length = out.length ∧ ∀ j < st.2.val, (vals st.1)[j]! = value.val)
  · rintro ⟨o, i⟩ ⟨hol, hi⟩
    dsimp only at hol hi
    unfold fill_loop.body
    by_cases hlt : i.val < o.length
    · simp only [show i < Slice.len o by rw [pc_lt_len]; exact hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.update_spec o i value hlt)
      rintro o1 rfl
      have := pc_len_le o
      apply WP.spec_bind (Usize.add_spec (x := i) (y := 1#usize) (by simp; omega))
      intro i1 hi1
      apply (WP.spec_ok _).2
      dsimp only
      have hi1' : i1.val = i.val + 1 := by simpa using hi1
      refine ⟨⟨by simpa using hol, fun j hj => ?_⟩, by omega⟩
      rw [pc_vals_set, pc_set_get _ _ _ _ (by rw [pc_vals_length]; exact hlt)]
      split_ifs with hji
      · rfl
      · exact hi j (by omega)
    · simp only [show ¬ i < Slice.len o by rw [pc_lt_len]; exact hlt, ↓reduceIte]
      exact (WP.spec_ok _).2 ⟨hol, fun j hj => hi j (by omega)⟩
  · exact ⟨rfl, fun j hj => by simp at hj⟩

private lemma pc_wws_total (shape perm s : Slice Std.Usize) (h : perm.length = shape.length) :
    write_walk_strides shape perm s ⦃ r s' => s'.length = s.length ∧
      (r = .Ok () ∨ r = .Err .PreparationFailed) ⦄ := by
  unfold write_walk_strides write_walk_strides_loop
  apply loop.spec_decr_nat
    (measure := fun st : Slice Std.Usize × Std.Usize × Std.Usize => perm.length - st.2.2.val)
    (inv := fun st => st.1.length = s.length)
  · rintro ⟨o, run, pos⟩ hol
    dsimp only at hol
    unfold write_walk_strides_loop.body
    by_cases hlt : pos.val < perm.length
    · have hps : pos.val < shape.length := by omega
      simp only [show pos < Slice.len perm by rw [pc_lt_len]; exact hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec perm pos hlt)
      rintro ax rfl
      apply WP.spec_bind (Pₘ := fun o1 : Slice Std.Usize => o1.length = s.length)
      · split
        · rename_i hax
          exact WP.spec_mono (Slice.update_spec o _ run ((pc_lt_len _ _).1 hax))
            (fun o1 h1 => by rw [h1]; simpa using hol)
        · exact (WP.spec_ok _).2 hol
      intro o1 ho1
      have := pc_len_le perm
      apply WP.spec_bind (Usize.add_spec (x := pos) (y := 1#usize) (by simp; omega))
      intro p1 hp1
      have hp1' : p1.val = pos.val + 1 := by simpa using hp1
      split
      · apply WP.spec_bind (Slice.index_usize_spec shape pos hps)
        rintro d rfl
        apply WP.spec_bind (pc_lift _)
        rintro c rfl
        cases Usize.checked_mul run shape.val[pos.val] with
        | none => exact (WP.spec_ok _).2 ⟨ho1, Or.inr rfl⟩
        | some v => exact (WP.spec_ok _).2 ⟨ho1, by dsimp only; omega⟩
      · exact (WP.spec_ok _).2 ⟨ho1, by dsimp only; omega⟩
    · simp only [show ¬ pos < Slice.len perm by rw [pc_lt_len]; exact hlt, ↓reduceIte]
      exact (WP.spec_ok _).2 ⟨hol, Or.inl rfl⟩
  · rfl

/-- `write_walk_strides` on a zeroed output and a permutation: the stride of axis `a` is the
product of the memory extents before its memory position. -/
private lemma pc_wws_exact {N : ℕ} (shape perm s : Slice Std.Usize) (P : Equiv.Perm (Fin N))
    (hperm : vals perm = permVals P) (hsh : shape.length = N) (hs : s.length = N)
    (hz : ∀ i < N, (vals s)[i]! = 0)
    (hfit : ∀ p, p + 1 < N → ((vals shape).take (p + 1)).prod ≤ Usize.max) :
    write_walk_strides shape perm s ⦃ r s' => r = .Ok () ∧ s'.length = N ∧
      ∀ a : Fin N, (vals s')[a.val]! = ((vals shape).take (P.symm a).val).prod ⦄ := by
  have hpl : perm.length = N := by rw [← pc_vals_length, hperm]; simp [permVals]
  have hpv : ∀ p : Fin N, (vals perm)[p.val]! = (P p).val := fun p => by
    rw [hperm, permVals, pc_ofFn_get _ _ p.isLt]
  unfold write_walk_strides write_walk_strides_loop
  apply loop.spec_decr_nat
    (measure := fun st : Slice Std.Usize × Std.Usize × Std.Usize => N - st.2.2.val)
    (inv := fun st => st.1.length = N ∧ st.2.2.val ≤ N ∧
      (st.2.2.val < N → st.2.1.val = ((vals shape).take st.2.2.val).prod) ∧
      ∀ a : Fin N, (vals st.1)[a.val]! =
        if (P.symm a).val < st.2.2.val then ((vals shape).take (P.symm a).val).prod else 0)
  · rintro ⟨o, run, pos⟩ ⟨hol, hpos, hrun, hent⟩
    dsimp only at hol hpos hrun hent
    unfold write_walk_strides_loop.body
    by_cases hlt : pos.val < N
    · have hlt' : pos.val < perm.length := by omega
      simp only [show pos < Slice.len perm by rw [pc_lt_len]; omega, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec perm pos hlt')
      rintro ax rfl
      have hax : (perm.val[pos.val]).val = (P ⟨pos.val, hlt⟩).val := by
        rw [← pc_vals_get perm pos.val hlt']
        exact hpv ⟨pos.val, hlt⟩
      have haxl : (perm.val[pos.val]).val < o.length := by rw [hax, hol]; exact (P _).isLt
      simp only [show perm.val[pos.val] < Slice.len o by rw [pc_lt_len]; exact haxl, ↓reduceIte]
      apply WP.spec_bind (Slice.update_spec o _ run haxl)
      rintro o1 rfl
      have hent' : ∀ a : Fin N, (vals (o.set perm.val[pos.val] run))[a.val]! =
          if (P.symm a).val < pos.val + 1 then ((vals shape).take (P.symm a).val).prod
          else 0 := by
        intro a
        rw [pc_vals_set, pc_set_get _ _ _ _ (by rw [pc_vals_length]; exact haxl), hax]
        by_cases ha : a = P ⟨pos.val, hlt⟩
        · subst ha
          simp [hrun hlt]
        · have hne : a.val ≠ (P ⟨pos.val, hlt⟩).val := fun h => ha (Fin.ext h)
          have hne' : (P.symm a).val ≠ pos.val := fun h =>
            ha (by rw [← P.apply_symm_apply a]; exact congrArg P (Fin.ext h))
          rw [ite_eq_right hne, hent a]
          split_ifs <;> first | rfl | omega
      have := pc_len_le perm
      apply WP.spec_bind (Usize.add_spec (x := pos) (y := 1#usize) (by simp; omega))
      intro p1 hp1
      have hp1' : p1.val = pos.val + 1 := by simpa using hp1
      split
      · rename_i hnx
        have hnx' : pos.val + 1 < N := by rw [pc_lt_len] at hnx; omega
        have hps : pos.val < shape.length := by omega
        apply WP.spec_bind (Slice.index_usize_spec shape pos hps)
        rintro d rfl
        apply WP.spec_bind (pc_lift _)
        rintro c rfl
        have htake : ((vals shape).take (pos.val + 1)).prod =
            run.val * (shape.val[pos.val]).val := by
          rw [List.prod_take_succ _ _ (by rw [pc_vals_length]; exact hps), hrun hlt, pc_vals_get']
        have hck := Usize.checked_mul_bv_spec run shape.val[pos.val]
        cases h : Usize.checked_mul run shape.val[pos.val] with
        | none =>
          rw [h] at hck
          exact absurd (hfit pos.val hnx') (by omega)
        | some v =>
          rw [h] at hck
          apply (WP.spec_ok _).2
          dsimp only
          refine ⟨⟨by simpa using hol, by omega, fun _ => ?_, ?_⟩, by omega⟩
          · rw [hp1', htake]
            exact hck.2.1
          · rw [hp1']
            exact hent'
      · rename_i hnx
        have hnx' : ¬ pos.val + 1 < N := by rw [pc_lt_len] at hnx; omega
        apply (WP.spec_ok _).2
        dsimp only
        refine ⟨⟨by simpa using hol, by omega, fun h => absurd h (by omega), ?_⟩, by omega⟩
        rw [hp1']
        exact hent'
    · have hge : ¬ pos < Slice.len perm := by rw [pc_lt_len]; omega
      simp only [hge, ↓reduceIte]
      refine (WP.spec_ok _).2 ⟨rfl, hol, fun a => ?_⟩
      rw [hent a, ite_eq_left (by have := (P.symm a).isLt; omega)]
  · refine ⟨hs, by simp, fun _ => by simp, fun a => ?_⟩
    rw [hz a.val a.isLt]
    simp

/-! ### `walk_summary` -/

private lemma pc_get_oob (l : List ℕ) (i : ℕ) (h : l.length ≤ i) : l[i]! = 0 := by
  rw [getElem!_neg l i (by omega)]
  rfl

private def pc_ext (region : Slice AxisRange) (b : ℕ) : ℕ :=
  (ends region)[b]! - (starts region)[b]!

private def pc_first (local_ranges region : Slice AxisRange) (b : ℕ) : ℕ :=
  (starts region)[b]! - (starts local_ranges)[b]!

/-- The walk's arithmetic fits: every axis is nonempty and starts inside the box, and the largest
offset and the run count fit `usize`. -/
private def pc_ws_ok (local_ranges region : Slice AxisRange) (stride : Slice Std.Usize) : Prop :=
  (∀ b < region.length, (starts local_ranges)[b]! ≤ (starts region)[b]! ∧
      (starts region)[b]! < (ends region)[b]!) ∧
    (∑ b ∈ Finset.range region.length, pc_first local_ranges region b * (vals stride)[b]!) +
      (∑ b ∈ Finset.range region.length, (pc_ext region b - 1) * (vals stride)[b]!) ≤
      Usize.max ∧
    ∏ b ∈ Finset.range region.length, pc_ext region b ≤ Usize.max

private def pc_ws_post (local_ranges region : Slice AxisRange)
    (stride extent_out : Slice Std.Usize) :
    core.result.Result RegionWalkSummary TransposeKernelError × Slice Std.Usize → Prop
  | (.Ok sm, e') => e'.length = extent_out.length ∧
      sm.start.val =
        ∑ b ∈ Finset.range region.length, pc_first local_ranges region b * (vals stride)[b]! ∧
      sm.max_offset.val = sm.start.val +
        ∑ b ∈ Finset.range region.length, (pc_ext region b - 1) * (vals stride)[b]! ∧
      sm.outer_len.val = ∏ b ∈ Finset.Ico 1 region.length, pc_ext region b ∧
      sm.run_len.val = pc_ext region 0 ∧ sm.run_stride.val = (vals stride)[0]! ∧
      ∀ b < region.length, (vals e')[b]! = pc_ext region b
  | (.Err err, e') => e'.length = extent_out.length ∧ err = .PreparationFailed ∧
      ¬ pc_ws_ok local_ranges region stride

private def pc_ws_inv (local_ranges region : Slice AxisRange)
    (stride extent_out : Slice Std.Usize) :
    Slice Std.Usize × Std.Usize × Std.Usize × Std.Usize × Std.Usize × Std.Usize × Std.Usize →
      Prop
  | (e1, start, span, outer, runLen, runStride, axis) =>
    e1.length = extent_out.length ∧ axis.val ≤ region.length ∧
    start.val = ∑ b ∈ Finset.range axis.val, pc_first local_ranges region b * (vals stride)[b]! ∧
    span.val = ∑ b ∈ Finset.range axis.val, (pc_ext region b - 1) * (vals stride)[b]! ∧
    outer.val = ∏ b ∈ Finset.Ico 1 axis.val, pc_ext region b ∧
    (axis.val = 0 → runLen.val = 0 ∧ runStride.val = 0) ∧
    (0 < axis.val → runLen.val = pc_ext region 0 ∧ runStride.val = (vals stride)[0]!) ∧
    ∀ b < axis.val, (vals e1)[b]! = pc_ext region b

private lemma pc_ws_spec (local_ranges region : Slice AxisRange)
    (stride extent_out : Slice Std.Usize)
    (hl : local_ranges.length = region.length) (hs : stride.length = region.length)
    (he : extent_out.length = region.length) :
    walk_summary local_ranges region stride extent_out ⦃
      pc_ws_post local_ranges region stride extent_out ⦄ := by
  unfold walk_summary walk_summary_loop
  apply loop.spec_decr_nat
    (measure := fun st : Slice Std.Usize × Std.Usize × Std.Usize × Std.Usize × Std.Usize ×
      Std.Usize × Std.Usize => region.length - st.2.2.2.2.2.2.val)
    (inv := pc_ws_inv local_ranges region stride extent_out)
  · rintro ⟨e1, st, sp, ou, rl, rs, ax⟩ ⟨he1, hax, hst, hsp, hou, hr0, hr1, hent⟩
    unfold walk_summary_loop.body
    by_cases hlt : ax.val < region.length
    · have hll : ax.val < local_ranges.length := by omega
      have hsl : ax.val < stride.length := by omega
      have hel : ax.val < e1.length := by omega
      simp only [show ax < Slice.len region by rw [pc_lt_len]; exact hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec region ax hlt)
      rintro rq rfl
      have hRS := pc_starts_get region ax.val hlt
      have hRE := pc_ends_get region ax.val hlt
      have hLS := pc_starts_get local_ranges ax.val hll
      have hSV := pc_vals_get stride ax.val hsl
      have hok_ax := fun hok : pc_ws_ok local_ranges region stride => hok.1 ax.val hlt
      have hok_le : pc_ws_ok local_ranges region stride →
          st.val + pc_first local_ranges region ax.val * (vals stride)[ax.val]! +
            (sp.val + (pc_ext region ax.val - 1) * (vals stride)[ax.val]!) ≤ Usize.max := by
        intro hok
        have hsub := Finset.range_mono (show ax.val + 1 ≤ region.length by omega)
        have h1 := Finset.sum_le_sum_of_subset
          (f := fun b => pc_first local_ranges region b * (vals stride)[b]!) hsub
        have h2 := Finset.sum_le_sum_of_subset
          (f := fun b => (pc_ext region b - 1) * (vals stride)[b]!) hsub
        simp only [Finset.sum_range_succ] at h1 h2
        have := hok.2.1
        omega
      apply WP.spec_bind (pc_lift _)
      rintro o rfl
      have hc1 := Usize.checked_sub_bv_spec (region.val[ax.val]).«end» (region.val[ax.val]).start
      cases h1 : Usize.checked_sub (region.val[ax.val]).«end» (region.val[ax.val]).start with
      | none =>
        rw [h1] at hc1
        exact (WP.spec_ok _).2 ⟨he1, rfl, fun hok => by have := hok_ax hok; omega⟩
      | some len =>
        rw [h1] at hc1
        obtain ⟨hc1a, hc1b, -⟩ := hc1
        have hX : pc_ext region ax.val = len.val := by unfold pc_ext; omega
        apply WP.spec_bind (Slice.index_usize_spec local_ranges ax hll)
        rintro lr rfl
        apply WP.spec_bind (pc_lift _)
        rintro o1 rfl
        have hc2 := Usize.checked_sub_bv_spec (region.val[ax.val]).start
          (local_ranges.val[ax.val]).start
        cases h2 : Usize.checked_sub (region.val[ax.val]).start
            (local_ranges.val[ax.val]).start with
        | none =>
          rw [h2] at hc2
          exact (WP.spec_ok _).2 ⟨he1, rfl, fun hok => by have := hok_ax hok; omega⟩
        | some fst =>
          rw [h2] at hc2
          obtain ⟨hc2a, hc2b, -⟩ := hc2
          have hF : pc_first local_ranges region ax.val = fst.val := by unfold pc_first; omega
          apply WP.spec_bind (pc_lift _)
          rintro o2 rfl
          have hc3 := Usize.checked_sub_bv_spec len 1#usize
          cases h3 : Usize.checked_sub len 1#usize with
          | none =>
            rw [h3] at hc3
            exact (WP.spec_ok _).2 ⟨he1, rfl, fun hok => by
              have := hok_ax hok; simp at hc3; omega⟩
          | some lst =>
            rw [h3] at hc3
            obtain ⟨-, hc3b, -⟩ := hc3
            have hlst : lst.val = len.val - 1 := by simpa using hc3b
            rw [hF, hX, hSV, ← hlst] at hok_le
            apply WP.spec_bind (Slice.index_mut_usize_spec e1 ax hel)
            rintro ⟨x, back⟩ ⟨-, rfl⟩
            apply WP.spec_bind (Slice.index_usize_spec stride ax hsl)
            rintro sv rfl
            have hlenS : (e1.set ax len).length = extent_out.length := by simpa using he1
            apply WP.spec_bind (pc_lift _)
            rintro o3 rfl
            have hc4 := Usize.checked_mul_bv_spec fst stride.val[ax.val]
            cases h4 : Usize.checked_mul fst stride.val[ax.val] with
            | none =>
              rw [h4] at hc4
              exact (WP.spec_ok _).2 ⟨hlenS, rfl, fun hok => by have := hok_le hok; omega⟩
            | some t1 =>
              rw [h4] at hc4
              obtain ⟨-, hc4b, -⟩ := hc4
              apply WP.spec_bind (pc_lift _)
              rintro o4 rfl
              have hc5 := Usize.checked_add_bv_spec st t1
              cases h5 : Usize.checked_add st t1 with
              | none =>
                rw [h5] at hc5
                exact (WP.spec_ok _).2 ⟨hlenS, rfl, fun hok => by have := hok_le hok; omega⟩
              | some st' =>
                rw [h5] at hc5
                obtain ⟨-, hc5b, -⟩ := hc5
                apply WP.spec_bind (pc_lift _)
                rintro o5 rfl
                have hc6 := Usize.checked_mul_bv_spec lst stride.val[ax.val]
                cases h6 : Usize.checked_mul lst stride.val[ax.val] with
                | none =>
                  rw [h6] at hc6
                  exact (WP.spec_ok _).2 ⟨hlenS, rfl, fun hok => by have := hok_le hok; omega⟩
                | some t2 =>
                  rw [h6] at hc6
                  obtain ⟨-, hc6b, -⟩ := hc6
                  apply WP.spec_bind (pc_lift _)
                  rintro o6 rfl
                  have hc7 := Usize.checked_add_bv_spec sp t2
                  cases h7 : Usize.checked_add sp t2 with
                  | none =>
                    rw [h7] at hc7
                    exact (WP.spec_ok _).2 ⟨hlenS, rfl, fun hok => by have := hok_le hok; omega⟩
                  | some sp' =>
                    rw [h7] at hc7
                    obtain ⟨-, hc7b, -⟩ := hc7
                    have hst' : st'.val = ∑ b ∈ Finset.range (ax.val + 1),
                        pc_first local_ranges region b * (vals stride)[b]! := by
                      rw [Finset.sum_range_succ, ← hst, hF, hSV]
                      omega
                    have hsp' : sp'.val = ∑ b ∈ Finset.range (ax.val + 1),
                        (pc_ext region b - 1) * (vals stride)[b]! := by
                      rw [Finset.sum_range_succ, ← hsp, hX, hSV, ← hlst]
                      omega
                    have hent' : ∀ b < ax.val + 1,
                        (vals (e1.set ax len))[b]! = pc_ext region b := by
                      intro b hb
                      rw [pc_vals_set, pc_set_get _ _ _ _ (by rw [pc_vals_length]; exact hel)]
                      split_ifs with hb'
                      · rw [hb', hX]
                      · exact hent b (by omega)
                    have := pc_len_le region
                    dsimp only
                    split
                    · rename_i hax0
                      have hax0' : ax.val = 0 := by rw [hax0]; rfl
                      apply WP.spec_bind (Usize.add_spec (x := ax) (y := 1#usize) (by simp; omega))
                      intro a1 ha1
                      have ha1' : a1.val = ax.val + 1 := by simpa using ha1
                      apply (WP.spec_ok _).2
                      dsimp only
                      refine ⟨⟨hlenS, by omega, by rw [ha1']; exact hst', by rw [ha1']; exact hsp',
                        ?_, fun h => by omega, fun _ => ⟨?_, ?_⟩, by rw [ha1']; exact hent'⟩,
                        by omega⟩
                      · rw [hou, ha1', hax0']
                        simp
                      · rw [← hax0', hX]
                      · rw [← hax0', hSV]
                    · rename_i hax0
                      have hax0' : ax.val ≠ 0 := fun h =>
                        hax0 (UScalar.eq_of_val_eq (by simpa using h))
                      apply WP.spec_bind (pc_lift _)
                      rintro o7 rfl
                      have hprod : pc_ws_ok local_ranges region stride →
                          ou.val * len.val ≤ Usize.max := by
                        intro hok
                        rw [hou, ← hX, ← Finset.prod_Ico_succ_top (by omega)]
                        refine le_trans (Nat.le_of_dvd (Finset.prod_pos fun b hb => ?_)
                          (Finset.prod_dvd_prod_of_subset _ _ _ fun b hb => ?_)) hok.2.2
                        · have := hok.1 b (Finset.mem_range.1 hb)
                          unfold pc_ext
                          omega
                        · simp only [Finset.mem_Ico, Finset.mem_range] at hb ⊢
                          omega
                      have hc8 := Usize.checked_mul_bv_spec ou len
                      cases h8 : Usize.checked_mul ou len with
                      | none =>
                        rw [h8] at hc8
                        exact (WP.spec_ok _).2 ⟨hlenS, rfl, fun hok => by
                          have := hprod hok; omega⟩
                      | some ou' =>
                        rw [h8] at hc8
                        obtain ⟨-, hc8b, -⟩ := hc8
                        apply WP.spec_bind (Usize.add_spec (x := ax) (y := 1#usize)
                          (by simp; omega))
                        intro a1 ha1
                        have ha1' : a1.val = ax.val + 1 := by simpa using ha1
                        apply (WP.spec_ok _).2
                        dsimp only
                        refine ⟨⟨hlenS, by omega, by rw [ha1']; exact hst',
                          by rw [ha1']; exact hsp', ?_, fun h => by omega,
                          fun _ => hr1 (by omega), by rw [ha1']; exact hent'⟩, by omega⟩
                        rw [ha1', hc8b, hou, ← hX, Finset.prod_Ico_succ_top (by omega)]
    · have hax' : ax.val = region.length := by omega
      simp only [show ¬ ax < Slice.len region by rw [pc_lt_len]; exact hlt, ↓reduceIte]
      apply WP.spec_bind (pc_lift _)
      rintro o rfl
      rw [hax'] at hst hsp hou hent
      have hc := Usize.checked_add_bv_spec st sp
      cases h : Usize.checked_add st sp with
      | none =>
        rw [h] at hc
        exact (WP.spec_ok _).2 ⟨he1, rfl, fun hok => by have := hok.2.1; omega⟩
      | some mo =>
        rw [h] at hc
        apply (WP.spec_ok _).2
        refine ⟨he1, hst, by rw [hc.2.1, hsp, hst], hou, ?_, ?_, hent⟩
        · rcases Nat.eq_zero_or_pos region.length with h0 | h0
          · rw [(hr0 (by omega)).1]
            unfold pc_ext
            rw [pc_get_oob _ _ (by rw [pc_ends_length]; omega),
              pc_get_oob _ _ (by rw [pc_starts_length]; omega)]
          · exact (hr1 (by omega)).1
        · rcases Nat.eq_zero_or_pos region.length with h0 | h0
          · rw [(hr0 (by omega)).2, pc_get_oob _ _ (by rw [pc_vals_length]; omega)]
          · exact (hr1 (by omega)).2
  · refine ⟨rfl, by simp, by simp, by simp, by simp, fun _ => by simp, fun h => by simp at h,
      fun b hb => by simp at hb⟩

theorem build_region_walk_length_mismatch (local_ranges : Slice AxisRange)
    (shape_memory perm_axes : Slice Std.Usize) (region : Slice AxisRange)
    (stride_out extent_out : Slice Std.Usize)
    (h : ¬(local_ranges.length = region.length ∧ shape_memory.length = region.length ∧
      perm_axes.length = region.length ∧ stride_out.length = region.length ∧
      extent_out.length = region.length)) :
    build_region_walk local_ranges shape_memory perm_axes region stride_out extent_out =
      ok (.Err .LengthMismatch, stride_out, extent_out) := by
  unfold build_region_walk
  simp only [pc_len_bne, ne_eq]
  split_ifs <;> first | rfl | (exfalso; exact h ⟨by omega, by omega, by omega, by omega, by omega⟩)

/-- A region that is empty or leaves the local box on some axis, or a permutation entry out of
range, fails before either output is written. -/
theorem build_region_walk_preflight_fail (local_ranges : Slice AxisRange)
    (shape_memory perm_axes : Slice Std.Usize) (region : Slice AxisRange)
    (stride_out extent_out : Slice Std.Usize)
    (hl : local_ranges.length = region.length) (hs : shape_memory.length = region.length)
    (hp : perm_axes.length = region.length) (hso : stride_out.length = region.length)
    (heo : extent_out.length = region.length)
    (h : (∃ a < region.length, ¬((starts local_ranges)[a]! ≤ (starts region)[a]! ∧
        (starts region)[a]! < (ends region)[a]! ∧ (ends region)[a]! ≤ (ends local_ranges)[a]!)) ∨
      ∃ p < region.length, region.length ≤ (vals perm_axes)[p]!) :
    build_region_walk local_ranges shape_memory perm_axes region stride_out extent_out =
      ok (.Err .PreparationFailed, stride_out, extent_out) := by
  have hlen : (Slice.len region).val = region.length := by simp
  apply pc_spec_eq
  unfold build_region_walk
  simp only [pc_len_bne, ne_eq, hl, hs, hp, hso, heo, not_true_eq_false, ↓reduceIte]
  apply WP.spec_bind (pc_rni_spec local_ranges region hl)
  rintro r (⟨rfl, hall⟩ | ⟨rfl, -⟩)
  · apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Ok.spec ())
    rintro cf rfl
    apply WP.spec_bind (pc_ab_spec perm_axes (Slice.len region))
    rintro r1 (⟨rfl, hall1⟩ | ⟨⟨e, rfl⟩, -⟩)
    · exfalso
      obtain ⟨p, hp', hle⟩ := h.resolve_left (fun ⟨a, ha, hn⟩ => hn (hall a ha))
      have := hall1 p (by omega)
      omega
    · exact (WP.spec_ok _).2 rfl
  · apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Err.spec _)
    rintro cf rfl
    apply WP.spec_bind
      (core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual_Err.spec
        RegionWalkSummary (core.convert.FromSame TransposeKernelError) _ _ rfl)
    rintro r1 rfl
    exact (WP.spec_ok _).2 rfl

/-- Panic freedom on every input; the outputs keep their lengths and the only errors are
`LengthMismatch` and `PreparationFailed`. -/
theorem build_region_walk_total (local_ranges : Slice AxisRange)
    (shape_memory perm_axes : Slice Std.Usize) (region : Slice AxisRange)
    (stride_out extent_out : Slice Std.Usize) :
    ∃ res s e, build_region_walk local_ranges shape_memory perm_axes region stride_out
        extent_out = ok (res, s, e) ∧
      s.length = stride_out.length ∧ e.length = extent_out.length ∧
      ∀ err, res = .Err err → err = .LengthMismatch ∨ err = .PreparationFailed := by
  by_cases hall : local_ranges.length = region.length ∧ shape_memory.length = region.length ∧
      perm_axes.length = region.length ∧ stride_out.length = region.length ∧
      extent_out.length = region.length
  · obtain ⟨hl, hs, hp, hso, heo⟩ := hall
    have hspec : build_region_walk local_ranges shape_memory perm_axes region stride_out
        extent_out ⦃ x => x.2.1.length = region.length ∧ x.2.2.length = region.length ∧
          ∀ err, x.1 = .Err err → err = .LengthMismatch ∨ err = .PreparationFailed ⦄ := by
      unfold build_region_walk
      simp only [pc_len_bne, ne_eq, hl, hs, hp, hso, heo, not_true_eq_false, ↓reduceIte]
      apply WP.spec_bind (pc_rni_spec local_ranges region hl)
      rintro r (⟨rfl, -⟩ | ⟨rfl, -⟩)
      · apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Ok.spec ())
        rintro cf rfl
        apply WP.spec_bind (pc_ab_spec perm_axes (Slice.len region))
        rintro r1 (⟨rfl, -⟩ | ⟨⟨e, rfl⟩, -⟩)
        · apply WP.spec_bind (pc_fill_spec stride_out 0#usize)
          rintro s1 ⟨hs1, -⟩
          apply WP.spec_bind (pc_wws_total shape_memory perm_axes s1 (by omega))
          rintro ⟨r2, s2⟩ ⟨hs2, hr2 | hr2⟩ <;> subst hr2
          · apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Ok.spec ())
            rintro cf rfl
            apply WP.spec_bind (pc_ws_spec local_ranges region s2 extent_out hl (by omega) heo)
            rintro ⟨r3, e1⟩ hpost
            apply (WP.spec_ok _).2
            cases r3 with
            | Ok sm =>
              obtain ⟨he1, -⟩ := hpost
              exact ⟨by dsimp only; omega, by dsimp only; omega, fun err h => by cases h⟩
            | Err err =>
              obtain ⟨he1, rfl, -⟩ := hpost
              exact ⟨by dsimp only; omega, by dsimp only; omega,
                fun err' h => by cases h; exact Or.inr rfl⟩
          · apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Err.spec _)
            rintro cf rfl
            apply WP.spec_bind
              (core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual_Err.spec
                RegionWalkSummary (core.convert.FromSame TransposeKernelError) _ _ rfl)
            rintro r3 rfl
            exact (WP.spec_ok _).2 ⟨by dsimp only; omega, heo,
              fun err h => by cases h; exact Or.inr rfl⟩
        · exact (WP.spec_ok _).2 ⟨hso, heo, fun err h => by cases h; exact Or.inr rfl⟩
      · apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Err.spec _)
        rintro cf rfl
        apply WP.spec_bind
          (core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual_Err.spec
            RegionWalkSummary (core.convert.FromSame TransposeKernelError) _ _ rfl)
        rintro r1 rfl
        exact (WP.spec_ok _).2 ⟨hso, heo, fun err h => by cases h; exact Or.inr rfl⟩
    obtain ⟨⟨res, s, e⟩, hr, hs', he', hpost⟩ := pc_wp_exists hspec
    exact ⟨res, s, e, hr, by dsimp only at hs'; omega, by dsimp only at he'; omega, hpost⟩
  · exact ⟨_, _, _, build_region_walk_length_mismatch _ _ _ _ _ _ hall, rfl, rfl,
      fun err h => Or.inl (by cases h; rfl)⟩

/-- **The walk.** For a preflighted region of a valid layout whose local length fits `usize`,
`build_region_walk` succeeds with exactly `Algorithm.RegionWalk.regionWalk`, and the walk's
largest offset stays inside the local block. -/
theorem build_region_walk_refines_regionWalk {n : ℕ} (local_ranges : Slice AxisRange)
    (shape_memory perm_axes : Slice Std.Usize) (region : Slice AxisRange)
    (stride_out extent_out : Slice Std.Usize) (L : Layout (n + 1)) (r : Region (n + 1))
    (hls : starts local_ranges = List.ofFn L.lo) (hle : ends local_ranges = List.ofFn L.hi)
    (hrs : starts region = List.ofFn r.lo) (hre : ends region = List.ofFn r.hi)
    (hperm : vals perm_axes = permVals L.perm) (hshape : vals shape_memory = List.ofFn L.memExt)
    (hso : stride_out.length = n + 1) (heo : extent_out.length = n + 1)
    (hpre : Preflight L r) (hmax : L.localLen ≤ Usize.max) :
    ∃ summary s e, build_region_walk local_ranges shape_memory perm_axes region stride_out
        extent_out = ok (.Ok summary, s, e) ∧
      summary.start.val = (regionWalk L r).start ∧
      summary.outer_len.val = (regionWalk L r).outerLen ∧
      summary.run_len.val = (regionWalk L r).runLen ∧
      summary.run_stride.val = (regionWalk L r).runStride ∧
      vals s = List.ofFn (regionWalk L r).stride ∧ vals e = List.ofFn (regionWalk L r).extent ∧
      summary.max_offset.val =
        (regionWalk L r).start + ∑ a, ((regionWalk L r).extent a - 1) * (regionWalk L r).stride a ∧
      summary.max_offset.val < L.localLen := by
  have hrl : region.length = n + 1 := by rw [← pc_starts_length, hrs, List.length_ofFn]
  have hll : local_ranges.length = n + 1 := by rw [← pc_starts_length, hls, List.length_ofFn]
  have hpl : perm_axes.length = n + 1 := by rw [← pc_vals_length, hperm]; simp [permVals]
  have hsl : shape_memory.length = n + 1 := by rw [← pc_vals_length, hshape, List.length_ofFn]
  have hLlo : ∀ a : Fin (n + 1), (starts local_ranges)[a.val]! = L.lo a := fun a => by
    rw [hls, pc_ofFn_get _ _ a.isLt]
  have hLhi : ∀ a : Fin (n + 1), (ends local_ranges)[a.val]! = L.hi a := fun a => by
    rw [hle, pc_ofFn_get _ _ a.isLt]
  have hRlo : ∀ a : Fin (n + 1), (starts region)[a.val]! = r.lo a := fun a => by
    rw [hrs, pc_ofFn_get _ _ a.isLt]
  have hRhi : ∀ a : Fin (n + 1), (ends region)[a.val]! = r.hi a := fun a => by
    rw [hre, pc_ofFn_get _ _ a.isLt]
  have hext : ∀ a, 0 < L.ext a := fun a => by
    have := hpre.lo_le a
    have := hpre.hi_le a
    have := hpre.nonempty a
    unfold Layout.ext
    omega
  have hfit : ∀ p, p + 1 < n + 1 → ((vals shape_memory).take (p + 1)).prod ≤ Usize.max := by
    intro p _
    refine le_trans ?_ hmax
    rw [Layout.localLen_eq_memProd, hshape, ← List.prod_ofFn,
      ← List.prod_take_mul_prod_drop (List.ofFn L.memExt) (p + 1)]
    refine Nat.le_mul_of_pos_right _ (List.prod_pos fun x hx => ?_)
    obtain ⟨i, rfl⟩ := List.mem_ofFn.1 (List.mem_of_mem_drop hx)
    exact hext (L.perm i)
  have hspec : build_region_walk local_ranges shape_memory perm_axes region stride_out
      extent_out ⦃ x => ∃ summary, x.1 = .Ok summary ∧
        summary.start.val = (regionWalk L r).start ∧
        summary.outer_len.val = (regionWalk L r).outerLen ∧
        summary.run_len.val = (regionWalk L r).runLen ∧
        summary.run_stride.val = (regionWalk L r).runStride ∧
        vals x.2.1 = List.ofFn (regionWalk L r).stride ∧
        vals x.2.2 = List.ofFn (regionWalk L r).extent ∧
        summary.max_offset.val = (regionWalk L r).start +
          ∑ a, ((regionWalk L r).extent a - 1) * (regionWalk L r).stride a ∧
        summary.max_offset.val < L.localLen ⦄ := by
    unfold build_region_walk
    simp only [pc_len_bne, ne_eq, hll, hsl, hpl, hrl, hso, heo, not_true_eq_false, ↓reduceIte]
    apply WP.spec_bind (pc_rni_spec local_ranges region (by omega))
    rintro rr (⟨rfl, -⟩ | ⟨-, a, ha, hbad⟩)
    swap
    · exfalso
      apply hbad
      have h1 := hLlo ⟨a, by omega⟩
      have h2 := hRlo ⟨a, by omega⟩
      have h3 := hRhi ⟨a, by omega⟩
      have h4 := hLhi ⟨a, by omega⟩
      dsimp only at h1 h2 h3 h4
      rw [h1, h2, h3, h4]
      exact ⟨hpre.lo_le _, hpre.nonempty _, hpre.hi_le _⟩
    apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Ok.spec ())
    rintro cf rfl
    apply WP.spec_bind (pc_ab_spec perm_axes (Slice.len region))
    rintro r1 (⟨rfl, -⟩ | ⟨-, p, hp', hbad⟩)
    swap
    · exfalso
      have h1 : (vals perm_axes)[p]! = (L.perm ⟨p, by omega⟩).val := by
        rw [hperm, permVals, pc_ofFn_get _ _ (by omega)]
      have h2 : (Slice.len region).val = region.length := by simp
      have := (L.perm ⟨p, by omega⟩).isLt
      omega
    apply WP.spec_bind (pc_fill_spec stride_out 0#usize)
    rintro s1 ⟨hs1, hz⟩
    apply WP.spec_bind (pc_wws_exact shape_memory perm_axes s1 L.perm hperm hsl (by omega)
      (fun i hi => by rw [hz i (by omega)]; simp) hfit)
    rintro ⟨r2, s2⟩ ⟨rfl, hs2, hst⟩
    apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Ok.spec ())
    rintro cf rfl
    apply WP.spec_bind (pc_ws_spec local_ranges region s2 extent_out (by omega) (by omega)
      (by omega))
    rintro ⟨r3, e1⟩ hpost
    have hstride : ∀ a : Fin (n + 1), (vals s2)[a.val]! = L.stride a := fun a => by
      rw [hst a, hshape, List.prod_take_ofFn]
      unfold Layout.stride
      simp only [Fin.lt_def, Layout.memExt]
    have hF : ∀ b : Fin (n + 1), pc_first local_ranges region b.val = r.lo b - L.lo b :=
      fun b => by unfold pc_first; rw [hRlo, hLlo]
    have hX : ∀ b : Fin (n + 1), pc_ext region b.val = r.ext b :=
      fun b => by unfold pc_ext; rw [hRhi, hRlo]; rfl
    have hsumF : ∑ b ∈ Finset.range region.length,
        pc_first local_ranges region b * (vals s2)[b]! = L.off r.lo := by
      rw [hrl, Finset.sum_range, Layout.off]
      exact Finset.sum_congr rfl fun b _ => by rw [hF, hstride]
    have hsumG : ∑ b ∈ Finset.range region.length, (pc_ext region b - 1) * (vals s2)[b]! =
        ∑ a, (r.ext a - 1) * L.stride a := by
      rw [hrl, Finset.sum_range]
      exact Finset.sum_congr rfl fun b _ => by rw [hX, hstride]
    have hprodX : ∏ b ∈ Finset.range region.length, pc_ext region b = ∏ a, r.ext a := by
      rw [hrl, Finset.prod_range]
      exact Finset.prod_congr rfl fun b _ => hX b
    have houter : ∏ b ∈ Finset.Ico 1 region.length, pc_ext region b =
        ∏ j : Fin n, r.ext j.succ := by
      rw [hrl, Finset.prod_Ico_eq_prod_range, Nat.add_sub_cancel, Finset.prod_range]
      refine Finset.prod_congr rfl fun j _ => ?_
      rw [← hX j.succ, Fin.val_succ, Nat.add_comm]
    have hoff : L.off r.lo + ∑ a, (r.ext a - 1) * L.stride a < L.localLen := by
      rw [← off_add L r.lo (fun a => r.ext a - 1) hpre.lo_le]
      apply Layout.off_lt_localLen
      intro a
      have := hpre.lo_le a
      have := hpre.hi_le a
      have := hpre.nonempty a
      simp only [Region.ext]
      constructor <;> omega
    have hok : pc_ws_ok local_ranges region s2 := by
      refine ⟨fun b hb => ?_, by rw [hsumF, hsumG]; omega, ?_⟩
      · have h1 := hLlo ⟨b, by omega⟩
        have h2 := hRlo ⟨b, by omega⟩
        have h3 := hRhi ⟨b, by omega⟩
        dsimp only at h1 h2 h3
        rw [h1, h2, h3]
        exact ⟨hpre.lo_le _, hpre.nonempty _⟩
      · rw [hprodX]
        refine le_trans (Finset.prod_le_prod fun a _ => ?_) hmax
        have := hpre.lo_le a
        have := hpre.hi_le a
        unfold Region.ext Layout.ext
        omega
    cases r3 with
    | Err err =>
      obtain ⟨-, -, hn⟩ := hpost
      exact absurd hok hn
    | Ok sm =>
      obtain ⟨he1, hstart, hmo, hout, hrun, hrs, hent⟩ := hpost
      apply (WP.spec_ok _).2
      refine ⟨sm, rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · rw [hstart, hsumF]
        rfl
      · rw [hout, houter]
        rfl
      · rw [hrun]
        exact hX 0
      · rw [hrs]
        exact hstride 0
      · refine List.ext_getElem (by simp [hs2]) fun i h1 h2 => ?_
        have hi : i < n + 1 := by simpa using h2
        have := hstride ⟨i, hi⟩
        dsimp only at this
        rw [← getElem!_pos (vals s2) i h1, this, List.getElem_ofFn]
        rfl
      · refine List.ext_getElem (by simp only [pc_vals_length, List.length_ofFn]; omega)
          fun i h1 h2 => ?_
        have hi : i < n + 1 := by simpa using h2
        have := hX ⟨i, hi⟩
        dsimp only at this
        rw [← getElem!_pos (vals e1) i h1, hent i (by omega), this, List.getElem_ofFn]
        rfl
      · rw [hmo, hstart, hsumF, hsumG]
        rfl
      · rw [hmo, hstart, hsumF, hsumG]
        exact hoff
  obtain ⟨⟨res, s, e⟩, hr, summary, rfl, h1, h2, h3, h4, h5, h6, h7, h8⟩ := pc_wp_exists hspec
  exact ⟨summary, s, e, hr, h1, h2, h3, h4, h5, h6, h7, h8⟩

/-- Zero spatial axes: an empty walk with one (empty) run. -/
theorem build_region_walk_zero_dim (local_ranges : Slice AxisRange)
    (shape_memory perm_axes : Slice Std.Usize) (region : Slice AxisRange)
    (stride_out extent_out : Slice Std.Usize) (hl : local_ranges.length = 0)
    (hs : shape_memory.length = 0) (hp : perm_axes.length = 0) (hr : region.length = 0)
    (hso : stride_out.length = 0) (heo : extent_out.length = 0) :
    build_region_walk local_ranges shape_memory perm_axes region stride_out extent_out =
      ok (.Ok (RegionWalkSummary.mk 0#usize 1#usize 0#usize 0#usize 0#usize), stride_out,
        extent_out) := by
  apply pc_spec_eq
  unfold build_region_walk
  simp only [pc_len_bne, ne_eq, hl, hs, hp, hr, hso, heo, not_true_eq_false, ↓reduceIte]
  apply WP.spec_bind (pc_rni_spec local_ranges region (by omega))
  rintro r (⟨rfl, -⟩ | ⟨-, a, ha, -⟩)
  swap
  · omega
  apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Ok.spec ())
  rintro cf rfl
  apply WP.spec_bind (pc_ab_spec perm_axes (Slice.len region))
  rintro r1 (⟨rfl, -⟩ | ⟨-, i, hi, -⟩)
  swap
  · omega
  apply WP.spec_bind (pc_fill_spec stride_out 0#usize)
  rintro s1 ⟨hs1, -⟩
  have hperm : vals perm_axes = permVals (Equiv.refl (Fin 0)) := by
    rw [List.eq_nil_of_length_eq_zero (l := vals perm_axes) (by rw [pc_vals_length]; exact hp)]
    rfl
  apply WP.spec_bind (pc_wws_exact shape_memory perm_axes s1 (Equiv.refl (Fin 0)) hperm hs
    (by omega) (fun i hi => absurd hi (by omega)) (fun p hp => absurd hp (by omega)))
  rintro ⟨r2, s2⟩ ⟨rfl, hs2, -⟩
  apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Ok.spec ())
  rintro cf rfl
  apply WP.spec_bind (pc_ws_spec local_ranges region s2 extent_out (by omega) (by omega)
    (by omega))
  rintro ⟨r3, e1⟩ hpost
  have hok : pc_ws_ok local_ranges region s2 :=
    ⟨fun b hb => absurd hb (by omega), by simp [hr], by simpa [hr] using pc_usize_le 1#usize⟩
  cases r3 with
  | Err err =>
    obtain ⟨-, -, hn⟩ := hpost
    exact absurd hok hn
  | Ok sm =>
    obtain ⟨he1, hstart, hmo, hout, hrun, hrs, -⟩ := hpost
    obtain rfl := pc_slice_len0 s2 stride_out hs2 hso
    obtain rfl := pc_slice_len0 e1 extent_out (by omega) heo
    obtain ⟨st, ol, rl, rs, mo⟩ := sm
    have h0 : (vals s2)[0]! = 0 := pc_get_oob _ _ (by rw [pc_vals_length]; omega)
    have hx0 : pc_ext region 0 = 0 := by
      unfold pc_ext
      rw [pc_get_oob _ _ (by rw [pc_ends_length]; omega),
        pc_get_oob _ _ (by rw [pc_starts_length]; omega)]
    dsimp only at hstart hmo hout hrun hrs
    rw [hr, Finset.range_zero, Finset.sum_empty] at hstart hmo
    rw [hr, Finset.Ico_eq_empty_of_le (by omega), Finset.prod_empty] at hout
    rw [hx0] at hrun
    rw [h0] at hrs
    apply (WP.spec_ok _).2
    simp only [Prod.mk.injEq, core.result.Result.Ok.injEq, RegionWalkSummary.mk.injEq, and_true]
    refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> apply UScalar.eq_of_val_eq <;> simp [*]

/-! ### `carry_outer` -/

private lemma pc_carry_spec (extent stride : Slice Std.Usize)
    (hs : stride.length = extent.length) (m : ℕ) :
    ∀ (k : ℕ) (counter : Slice Std.Usize) (offset axis : Std.Usize),
      axis.val = k → k + m = extent.length → counter.length = extent.length →
      ∑ j : Fin m, (vals counter)[j.val + k]! * (vals stride)[j.val + k]! ≤ offset.val →
      (advanceOuter m (fun j => (vals extent)[j.val + k]!) (fun j => (vals stride)[j.val + k]!)
        { counter := fun j => (vals counter)[j.val + k]!, offset := offset.val }).offset ≤
        Usize.max →
      carry_outer_loop extent stride counter offset axis ⦃ res c' =>
        ∃ v, res = .Ok v ∧ c'.length = counter.length ∧
          v.val = (advanceOuter m (fun j => (vals extent)[j.val + k]!)
            (fun j => (vals stride)[j.val + k]!)
            { counter := fun j => (vals counter)[j.val + k]!, offset := offset.val }).offset ∧
          (∀ j : Fin m, (vals c')[j.val + k]! =
            (advanceOuter m (fun j => (vals extent)[j.val + k]!)
              (fun j => (vals stride)[j.val + k]!)
              { counter := fun j => (vals counter)[j.val + k]!,
                offset := offset.val }).counter j) ∧
          ∀ i < k, (vals c')[i]! = (vals counter)[i]! ⦄ := by
  induction m with
  | zero =>
    intro k counter offset axis hax hk _ _ _
    unfold carry_outer_loop
    apply pc_loop_step
    unfold carry_outer_loop.body
    have hge : ¬ axis < Slice.len extent := by rw [pc_lt_len]; omega
    simp only [hge, ↓reduceIte, WP.spec_ok]
    exact ⟨offset, rfl, rfl, rfl, fun j => j.elim0, fun _ _ => rfl⟩
  | succ m ih =>
    intro k counter offset axis hax hk hcl hsum hmax
    subst hax
    have hkc : axis.val < counter.length := by omega
    have hks : axis.val < stride.length := by omega
    have hke : axis.val < extent.length := by omega
    have hidx : ∀ i : ℕ, i + 1 + axis.val = i + (axis.val + 1) := fun i => by omega
    have hC := pc_vals_get counter axis.val hkc
    have hE := pc_vals_get extent axis.val hke
    have hS := pc_vals_get stride axis.val hks
    rw [Fin.sum_univ_succ] at hsum
    simp only [Fin.val_zero, Nat.zero_add, Fin.val_succ, hidx, hC, hS] at hsum
    unfold carry_outer_loop
    apply pc_loop_step
    unfold carry_outer_loop.body
    simp only [show axis < Slice.len extent by rw [pc_lt_len]; omega, ↓reduceIte]
    apply WP.spec_bind (Slice.index_usize_spec counter axis hkc)
    rintro c rfl
    apply WP.spec_bind (pc_lift _)
    rintro o rfl
    apply WP.spec_bind (Pₘ := fun next : Std.Usize =>
      next.val = (counter.val[axis.val]).val + 1 ∨
        (next.val = (extent.val[axis.val]).val ∧
          Usize.max < (counter.val[axis.val]).val + 1))
    · have hck := Usize.checked_add_bv_spec counter.val[axis.val] 1#usize
      cases h : Usize.checked_add counter.val[axis.val] 1#usize with
      | none =>
        rw [h] at hck
        apply WP.spec_mono (Slice.index_usize_spec extent axis hke)
        rintro x rfl
        exact Or.inr ⟨rfl, by simpa using hck⟩
      | some v =>
        rw [h] at hck
        exact (WP.spec_ok _).2 (Or.inl (by simpa using hck.2.1))
    rintro next hnext
    apply WP.spec_bind (Slice.index_usize_spec extent axis hke)
    rintro e1 rfl
    have hemax := pc_usize_le (extent.val[axis.val])
    have hiff : next < extent.val[axis.val] ↔
        (counter.val[axis.val]).val + 1 < (extent.val[axis.val]).val := by
      change next.val < _ ↔ _
      omega
    by_cases hstep : (counter.val[axis.val]).val + 1 < (extent.val[axis.val]).val
    · have hA : advanceOuter (m + 1) (fun j => (vals extent)[j.val + axis.val]!)
          (fun j => (vals stride)[j.val + axis.val]!)
          { counter := fun j => (vals counter)[j.val + axis.val]!, offset := offset.val } =
          { counter := Fin.cons ((counter.val[axis.val]).val + 1)
              (fun j => (vals counter)[j.val + (axis.val + 1)]!),
            offset := offset.val + (stride.val[axis.val]).val } := by
        simp only [advanceOuter, Fin.val_zero, Nat.zero_add, Fin.val_succ, hidx, hC, hE, hS]
        exact ite_eq_left hstep
      rw [hA] at hmax ⊢
      have hnv : next.val = (counter.val[axis.val]).val + 1 := by omega
      simp only [hiff.2 hstep, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec stride axis hks)
      rintro s1 rfl
      apply WP.spec_bind (pc_lift _)
      rintro o1 rfl
      have hck := Usize.checked_add_bv_spec offset stride.val[axis.val]
      cases h : Usize.checked_add offset stride.val[axis.val] with
      | none =>
        rw [h] at hck
        exact absurd hmax (by simpa using hck)
      | some v =>
        rw [h] at hck
        apply WP.spec_bind (Slice.update_spec counter axis next hkc)
        rintro c1 rfl
        apply (WP.spec_ok _).2
        refine ⟨v, rfl, by simp, hck.2.1, fun j => ?_, fun i hi => ?_⟩
        · rw [pc_vals_set, pc_set_get _ _ _ _ (by rw [pc_vals_length]; exact hkc)]
          refine Fin.cases ?_ (fun j => ?_) j
          · simp [hnv]
          · simp only [Fin.val_succ, Fin.cons_succ, hidx]
            rw [ite_eq_right (by omega)]
        · rw [pc_vals_set, pc_set_get _ _ _ _ (by rw [pc_vals_length]; exact hkc),
            ite_eq_right (by omega)]
    · have hA : advanceOuter (m + 1) (fun j => (vals extent)[j.val + axis.val]!)
          (fun j => (vals stride)[j.val + axis.val]!)
          { counter := fun j => (vals counter)[j.val + axis.val]!, offset := offset.val } =
          { counter := Fin.cons 0 (advanceOuter m (fun j => (vals extent)[j.val + (axis.val + 1)]!)
              (fun j => (vals stride)[j.val + (axis.val + 1)]!)
              { counter := fun j => (vals counter)[j.val + (axis.val + 1)]!,
                offset := offset.val -
                  (counter.val[axis.val]).val * (stride.val[axis.val]).val }).counter,
            offset := (advanceOuter m (fun j => (vals extent)[j.val + (axis.val + 1)]!)
              (fun j => (vals stride)[j.val + (axis.val + 1)]!)
              { counter := fun j => (vals counter)[j.val + (axis.val + 1)]!,
                offset := offset.val -
                  (counter.val[axis.val]).val * (stride.val[axis.val]).val }).offset } := by
        simp only [advanceOuter, Fin.val_zero, Nat.zero_add, Fin.val_succ, hidx, hC, hE, hS]
        exact ite_eq_right hstep
      rw [hA] at hmax ⊢
      simp only [show ¬ next < extent.val[axis.val] from fun h => hstep (hiff.1 h),
        ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec stride axis hks)
      rintro s1 rfl
      apply WP.spec_bind (pc_lift _)
      rintro o1 rfl
      have hoff := pc_usize_le offset
      have hck := Usize.checked_mul_bv_spec counter.val[axis.val] stride.val[axis.val]
      cases h : Usize.checked_mul counter.val[axis.val] stride.val[axis.val] with
      | none =>
        rw [h] at hck
        exact absurd hck (by omega)
      | some d =>
        rw [h] at hck
        apply WP.spec_bind (pc_lift _)
        rintro o2 rfl
        have hck2 := Usize.checked_sub_bv_spec offset d
        cases h2 : Usize.checked_sub offset d with
        | none =>
          rw [h2] at hck2
          exact absurd hck2 (by omega)
        | some v1 =>
          rw [h2] at hck2
          have hv1 : v1.val = offset.val -
              (counter.val[axis.val]).val * (stride.val[axis.val]).val := by omega
          apply WP.spec_bind (Slice.update_spec counter axis 0#usize hkc)
          rintro s' rfl
          have hlen := pc_len_le extent
          apply WP.spec_bind (Usize.add_spec (x := axis) (y := 1#usize) (by simp; omega))
          intro axis1 hax1
          apply (WP.spec_ok _).2
          dsimp only
          have hpt : ∀ i : ℕ, (vals (counter.set axis 0#usize))[i + (axis.val + 1)]! =
              (vals counter)[i + (axis.val + 1)]! := fun i => by
            rw [pc_vals_set, pc_set_get _ _ _ _ (by rw [pc_vals_length]; exact hkc),
              ite_eq_right (by omega)]
          have hih := ih (axis.val + 1) (counter.set axis 0#usize) v1 axis1 (by simpa using hax1)
            (by omega) (by simpa using hcl) (by simp only [hpt]; omega)
            (by simp only [hpt]; rw [hv1]; exact hmax)
          simp only [hpt, hv1] at hih
          apply WP.spec_mono hih
          rintro ⟨res, c'⟩ ⟨v, hres, hlen', hv, hcnt, hpre⟩
          refine ⟨v, hres, by simpa using hlen', hv, fun j => ?_, fun i hi => ?_⟩
          · refine Fin.cases ?_ (fun j => ?_) j
            · have h0 := hpre axis.val (by omega)
              rw [pc_vals_set, pc_set_get _ _ _ _ (by rw [pc_vals_length]; exact hkc),
                ite_eq_left rfl] at h0
              simpa using h0
            · simp only [Fin.val_succ, Fin.cons_succ, hidx]
              exact hcnt j
          · rw [hpre i (by omega), pc_vals_set,
              pc_set_get _ _ _ _ (by rw [pc_vals_length]; exact hkc), ite_eq_right (by omega)]

private lemma pc_carry_unfold (extent stride counter : Slice Std.Usize)
    (offset axis : Std.Usize) :
    carry_outer_loop extent stride counter offset axis =
      Aeneas.Std.bind (carry_outer_loop.body extent stride counter offset axis) (fun r =>
        match r with
        | .cont (c, o, a) => carry_outer_loop extent stride c o a
        | .done x => ok x) := by
  unfold carry_outer_loop
  rw [loop]
  congr 1
  funext r
  rcases r with ⟨c, o, a⟩ | x <;> rfl

/-- The peeled first step of `advance_region_outer` is the first iteration of `carry_outer`. -/
private lemma pc_aro_eq (extent stride counter : Slice Std.Usize) (offset : Std.Usize)
    (hs : stride.length = extent.length) (hc : counter.length = extent.length) :
    advance_region_outer extent stride counter offset =
      carry_outer extent stride counter offset := by
  unfold advance_region_outer
  simp only [(pc_len_eq stride extent).2 hs, (pc_len_eq counter extent).2 hc, bne_self_eq_false,
    Bool.false_eq_true, ↓reduceIte]
  split
  · rename_i h1
    have h1' : 1 < extent.length := by simpa using h1
    have hc1 : (1#usize : Std.Usize).val < counter.length := by
      simpa using (show 1 < counter.length by omega)
    have he1 : (1#usize : Std.Usize).val < extent.length := by simpa using h1'
    have hs1 : (1#usize : Std.Usize).val < stride.length := by
      simpa using (show 1 < stride.length by omega)
    rw [pc_index_ok counter 1#usize hc1]
    simp only [lift, bind_ok]
    cases hck : Usize.checked_add (counter.val[(1#usize : Std.Usize).val]'hc1) 1#usize with
    | none =>
      simp only [pc_index_ok extent 1#usize he1, bind_ok, lt_self_iff_false, ↓reduceIte]
    | some v =>
      simp only [pc_index_ok extent 1#usize he1, bind_ok]
      split
      · rename_i hlt
        rw [carry_outer, pc_carry_unfold]
        unfold carry_outer_loop.body
        simp only [show (1#usize : Std.Usize) < Slice.len extent by rw [pc_lt_len]; exact he1,
          ↓reduceIte, pc_index_ok counter 1#usize hc1, pc_index_ok extent 1#usize he1,
          pc_index_ok stride 1#usize hs1, lift, bind_ok, hck, hlt]
        cases Usize.checked_add offset (stride.val[(1#usize : Std.Usize).val]'hs1) with
        | none => simp
        | some w => simp [pc_update_ok counter 1#usize v hc1]
      · rfl
  · rfl

private lemma pc_carry_total (extent stride counter : Slice Std.Usize) (offset axis : Std.Usize)
    (hs : stride.length = extent.length) (hc : counter.length = extent.length) :
    carry_outer_loop extent stride counter offset axis ⦃ _ c' => c'.length = counter.length ⦄ := by
  unfold carry_outer_loop
  apply loop.spec_decr_nat (measure := fun st : Slice Std.Usize × Std.Usize × Std.Usize =>
      extent.length - st.2.2.val)
    (inv := fun st => st.1.length = counter.length)
  · rintro ⟨c, o, a⟩ hcl
    dsimp only at hcl
    unfold carry_outer_loop.body
    by_cases ha : a.val < extent.length
    · have hac : a.val < c.length := by omega
      have has : a.val < stride.length := by omega
      simp only [show a < Slice.len extent by rw [pc_lt_len]; exact ha, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec c a hac)
      rintro x rfl
      apply WP.spec_bind (pc_lift _)
      rintro o' rfl
      apply WP.spec_bind (Pₘ := fun _ => True)
      · cases Usize.checked_add c.val[a.val] 1#usize with
        | none => exact WP.spec_mono (Slice.index_usize_spec extent a ha) (fun _ _ => trivial)
        | some v => exact (WP.spec_ok _).2 trivial
      rintro next -
      apply WP.spec_bind (Slice.index_usize_spec extent a ha)
      rintro e rfl
      split
      · apply WP.spec_bind (Slice.index_usize_spec stride a has)
        rintro y rfl
        apply WP.spec_bind (pc_lift _)
        rintro o1 rfl
        cases Usize.checked_add o stride.val[a.val] with
        | none => exact (WP.spec_ok _).2 hcl
        | some w =>
          apply WP.spec_bind (Slice.update_spec c a next hac)
          rintro c1 rfl
          exact (WP.spec_ok _).2 (by simpa using hcl)
      · apply WP.spec_bind (Slice.index_usize_spec stride a has)
        rintro y rfl
        apply WP.spec_bind (pc_lift _)
        rintro o1 rfl
        cases Usize.checked_mul c.val[a.val] stride.val[a.val] with
        | none => exact (WP.spec_ok _).2 hcl
        | some d =>
          apply WP.spec_bind (pc_lift _)
          rintro o2 rfl
          cases Usize.checked_sub o d with
          | none => exact (WP.spec_ok _).2 hcl
          | some w =>
            apply WP.spec_bind (Slice.update_spec c a 0#usize hac)
            rintro c1 rfl
            have hlen := pc_len_le extent
            apply WP.spec_bind (Usize.add_spec (x := a) (y := 1#usize) (by simp; omega))
            intro a1 ha1
            apply (WP.spec_ok _).2
            have ha1' : a1.val = a.val + 1 := by simpa using ha1
            exact ⟨by simpa using hcl, by dsimp only; omega⟩
    · simp only [show ¬ a < Slice.len extent by rw [pc_lt_len]; exact ha, ↓reduceIte]
      exact (WP.spec_ok _).2 hcl
  · rfl

/-- Every outer counter at its last value: all of them wrap and give back their offsets. -/
private lemma pc_all_wrap (n : ℕ) (ext stride c : Fin n → ℕ) (off : ℕ)
    (hlast : ∀ j, c j + 1 = ext j) (hle : ∑ j, c j * stride j ≤ off) :
    advanceOuter n ext stride { counter := c, offset := off } =
      { counter := fun _ => 0, offset := off - ∑ j, c j * stride j } := by
  induction n generalizing off with
  | zero =>
    simp only [advanceOuter, Finset.univ_eq_empty, Finset.sum_empty, Nat.sub_zero]
    congr 1
    funext j
    exact j.elim0
  | succ n ih =>
    rw [Fin.sum_univ_succ] at hle ⊢
    have h0 : ¬ c 0 + 1 < ext 0 := by have := hlast 0; omega
    simp only [advanceOuter, h0, ↓reduceIte]
    rw [ih (fun j => ext j.succ) (fun j => stride j.succ) (fun j => c j.succ) _
      (fun j => hlast j.succ) (by omega)]
    congr 1
    · funext j
      exact Fin.cases rfl (fun _ => rfl) j
    · dsimp only
      omega

theorem advance_region_outer_length_mismatch (extent stride counter : Slice Std.Usize)
    (offset : Std.Usize)
    (h : stride.length ≠ extent.length ∨ counter.length ≠ extent.length) :
    advance_region_outer extent stride counter offset = ok (.Err .LengthMismatch, counter) := by
  unfold advance_region_outer
  by_cases h1 : stride.length = extent.length
  · have h2 : counter.length ≠ extent.length := by omega
    simp only [pc_len_bne, ne_eq, h1, h2, not_true_eq_false, not_false_eq_true, ↓reduceIte]
  · simp only [pc_len_bne, ne_eq, h1, not_false_eq_true, ↓reduceIte]

/-- Panic freedom on every input; `counter` keeps its length. -/
theorem advance_region_outer_total (extent stride counter : Slice Std.Usize)
    (offset : Std.Usize) :
    ∃ res counter', advance_region_outer extent stride counter offset = ok (res, counter') ∧
      counter'.length = counter.length := by
  by_cases h1 : stride.length = extent.length
  · by_cases h2 : counter.length = extent.length
    · rw [pc_aro_eq _ _ _ _ h1 h2]
      obtain ⟨⟨res, c'⟩, hr, hl⟩ :=
        pc_wp_exists (pc_carry_total extent stride counter offset 1#usize h1 h2)
      exact ⟨res, c', hr, hl⟩
    · exact ⟨_, _, advance_region_outer_length_mismatch _ _ _ _ (Or.inr h2), rfl⟩
  · exact ⟨_, _, advance_region_outer_length_mismatch _ _ _ _ (Or.inl h1), rfl⟩

/-- **One advance.** With in-range outer counters, a next run, the offset invariant
`offset = base + Σ counter * stride`, and the walk's largest offset inside `usize`,
`advance_region_outer` is `Algorithm.RegionWalk.advanceOuter` over axes `1 ..< n + 1` and leaves
`counter[0]` alone. A length-1 outer axis may have any stride. -/
theorem advance_region_outer_refines_advanceOuter {n : ℕ} (extent stride counter : Slice Std.Usize)
    (offset : Std.Usize) (base : ℕ) (he : extent.length = n + 1) (hs : stride.length = n + 1)
    (hcl : counter.length = n + 1)
    (hc : ∀ j : Fin n, (vals counter)[j.val + 1]! < (vals extent)[j.val + 1]!)
    (hnext : finColOff n (fun j => (vals extent)[j.val + 1]!) (fun j => (vals counter)[j.val + 1]!)
      + 1 < ∏ j : Fin n, (vals extent)[j.val + 1]!)
    (ho : offset.val = base + ∑ j : Fin n, (vals counter)[j.val + 1]! * (vals stride)[j.val + 1]!)
    (hbound : base + ∑ j : Fin n, ((vals extent)[j.val + 1]! - 1) * (vals stride)[j.val + 1]! ≤
      Usize.max) :
    ∃ next counter', advance_region_outer extent stride counter offset =
        ok (.Ok next, counter') ∧
      counter'.length = n + 1 ∧
      next.val = (advanceOuter n (fun j => (vals extent)[j.val + 1]!)
        (fun j => (vals stride)[j.val + 1]!)
        { counter := fun j => (vals counter)[j.val + 1]!, offset := offset.val }).offset ∧
      (∀ j : Fin n, (vals counter')[j.val + 1]! =
        (advanceOuter n (fun j => (vals extent)[j.val + 1]!)
        (fun j => (vals stride)[j.val + 1]!)
        { counter := fun j => (vals counter)[j.val + 1]!, offset := offset.val }).counter j) ∧
      (vals counter')[0]! = (vals counter)[0]! := by
  have hs' : stride.length = extent.length := by omega
  have hc' : counter.length = extent.length := by omega
  rw [pc_aro_eq _ _ _ _ hs' hc']
  obtain ⟨hb, -, hsum⟩ := advanceOuter_spec n (fun j => (vals extent)[j.val + 1]!)
    (fun j => (vals stride)[j.val + 1]!)
    { counter := fun j => (vals counter)[j.val + 1]!, offset := offset.val } base hc hnext ho
  have hle : ∑ j : Fin n, (vals counter)[j.val + 1]! * (vals stride)[j.val + 1]! ≤ offset.val := by
    rw [ho]
    exact Nat.le_add_left _ _
  have hmax : (advanceOuter n (fun j => (vals extent)[j.val + 1]!)
      (fun j => (vals stride)[j.val + 1]!)
      { counter := fun j => (vals counter)[j.val + 1]!, offset := offset.val }).offset ≤
      Usize.max := by
    rw [hsum]
    refine le_trans (Nat.add_le_add_left (Finset.sum_le_sum fun j _ => ?_) base) hbound
    exact Nat.mul_le_mul_right _ (by have := hb j; omega)
  obtain ⟨⟨res, c'⟩, hr, v, hres, hlen, hv, hcnt, hpre⟩ := pc_wp_exists
    (pc_carry_spec extent stride hs' n 1 counter offset 1#usize (by simp) (by omega) hc' hle hmax)
  subst hres
  exact ⟨v, c', hr, by omega, hv, hcnt, hpre 0 (by omega)⟩

/-- When every outer counter sits at its last value (or there is no outer axis), all of them
wrap: the counters return to `0` and the offset to `base`. -/
theorem advance_region_outer_all_wrap {n : ℕ} (extent stride counter : Slice Std.Usize)
    (offset : Std.Usize) (base : ℕ) (he : extent.length = n + 1) (hs : stride.length = n + 1)
    (hcl : counter.length = n + 1)
    (hlast : ∀ j : Fin n, (vals counter)[j.val + 1]! + 1 = (vals extent)[j.val + 1]!)
    (ho : offset.val = base + ∑ j : Fin n, (vals counter)[j.val + 1]! * (vals stride)[j.val + 1]!) :
    ∃ next counter', advance_region_outer extent stride counter offset =
        ok (.Ok next, counter') ∧
      next.val = base ∧ counter'.length = n + 1 ∧
      (∀ j : Fin n, (vals counter')[j.val + 1]! = 0) ∧
      (vals counter')[0]! = (vals counter)[0]! := by
  have hs' : stride.length = extent.length := by omega
  have hc' : counter.length = extent.length := by omega
  rw [pc_aro_eq _ _ _ _ hs' hc']
  have hle : ∑ j : Fin n, (vals counter)[j.val + 1]! * (vals stride)[j.val + 1]! ≤ offset.val := by
    rw [ho]
    exact Nat.le_add_left _ _
  have hw := pc_all_wrap n _ (fun j => (vals stride)[j.val + 1]!) _ offset.val hlast hle
  have hmax : (advanceOuter n (fun j => (vals extent)[j.val + 1]!)
      (fun j => (vals stride)[j.val + 1]!)
      { counter := fun j => (vals counter)[j.val + 1]!, offset := offset.val }).offset ≤
      Usize.max := by
    rw [hw]
    have := pc_usize_le offset
    dsimp only
    omega
  obtain ⟨⟨res, c'⟩, hr, v, hres, hlen, hv, hcnt, hpre⟩ := pc_wp_exists
    (pc_carry_spec extent stride hs' n 1 counter offset 1#usize (by simp) (by omega) hc' hle hmax)
  subst hres
  refine ⟨v, c', hr, ?_, by omega, fun j => by rw [hcnt j, hw], hpre 0 (by omega)⟩
  rw [hv, hw]
  dsimp only
  omega

/-! ## The local transpose: `local_transpose_offsets` -/

section PartD

open PencilSpec.Algorithm.ArrayLayout

/-! ### Part D helpers -/

private lemma pd_wp_spec_to_exists {α : Type} {m : Result α} {P : α → Prop} (h : m ⦃ P ⦄) :
    ∃ v, m = ok v ∧ P v := by
  cases hm : m with
  | ret v =>
    rw [hm] at h
    exact ⟨v, rfl, (WP.spec_ok v).1 h⟩
  | vis e k =>
    rw [hm, WP.spec_vis] at h
    exact False.elim h
  | div =>
    rw [hm, WP.spec_div] at h
    exact False.elim h

@[local simp] private lemma pd_vals_length (s : Slice Std.Usize) : (vals s).length = s.length := by
  simp [vals]

private lemma pd_vals_get (s : Slice Std.Usize) (i : ℕ) (hi : i < s.length) :
    (vals s)[i]! = (s.val[i]'hi).val := by
  simp [vals, hi]

private lemma pd_vals_drop (s : Slice Std.Usize) (j : ℕ) (hj : j < s.length) :
    (vals s).drop j = (s.val[j]'hj).val :: (vals s).drop (j + 1) := by
  rw [List.drop_eq_getElem_cons (by simpa using hj)]
  simp [vals]

private lemma pd_vals_set (o : Slice Std.Usize) (j x : Std.Usize) :
    vals (o.set j x) = (vals o).set j.val x.val := by
  simp [vals, List.map_set]

private lemma pd_usize_val_le_max (x : Std.Usize) : x.val ≤ Usize.max := by
  have h : x.val < 2 ^ System.Platform.numBits := x.hBounds
  simp only [Usize.max, Usize.numBits, UScalarTy.Usize_numBits_eq]
  omega

private lemma pd_slice_length_le_max {α : Type} (s : Slice α) : s.length ≤ Usize.max :=
  Slice.length_ineq s

private lemma pd_lift_spec {α : Type} (x : α) : lift x ⦃ y => y = x ⦄ := by
  simp [lift, WP.spec_ok]

private lemma pd_len_ne {s t : Slice Std.Usize} (h : s.length ≠ t.length) :
    (Slice.len s != Slice.len t) = true := by
  simp only [bne_iff_ne, ne_eq]
  exact fun e => h (by simpa using congrArg (·.val) e)

private lemma pd_len_eq {s t : Slice Std.Usize} (h : s.length = t.length) :
    (Slice.len s != Slice.len t) = false := by
  have e : Slice.len s = Slice.len t := UScalar.eq_of_val_eq (by simpa using h)
  simp [e]

private lemma pd_take_set (l : List ℕ) (k x : ℕ) (hk : k < l.length) :
    (l.set k x).take (k + 1) = l.take k ++ [x] := by
  simp [List.take_add_one, hk, List.take_set, List.set_eq_of_length_le]

private lemma pd_take_succ (l : List ℕ) (j : ℕ) (hj : j < l.length) :
    l.take (j + 1) = l.take j ++ [l[j]] := by
  rw [List.take_add_one, List.getElem?_eq_getElem hj]
  rfl

private lemma pd_cmo_append (s c : List ℕ) (d i : ℕ) (h : s.length = c.length) :
    colMajorOffset (s ++ [d]) (c ++ [i]) = colMajorOffset s c + i * s.prod := by
  induction s generalizing c with
  | nil =>
    cases c with
    | nil => simp [colMajorOffset]
    | cons _ _ => simp at h
  | cons d' s ih =>
    cases c with
    | nil => simp at h
    | cons i' c =>
      simp only [List.cons_append, colMajorOffset, List.prod_cons]
      rw [ih c (by simpa using h)]
      ring

private lemma pd_cmo_take_le (s c : List ℕ) (k : ℕ) :
    colMajorOffset (s.take k) (c.take k) ≤ colMajorOffset s c := by
  induction s generalizing c k with
  | nil => cases c <;> cases k <;> simp [colMajorOffset]
  | cons d s ih =>
    cases c with
    | nil => cases k <;> simp [colMajorOffset]
    | cons i c =>
      cases k with
      | zero => simp [colMajorOffset]
      | succ k =>
        simp only [List.take_succ_cons, colMajorOffset]
        exact Nat.add_le_add_left (Nat.mul_le_mul_left d (ih c k)) i

private lemma pd_prod_take_le (l : List ℕ) (h : 0 ∉ l) (k : ℕ) :
    (l.take k).prod ≤ l.prod := by
  rw [← List.prod_take_mul_prod_drop l k]
  have hpos : 0 < (l.drop k).prod :=
    List.prod_pos fun a ha => Nat.pos_of_ne_zero fun h0 => h (h0 ▸ List.mem_of_mem_drop ha)
  exact Nat.le_mul_of_pos_right _ hpos

/-! ### `local_shape_valid` -/

/-- Entry `i` fails one of `local_shape_valid`'s checks. -/
private def pd_bad (S P Q : List ℕ) (i : ℕ) : Prop :=
  S[i]! = 0 ∨ S.length ≤ P[i]! ∨ S.length ≤ Q[i]!

private lemma pd_lsv_spec (S P Q : Slice Std.Usize) (hP : P.length = S.length)
    (hQ : Q.length = S.length) :
    local_shape_valid S P Q ⦃ r => match r with
      | .Ok _ => ∀ i < S.length, ¬ pd_bad (vals S) (vals P) (vals Q) i
      | .Err e => e = .PreparationFailed ∧
          ∃ i < S.length, pd_bad (vals S) (vals P) (vals Q) i ⦄ := by
  unfold local_shape_valid local_shape_valid_loop
  apply loop.spec_decr_nat (measure := fun i : Std.Usize => S.length - i.val)
    (inv := fun i : Std.Usize => i.val ≤ S.length ∧
      ∀ j < i.val, ¬ pd_bad (vals S) (vals P) (vals Q) j)
  · rintro i ⟨hle, hprev⟩
    unfold local_shape_valid_loop.body
    by_cases hlt : i < Slice.len S
    · have hlt' : i.val < S.length := by simpa using hlt
      have hS := pd_vals_get S i.val hlt'
      have hPv := pd_vals_get P i.val (hP ▸ hlt')
      have hQv := pd_vals_get Q i.val (hQ ▸ hlt')
      have hlP : i.val < P.length := hP ▸ hlt'
      have hlQ : i.val < Q.length := hQ ▸ hlt'
      simp only [hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec S i hlt')
      rintro x rfl
      by_cases h0 : S.val[i.val] = 0#usize
      · simp only [h0, ↓reduceIte, WP.spec_ok]
        exact ⟨trivial, i.val, hlt', Or.inl (by rw [hS, h0]; rfl)⟩
      simp only [h0, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec P i (hP ▸ hlt'))
      rintro y rfl
      by_cases hp : P.val[i.val] ≥ Slice.len S
      · simp only [hp, ↓reduceIte, WP.spec_ok]
        exact ⟨trivial, i.val, hlt', Or.inr (Or.inl (by rw [hPv, pd_vals_length]; simpa using hp))⟩
      simp only [hp, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec Q i (hQ ▸ hlt'))
      rintro z rfl
      by_cases hq : Q.val[i.val] ≥ Slice.len S
      · simp only [hq, ↓reduceIte, WP.spec_ok]
        exact ⟨trivial, i.val, hlt', Or.inr (Or.inr (by rw [hQv, pd_vals_length]; simpa using hq))⟩
      simp only [hq, ↓reduceIte]
      have hmax : i.val + (1#usize : Std.Usize).val ≤ Usize.max := by
        have := pd_slice_length_le_max S; simp; omega
      apply WP.spec_bind (Usize.add_spec hmax)
      intro i1 hi1
      have hi1' : i1.val = i.val + 1 := by simpa using hi1
      simp only [WP.spec_ok]
      refine ⟨⟨by omega, fun j hj => ?_⟩, by omega⟩
      rcases Nat.lt_or_ge j i.val with h | h
      · exact hprev j h
      obtain rfl : j = i.val := by omega
      have h0' : (S.val[i.val]).val ≠ 0 := fun e => h0 (UScalar.eq_of_val_eq (by simpa using e))
      have hp' : (P.val[i.val]).val < S.length := by simpa using hp
      have hq' : (Q.val[i.val]).val < S.length := by simpa using hq
      unfold pd_bad
      rw [hS, hPv, hQv, pd_vals_length]
      omega
    · have hge : S.length ≤ i.val := by simpa using hlt
      simp only [hlt, ↓reduceIte, WP.spec_ok]
      exact fun j hj => hprev j (by omega)
  · exact ⟨by simp, fun j hj => absurd hj (Nat.not_lt_zero j)⟩

/-! ### `decode_logical` -/

private lemma pd_decode_spec (S out : Slice Std.Usize) (m : Std.Usize)
    (hlen : out.length = S.length) (hnz : ∀ i < S.length, (vals S)[i]! ≠ 0) :
    decode_logical m S out ⦃ o => o.length = out.length ∧
      vals o = colMajorDecode (vals S) m.val ⦄ := by
  unfold decode_logical decode_logical_loop
  apply loop.spec_decr_nat
    (measure := fun st : Slice Std.Usize × Std.Usize × Std.Usize => S.length - st.2.2.val)
    (inv := fun st : Slice Std.Usize × Std.Usize × Std.Usize =>
      st.1.length = out.length ∧ st.2.2.val ≤ S.length ∧
      (vals st.1).take st.2.2.val ++ colMajorDecode ((vals S).drop st.2.2.val) st.2.1.val =
        colMajorDecode (vals S) m.val)
  · rintro ⟨o, r, k⟩ ⟨hol, hk, hinv⟩
    dsimp only at hol hk hinv ⊢
    unfold decode_logical_loop.body
    by_cases hlt : k < Slice.len S
    · have hlt' : k.val < S.length := by simpa using hlt
      simp only [hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec S k hlt')
      rintro e rfl
      have he : (S.val[k.val]).val ≠ 0 := by rw [← pd_vals_get]; exact hnz _ hlt'
      have he' : (S.val[k.val] != 0#usize) = true := by
        simp only [bne_iff_ne, ne_eq]
        exact fun h => he (by simp [h])
      simp only [he', ↓reduceIte]
      apply WP.spec_bind (Pₘ := fun p : Slice Std.Usize × Std.Usize =>
        p.1.length = o.length ∧ vals p.1 = (vals o).set k.val (r.val % (S.val[k.val]).val) ∧
          p.2.val = r.val / (S.val[k.val]).val)
      · apply WP.spec_bind (Usize.rem_spec r he)
        intro i1 hi1
        apply WP.spec_bind (Slice.update_spec o k i1 (by omega))
        rintro s rfl
        apply WP.spec_bind (Usize.div_spec r he)
        intro r2 hr2
        simp only [WP.spec_ok]
        exact ⟨by simp, by rw [pd_vals_set, hi1], hr2⟩
      rintro ⟨o1, r1⟩ ⟨hl1, hv1, hr1⟩
      dsimp only at hl1 hv1 hr1 ⊢
      have hmax : k.val + (1#usize : Std.Usize).val ≤ Usize.max := by
        have := pd_slice_length_le_max S; simp; omega
      apply WP.spec_bind (Usize.add_spec hmax)
      intro k1 hk1
      have hk1' : k1.val = k.val + 1 := by simpa using hk1
      simp only [WP.spec_ok]
      refine ⟨⟨by omega, by omega, ?_⟩, by omega⟩
      rw [hk1', hv1, pd_take_set _ _ _ (by rw [pd_vals_length]; omega), hr1, List.append_assoc,
        List.singleton_append, ← hinv, pd_vals_drop S k.val hlt']
      rfl
    · have hge : S.length ≤ k.val := by simpa using hlt
      simp only [hlt, ↓reduceIte, WP.spec_ok]
      rw [List.take_of_length_le (by rw [pd_vals_length]; omega),
        List.drop_of_length_le (by rw [pd_vals_length]; omega)] at hinv
      exact ⟨hol, by simpa [colMajorDecode] using hinv⟩
  · simp

/-! ### `permuted_offset` -/

/-- The memory-order index vector that `permuted_offset` reads: entry `p` is `D[P[p]]`. -/
private def pd_pv (D P : List ℕ) : List ℕ := P.map (fun p => D[p]!)

private lemma pd_po_spec (E P G : Slice Std.Usize) (hP : P.length = E.length)
    (hidx : ∀ p < P.length, (vals P)[p]! < G.length) :
    permuted_offset E P G ⦃ r => List.Forall₂ (· < ·) (pd_pv (vals G) (vals P)) (vals E) →
      (vals E).prod ≤ Usize.max →
      ∃ o, r = .Ok o ∧ o.val = colMajorOffset (vals E) (pd_pv (vals G) (vals P)) ⦄ := by
  unfold permuted_offset permuted_offset_loop
  apply loop.spec_decr_nat
    (measure := fun st : Std.Usize × Std.Usize × Std.Usize => P.length - st.2.2.val)
    (inv := fun st : Std.Usize × Std.Usize × Std.Usize => st.2.2.val ≤ P.length ∧
      (List.Forall₂ (· < ·) (pd_pv (vals G) (vals P)) (vals E) → (vals E).prod ≤ Usize.max →
        st.1.val = colMajorOffset ((vals E).take st.2.2.val)
          ((pd_pv (vals G) (vals P)).take st.2.2.val) ∧
        (st.2.2.val < P.length → st.2.1.val = ((vals E).take st.2.2.val).prod)))
  · rintro ⟨o, s, j⟩ ⟨hj, hinv⟩
    dsimp only at hj hinv ⊢
    unfold permuted_offset_loop.body
    have hVl : (pd_pv (vals G) (vals P)).length = P.length := by simp [pd_pv]
    by_cases hlt : j < Slice.len P
    · have hlt' : j.val < P.length := by simpa using hlt
      have hltE : j.val < E.length := hP ▸ hlt'
      have hPj := pd_vals_get P j.val hlt'
      have hG : (P.val[j.val]).val < G.length := hPj ▸ hidx j.val hlt'
      have hVj : (pd_pv (vals G) (vals P))[j.val]'(by omega) = (G.val[(P.val[j.val]).val]).val := by
        have hPj' : (vals P)[j.val]'(by simpa using hlt') = (P.val[j.val]).val := by
          simp [vals]
        simp only [pd_pv, List.getElem_map, hPj', pd_vals_get G _ hG]
      have hEj : (vals E)[j.val]'(by simpa using hltE) = (E.val[j.val]).val := by
        rw [← getElem!_pos, pd_vals_get E _ hltE]
      -- Facts that hold under the success hypotheses.
      have hgood : List.Forall₂ (· < ·) (pd_pv (vals G) (vals P)) (vals E) →
          (vals E).prod ≤ Usize.max →
          (G.val[(P.val[j.val]).val]).val < (E.val[j.val]).val ∧
          colMajorOffset ((vals E).take (j.val + 1)) ((pd_pv (vals G) (vals P)).take (j.val + 1)) =
            o.val + (G.val[(P.val[j.val]).val]).val * s.val ∧
          colMajorOffset ((vals E).take (j.val + 1))
            ((pd_pv (vals G) (vals P)).take (j.val + 1)) ≤ Usize.max ∧
          ((vals E).take (j.val + 1)).prod = ((vals E).take j.val).prod * (E.val[j.val]).val ∧
          ((vals E).take (j.val + 1)).prod ≤ Usize.max := by
        intro hF hpm
        obtain ⟨ho, hs⟩ := hinv hF hpm
        have hlt2 := (List.forall₂_iff_get.1 hF).2 j.val (by omega) (by simpa using hltE)
        simp only [List.get_eq_getElem, hVj, hEj] at hlt2
        have hcmo := colMajorOffset_lt_prod _ _ hF
        have hnz : 0 ∉ vals E := fun h0 => by
          rw [List.prod_eq_zero h0] at hcmo; exact Nat.not_lt_zero _ hcmo
        have hstep : colMajorOffset ((vals E).take (j.val + 1))
            ((pd_pv (vals G) (vals P)).take (j.val + 1)) =
            o.val + (G.val[(P.val[j.val]).val]).val * s.val := by
          rw [pd_take_succ _ _ (by simpa using hltE), pd_take_succ _ _ (by omega),
            pd_cmo_append _ _ _ _
              (by rw [List.length_take, List.length_take, pd_vals_length, hVl, hP]),
            ho, hVj, hs hlt']
        have hprod : ((vals E).take (j.val + 1)).prod =
            ((vals E).take j.val).prod * (E.val[j.val]).val := by
          rw [pd_take_succ _ _ (by simpa using hltE), List.prod_append, List.prod_singleton, hEj]
        have := pd_cmo_take_le (vals E) (pd_pv (vals G) (vals P)) (j.val + 1)
        have := pd_prod_take_le (vals E) hnz (j.val + 1)
        exact ⟨hlt2, hstep, by omega, hprod, by omega⟩
      simp only [hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec P j hlt')
      rintro x rfl
      apply WP.spec_bind (Slice.index_usize_spec G (P.val[j.val]) hG)
      rintro idx rfl
      apply WP.spec_bind (Slice.index_usize_spec E j hltE)
      rintro ext rfl
      by_cases hge : G.val[(P.val[j.val]).val] ≥ E.val[j.val]
      · simp only [hge, ↓reduceIte, WP.spec_ok]
        intro hF hpm
        have := (hgood hF hpm).1
        have : (E.val[j.val]).val ≤ (G.val[(P.val[j.val]).val]).val := by simpa using hge
        omega
      simp only [hge, ↓reduceIte]
      apply WP.spec_bind (pd_lift_spec _)
      rintro m1 rfl
      have hc1 := Usize.checked_mul_bv_spec (G.val[(P.val[j.val]).val]) s
      cases hm1 : Usize.checked_mul (G.val[(P.val[j.val]).val]) s with
      | none =>
        rw [hm1] at hc1
        simp only [WP.spec_ok]
        intro hF hpm
        obtain ⟨_, h2, h3, _⟩ := hgood hF hpm
        omega
      | some v =>
        rw [hm1] at hc1
        obtain ⟨_, hv, _⟩ := hc1
        simp only
        apply WP.spec_bind (pd_lift_spec _)
        rintro m2 rfl
        have hc2 := Usize.checked_add_bv_spec o v
        cases hm2 : Usize.checked_add o v with
        | none =>
          rw [hm2] at hc2
          simp only [WP.spec_ok]
          intro hF hpm
          obtain ⟨_, h2, h3, _⟩ := hgood hF hpm
          omega
        | some w =>
          rw [hm2] at hc2
          obtain ⟨_, hw, _⟩ := hc2
          simp only
          have hmax : j.val + (1#usize : Std.Usize).val ≤ Usize.max := by
            have := pd_slice_length_le_max P; simp; omega
          apply WP.spec_bind (Usize.add_spec hmax)
          intro j1 hj1
          have hj1' : j1.val = j.val + 1 := by simpa using hj1
          by_cases hlt2 : j1 < Slice.len P
          · simp only [hlt2, ↓reduceIte]
            apply WP.spec_bind (pd_lift_spec _)
            rintro m3 rfl
            have hc3 := Usize.checked_mul_bv_spec s (E.val[j.val])
            cases hm3 : Usize.checked_mul s (E.val[j.val]) with
            | none =>
              rw [hm3] at hc3
              simp only [WP.spec_ok]
              intro hF hpm
              obtain ⟨_, _, _, h4, h5⟩ := hgood hF hpm
              rw [h4, ← (hinv hF hpm).2 hlt'] at h5
              omega
            | some z =>
              rw [hm3] at hc3
              obtain ⟨_, hz, _⟩ := hc3
              simp only [WP.spec_ok]
              refine ⟨⟨by omega, fun hF hpm => ?_⟩, by omega⟩
              obtain ⟨_, h2, _, h4, _⟩ := hgood hF hpm
              refine ⟨by rw [hj1', h2, hw, hv], fun _ => ?_⟩
              rw [hj1', h4, hz, (hinv hF hpm).2 hlt']
          · simp only [hlt2, ↓reduceIte, WP.spec_ok]
            have : P.length ≤ j1.val := by simpa using hlt2
            refine ⟨⟨by omega, fun hF hpm => ⟨?_, fun h => by omega⟩⟩, by omega⟩
            obtain ⟨_, h2, _⟩ := hgood hF hpm
            rw [hj1', h2, hw, hv]
    · have hge : P.length ≤ j.val := by simpa using hlt
      simp only [hlt, ↓reduceIte, WP.spec_ok]
      intro hF hpm
      refine ⟨o, rfl, ?_⟩
      rw [(hinv hF hpm).1, List.take_of_length_le (by rw [pd_vals_length]; omega),
        List.take_of_length_le (by omega)]
  · exact ⟨by simp, fun _ _ => ⟨by simp [colMajorOffset], fun _ => by simp⟩⟩

/-! ### The whole kernel -/

/-- The success conditions of `local_transpose_offsets` on slice contents: every entry passes
`local_shape_valid`, both permuted index vectors are in bounds with a representable memory
extent product, and both block offsets fit in `usize`. -/
private def pd_good (lin len : ℕ) (S SP DP ES ED : List ℕ) : Prop :=
  (∀ i < S.length, ¬ pd_bad S SP DP i) ∧
  List.Forall₂ (· < ·) (pd_pv (colMajorDecode S (lin % len)) SP) ES ∧ ES.prod ≤ Usize.max ∧
  List.Forall₂ (· < ·) (pd_pv (colMajorDecode S (lin % len)) DP) ED ∧ ED.prod ≤ Usize.max ∧
  lin / len * len + colMajorOffset ES (pd_pv (colMajorDecode S (lin % len)) SP) ≤ Usize.max ∧
  lin / len * len + colMajorOffset ED (pd_pv (colMajorDecode S (lin % len)) DP) ≤ Usize.max

private lemma pd_main_spec (linear local_len : Std.Usize)
    (S SP DP ES ED scratch : Slice Std.Usize)
    (h1 : SP.length = S.length) (h2 : DP.length = S.length) (h3 : ES.length = S.length)
    (h4 : ED.length = S.length) (h5 : scratch.length = S.length) (hL : local_len.val ≠ 0) :
    local_transpose_offsets linear local_len S SP DP ES ED scratch ⦃ r =>
      r.2.length = scratch.length ∧
      ((∃ i < S.length, pd_bad (vals S) (vals SP) (vals DP) i) →
        r = (.Err .PreparationFailed, scratch)) ∧
      (pd_good linear.val local_len.val (vals S) (vals SP) (vals DP) (vals ES) (vals ED) →
        ∃ s d, r.1 = .Ok (s, d) ∧
          vals r.2 = colMajorDecode (vals S) (linear.val % local_len.val) ∧
          s.val = linear.val / local_len.val * local_len.val + colMajorOffset (vals ES)
            (pd_pv (colMajorDecode (vals S) (linear.val % local_len.val)) (vals SP)) ∧
          d.val = linear.val / local_len.val * local_len.val + colMajorOffset (vals ED)
            (pd_pv (colMajorDecode (vals S) (linear.val % local_len.val)) (vals DP))) ⦄ := by
  have hL' : local_len ≠ 0#usize := fun h => hL (by simp [h])
  unfold local_transpose_offsets
  simp only [pd_len_eq h1, pd_len_eq h2, pd_len_eq h3, pd_len_eq h4, pd_len_eq h5, hL',
    Bool.false_eq_true, ↓reduceIte]
  apply WP.spec_bind (pd_lsv_spec S SP DP h1 h2)
  intro r0 hr0
  cases r0 with
  | Err e =>
    obtain ⟨rfl, i, hi, hbad⟩ := hr0
    apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Err.spec _)
    rintro cf rfl
    apply WP.spec_bind
      (core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual_Err.spec
        _ (core.convert.FromSame TransposeKernelError) _ _ rfl)
    rintro r1 rfl
    simp only [WP.spec_ok]
    exact ⟨trivial, fun _ => rfl, fun hG => absurd hbad (hG.1 i (by rw [pd_vals_length]; exact hi))⟩
  | Ok u =>
    have hnb : ¬ ∃ i < S.length, pd_bad (vals S) (vals SP) (vals DP) i :=
      fun ⟨i, hi, hb⟩ => hr0 i hi hb
    have hnz : ∀ i < S.length, (vals S)[i]! ≠ 0 := fun i hi h => hr0 i hi (Or.inl h)
    apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Ok.spec u)
    rintro cf rfl
    apply WP.spec_bind (Usize.rem_spec linear hL)
    intro i5 hi5
    apply WP.spec_bind (pd_decode_spec S scratch i5 h5 hnz)
    rintro sc ⟨hlsc, hvsc⟩
    rw [hi5] at hvsc
    have hsp : ∀ p < SP.length, (vals SP)[p]! < sc.length := fun p hp => by
      have := hr0 p (by omega)
      unfold pd_bad at this
      rw [pd_vals_length] at this
      omega
    have hdp : ∀ p < DP.length, (vals DP)[p]! < sc.length := fun p hp => by
      have := hr0 p (by omega)
      unfold pd_bad at this
      rw [pd_vals_length] at this
      omega
    apply WP.spec_bind (pd_po_spec ES SP sc (by omega) hsp)
    intro r1 hr1
    rw [hvsc] at hr1
    cases r1 with
    | Err e =>
      apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Err.spec _)
      rintro cf rfl
      apply WP.spec_bind
        (core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual_Err.spec
          _ (core.convert.FromSame TransposeKernelError) _ _ rfl)
      rintro r rfl
      simp only [WP.spec_ok]
      refine ⟨hlsc, fun h => absurd h hnb, fun hG => ?_⟩
      obtain ⟨o, ho, -⟩ := hr1 hG.2.1 hG.2.2.1
      cases ho
    | Ok v =>
      apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Ok.spec v)
      rintro cf rfl
      apply WP.spec_bind (pd_po_spec ED DP sc (by omega) hdp)
      intro r2 hr2
      rw [hvsc] at hr2
      cases r2 with
      | Err e =>
        apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Err.spec _)
        rintro cf rfl
        apply WP.spec_bind
          (core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual_Err.spec
            _ (core.convert.FromSame TransposeKernelError) _ _ rfl)
        rintro r rfl
        simp only [WP.spec_ok]
        refine ⟨hlsc, fun h => absurd h hnb, fun hG => ?_⟩
        obtain ⟨o, ho, -⟩ := hr2 hG.2.2.2.1 hG.2.2.2.2.1
        cases ho
      | Ok w =>
        apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Ok.spec w)
        rintro cf rfl
        apply WP.spec_bind (Usize.div_spec linear hL)
        intro q hq
        apply WP.spec_bind (pd_lift_spec _)
        rintro m1 rfl
        have hqL : q.val * local_len.val ≤ linear.val := by
          rw [hq]; exact Nat.div_mul_le_self _ _
        have hc := Usize.checked_mul_bv_spec q local_len
        cases hm : Usize.checked_mul q local_len with
        | none =>
          rw [hm] at hc
          have := pd_usize_val_le_max linear
          omega
        | some b =>
          rw [hm] at hc
          obtain ⟨_, hb, _⟩ := hc
          simp only
          apply WP.spec_bind (pd_lift_spec _)
          rintro m2 rfl
          have hc1 := Usize.checked_add_bv_spec b v
          cases hm1 : Usize.checked_add b v with
          | none =>
            rw [hm1] at hc1
            simp only [WP.spec_ok]
            refine ⟨hlsc, fun h => absurd h hnb, fun hG => ?_⟩
            obtain ⟨o, ho, hov⟩ := hr1 hG.2.1 hG.2.2.1
            cases ho
            have := hG.2.2.2.2.2.1
            rw [hb, hq, hov] at hc1
            omega
          | some s1 =>
            rw [hm1] at hc1
            obtain ⟨_, hs1, _⟩ := hc1
            simp only
            apply WP.spec_bind (pd_lift_spec _)
            rintro m3 rfl
            have hc2 := Usize.checked_add_bv_spec b w
            cases hm2 : Usize.checked_add b w with
            | none =>
              rw [hm2] at hc2
              simp only [WP.spec_ok]
              refine ⟨hlsc, fun h => absurd h hnb, fun hG => ?_⟩
              obtain ⟨o, ho, hov⟩ := hr2 hG.2.2.2.1 hG.2.2.2.2.1
              cases ho
              have := hG.2.2.2.2.2.2
              rw [hb, hq, hov] at hc2
              omega
            | some d1 =>
              rw [hm2] at hc2
              obtain ⟨_, hd1, _⟩ := hc2
              simp only [WP.spec_ok]
              refine ⟨hlsc, fun h => absurd h hnb, fun hG => ⟨s1, d1, rfl, hvsc, ?_, ?_⟩⟩
              · obtain ⟨o, ho, hov⟩ := hr1 hG.2.1 hG.2.2.1
                cases ho
                rw [hs1, hb, hq, hov]
              · obtain ⟨o, ho, hov⟩ := hr2 hG.2.2.2.1 hG.2.2.2.2.1
                cases ho
                rw [hd1, hb, hq, hov]

/-! ### Bridge to `Algorithm.Transpose` -/

private lemma pd_decode_ofFn (n : ℕ) (d : Fin n → ℕ) (m : ℕ) :
    colMajorDecode (List.ofFn d) m = List.ofFn (finColDecode n d m) := by
  induction n generalizing m with
  | zero => simp [colMajorDecode]
  | succ n ih => simp [List.ofFn_succ, colMajorDecode, finColDecode, ih]

private lemma pd_cmo_ofFn (n : ℕ) (d v : Fin n → ℕ) :
    colMajorOffset (List.ofFn d) (List.ofFn v) = finColOff n d v := by
  induction n with
  | zero => simp [colMajorOffset, finColOff]
  | succ n ih => simp [List.ofFn_succ, colMajorOffset, finColOff, ih]

private lemma pd_forall₂_ofFn (n : ℕ) (v d : Fin n → ℕ) (h : ∀ i, v i < d i) :
    List.Forall₂ (· < ·) (List.ofFn v) (List.ofFn d) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.ofFn_succ, List.ofFn_succ, List.forall₂_cons]
    exact ⟨h 0, ih _ _ (fun i => h i.succ)⟩

private lemma pd_pv_ofFn {N : ℕ} (f : Fin N → ℕ) (σ : Equiv.Perm (Fin N)) :
    pd_pv (List.ofFn f) (permVals σ) = List.ofFn (fun p => f (σ p)) := by
  unfold pd_pv permVals
  rw [List.map_ofFn]
  congr 1
  funext p
  simp only [Function.comp_apply, List.getElem!_ofFn _ _ (σ p).isLt, Fin.eta]

private lemma pd_off {N : ℕ} (L : Layout N) (v : Fin N → ℕ) :
    L.off (fun a => L.lo a + v a) = finColOff N L.memExt (fun p => v (L.perm p)) := by
  rw [Layout.off_eq_finColMajor_mem, ← finColOff_eq_finColMajor]
  congr 1
  funext p
  simp [Layout.memIdx]

theorem local_transpose_offsets_length_mismatch (linear local_len : Std.Usize)
    (logical_shape source_perm dest_perm source_shape_memory dest_shape_memory
      scratch : Slice Std.Usize)
    (h : ¬(source_perm.length = logical_shape.length ∧ dest_perm.length = logical_shape.length ∧
      source_shape_memory.length = logical_shape.length ∧
      dest_shape_memory.length = logical_shape.length ∧ scratch.length = logical_shape.length)) :
    local_transpose_offsets linear local_len logical_shape source_perm dest_perm
      source_shape_memory dest_shape_memory scratch = ok (.Err .LengthMismatch, scratch) := by
  unfold local_transpose_offsets
  by_cases h1 : source_perm.length = logical_shape.length
  · by_cases h2 : dest_perm.length = logical_shape.length
    · by_cases h3 : source_shape_memory.length = logical_shape.length
      · by_cases h4 : dest_shape_memory.length = logical_shape.length
        · have h5 : scratch.length ≠ logical_shape.length := fun h5 => h ⟨h1, h2, h3, h4, h5⟩
          simp [pd_len_eq h1, pd_len_eq h2, pd_len_eq h3, pd_len_eq h4, pd_len_ne h5]
        · simp [pd_len_eq h1, pd_len_eq h2, pd_len_eq h3, pd_len_ne h4]
      · simp [pd_len_eq h1, pd_len_eq h2, pd_len_ne h3]
    · simp [pd_len_eq h1, pd_len_ne h2]
  · simp [pd_len_ne h1]

/-- A zero local length, a zero logical extent or a permutation entry out of range fails
before `scratch` is written. -/
theorem local_transpose_offsets_invalid (linear local_len : Std.Usize)
    (logical_shape source_perm dest_perm source_shape_memory dest_shape_memory
      scratch : Slice Std.Usize)
    (h1 : source_perm.length = logical_shape.length) (h2 : dest_perm.length = logical_shape.length)
    (h3 : source_shape_memory.length = logical_shape.length)
    (h4 : dest_shape_memory.length = logical_shape.length)
    (h5 : scratch.length = logical_shape.length)
    (h : local_len.val = 0 ∨ ∃ i < logical_shape.length, (vals logical_shape)[i]! = 0 ∨
      logical_shape.length ≤ (vals source_perm)[i]! ∨ logical_shape.length ≤ (vals dest_perm)[i]!) :
    local_transpose_offsets linear local_len logical_shape source_perm dest_perm
      source_shape_memory dest_shape_memory scratch = ok (.Err .PreparationFailed, scratch) := by
  by_cases hL : local_len.val = 0
  · have hL' : local_len = 0#usize := UScalar.eq_of_val_eq (by simpa using hL)
    simp [local_transpose_offsets, pd_len_eq h1, pd_len_eq h2, pd_len_eq h3, pd_len_eq h4,
      pd_len_eq h5, hL']
  have hbad : ∃ i < logical_shape.length,
      pd_bad (vals logical_shape) (vals source_perm) (vals dest_perm) i := by
    rcases h with h | ⟨i, hi, hb⟩
    · exact absurd h hL
    · exact ⟨i, hi, by unfold pd_bad; rw [pd_vals_length]; exact hb⟩
  obtain ⟨r, hr, -, hp, -⟩ :=
    pd_wp_spec_to_exists (pd_main_spec linear local_len _ _ _ _ _ _ h1 h2 h3 h4 h5 hL)
  rw [hr, hp hbad]

/-- Panic freedom on every input; `scratch` keeps its length. -/
theorem local_transpose_offsets_total (linear local_len : Std.Usize)
    (logical_shape source_perm dest_perm source_shape_memory dest_shape_memory
      scratch : Slice Std.Usize) :
    ∃ res scratch', local_transpose_offsets linear local_len logical_shape source_perm dest_perm
        source_shape_memory dest_shape_memory scratch = ok (res, scratch') ∧
      scratch'.length = scratch.length := by
  by_cases hl : source_perm.length = logical_shape.length ∧
      dest_perm.length = logical_shape.length ∧
      source_shape_memory.length = logical_shape.length ∧
      dest_shape_memory.length = logical_shape.length ∧ scratch.length = logical_shape.length
  · obtain ⟨h1, h2, h3, h4, h5⟩ := hl
    by_cases hL : local_len.val = 0
    · exact ⟨_, _, local_transpose_offsets_invalid linear local_len _ _ _ _ _ _ h1 h2 h3 h4 h5
        (Or.inl hL), rfl⟩
    obtain ⟨⟨res, sc⟩, hr, hlen, -⟩ :=
      pd_wp_spec_to_exists (pd_main_spec linear local_len _ _ _ _ _ _ h1 h2 h3 h4 h5 hL)
    exact ⟨res, sc, hr, hlen⟩
  · exact ⟨_, _, local_transpose_offsets_length_mismatch linear local_len _ _ _ _ _ _ hl, rfl⟩

/-- **The local transpose offsets.** Under the plan invariants of two layouts over the same box,
element `linear` decodes to the local coordinate `coord` and maps to that coordinate's storage
offset in each layout, inside extra block `linear / local_len`. -/
theorem local_transpose_offsets_refines_spec {N : ℕ} (linear local_len : Std.Usize)
    (logical_shape source_perm dest_perm source_shape_memory dest_shape_memory
      scratch : Slice Std.Usize) (Ls Ld : Layout N) (extra : ℕ) (hbox : SameBox Ls Ld)
    (hshape : vals logical_shape = List.ofFn Ls.ext) (hlen : local_len.val = Ls.localLen)
    (hpos : 0 < Ls.localLen) (hlin : linear.val < Ls.localLen * extra)
    (hmax : Ls.localLen * extra ≤ Usize.max)
    (hsp : vals source_perm = permVals Ls.perm) (hdp : vals dest_perm = permVals Ld.perm)
    (hsm : vals source_shape_memory = List.ofFn Ls.memExt)
    (hdm : vals dest_shape_memory = List.ofFn Ld.memExt) (hscratch : scratch.length = N) :
    ∃ s d scratch', local_transpose_offsets linear local_len logical_shape source_perm dest_perm
        source_shape_memory dest_shape_memory scratch = ok (.Ok (s, d), scratch') ∧
      vals scratch' = List.ofFn (decodeCoord Ls (linear.val % Ls.localLen)) ∧
      s.val = linear.val / Ls.localLen * Ls.localLen +
        Ls.off (fun a => Ls.lo a + decodeCoord Ls (linear.val % Ls.localLen) a) ∧
      d.val = linear.val / Ls.localLen * Ls.localLen +
        Ld.off (fun a => Ld.lo a + decodeCoord Ls (linear.val % Ls.localLen) a) := by
  have hlenOf (s : Slice Std.Usize) (l : List ℕ) (h : vals s = l) : s.length = l.length := by
    rw [← pd_vals_length, h]
  have hN : logical_shape.length = N := by rw [hlenOf _ _ hshape, List.length_ofFn]
  have h1 : source_perm.length = logical_shape.length := by
    rw [hlenOf _ _ hsp, hN, permVals, List.length_ofFn]
  have h2 : dest_perm.length = logical_shape.length := by
    rw [hlenOf _ _ hdp, hN, permVals, List.length_ofFn]
  have h3 : source_shape_memory.length = logical_shape.length := by
    rw [hlenOf _ _ hsm, hN, List.length_ofFn]
  have h4 : dest_shape_memory.length = logical_shape.length := by
    rw [hlenOf _ _ hdm, hN, List.length_ofFn]
  have h5 : scratch.length = logical_shape.length := by rw [hscratch, hN]
  have hL : local_len.val ≠ 0 := by omega
  have hext : ∀ a, 0 < Ls.ext a := Layout.ext_pos Ls hpos
  have hdl : ∀ a, decodeCoord Ls (linear.val % Ls.localLen) a < Ls.ext a :=
    finColDecode_lt N Ls.ext hext _ (Nat.mod_lt _ hpos)
  have hdec : colMajorDecode (vals logical_shape) (linear.val % local_len.val) =
      List.ofFn (decodeCoord Ls (linear.val % Ls.localLen)) := by
    rw [hshape, hlen, pd_decode_ofFn]
    rfl
  have hVS : pd_pv (List.ofFn (decodeCoord Ls (linear.val % Ls.localLen))) (vals source_perm) =
      List.ofFn (fun p => decodeCoord Ls (linear.val % Ls.localLen) (Ls.perm p)) := by
    rw [hsp, pd_pv_ofFn]
  have hVD : pd_pv (List.ofFn (decodeCoord Ls (linear.val % Ls.localLen))) (vals dest_perm) =
      List.ofFn (fun p => decodeCoord Ls (linear.val % Ls.localLen) (Ld.perm p)) := by
    rw [hdp, pd_pv_ofFn]
  have hbS : ∀ p, decodeCoord Ls (linear.val % Ls.localLen) (Ls.perm p) < Ls.memExt p :=
    fun p => hdl _
  have hbD : ∀ p, decodeCoord Ls (linear.val % Ls.localLen) (Ld.perm p) < Ld.memExt p :=
    fun p => by rw [Layout.memExt, ← hbox.ext_eq]; exact hdl _
  have hcS : colMajorOffset (vals source_shape_memory)
      (List.ofFn fun p => decodeCoord Ls (linear.val % Ls.localLen) (Ls.perm p)) =
      Ls.off (fun a => Ls.lo a + decodeCoord Ls (linear.val % Ls.localLen) a) := by
    rw [hsm, pd_cmo_ofFn, pd_off]
  have hcD : colMajorOffset (vals dest_shape_memory)
      (List.ofFn fun p => decodeCoord Ls (linear.val % Ls.localLen) (Ld.perm p)) =
      Ld.off (fun a => Ld.lo a + decodeCoord Ls (linear.val % Ls.localLen) a) := by
    rw [hdm, pd_cmo_ofFn, pd_off]
  have hpS : (vals source_shape_memory).prod = Ls.localLen := by
    rw [hsm, List.prod_ofFn, ← Layout.localLen_eq_memProd]
  have hpD : (vals dest_shape_memory).prod = Ls.localLen := by
    rw [hdm, List.prod_ofFn, ← Layout.localLen_eq_memProd, ← hbox.localLen_eq]
  have hFS : List.Forall₂ (· < ·)
      (List.ofFn fun p => decodeCoord Ls (linear.val % Ls.localLen) (Ls.perm p))
      (vals source_shape_memory) := by
    rw [hsm]; exact pd_forall₂_ofFn _ _ _ hbS
  have hFD : List.Forall₂ (· < ·)
      (List.ofFn fun p => decodeCoord Ls (linear.val % Ls.localLen) (Ld.perm p))
      (vals dest_shape_memory) := by
    rw [hdm]; exact pd_forall₂_ofFn _ _ _ hbD
  have hltS := colMajorOffset_lt_prod _ _ hFS
  have hltD := colMajorOffset_lt_prod _ _ hFD
  rw [hcS, hpS] at hltS
  rw [hcD, hpD] at hltD
  have hextra : linear.val / Ls.localLen + 1 ≤ extra :=
    (Nat.div_lt_iff_lt_mul hpos).2 (by rwa [Nat.mul_comm])
  have hblk : linear.val / Ls.localLen * Ls.localLen + Ls.localLen ≤ Usize.max := by
    have := Nat.mul_le_mul_right Ls.localLen hextra
    rw [Nat.add_one_mul, Nat.mul_comm extra] at this
    omega
  have hgood : pd_good linear.val local_len.val (vals logical_shape) (vals source_perm)
      (vals dest_perm) (vals source_shape_memory) (vals dest_shape_memory) := by
    unfold pd_good
    rw [hdec, hVS, hVD, hcS, hcD, hpS, hpD, hlen]
    refine ⟨fun i hi => ?_, hFS, by omega, hFD, by omega, by omega, by omega⟩
    · rw [hshape, List.length_ofFn] at hi
      unfold pd_bad
      rw [hshape, hsp, hdp, List.length_ofFn, permVals, permVals, List.getElem!_ofFn _ _ hi,
        List.getElem!_ofFn _ _ hi, List.getElem!_ofFn _ _ hi]
      have := hext ⟨i, hi⟩
      have := (Ls.perm ⟨i, hi⟩).isLt
      have := (Ld.perm ⟨i, hi⟩).isLt
      omega
  obtain ⟨⟨res, sc⟩, hr, -, -, hp⟩ :=
    pd_wp_spec_to_exists (pd_main_spec linear local_len _ _ _ _ _ _ h1 h2 h3 h4 h5 hL)
  obtain ⟨s, d, hres, hvsc, hs, hd⟩ := hp hgood
  dsimp only at hres hvsc
  subst hres
  refine ⟨s, d, sc, hr, ?_, ?_, ?_⟩
  · rw [hvsc, hdec]
  · rw [hs, hdec, hVS, hcS, hlen]
  · rw [hd, hdec, hVD, hcD, hlen]

/-- The same result as `Algorithm.Transpose.localIndex`, the modeled `logical_offsets`. -/
theorem local_transpose_offsets_localIndex {N : ℕ} (linear local_len : Std.Usize)
    (logical_shape source_perm dest_perm source_shape_memory dest_shape_memory
      scratch : Slice Std.Usize) (Ls Ld : Layout N) (extra : ℕ) (hbox : SameBox Ls Ld)
    (hshape : vals logical_shape = List.ofFn Ls.ext) (hlen : local_len.val = Ls.localLen)
    (hpos : 0 < Ls.localLen) (hlin : linear.val < Ls.localLen * extra)
    (hmax : Ls.localLen * extra ≤ Usize.max)
    (hsp : vals source_perm = permVals Ls.perm) (hdp : vals dest_perm = permVals Ld.perm)
    (hsm : vals source_shape_memory = List.ofFn Ls.memExt)
    (hdm : vals dest_shape_memory = List.ofFn Ld.memExt) (hscratch : scratch.length = N) :
    ∃ s d scratch', local_transpose_offsets linear local_len logical_shape source_perm dest_perm
        source_shape_memory dest_shape_memory scratch = ok (.Ok (s, d), scratch') ∧
      s.val = localIndex Ls Ls extra linear.val ∧ d.val = localIndex Ls Ld extra linear.val := by
  obtain ⟨s, d, sc, hr, -, hs, hd⟩ := local_transpose_offsets_refines_spec linear local_len
    logical_shape source_perm dest_perm source_shape_memory dest_shape_memory scratch Ls Ld extra
    hbox hshape hlen hpos hlin hmax hsp hdp hsm hdm hscratch
  refine ⟨s, d, sc, hr, ?_, ?_⟩
  · rw [hs, pd_off, finColOff_eq_finColMajor]
    rfl
  · rw [hd, pd_off, finColOff_eq_finColMajor, localIndex, ← hbox.localLen_eq]

end PartD

/-! ## Helpers -/

private lemma pe_wp_exists {α : Type} {m : Result α} {P : α → Prop} (h : m ⦃ P ⦄) :
    ∃ v, m = ok v ∧ P v := by
  cases hm : m with
  | ret v =>
    rw [hm] at h
    exact ⟨v, rfl, (WP.spec_ok v).1 h⟩
  | vis e k =>
    rw [hm, WP.spec_vis] at h
    exact False.elim h
  | div =>
    rw [hm, WP.spec_div] at h
    exact False.elim h

private lemma pe_lift_spec {α : Type} (x : α) : lift x ⦃ y => y = x ⦄ := by
  simp [lift, WP.spec_ok]

private lemma pe_usize_le (x : Std.Usize) : x.val ≤ Usize.max := by
  have h : x.val < 2 ^ System.Platform.numBits := x.hBounds
  simp only [Usize.max, Usize.numBits, UScalarTy.Usize_numBits_eq]
  omega

private lemma pe_len_eq {α β : Type} (a : Slice α) (b : Slice β) :
    Slice.len a = Slice.len b ↔ a.length = b.length :=
  ⟨fun h => by simpa using congrArg UScalar.val h, fun h => UScalar.eq_of_val_eq (by simpa using h)⟩

private lemma pe_starts_get (s : Slice AxisRange) (a : ℕ) (h : a < s.length) :
    (starts s)[a]! = (s.val[a]'h).start.val := by
  simp [starts, h]

private lemma pe_ends_get (s : Slice AxisRange) (a : ℕ) (h : a < s.length) :
    (ends s)[a]! = (s.val[a]'h).«end».val := by
  simp [ends, h]

private lemma pe_add_one {α : Type} (j : Std.Usize) (s : Slice α) (h : j.val < s.length) :
    j + 1#usize ⦃ j1 => j1.val = j.val + 1 ⦄ := by
  have hmax : j.val + (1#usize : Std.Usize).val ≤ Usize.max := by
    have : s.length ≤ Usize.max := Slice.length_ineq s
    simp; omega
  exact WP.spec_mono (Usize.add_spec hmax) (fun _ h1 => by simpa using h1)

private lemma pe_sub_cases {β : Type} (x y : Std.Usize) (k : Option Std.Usize → Result β)
    (P : β → Prop) (hn : x.val < y.val → k none ⦃ P ⦄)
    (hs : ∀ z : Std.Usize, z.val = x.val - y.val → y.val ≤ x.val → k (some z) ⦃ P ⦄) :
    Std.bind (lift (Usize.checked_sub x y)) k ⦃ P ⦄ := by
  have hc := Usize.checked_sub_bv_spec x y
  apply WP.spec_bind (pe_lift_spec _)
  rintro o rfl
  cases ho : Usize.checked_sub x y with
  | none => rw [ho] at hc; exact hn hc
  | some z => rw [ho] at hc; exact hs z hc.2.1 hc.1

private lemma pe_mul_cases {β : Type} (x y : Std.Usize) (k : Option Std.Usize → Result β)
    (P : β → Prop) (hn : Usize.max < x.val * y.val → k none ⦃ P ⦄)
    (hs : ∀ z : Std.Usize, z.val = x.val * y.val → k (some z) ⦃ P ⦄) :
    Std.bind (lift (Usize.checked_mul x y)) k ⦃ P ⦄ := by
  have hc := Usize.checked_mul_bv_spec x y
  apply WP.spec_bind (pe_lift_spec _)
  rintro o rfl
  cases ho : Usize.checked_mul x y with
  | none => rw [ho] at hc; exact hn hc
  | some z => rw [ho] at hc; exact hs z hc.2.1

private lemma pe_add_cases {β : Type} (x y : Std.Usize) (k : Option Std.Usize → Result β)
    (P : β → Prop) (hn : Usize.max < x.val + y.val → k none ⦃ P ⦄)
    (hs : ∀ z : Std.Usize, z.val = x.val + y.val → k (some z) ⦃ P ⦄) :
    Std.bind (lift (Usize.checked_add x y)) k ⦃ P ⦄ := by
  have hc := Usize.checked_add_bv_spec x y
  apply WP.spec_bind (pe_lift_spec _)
  rintro o rfl
  cases ho : Usize.checked_add x y with
  | none => rw [ho] at hc; exact hn hc
  | some z => rw [ho] at hc; exact hs z hc.2.1

private lemma pe_prod_take_le (l : List ℕ) (h : 0 ∉ l) (k : ℕ) : (l.take k).prod ≤ l.prod := by
  rw [← List.prod_take_mul_prod_drop l k]
  have hpos : 0 < (l.drop k).prod :=
    List.prod_pos fun a ha => Nat.pos_of_ne_zero fun h0 => h (h0 ▸ List.mem_of_mem_drop ha)
  exact Nat.le_mul_of_pos_right _ hpos

/-! ## `region_has_zero` -/

private lemma pe_has_zero_spec (region : Slice AxisRange) :
    region_has_zero region ⦃ res =>
      (∀ e, res = .Err e → e = .PreparationFailed) ∧
      ((∀ a < region.length, (starts region)[a]! ≤ (ends region)[a]!) →
        res = .Ok (decide (∃ a < region.length, (ends region)[a]! = (starts region)[a]!))) ⦄ := by
  unfold region_has_zero region_has_zero_loop
  apply loop.spec_decr_nat (measure := fun st : Bool × Std.Usize => region.length - st.2.val)
    (inv := fun st : Bool × Std.Usize =>
      st.1 = decide (∃ a < st.2.val, a < region.length ∧ (ends region)[a]! = (starts region)[a]!))
  · rintro ⟨hz, j⟩ hinv
    dsimp only at hinv
    unfold region_has_zero_loop.body
    by_cases hlt : j < Slice.len region
    · have hlt' : j.val < region.length := by simpa using hlt
      simp only [hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec region j hlt')
      rintro x rfl
      have hs := pe_starts_get region j.val hlt'
      have he := pe_ends_get region j.val hlt'
      by_cases hinv' : region.val[j.val].end < region.val[j.val].start
      · simp only [hinv', ↓reduceIte, WP.spec_ok]
        refine ⟨fun e he => (by cases he; rfl), fun hall => ?_⟩
        have := hall j.val hlt'
        have : region.val[j.val].end.val < region.val[j.val].start.val := by simpa using hinv'
        omega
      · simp only [hinv', ↓reduceIte]
        have hz' : (ends region)[j.val]! = (starts region)[j.val]! ↔
            region.val[j.val].end = region.val[j.val].start := by
          rw [he, hs]; exact ⟨UScalar.eq_of_val_eq, fun h => h ▸ rfl⟩
        apply WP.spec_bind (Pₘ := fun b => b = (hz || decide (region.val[j.val].end =
          region.val[j.val].start)))
        · split_ifs with h <;> simp [h, WP.spec_ok]
        rintro b rfl
        apply WP.spec_bind (pe_add_one j region hlt')
        intro j1 hj1
        simp only [WP.spec_ok]
        refine ⟨?_, by omega⟩
        rw [hinv, hj1]
        by_cases h : region.val[j.val].end = region.val[j.val].start
        · simp only [h, decide_true, Bool.or_true, true_eq_decide_iff]
          exact ⟨j.val, by omega, hlt', hz'.2 h⟩
        · replace h := mt hz'.1 h
          simp only [mt hz'.2 h, decide_false, Bool.or_false, decide_eq_decide]
          constructor
          · rintro ⟨a, ha, h1, h2⟩; exact ⟨a, by omega, h1, h2⟩
          · rintro ⟨a, ha, h1, h2⟩
            refine ⟨a, ?_, h1, h2⟩
            rcases Nat.lt_succ_iff_lt_or_eq.1 ha with ha | ha
            · exact ha
            · exact absurd (ha ▸ h2) h
    · have hge : region.length ≤ j.val := by simpa using hlt
      simp only [hlt, ↓reduceIte, WP.spec_ok]
      refine ⟨fun _ he => (nomatch he), fun _ => ?_⟩
      rw [hinv]
      congr 1
      refine decide_eq_decide.2 ?_
      exact ⟨fun ⟨a, _, h1, h2⟩ => ⟨a, h1, h2⟩, fun ⟨a, h1, h2⟩ => ⟨a, by omega, h1, h2⟩⟩
  · simp

/-! ## `region_product` and `region_spatial_len` -/

/-- The extents `end - start` of a region slice. -/
private def pe_exts (s : Slice AxisRange) : List ℕ := s.val.map (fun x => x.«end».val - x.start.val)

private lemma pe_exts_no_zero (region : Slice AxisRange)
    (hall : ∀ a < region.length, (starts region)[a]! < (ends region)[a]!) :
    0 ∉ pe_exts region := by
  intro h
  obtain ⟨i, hi, he⟩ := List.mem_iff_getElem.1 h
  simp only [pe_exts, List.length_map, List.getElem_map] at hi he
  have := hall i hi
  rw [pe_starts_get _ _ hi, pe_ends_get _ _ hi] at this
  omega

private lemma pe_product_spec (region : Slice AxisRange) :
    region_product region ⦃ res =>
      match res with
      | .Ok v => v.val = (pe_exts region).prod
      | .Err e => e = .PreparationFailed ∧
          ((∀ a < region.length, (starts region)[a]! < (ends region)[a]!) →
            Usize.max < (pe_exts region).prod) ⦄ := by
  unfold region_product region_product_loop
  apply loop.spec_decr_nat
    (measure := fun st : Std.Usize × Std.Usize => region.length - st.2.val)
    (inv := fun st : Std.Usize × Std.Usize => st.1.val = ((pe_exts region).take st.2.val).prod)
  · rintro ⟨q, j⟩ hq
    dsimp only at hq
    unfold region_product_loop.body
    by_cases hlt : j < Slice.len region
    · have hlt' : j.val < region.length := by simpa using hlt
      have hlt2 : j.val < (pe_exts region).length := by simpa [pe_exts] using hlt'
      simp only [hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec region j hlt')
      rintro x rfl
      apply pe_sub_cases
      · intro hc
        refine (WP.spec_ok _).2 ⟨rfl, fun hall => ?_⟩
        have := hall j.val hlt'
        rw [pe_starts_get _ _ hlt', pe_ends_get _ _ hlt'] at this
        omega
      intro d hd _
      have htake : ((pe_exts region).take (j.val + 1)).prod = q.val * d.val := by
        rw [List.prod_take_succ _ _ hlt2, hq, hd]
        simp [pe_exts]
      apply pe_mul_cases
      · intro hm
        refine (WP.spec_ok _).2 ⟨rfl, fun hall => ?_⟩
        have := pe_prod_take_le _ (pe_exts_no_zero region hall) (j.val + 1)
        omega
      intro z hz
      apply WP.spec_bind (pe_add_one j region hlt')
      intro j1 hj1
      simp only [WP.spec_ok]
      refine ⟨?_, by omega⟩
      rw [hj1, htake, hz]
    · have hge : region.length ≤ j.val := by simpa using hlt
      simp only [hlt, ↓reduceIte, WP.spec_ok]
      rw [hq, List.take_of_length_le (by simpa [pe_exts] using hge)]
  · simp

private lemma pe_spatial_spec (region : Slice AxisRange) :
    region_spatial_len region ⦃ res =>
      (∀ e, res = .Err e → e = .PreparationFailed) ∧
      ((∀ a < region.length, (starts region)[a]! ≤ (ends region)[a]!) →
        (∃ a < region.length, (ends region)[a]! = (starts region)[a]!) → res = .Ok 0#usize) ∧
      ((∀ a < region.length, (starts region)[a]! < (ends region)[a]!) →
        match res with
        | .Ok v => v.val = (pe_exts region).prod
        | .Err _ => Usize.max < (pe_exts region).prod) ⦄ := by
  unfold region_spatial_len
  apply WP.spec_bind (pe_has_zero_spec region)
  rintro res ⟨hr1, hr2⟩
  have hnz (hall : ∀ a < region.length, (starts region)[a]! < (ends region)[a]!) :
      res = .Ok false := by
    rw [hr2 (fun a ha => (hall a ha).le)]
    simp only [core.result.Result.Ok.injEq, decide_eq_false_iff_not, not_exists, not_and]
    exact fun a ha h => absurd (hall a ha) (by omega)
  cases res with
  | Ok b =>
    cases b with
    | true =>
      simp only [↓reduceIte]
      exact (WP.spec_ok _).2
        ⟨fun _ h => (nomatch h), ⟨fun _ _ => rfl, fun hall => nomatch hnz hall⟩⟩
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      apply WP.spec_mono (pe_product_spec region)
      rintro res hres
      refine ⟨fun e he => ?_, fun hle hz => ?_, fun _ => ?_⟩
      · subst he; exact hres.1
      · have := hr2 hle
        simp only [core.result.Result.Ok.injEq, false_eq_decide_iff] at this
        exact absurd hz this
      · cases res with
        | Ok v => exact hres
        | Err e => exact hres.2 ‹_›
  | Err e =>
    refine (WP.spec_ok _).2 ⟨fun e' he => ?_, ⟨fun hle _ => (nomatch hr2 hle),
      fun hall => nomatch hnz hall⟩⟩
    cases he
    exact hr1 e rfl

/-! ## `region_inside` -/

private lemma pe_inside_spec (lr region : Slice AxisRange) (hl : lr.length = region.length) :
    region_inside lr region ⦃ res =>
      (∀ e, res = .Err e → e = .PreparationFailed) ∧
      ((∀ a < region.length, (starts lr)[a]! ≤ (starts region)[a]! ∧
        (ends region)[a]! ≤ (ends lr)[a]!) → res = .Ok ()) ⦄ := by
  unfold region_inside region_inside_loop
  apply loop.spec_decr_nat (measure := fun j : Std.Usize => region.length - j.val)
    (inv := fun _ => True)
  · intro j _
    unfold region_inside_loop.body
    by_cases hlt : j < Slice.len region
    · have hlt' : j.val < region.length := by simpa using hlt
      have hlt2 : j.val < lr.length := by omega
      simp only [hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec lr j hlt2)
      rintro x rfl
      apply WP.spec_bind (Slice.index_usize_spec region j hlt')
      rintro y rfl
      have h1 := pe_starts_get lr j.val hlt2
      have h2 := pe_starts_get region j.val hlt'
      have h3 := pe_ends_get lr j.val hlt2
      have h4 := pe_ends_get region j.val hlt'
      by_cases hs : region.val[j.val].start < lr.val[j.val].start
      · simp only [hs, ↓reduceIte]
        refine (WP.spec_ok _).2 ⟨fun e he => (by cases he; rfl), fun hall => ?_⟩
        have := (hall j.val hlt').1
        have : region.val[j.val].start.val < lr.val[j.val].start.val := by simpa using hs
        omega
      simp only [hs, ↓reduceIte]
      by_cases he : region.val[j.val].end > lr.val[j.val].end
      · simp only [he, ↓reduceIte]
        refine (WP.spec_ok _).2 ⟨fun e he => (by cases he; rfl), fun hall => ?_⟩
        have := (hall j.val hlt').2
        have : lr.val[j.val].end.val < region.val[j.val].end.val := by simpa using he
        omega
      simp only [he, ↓reduceIte]
      apply WP.spec_bind (pe_add_one j region hlt')
      intro j1 hj1
      simp only [WP.spec_ok]
      exact ⟨trivial, by omega⟩
    · simp only [hlt, ↓reduceIte]
      exact (WP.spec_ok _).2 ⟨fun _ h => (nomatch h), fun _ => rfl⟩
  · trivial

/-! ## The layout facts behind `validate_region_offsets` -/

/-- The slices encode the layout `L` and the region `r`, and `r` passes the preflight. -/
private structure pe_Hyp {N : ℕ} (lr : Slice AxisRange) (lsm pa : Slice Std.Usize)
    (region : Slice AxisRange) (L : Layout N) (r : Region N) : Prop where
  ls : starts lr = List.ofFn L.lo
  le : ends lr = List.ofFn L.hi
  rs : starts region = List.ofFn r.lo
  re : ends region = List.ofFn r.hi
  perm : vals pa = permVals L.perm
  shape : vals lsm = List.ofFn L.memExt
  pre : Preflight L r

private lemma pe_len {α : Type} {N : ℕ} {s : Slice α} {g : α → ℕ} {f : Fin N → ℕ}
    (h : s.val.map g = List.ofFn f) : s.length = N := by
  simpa using congrArg List.length h

private lemma pe_at {α : Type} {N : ℕ} {s : Slice α} {g : α → ℕ} {f : Fin N → ℕ}
    (h : s.val.map g = List.ofFn f) (i : ℕ) (hi : i < s.length) (a : Fin N) (hia : i = a.val) :
    g (s.val[i]'hi) = f a := by
  subst hia
  have := List.getElem_of_eq h (by simpa using hi)
  simpa using this

/-- Memory extents of the layout. -/
private def pe_E {N : ℕ} (L : Layout N) : List ℕ := List.ofFn L.memExt

/-- The stride of memory position `k`: the product of the memory extents before it. -/
private def pe_P {N : ℕ} (L : Layout N) (k : ℕ) : ℕ := ((pe_E L).take k).prod

/-- The terms of the last corner's column-major offset, in memory order. -/
private def pe_terms {N : ℕ} (L : Layout N) (r : Region N) : List ℕ :=
  List.ofFn (fun p => L.memIdx (fun a => r.hi a - 1) p * pe_P L p.val)

/-- The offset of the last corner over the first `k` memory positions. -/
private def pe_S {N : ℕ} (L : Layout N) (r : Region N) (k : ℕ) : ℕ := ((pe_terms L r).take k).sum

private lemma pe_S_full {N : ℕ} (L : Layout N) (r : Region N) (k : ℕ) (hk : N ≤ k) :
    pe_S L r k = L.off (fun a => r.hi a - 1) := by
  unfold pe_S
  rw [List.take_of_length_le (by simp [pe_terms]; omega), pe_terms, List.sum_ofFn,
    Layout.off_eq_finColMajor_mem]
  unfold finColMajor
  refine Finset.sum_congr rfl (fun p _ => ?_)
  unfold pe_P pe_E
  rw [List.prod_take_ofFn]
  rfl

private lemma pe_step {N : ℕ} (L : Layout N) (r : Region N) (hpre : Preflight L r) (k : ℕ)
    (hk : k < N) (hS : pe_S L r k < pe_P L k) :
    pe_S L r (k + 1) = pe_S L r k + L.memIdx (fun a => r.hi a - 1) ⟨k, hk⟩ * pe_P L k ∧
    pe_P L (k + 1) = pe_P L k * L.memExt ⟨k, hk⟩ ∧
    pe_S L r (k + 1) < pe_P L (k + 1) ∧ pe_P L (k + 1) ≤ L.localLen := by
  have h1 : pe_S L r (k + 1) = pe_S L r k + L.memIdx (fun a => r.hi a - 1) ⟨k, hk⟩ * pe_P L k := by
    unfold pe_S
    rw [List.sum_take_succ _ _ (by simp [pe_terms]; omega)]
    simp [pe_terms]
  have h2 : pe_P L (k + 1) = pe_P L k * L.memExt ⟨k, hk⟩ := by
    unfold pe_P
    rw [List.prod_take_succ _ _ (by simp [pe_E]; omega)]
    simp [pe_E]
  have hlt : L.memIdx (fun a => r.hi a - 1) ⟨k, hk⟩ + 1 ≤ L.memExt ⟨k, hk⟩ := by
    have := hpre.lo_le (L.perm ⟨k, hk⟩)
    have := hpre.hi_le (L.perm ⟨k, hk⟩)
    have := hpre.nonempty (L.perm ⟨k, hk⟩)
    simp only [Layout.memIdx, Layout.memExt, Layout.ext]
    omega
  have h3 := Nat.mul_le_mul_right (pe_P L k) hlt
  rw [Nat.add_mul, Nat.one_mul] at h3
  have hnz : 0 ∉ pe_E L := by
    simp only [pe_E, List.mem_ofFn, not_exists]
    intro p hp
    have := hpre.lo_le (L.perm p)
    have := hpre.hi_le (L.perm p)
    have := hpre.nonempty (L.perm p)
    simp only [Layout.memExt, Layout.ext] at hp
    omega
  refine ⟨h1, h2, by rw [h1, h2, Nat.mul_comm (pe_P L k)]; omega, ?_⟩
  rw [Layout.localLen_eq_memProd, ← List.prod_ofFn]
  exact pe_prod_take_le _ hnz _

/-! ## `last_corner_offset` -/

private lemma pe_corner_spec {N : ℕ} (L : Layout N) (r : Region N) (lr : Slice AxisRange)
    (lsm pa : Slice Std.Usize) (region : Slice AxisRange) (hl : lr.length = region.length)
    (hs : lsm.length = pa.length) :
    last_corner_offset lr lsm pa region ⦃ res =>
      match res with
      | .Ok v => pe_Hyp lr lsm pa region L r → v.val = L.off (fun a => r.hi a - 1)
      | .Err e => e = .PreparationFailed ∧
          (pe_Hyp lr lsm pa region L r → Usize.max < L.localLen) ⦄ := by
  unfold last_corner_offset last_corner_offset_loop
  apply loop.spec_decr_nat
    (measure := fun st : Std.Usize × Std.Usize × Std.Usize => pa.length - st.2.2.val)
    (inv := fun st : Std.Usize × Std.Usize × Std.Usize => pe_Hyp lr lsm pa region L r →
      st.1.val = pe_S L r st.2.2.val ∧ st.1.val < pe_P L st.2.2.val ∧
      (st.2.2.val < N → st.2.1.val = pe_P L st.2.2.val))
  · rintro ⟨off, st, k⟩ hinv
    dsimp only at hinv
    unfold last_corner_offset_loop.body
    by_cases hlt : k < Slice.len pa
    · have hlt' : k.val < pa.length := by simpa using hlt
      have hk2 : k.val < lsm.length := by omega
      simp only [hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec pa k hlt')
      rintro x rfl
      have hpa (hH : pe_Hyp lr lsm pa region L r) :
          ∃ hkN : k.val < N, (pa.val[k.val]).val = (L.perm ⟨k.val, hkN⟩).val ∧
            region.length = N ∧ pa.length = N := by
        have hN : pa.length = N := pe_len hH.perm
        exact ⟨by omega, pe_at hH.perm k.val hlt' ⟨k.val, by omega⟩ rfl, pe_len hH.rs, hN⟩
      by_cases hax : pa.val[k.val] >= Slice.len region
      · simp only [hax, ↓reduceIte]
        refine (WP.spec_ok _).2 ⟨rfl, fun hH => ?_⟩
        obtain ⟨hkN, h1, h2, -⟩ := hpa hH
        have : region.length ≤ (pa.val[k.val]).val := by simpa using hax
        have := (L.perm ⟨k.val, hkN⟩).isLt
        omega
      have hx : (pa.val[k.val]).val < region.length := by simpa using hax
      have hx2 : (pa.val[k.val]).val < lr.length := by omega
      simp only [hax, ↓reduceIte]
      have G (hH : pe_Hyp lr lsm pa region L r) :
          (lr.val[(pa.val[k.val]).val]'hx2).start.val <
            (region.val[(pa.val[k.val]).val]'hx).end.val ∧
          (region.val[(pa.val[k.val]).val]'hx).end.val - 1 -
            (lr.val[(pa.val[k.val]).val]'hx2).start.val < (lsm.val[k.val]'hk2).val ∧
          off.val = pe_S L r k.val ∧ st.val = pe_P L k.val ∧
          pe_S L r (k.val + 1) = pe_S L r k.val + ((region.val[(pa.val[k.val]).val]'hx).end.val -
            1 - (lr.val[(pa.val[k.val]).val]'hx2).start.val) * pe_P L k.val ∧
          pe_P L (k.val + 1) = pe_P L k.val * (lsm.val[k.val]'hk2).val ∧
          pe_S L r (k.val + 1) < pe_P L (k.val + 1) ∧ pe_P L (k.val + 1) ≤ L.localLen ∧
          pa.length = N := by
        obtain ⟨hkN, hxa, -, hN⟩ := hpa hH
        obtain ⟨hoff, hoffP, hst⟩ := hinv hH
        have hE := pe_at hH.re _ hx _ hxa
        have hS := pe_at hH.ls _ hx2 _ hxa
        have hX := pe_at hH.shape k.val hk2 ⟨k.val, hkN⟩ rfl
        obtain ⟨s1, s2, s3, s4⟩ := pe_step L r hH.pre k.val hkN (hoff ▸ hoffP)
        have := hH.pre.lo_le (L.perm ⟨k.val, hkN⟩)
        have := hH.pre.hi_le (L.perm ⟨k.val, hkN⟩)
        have := hH.pre.nonempty (L.perm ⟨k.val, hkN⟩)
        have hidx : L.memIdx (fun a => r.hi a - 1) ⟨k.val, hkN⟩ =
            r.hi (L.perm ⟨k.val, hkN⟩) - 1 - L.lo (L.perm ⟨k.val, hkN⟩) := rfl
        have hext : L.memExt ⟨k.val, hkN⟩ =
            L.hi (L.perm ⟨k.val, hkN⟩) - L.lo (L.perm ⟨k.val, hkN⟩) := rfl
        rw [hE, hS, hX, hoff, hst hkN]
        rw [hidx] at s1
        rw [hext] at s2 ⊢
        exact ⟨by omega, by omega, rfl, rfl, s1, s2, s3, s4, hN⟩
      apply WP.spec_bind (Slice.index_usize_spec region _ hx)
      rintro ar rfl
      apply pe_sub_cases
      · intro hc
        refine (WP.spec_ok _).2 ⟨rfl, fun hH => ?_⟩
        have := (G hH).1
        simp at hc
        omega
      intro v hv _
      apply WP.spec_bind (Slice.index_usize_spec lr _ hx2)
      rintro ar1 rfl
      apply pe_sub_cases
      · intro hc
        refine (WP.spec_ok _).2 ⟨rfl, fun hH => ?_⟩
        have := (G hH).1
        simp at hv
        omega
      intro v1 hv1 _
      apply WP.spec_bind (Slice.index_usize_spec lsm k hk2)
      rintro ext rfl
      rw [show (1#usize : Std.Usize).val = 1 by simp] at hv
      by_cases hge : v1 >= lsm.val[k.val]
      · simp only [hge, ↓reduceIte]
        refine (WP.spec_ok _).2 ⟨rfl, fun hH => ?_⟩
        have := (G hH).2.1
        have : (lsm.val[k.val]).val ≤ v1.val := by simpa using hge
        omega
      simp only [hge, ↓reduceIte]
      apply pe_mul_cases
      · intro hm
        refine (WP.spec_ok _).2 ⟨rfl, fun hH => ?_⟩
        obtain ⟨-, -, -, hst, hs1, -, hs3, hs4, -⟩ := G hH
        rw [hv1, hv, hst] at hm
        omega
      intro v2 hv2
      apply pe_add_cases
      · intro hm
        refine (WP.spec_ok _).2 ⟨rfl, fun hH => ?_⟩
        obtain ⟨-, -, hoff, hst, hs1, -, hs3, hs4, -⟩ := G hH
        rw [hv2, hv1, hv, hst, hoff] at hm
        omega
      intro v3 hv3
      apply WP.spec_bind (pe_add_one k pa hlt')
      intro k1 hk1
      by_cases hk1l : k1 < Slice.len pa
      · simp only [hk1l, ↓reduceIte]
        apply pe_mul_cases
        · intro hm
          refine (WP.spec_ok _).2 ⟨rfl, fun hH => ?_⟩
          obtain ⟨-, -, -, hst, -, hs2, -, hs4, -⟩ := G hH
          rw [hst] at hm
          omega
        intro v4 hv4
        refine (WP.spec_ok _).2 ⟨fun hH => ?_, by simp only; omega⟩
        obtain ⟨-, -, hoff, hst, hs1, hs2, hs3, -, -⟩ := G hH
        rw [hk1, hv3, hv2, hv1, hv, hoff, hst]
        exact ⟨hs1.symm, by omega, fun _ => by rw [hv4, hst, hs2]⟩
      · have hk1l' : pa.length ≤ k1.val := by simpa using hk1l
        simp only [hk1l, ↓reduceIte]
        refine (WP.spec_ok _).2 ⟨fun hH => ?_, by simp only; omega⟩
        obtain ⟨-, -, hoff, hst, hs1, -, hs3, -, hN⟩ := G hH
        rw [hk1, hv3, hv2, hv1, hv, hoff, hst]
        exact ⟨hs1.symm, by omega, fun h => by omega⟩
    · have hge : pa.length ≤ k.val := by simpa using hlt
      simp only [hlt, ↓reduceIte]
      refine (WP.spec_ok _).2 (fun hH => ?_)
      rw [(hinv hH).1]
      exact pe_S_full L r k.val (by rw [← pe_len hH.perm]; exact hge)
  · intro _
    simp [pe_S, pe_P]

/-! ## The whole check -/

private lemma pe_get_ofFn {N : ℕ} (f : Fin N → ℕ) (a : ℕ) (ha : a < N) :
    (List.ofFn f)[a]! = f ⟨a, ha⟩ := by
  simp [ha]

private lemma pe_region_facts {N : ℕ} {lr : Slice AxisRange} {lsm pa : Slice Std.Usize}
    {region : Slice AxisRange} {L : Layout N} {r : Region N} (hH : pe_Hyp lr lsm pa region L r) :
    (∀ a < region.length, (starts region)[a]! < (ends region)[a]!) ∧
    (∀ a < region.length, (starts lr)[a]! ≤ (starts region)[a]! ∧
      (ends region)[a]! ≤ (ends lr)[a]!) ∧
    (pe_exts region).prod = r.size ∧ 0 < r.size ∧ r.size ≤ L.localLen ∧
    L.off (fun a => r.hi a - 1) < L.localLen := by
  have hN := pe_len hH.rs
  have hpre := hH.pre
  refine ⟨fun a ha => ?_, fun a ha => ?_, ?_, Finset.prod_pos (fun a _ => hpre.ext_pos a), ?_, ?_⟩
  · rw [hH.rs, hH.re, pe_get_ofFn _ a (by omega), pe_get_ofFn _ a (by omega)]
    exact hpre.nonempty _
  · rw [hH.rs, hH.re, hH.ls, hH.le, pe_get_ofFn _ a (by omega), pe_get_ofFn _ a (by omega),
      pe_get_ofFn _ a (by omega), pe_get_ofFn _ a (by omega)]
    exact ⟨hpre.lo_le _, hpre.hi_le _⟩
  · have : pe_exts region = List.ofFn r.ext := by
      apply List.ext_getElem (by simp [pe_exts, hN])
      intro i h1 h2
      simp only [pe_exts, List.getElem_map, List.getElem_ofFn]
      have hi : i < region.length := by simpa [pe_exts] using h1
      rw [pe_at hH.re i hi ⟨i, by omega⟩ rfl, pe_at hH.rs i hi ⟨i, by omega⟩ rfl]
      rfl
    rw [this, List.prod_ofFn]
    rfl
  · refine Finset.prod_le_prod (fun a _ => ?_)
    have := hpre.lo_le a
    have := hpre.hi_le a
    simp only [Region.ext, Layout.ext]
    omega
  · refine Layout.off_lt_localLen L _ (hpre.inBox (fun a => ?_))
    have := hpre.nonempty a
    omega

private lemma pe_main {N : ℕ} (L : Layout N) (r : Region N) (lr : Slice AxisRange)
    (lsm pa : Slice Std.Usize) (ll sl : Std.Usize) (region : Slice AxisRange) (ec : Std.Usize) :
    validate_region_offsets lr lsm pa ll sl region ec ⦃ res =>
      (∀ err, res = .Err err → err = .LengthMismatch ∨ err = .PreparationFailed) ∧
      (pe_Hyp lr lsm pa region L r → 0 < ec.val →
        (res = .Ok () → L.off (fun a => r.hi a - 1) < ll.val ∧
          (ec.val - 1) * ll.val + L.off (fun a => r.hi a - 1) < sl.val) ∧
        (L.localLen ≤ Usize.max → L.localLen ≤ ll.val →
          (ec.val - 1) * ll.val + L.off (fun a => r.hi a - 1) < sl.val → res = .Ok ())) ⦄ := by
  have hlen (hH : pe_Hyp lr lsm pa region L r) : lr.length = region.length ∧
      lsm.length = region.length ∧ pa.length = region.length := by
    rw [pe_len hH.ls, pe_len hH.shape, pe_len hH.perm, pe_len hH.rs]
    exact ⟨rfl, rfl, rfl⟩
  unfold validate_region_offsets
  simp only [bne_iff_ne, ne_eq, pe_len_eq]
  by_cases h1 : lr.length = region.length
  swap
  · simp only [h1, not_false_eq_true, ↓reduceIte]
    exact (WP.spec_ok _).2 ⟨fun _ h => by cases h; exact Or.inl rfl,
      fun hH => absurd (hlen hH).1 h1⟩
  by_cases h2 : lsm.length = region.length
  swap
  · simp only [h1, h2, not_true_eq_false, not_false_eq_true, ↓reduceIte]
    exact (WP.spec_ok _).2 ⟨fun _ h => by cases h; exact Or.inl rfl,
      fun hH => absurd (hlen hH).2.1 h2⟩
  by_cases h3 : pa.length = region.length
  swap
  · simp only [h1, h2, h3, not_true_eq_false, not_false_eq_true, ↓reduceIte]
    exact (WP.spec_ok _).2 ⟨fun _ h => by cases h; exact Or.inl rfl,
      fun hH => absurd (hlen hH).2.2 h3⟩
  simp only [h1, h2, h3, not_true_eq_false, ↓reduceIte]
  by_cases hec : ec = 0#usize
  · simp only [hec, ↓reduceIte]
    exact (WP.spec_ok _).2 ⟨fun _ h => (nomatch h), fun _ hx => absurd hx (by simp)⟩
  simp only [hec, ↓reduceIte]
  have hec' : 1 ≤ ec.val := by
    have : ec.val ≠ 0 := fun h => hec (UScalar.eq_of_val_eq (by simpa using h))
    omega
  apply WP.spec_bind (pe_spatial_spec region)
  rintro res ⟨hr1, -, hr3⟩
  cases res with
  | Err e =>
    refine (WP.spec_ok _).2 ⟨fun _ h => by cases h; exact Or.inr (hr1 _ rfl),
      fun hH _ => ⟨fun h => (nomatch h), fun hmax _ _ => ?_⟩⟩
    obtain ⟨hlt, -, hprod, -, hle, -⟩ := pe_region_facts hH
    have := hr3 hlt
    omega
  | Ok v =>
    dsimp only
    split
    · next hv0 =>
      refine (WP.spec_ok _).2 ⟨fun _ h => (nomatch h), fun hH _ => ⟨fun _ => ?_, fun _ _ _ => rfl⟩⟩
      obtain ⟨hlt, -, hprod, hpos, -⟩ := pe_region_facts hH
      have := hr3 hlt
      simp only at this
      omega
    apply WP.spec_bind (pe_inside_spec lr region h1)
    rintro res ⟨hi1, hi2⟩
    cases res with
    | Err e =>
      apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Err.spec e)
      rintro cf rfl
      apply WP.spec_mono
        (core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual_Err.spec
          Unit (core.convert.FromSame TransposeKernelError) e e rfl)
      rintro out rfl
      refine ⟨fun _ h => by cases h; exact Or.inr (hi1 _ rfl),
        fun hH _ => ⟨fun h => (nomatch h), fun _ _ _ => ?_⟩⟩
      exact nomatch hi2 (pe_region_facts hH).2.1
    | Ok u =>
      apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Ok.spec u)
      rintro cf rfl
      dsimp only
      apply WP.spec_bind (pe_corner_spec L r lr lsm pa region h1 (by omega))
      rintro res hres
      cases res with
      | Err e =>
        apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Err.spec e)
        rintro cf rfl
        apply WP.spec_mono
          (core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual_Err.spec
            Unit (core.convert.FromSame TransposeKernelError) e e rfl)
        rintro out rfl
        refine ⟨fun _ h => by cases h; exact Or.inr hres.1,
          fun hH _ => ⟨fun h => (nomatch h), fun hmax _ _ => ?_⟩⟩
        have := hres.2 hH
        omega
      | Ok w =>
        apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Ok.spec w)
        rintro cf rfl
        dsimp only
        by_cases hge : w >= ll
        · simp only [hge, ↓reduceIte]
          refine (WP.spec_ok _).2 ⟨fun _ h => by cases h; exact Or.inr rfl,
            fun hH _ => ⟨fun h => (nomatch h), fun _ hll _ => ?_⟩⟩
          have := hres hH
          have := (pe_region_facts hH).2.2.2.2.2
          have : ll.val ≤ w.val := by simpa using hge
          omega
        have hwl : w.val < ll.val := by simpa using hge
        simp only [hge, ↓reduceIte]
        apply WP.spec_bind (Usize.sub_spec (y := 1#usize) (by simpa using hec'))
        rintro i4 ⟨hi4, -⟩
        apply pe_mul_cases
        · intro hm
          refine (WP.spec_ok _).2 ⟨fun _ h => by cases h; exact Or.inr rfl,
            fun hH _ => ⟨fun h => (nomatch h), fun _ _ hst => ?_⟩⟩
          have : sl.val ≤ Usize.max := pe_usize_le sl
          simp only [hi4, show (1#usize : Std.Usize).val = 1 by simp] at hm
          omega
        intro z hz
        apply pe_add_cases
        · intro hm
          refine (WP.spec_ok _).2 ⟨fun _ h => by cases h; exact Or.inr rfl,
            fun hH _ => ⟨fun h => (nomatch h), fun _ _ hst => ?_⟩⟩
          have : sl.val ≤ Usize.max := pe_usize_le sl
          have := hres hH
          simp only [hz, hi4, show (1#usize : Std.Usize).val = 1 by simp] at hm
          omega
        intro z1 hz1
        simp only [hi4, show (1#usize : Std.Usize).val = 1 by simp] at hz
        by_cases hge2 : z1 >= sl
        · simp only [hge2, ↓reduceIte]
          refine (WP.spec_ok _).2 ⟨fun _ h => by cases h; exact Or.inr rfl,
            fun hH _ => ⟨fun h => (nomatch h), fun _ _ hst => ?_⟩⟩
          have := hres hH
          have : sl.val ≤ z1.val := by simpa using hge2
          omega
        have : z1.val < sl.val := by simpa using hge2
        simp only [hge2, ↓reduceIte]
        refine (WP.spec_ok _).2
          ⟨fun _ h => (nomatch h), fun hH _ => ⟨fun _ => ?_, fun _ _ _ => rfl⟩⟩
        have := hres hH
        refine ⟨by omega, by omega⟩

/-! ## `validate_region_offsets` -/

theorem validate_region_offsets_length_mismatch (local_ranges : Slice AxisRange)
    (local_shape_memory perm_axes : Slice Std.Usize) (local_len storage_len : Std.Usize)
    (region : Slice AxisRange) (extra_count : Std.Usize)
    (h : ¬(local_ranges.length = region.length ∧ local_shape_memory.length = region.length ∧
      perm_axes.length = region.length)) :
    validate_region_offsets local_ranges local_shape_memory perm_axes local_len storage_len region
      extra_count = ok (.Err .LengthMismatch) := by
  unfold validate_region_offsets
  simp only [bne_iff_ne, ne_eq, pe_len_eq]
  by_cases h1 : local_ranges.length = region.length
  · by_cases h2 : local_shape_memory.length = region.length
    · simp [h1, h2, show ¬perm_axes.length = region.length from fun h3 => h ⟨h1, h2, h3⟩]
    · simp [h1, h2]
  · simp [h1]

/-- Panic freedom on every input; the only errors are `LengthMismatch` and `PreparationFailed`. -/
theorem validate_region_offsets_total (local_ranges : Slice AxisRange)
    (local_shape_memory perm_axes : Slice Std.Usize) (local_len storage_len : Std.Usize)
    (region : Slice AxisRange) (extra_count : Std.Usize) :
    ∃ res, validate_region_offsets local_ranges local_shape_memory perm_axes local_len
        storage_len region extra_count = ok res ∧
      ∀ err, res = .Err err → err = .LengthMismatch ∨ err = .PreparationFailed := by
  obtain ⟨res, hres, h1, -⟩ := pe_wp_exists (pe_main (N := 0) ⟨fun _ => 0, fun _ => 0, 1⟩
    ⟨fun _ => 0, fun _ => 0⟩ local_ranges local_shape_memory perm_axes local_len storage_len
    region extra_count)
  exact ⟨res, hres, h1⟩

/-- No extra block: accepted before any region check. -/
theorem validate_region_offsets_extra_zero (local_ranges : Slice AxisRange)
    (local_shape_memory perm_axes : Slice Std.Usize) (local_len storage_len : Std.Usize)
    (region : Slice AxisRange) (hl : local_ranges.length = region.length)
    (hs : local_shape_memory.length = region.length) (hp : perm_axes.length = region.length) :
    validate_region_offsets local_ranges local_shape_memory perm_axes local_len storage_len region
      0#usize = ok (.Ok ()) := by
  unfold validate_region_offsets
  simp [pe_len_eq, hl, hs, hp]

/-- An empty, non-inverted region is accepted before the box check. -/
theorem validate_region_offsets_empty_region (local_ranges : Slice AxisRange)
    (local_shape_memory perm_axes : Slice Std.Usize) (local_len storage_len : Std.Usize)
    (region : Slice AxisRange) (extra_count : Std.Usize) (hl : local_ranges.length = region.length)
    (hs : local_shape_memory.length = region.length) (hp : perm_axes.length = region.length)
    (hx : extra_count.val ≠ 0)
    (hle : ∀ a < region.length, (starts region)[a]! ≤ (ends region)[a]!)
    (hz : ∃ a < region.length, (ends region)[a]! = (starts region)[a]!) :
    validate_region_offsets local_ranges local_shape_memory perm_axes local_len storage_len region
      extra_count = ok (.Ok ()) := by
  obtain ⟨res, hres, -, h2, -⟩ := pe_wp_exists (pe_spatial_spec region)
  rw [h2 hle hz] at hres
  have hx' : extra_count ≠ 0#usize := fun h => hx (by simp [h])
  unfold validate_region_offsets
  simp [pe_len_eq, hl, hs, hp, hx', hres]

/-- **Soundness.** An accepted nonempty in-box region of a valid layout has every element of
every extra block inside the storage. -/
theorem validate_region_offsets_refines_spec {N : ℕ} (local_ranges : Slice AxisRange)
    (local_shape_memory perm_axes : Slice Std.Usize) (local_len storage_len : Std.Usize)
    (region : Slice AxisRange) (extra_count : Std.Usize) (L : Layout N) (r : Region N)
    (hls : starts local_ranges = List.ofFn L.lo) (hle : ends local_ranges = List.ofFn L.hi)
    (hrs : starts region = List.ofFn r.lo) (hre : ends region = List.ofFn r.hi)
    (hperm : vals perm_axes = permVals L.perm)
    (hshape : vals local_shape_memory = List.ofFn L.memExt)
    (hx : 0 < extra_count.val) (hpre : Preflight L r)
    (hok : validate_region_offsets local_ranges local_shape_memory perm_axes local_len storage_len
      region extra_count = ok (.Ok ())) :
    ∀ g ∈ r.toSet, ∀ e < extra_count.val, e * local_len.val + L.off g < storage_len.val := by
  obtain ⟨res, hres, -, h2⟩ := pe_wp_exists (pe_main L r local_ranges local_shape_memory perm_axes
    local_len storage_len region extra_count)
  rw [hok] at hres
  obtain ⟨-, hlt⟩ := (h2 ⟨hls, hle, hrs, hre, hperm, hshape, hpre⟩ hx).1 (by simpa using hres.symm)
  intro g hg e he
  have hoff : L.off g ≤ L.off (fun a => r.hi a - 1) :=
    Finset.sum_le_sum (fun a _ => Nat.mul_le_mul_right _ (Nat.sub_le_sub_right (by
      show g a ≤ r.hi a - 1
      have := hg a
      omega) _))
  have : e * local_len.val ≤ (extra_count.val - 1) * local_len.val :=
    Nat.mul_le_mul_right _ (by omega)
  omega

/-- **Completeness.** If the local block fits `usize`, `local_len` covers it, and the last
element of the last extra block lies inside the storage, the region is accepted. -/
theorem validate_region_offsets_complete {N : ℕ} (local_ranges : Slice AxisRange)
    (local_shape_memory perm_axes : Slice Std.Usize) (local_len storage_len : Std.Usize)
    (region : Slice AxisRange) (extra_count : Std.Usize) (L : Layout N) (r : Region N)
    (hls : starts local_ranges = List.ofFn L.lo) (hle : ends local_ranges = List.ofFn L.hi)
    (hrs : starts region = List.ofFn r.lo) (hre : ends region = List.ofFn r.hi)
    (hperm : vals perm_axes = permVals L.perm)
    (hshape : vals local_shape_memory = List.ofFn L.memExt)
    (hx : 0 < extra_count.val) (hpre : Preflight L r) (hmax : L.localLen ≤ Usize.max)
    (hll : L.localLen ≤ local_len.val)
    (hstore : (extra_count.val - 1) * local_len.val + L.off (fun a => r.hi a - 1) <
      storage_len.val) :
    validate_region_offsets local_ranges local_shape_memory perm_axes local_len storage_len region
      extra_count = ok (.Ok ()) := by
  obtain ⟨res, hres, -, h2⟩ := pe_wp_exists (pe_main L r local_ranges local_shape_memory perm_axes
    local_len storage_len region extra_count)
  rw [hres, (h2 ⟨hls, hle, hrs, hre, hperm, hshape, hpre⟩ hx).2 hmax hll hstore]

/-! ## Transport limits and verified execution peers -/

theorem checked_mpi_count_refines_scaledSegmentValid (count displacement countMax : Std.Usize)
    (mode : PencilSpec.Spec.Transpose.TransportMode) :
    checked_mpi_count count displacement (mode = .allToAllv) countMax =
      ok (if PencilSpec.Spec.Transpose.scaledSegmentValid Usize.max countMax.val mode
          count.val displacement.val 1 then .Ok count else .Err .CountOverflow) := by
  rw [checked_mpi_count_spec]
  have hCount := pb_usize_val_le_max count
  have hDisplacement := pb_usize_val_le_max displacement
  let overflow := countMax.val < count.val ∨
    (decide (mode = .allToAllv) = true ∧ countMax.val < displacement.val) ∨
    Usize.max < count.val + displacement.val
  have hOverflow : overflow ↔
      ¬ PencilSpec.Spec.Transpose.scaledSegmentValid Usize.max countMax.val mode
        count.val displacement.val 1 = true := by
    cases mode <;>
      simp [overflow, PencilSpec.Spec.Transpose.scaledSegmentValid,
        hCount, hDisplacement] <;> omega
  change ok (if overflow then core.result.Result.Err TransposeKernelError.CountOverflow
      else core.result.Result.Ok count) =
    ok (if PencilSpec.Spec.Transpose.scaledSegmentValid Usize.max countMax.val mode
      count.val displacement.val 1 then core.result.Result.Ok count
      else core.result.Result.Err TransposeKernelError.CountOverflow)
  by_cases hvalid : PencilSpec.Spec.Transpose.scaledSegmentValid Usize.max countMax.val mode
      count.val displacement.val 1 = true
  · have hNoOverflow : ¬ overflow := fun hover => (hOverflow.mp hover) hvalid
    simp [overflow, hvalid, hNoOverflow]
  · have hOverflowTrue : overflow := hOverflow.mpr hvalid
    simp [overflow, hvalid, hOverflowTrue]

theorem checked_partition_count_refines_scaledSegmentValid
    (count displacement total countMax : Std.Usize)
    (mode : PencilSpec.Spec.Transpose.TransportMode) :
    checked_partition_count count displacement total (mode = .allToAllv) countMax =
      ok (if PencilSpec.Spec.Transpose.scaledSegmentValid Usize.max countMax.val mode
          count.val displacement.val 1 then
          if count.val + displacement.val ≤ total.val then .Ok count else .Err .PreparationFailed
        else .Err .CountOverflow) := by
  rw [checked_partition_count_spec]
  have hCount := pb_usize_val_le_max count
  have hDisplacement := pb_usize_val_le_max displacement
  let overflow := countMax.val < count.val ∨
    (decide (mode = .allToAllv) = true ∧ countMax.val < displacement.val) ∨
    Usize.max < count.val + displacement.val
  have hOverflow : overflow ↔
      ¬ PencilSpec.Spec.Transpose.scaledSegmentValid Usize.max countMax.val mode
        count.val displacement.val 1 = true := by
    cases mode <;>
      simp [overflow, PencilSpec.Spec.Transpose.scaledSegmentValid,
        hCount, hDisplacement] <;> omega
  change ok (if overflow then core.result.Result.Err TransposeKernelError.CountOverflow else
      if total.val < count.val + displacement.val then
        core.result.Result.Err TransposeKernelError.PreparationFailed
      else core.result.Result.Ok count) =
    ok (if PencilSpec.Spec.Transpose.scaledSegmentValid Usize.max countMax.val mode
      count.val displacement.val 1 then
      if count.val + displacement.val ≤ total.val then core.result.Result.Ok count
      else core.result.Result.Err TransposeKernelError.PreparationFailed
    else core.result.Result.Err TransposeKernelError.CountOverflow)
  by_cases hvalid : PencilSpec.Spec.Transpose.scaledSegmentValid Usize.max countMax.val mode
      count.val displacement.val 1 = true
  · have hNoOverflow : ¬ overflow := fun hover => (hOverflow.mp hover) hvalid
    by_cases hTotal : count.val + displacement.val ≤ total.val
    · simp [overflow, hvalid, hNoOverflow, hTotal]
    · have hTotal' : total.val < count.val + displacement.val := by omega
      simp [overflow, hvalid, hNoOverflow, hTotal, hTotal']
  · have hOverflowTrue : overflow := hOverflow.mpr hvalid
    simp [overflow, hvalid, hOverflowTrue]

theorem peer_scaled_refines_scaledSegmentValid
    (sendLen recvLen sendDisp recvDisp batch countMax : Std.Usize)
    (mode : PencilSpec.Spec.Transpose.TransportMode) :
    ∃ scaled, peer_scaled sendLen recvLen sendDisp recvDisp batch = ok scaled ∧
      (∀ error, scaled = .Err error → error = .CountOverflow) ∧
      (∀ sendCount recvCount sendDisplacement recvDisplacement,
        scaled = .Ok (sendCount, recvCount, sendDisplacement, recvDisplacement) →
          sendCount.val = sendLen.val * batch.val ∧
          recvCount.val = recvLen.val * batch.val ∧
          sendDisplacement.val = sendDisp.val * batch.val ∧
          recvDisplacement.val = recvDisp.val * batch.val) ∧
      (PencilSpec.Spec.Transpose.scaledSegmentValid Usize.max countMax.val mode
          sendLen.val sendDisp.val batch.val = true →
       PencilSpec.Spec.Transpose.scaledSegmentValid Usize.max countMax.val mode
          recvLen.val recvDisp.val batch.val = true →
        ∃ sendCount recvCount sendDisplacement recvDisplacement,
          scaled = .Ok (sendCount, recvCount, sendDisplacement, recvDisplacement) ∧
          sendCount.val = sendLen.val * batch.val ∧
          recvCount.val = recvLen.val * batch.val ∧
          sendDisplacement.val = sendDisp.val * batch.val ∧
          recvDisplacement.val = recvDisp.val * batch.val) := by
  obtain ⟨scaled, hrun, hok, hvalues, herr⟩ :=
    peer_scaled_spec sendLen recvLen sendDisp recvDisp batch
  refine ⟨scaled, hrun, ?_, ?_, ?_⟩
  · exact herr
  · intro sendCount recvCount sendDisplacement recvDisplacement hscaled
    exact hvalues sendCount recvCount sendDisplacement recvDisplacement hscaled
  · intro hSend hRecv
    have hSendProducts :
        sendLen.val * batch.val ≤ Usize.max ∧ sendDisp.val * batch.val ≤ Usize.max := by
      have hprop := of_decide_eq_true (by simpa [PencilSpec.Spec.Transpose.scaledSegmentValid]
        using hSend)
      exact ⟨hprop.1, hprop.2.1⟩
    have hRecvProducts :
        recvLen.val * batch.val ≤ Usize.max ∧ recvDisp.val * batch.val ≤ Usize.max := by
      have hprop := of_decide_eq_true (by simpa [PencilSpec.Spec.Transpose.scaledSegmentValid]
        using hRecv)
      exact ⟨hprop.1, hprop.2.1⟩
    obtain ⟨scaledTuple, hscaled⟩ := hok.mpr
      ⟨hSendProducts.1, hRecvProducts.1, hSendProducts.2, hRecvProducts.2⟩
    rcases scaledTuple with ⟨sendCount, recvCount, sendDisplacement, recvDisplacement⟩
    refine ⟨sendCount, recvCount, sendDisplacement, recvDisplacement, hscaled, ?_⟩
    exact hvalues sendCount recvCount sendDisplacement recvDisplacement hscaled

theorem checked_partition_count_refines_prefixConsistent
    (segments : List PencilSpec.Spec.Transpose.PeerSpatialSegment)
    (i : Nat) (hi : i < segments.length) (batch : Nat)
    (countMax : Std.Usize) (mode : PencilSpec.Spec.Transpose.TransportMode)
    (sendCount sendDisplacement sendTotal recvCount recvDisplacement recvTotal : Std.Usize)
    (hPrefix : PencilSpec.Spec.Transpose.PrefixConsistentPeers segments)
    (hSendCount : sendCount.val = (segments[i]'hi).sendSpatialLen * batch)
    (hSendDisplacement : sendDisplacement.val = (segments[i]'hi).sendSpatialDisp * batch)
    (hSendTotal : sendTotal.val =
      (segments.map PencilSpec.Spec.Transpose.PeerSpatialSegment.sendSpatialLen).sum * batch)
    (hSendValid : PencilSpec.Spec.Transpose.scaledSegmentValid Usize.max countMax.val mode
      sendCount.val sendDisplacement.val 1 = true)
    (hRecvCount : recvCount.val = (segments[i]'hi).recvSpatialLen * batch)
    (hRecvDisplacement : recvDisplacement.val = (segments[i]'hi).recvSpatialDisp * batch)
    (hRecvTotal : recvTotal.val =
      (segments.map PencilSpec.Spec.Transpose.PeerSpatialSegment.recvSpatialLen).sum * batch)
    (hRecvValid : PencilSpec.Spec.Transpose.scaledSegmentValid Usize.max countMax.val mode
      recvCount.val recvDisplacement.val 1 = true) :
    checked_partition_count sendCount sendDisplacement sendTotal (mode = .allToAllv) countMax =
      ok (.Ok sendCount) /\
    checked_partition_count recvCount recvDisplacement recvTotal (mode = .allToAllv) countMax =
      ok (.Ok recvCount) := by
  have hBounds := PencilSpec.Spec.Transpose.prefixConsistent_implies_partition_bounds hPrefix
  have hSendEnd : sendCount.val + sendDisplacement.val ≤ sendTotal.val := by
    calc
      sendCount.val + sendDisplacement.val =
          (segments[i]'hi).sendSpatialLen * batch +
            (segments[i]'hi).sendSpatialDisp * batch := by rw [hSendCount, hSendDisplacement]
      _ = ((segments[i]'hi).sendSpatialDisp + (segments[i]'hi).sendSpatialLen) * batch := by
        rw [Nat.add_mul]
        omega
      _ ≤ (segments.map PencilSpec.Spec.Transpose.PeerSpatialSegment.sendSpatialLen).sum * batch :=
        Nat.mul_le_mul_right batch (hBounds.1 i hi)
      _ = sendTotal.val := hSendTotal.symm
  have hRecvEnd : recvCount.val + recvDisplacement.val ≤ recvTotal.val := by
    calc
      recvCount.val + recvDisplacement.val =
          (segments[i]'hi).recvSpatialLen * batch +
            (segments[i]'hi).recvSpatialDisp * batch := by rw [hRecvCount, hRecvDisplacement]
      _ = ((segments[i]'hi).recvSpatialDisp + (segments[i]'hi).recvSpatialLen) * batch := by
        rw [Nat.add_mul]
        omega
      _ ≤ (segments.map PencilSpec.Spec.Transpose.PeerSpatialSegment.recvSpatialLen).sum * batch :=
        Nat.mul_le_mul_right batch (hBounds.2 i hi)
      _ = recvTotal.val := hRecvTotal.symm
  constructor
  · simpa [hSendValid, hSendEnd] using
      checked_partition_count_refines_scaledSegmentValid sendCount sendDisplacement sendTotal
        countMax mode
  · simpa [hRecvValid, hRecvEnd] using
      checked_partition_count_refines_scaledSegmentValid recvCount recvDisplacement recvTotal
        countMax mode

structure ImplRegionLayout where
  localRanges : Slice AxisRange
  localShapeMemory : Slice Std.Usize
  permAxes : Slice Std.Usize
  localLen : Std.Usize
  storageLen : Std.Usize

structure ImplPeerInput where
  peerRank : Std.Usize
  peerCoord : Std.Usize
  sendSpatialLen : Std.Usize
  recvSpatialLen : Std.Usize
  sendSpatialDisp : Std.Usize
  recvSpatialDisp : Std.Usize
  sendRegion : Slice AxisRange
  recvRegion : Slice AxisRange

def ImplPeerInput.segment (peer : ImplPeerInput) :
    PencilSpec.Spec.Transpose.PeerSpatialSegment :=
  ⟨peer.sendSpatialLen.val, peer.recvSpatialLen.val,
    peer.sendSpatialDisp.val, peer.recvSpatialDisp.val⟩

private theorem sum_map_mul_right_impl (values : List Nat) (batch : Nat) :
    (values.map (· * batch)).sum = values.sum * batch := by
  induction values with
  | nil => simp
  | cons value values ih => simp [ih, Nat.add_mul]

theorem implPeerInput_segment_refines_peer_scaled (peer : ImplPeerInput)
    (batch : Nat) (extraCount : Std.Usize) (hBatch : extraCount.val = batch) :
    ∃ scaled, peer_scaled peer.sendSpatialLen peer.recvSpatialLen peer.sendSpatialDisp
      peer.recvSpatialDisp extraCount = ok scaled ∧
      (∀ sendCount recvCount sendDisplacement recvDisplacement,
        scaled = .Ok (sendCount, recvCount, sendDisplacement, recvDisplacement) →
          sendCount.val = peer.segment.sendSpatialLen * batch ∧
          recvCount.val = peer.segment.recvSpatialLen * batch ∧
          sendDisplacement.val = peer.segment.sendSpatialDisp * batch ∧
          recvDisplacement.val = peer.segment.recvSpatialDisp * batch) := by
  obtain ⟨scaled, hrun, -, hvalues, -⟩ :=
    peer_scaled_spec peer.sendSpatialLen peer.recvSpatialLen peer.sendSpatialDisp
      peer.recvSpatialDisp extraCount
  refine ⟨scaled, hrun, ?_⟩
  intro sendCount recvCount sendDisplacement recvDisplacement hscaled
  obtain ⟨hSend, hRecv, hSendDisp, hRecvDisp⟩ :=
    hvalues sendCount recvCount sendDisplacement recvDisplacement hscaled
  exact ⟨by simpa [ImplPeerInput.segment, hBatch] using hSend,
    by simpa [ImplPeerInput.segment, hBatch] using hRecv,
    by simpa [ImplPeerInput.segment, hBatch] using hSendDisp,
    by simpa [ImplPeerInput.segment, hBatch] using hRecvDisp⟩

def regionLenMatches (region : Slice AxisRange) (expected : Std.Usize) : Bool :=
  match Aeneas.Std.Result.match (region_spatial_len region) with
  | Aeneas.Std.MatchResult.ok (.Ok actual) => actual == expected
  | Aeneas.Std.MatchResult.ok (.Err _) => false
  | Aeneas.Std.MatchResult.vis _ _ => false
  | Aeneas.Std.MatchResult.div => false

def regionOffsetsValid (layout : ImplRegionLayout) (region : Slice AxisRange)
    (extraCount : Std.Usize) : Bool :=
  match Aeneas.Std.Result.match
      (validate_region_offsets layout.localRanges layout.localShapeMemory layout.permAxes
        layout.localLen layout.storageLen region extraCount) with
  | Aeneas.Std.MatchResult.ok (.Ok ()) => true
  | Aeneas.Std.MatchResult.ok (.Err _) => false
  | Aeneas.Std.MatchResult.vis _ _ => false
  | Aeneas.Std.MatchResult.div => false

theorem regionLenMatches_exact (region : Slice AxisRange) (expected : Std.Usize) :
    regionLenMatches region expected = true ↔
      region_spatial_len region = ok (.Ok expected) := by
  cases h : region_spatial_len region with
  | ret result =>
    cases result with
    | Ok actual => simp [regionLenMatches, h]
    | Err error => simp [regionLenMatches, h]
  | vis effect continuation => simp [regionLenMatches, h]
  | div => simp [regionLenMatches, h]

theorem regionOffsetsValid_exact (layout : ImplRegionLayout)
    (region : Slice AxisRange) (extraCount : Std.Usize) :
    regionOffsetsValid layout region extraCount = true ↔
      validate_region_offsets layout.localRanges layout.localShapeMemory layout.permAxes
        layout.localLen layout.storageLen region extraCount = ok (.Ok ()) := by
  cases h : validate_region_offsets layout.localRanges layout.localShapeMemory layout.permAxes
      layout.localLen layout.storageLen region extraCount with
  | ret result =>
    cases result with
    | Ok _ => simp [regionOffsetsValid, h]
    | Err error => simp [regionOffsetsValid, h]
  | vis effect continuation => simp [regionOffsetsValid, h]
  | div => simp [regionOffsetsValid, h]

/-- The send proof follows `intersect_ranges(local_ranges, peer_ranges)` before
checking the returned region against the same local layout. -/
theorem plan_peer_send_region_checks_succeed
    (sourceLayout : ImplRegionLayout) (peerRanges intersectionBuffer region : Slice AxisRange)
    (extraCount sendSpatialLen : Std.Usize)
    (_hIntersection : intersect_ranges sourceLayout.localRanges peerRanges intersectionBuffer =
      ok (.Ok (), region))
    (hLength : region_spatial_len region = ok (.Ok sendSpatialLen))
    (hOffsets : validate_region_offsets sourceLayout.localRanges sourceLayout.localShapeMemory
      sourceLayout.permAxes sourceLayout.localLen sourceLayout.storageLen region extraCount =
        ok (.Ok ())) :
    regionLenMatches region sendSpatialLen = true /\
    regionOffsetsValid sourceLayout region extraCount = true := by
  exact ⟨(regionLenMatches_exact region sendSpatialLen).2 hLength,
    (regionOffsetsValid_exact sourceLayout region extraCount).2 hOffsets⟩

/-- The receive proof follows `intersect_ranges(peer_ranges, local_ranges)` and
checks the returned region against the destination layout. -/
theorem plan_peer_recv_region_checks_succeed
    (destinationLayout : ImplRegionLayout) (peerRanges intersectionBuffer region : Slice AxisRange)
    (extraCount recvSpatialLen : Std.Usize)
    (_hIntersection : intersect_ranges peerRanges destinationLayout.localRanges
      intersectionBuffer = ok (.Ok (), region))
    (hLength : region_spatial_len region = ok (.Ok recvSpatialLen))
    (hOffsets : validate_region_offsets destinationLayout.localRanges
      destinationLayout.localShapeMemory destinationLayout.permAxes destinationLayout.localLen
      destinationLayout.storageLen region extraCount = ok (.Ok ())) :
    regionLenMatches region recvSpatialLen = true /\
    regionOffsetsValid destinationLayout region extraCount = true := by
  exact ⟨(regionLenMatches_exact region recvSpatialLen).2 hLength,
    (regionOffsetsValid_exact destinationLayout region extraCount).2 hOffsets⟩

def mkVerifiedPlanPeer (sourceLayout destinationLayout : ImplRegionLayout)
    (extraCount : Std.Usize) (peer : ImplPeerInput) :
    PencilSpec.Spec.Transpose.PlanPeerDescriptor :=
  { peerRank := peer.peerRank.val
    peerCoord := peer.peerCoord.val
    seg := peer.segment
    regionBoundsOk :=
      regionLenMatches peer.sendRegion peer.sendSpatialLen &&
      regionLenMatches peer.recvRegion peer.recvSpatialLen &&
      regionOffsetsValid sourceLayout peer.sendRegion extraCount &&
      regionOffsetsValid destinationLayout peer.recvRegion extraCount }

theorem mkVerifiedPlanPeer_regionBoundsOk
    (sourceLayout destinationLayout : ImplRegionLayout) (extraCount : Std.Usize)
    (peer : ImplPeerInput)
    (hSend : regionLenMatches peer.sendRegion peer.sendSpatialLen = true /\
      regionOffsetsValid sourceLayout peer.sendRegion extraCount = true)
    (hRecv : regionLenMatches peer.recvRegion peer.recvSpatialLen = true /\
      regionOffsetsValid destinationLayout peer.recvRegion extraCount = true) :
    (mkVerifiedPlanPeer sourceLayout destinationLayout extraCount peer).regionBoundsOk = true := by
  simp [mkVerifiedPlanPeer, hSend.1, hSend.2, hRecv.1, hRecv.2]

theorem mkVerifiedPlanPeer_rejects_mismatched_stored_len
    (sourceLayout destinationLayout : ImplRegionLayout) (extraCount : Std.Usize)
    (peer : ImplPeerInput) (actualLen : Std.Usize)
    (hLength : region_spatial_len peer.sendRegion = ok (.Ok actualLen))
    (hMismatch : actualLen ≠ peer.sendSpatialLen) :
    (mkVerifiedPlanPeer sourceLayout destinationLayout extraCount peer).regionBoundsOk = false := by
  have hNotMatch : regionLenMatches peer.sendRegion peer.sendSpatialLen ≠ true := by
    intro hmatch
    have hresult := (regionLenMatches_exact peer.sendRegion peer.sendSpatialLen).1 hmatch
    rw [hLength] at hresult
    have hinner := Result.ok_injective hresult
    cases hinner
    exact hMismatch rfl
  cases hsend : regionLenMatches peer.sendRegion peer.sendSpatialLen with
  | false => simp [mkVerifiedPlanPeer, hsend]
  | true => exact False.elim (hNotMatch hsend)

/-- The constructed-plan bridge is conditional on the exact execution metadata:
all peers share one batch and the two initialized storage lengths. -/
theorem verifiedPlanPeers_satisfy_execution_guards
    (axisExtent localCoord batch sourceLen destinationLen : Nat)
    (extraCount : Std.Usize) (sourceLayout destinationLayout : ImplRegionLayout)
    (peers : List ImplPeerInput)
    (hBatch : extraCount.val = batch)
    (hSrcStorage : sourceLayout.storageLen.val = sourceLen)
    (hDstStorage : destinationLayout.storageLen.val = destinationLen)
    (hSrcLen : sourceLen = sourceLayout.localLen.val * batch)
    (hDstLen : destinationLen = destinationLayout.localLen.val * batch)
    (hPeerCount : peers.length = axisExtent) (hLocalCoord : localCoord < axisExtent)
    (hRanksNodup : (peers.map (fun peer => peer.peerRank.val)).Nodup)
    (hRanksBound : ∀ peer ∈ peers, peer.peerRank.val < peers.length)
    (hCoordsNodup : (peers.map (fun peer => peer.peerCoord.val)).Nodup)
    (hCoordsBound : ∀ peer ∈ peers, peer.peerCoord.val < axisExtent)
    (hPrefix : PencilSpec.Spec.Transpose.PrefixConsistentPeers
      (peers.map ImplPeerInput.segment))
    (hSendTotal : (peers.map (fun peer => peer.sendSpatialLen.val)).sum = sourceLayout.localLen.val)
    (hRecvTotal : (peers.map (fun peer => peer.recvSpatialLen.val)).sum =
      destinationLayout.localLen.val)
    (hSendLength : ∀ peer ∈ peers,
      region_spatial_len peer.sendRegion = ok (.Ok peer.sendSpatialLen))
    (hRecvLength : ∀ peer ∈ peers,
      region_spatial_len peer.recvRegion = ok (.Ok peer.recvSpatialLen))
    (hSendOffsets : ∀ peer ∈ peers,
      validate_region_offsets sourceLayout.localRanges sourceLayout.localShapeMemory
        sourceLayout.permAxes sourceLayout.localLen sourceLayout.storageLen peer.sendRegion
        extraCount = ok (.Ok ()))
    (hRecvOffsets : ∀ peer ∈ peers,
      validate_region_offsets destinationLayout.localRanges destinationLayout.localShapeMemory
        destinationLayout.permAxes destinationLayout.localLen destinationLayout.storageLen
        peer.recvRegion extraCount = ok (.Ok ())) :
    PencilSpec.Spec.Transpose.WellFormedPlanPeers axisExtent sourceLayout.localLen.val
      destinationLayout.localLen.val localCoord
      (peers.map (mkVerifiedPlanPeer sourceLayout destinationLayout extraCount)) /\
    sourceLayout.storageLen.val =
      (peers.map (fun peer => peer.sendSpatialLen.val * batch)).sum /\
    destinationLayout.storageLen.val =
      (peers.map (fun peer => peer.recvSpatialLen.val * batch)).sum /\
    (∀ peer ∈ peers,
      ∃ scaled, peer_scaled peer.sendSpatialLen peer.recvSpatialLen peer.sendSpatialDisp
        peer.recvSpatialDisp extraCount = ok scaled ∧
        (∀ sendCount recvCount sendDisplacement recvDisplacement,
          scaled = .Ok (sendCount, recvCount, sendDisplacement, recvDisplacement) →
            sendCount.val = peer.segment.sendSpatialLen * batch ∧
            recvCount.val = peer.segment.recvSpatialLen * batch ∧
            sendDisplacement.val = peer.segment.sendSpatialDisp * batch ∧
            recvDisplacement.val = peer.segment.recvSpatialDisp * batch)) := by
  have hRegions : ∀ peer ∈ peers,
      (mkVerifiedPlanPeer sourceLayout destinationLayout extraCount peer).regionBoundsOk = true := by
    intro peer hpeer
    have hSendChecks : regionLenMatches peer.sendRegion peer.sendSpatialLen = true /\
        regionOffsetsValid sourceLayout peer.sendRegion extraCount = true :=
      ⟨(regionLenMatches_exact peer.sendRegion peer.sendSpatialLen).2 (hSendLength peer hpeer),
        (regionOffsetsValid_exact sourceLayout peer.sendRegion extraCount).2
          (hSendOffsets peer hpeer)⟩
    have hRecvChecks : regionLenMatches peer.recvRegion peer.recvSpatialLen = true /\
        regionOffsetsValid destinationLayout peer.recvRegion extraCount = true :=
      ⟨(regionLenMatches_exact peer.recvRegion peer.recvSpatialLen).2 (hRecvLength peer hpeer),
        (regionOffsetsValid_exact destinationLayout peer.recvRegion extraCount).2
          (hRecvOffsets peer hpeer)⟩
    exact mkVerifiedPlanPeer_regionBoundsOk sourceLayout destinationLayout extraCount peer
      hSendChecks hRecvChecks
  have hSegmentMap :
      (peers.map (mkVerifiedPlanPeer sourceLayout destinationLayout extraCount)).map
        PencilSpec.Spec.Transpose.PlanPeerDescriptor.seg =
        peers.map ImplPeerInput.segment := by
    simp [mkVerifiedPlanPeer, ImplPeerInput.segment, List.map_map, Function.comp_def]
  have hWF : PencilSpec.Spec.Transpose.WellFormedPlanPeers axisExtent
      sourceLayout.localLen.val destinationLayout.localLen.val localCoord
      (peers.map (mkVerifiedPlanPeer sourceLayout destinationLayout extraCount)) := by
    refine ⟨by simp [hPeerCount], hLocalCoord, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · rw [hSegmentMap]
      exact hPrefix
    · simpa [List.map_map, Function.comp_def, mkVerifiedPlanPeer] using hRanksNodup
    · intro descriptor hdescriptor
      rcases List.mem_map.mp hdescriptor with ⟨peer, hpeer, rfl⟩
      simpa [mkVerifiedPlanPeer] using hRanksBound peer hpeer
    · simpa [List.map_map, Function.comp_def, mkVerifiedPlanPeer] using hCoordsNodup
    · intro descriptor hdescriptor
      rcases List.mem_map.mp hdescriptor with ⟨peer, hpeer, rfl⟩
      simpa [mkVerifiedPlanPeer] using hCoordsBound peer hpeer
    · simpa [List.map_map, Function.comp_def, ImplPeerInput.segment,
        mkVerifiedPlanPeer] using hSendTotal
    · simpa [List.map_map, Function.comp_def, ImplPeerInput.segment,
        mkVerifiedPlanPeer] using hRecvTotal
    · intro descriptor hdescriptor
      rcases List.mem_map.mp hdescriptor with ⟨peer, hpeer, rfl⟩
      exact hRegions peer hpeer
  have hSendScale :
      (peers.map (fun peer => peer.sendSpatialLen.val * batch)).sum =
        (peers.map (fun peer => peer.sendSpatialLen.val)).sum * batch := by
    simpa only [List.map_map, Function.comp_def] using
      sum_map_mul_right_impl (peers.map (fun peer => peer.sendSpatialLen.val)) batch
  have hRecvScale :
      (peers.map (fun peer => peer.recvSpatialLen.val * batch)).sum =
        (peers.map (fun peer => peer.recvSpatialLen.val)).sum * batch := by
    simpa only [List.map_map, Function.comp_def] using
      sum_map_mul_right_impl (peers.map (fun peer => peer.recvSpatialLen.val)) batch
  have hSourceStorage : sourceLayout.storageLen.val =
      (peers.map (fun peer => peer.sendSpatialLen.val * batch)).sum := by
    calc
      sourceLayout.storageLen.val = sourceLen := hSrcStorage
      _ = sourceLayout.localLen.val * batch := hSrcLen
      _ = (peers.map (fun peer => peer.sendSpatialLen.val)).sum * batch := by
        rw [← hSendTotal]
      _ = (peers.map (fun peer => peer.sendSpatialLen.val * batch)).sum := hSendScale.symm
  have hDestinationStorage : destinationLayout.storageLen.val =
      (peers.map (fun peer => peer.recvSpatialLen.val * batch)).sum := by
    calc
      destinationLayout.storageLen.val = destinationLen := hDstStorage
      _ = destinationLayout.localLen.val * batch := hDstLen
      _ = (peers.map (fun peer => peer.recvSpatialLen.val)).sum * batch := by
        rw [← hRecvTotal]
      _ = (peers.map (fun peer => peer.recvSpatialLen.val * batch)).sum := hRecvScale.symm
  have hPeerScaled : ∀ peer ∈ peers,
      ∃ scaled, peer_scaled peer.sendSpatialLen peer.recvSpatialLen peer.sendSpatialDisp
        peer.recvSpatialDisp extraCount = ok scaled ∧
        (∀ sendCount recvCount sendDisplacement recvDisplacement,
          scaled = .Ok (sendCount, recvCount, sendDisplacement, recvDisplacement) →
            sendCount.val = peer.segment.sendSpatialLen * batch ∧
            recvCount.val = peer.segment.recvSpatialLen * batch ∧
            sendDisplacement.val = peer.segment.sendSpatialDisp * batch ∧
            recvDisplacement.val = peer.segment.recvSpatialDisp * batch) := by
    intro peer _hpeer
    exact implPeerInput_segment_refines_peer_scaled peer batch extraCount hBatch
  exact ⟨hWF, hSourceStorage, hDestinationStorage, hPeerScaled⟩

private lemma one_le_usize_max : 1 ≤ Usize.max := by
  have h := Usize.cMax_bound_concrete.1
  omega

private def singletonAxisRange (start finish : Std.Usize) : Slice AxisRange :=
  Slice.from [⟨start, finish⟩] (by simp; exact one_le_usize_max)

private theorem singleton_unit_region_spatial_len (start finish : Std.Usize)
    (hgap : finish.val = start.val + 1) :
    region_spatial_len (singletonAxisRange start finish) = ok (.Ok 1#usize) := by
  let logical : PencilSpec.Algorithm.TransposeDistributed.Region 1 :=
    ⟨fun _ => start.val, fun _ => finish.val⟩
  have hstarts : starts (singletonAxisRange start finish) = List.ofFn logical.lo := by
    simp [starts, singletonAxisRange, logical]
  have hends : ends (singletonAxisRange start finish) = List.ofFn logical.hi := by
    simp [ends, singletonAxisRange, logical]
  have hle : ∀ axis, logical.lo axis ≤ logical.hi axis := by
    intro axis
    fin_cases axis
    simp [logical]
    omega
  obtain ⟨res, hrun, hproduct, -, -⟩ :=
    region_spatial_len_refines_spec (singletonAxisRange start finish) logical
      hstarts hends hle
  have hExtent : logical.ext 0 = 1 := by
    simp [logical, PencilSpec.Algorithm.TransposeDistributed.Region.ext, hgap]
  have hoption :
      (match res with
       | .Ok value => some value.val
       | .Err _ => none) = some 1 := by
    simpa [PencilSpec.Spec.IoPersistence.ZeroFirstCheckedProductSpec,
      hExtent, one_le_usize_max] using hproduct
  cases hres : res with
  | Ok value =>
    have hval : value.val = 1 := by simpa [hres] using hoption
    have hvalue : value = 1#usize := UScalar.eq_of_val_eq (by simpa using hval)
    calc
      region_spatial_len (singletonAxisRange start finish) = ok res := hrun
      _ = ok (.Ok (1#usize)) := by rw [hres, hvalue]
  | Err error => simp [hres] at hoption

private def outOfBoxSourceLayout : ImplRegionLayout :=
  { localRanges := singletonAxisRange 0#usize 1#usize
    localShapeMemory := Slice.from [1#usize] (by simp; exact one_le_usize_max)
    permAxes := Slice.from [0#usize] (by simp; exact one_le_usize_max)
    localLen := 1#usize
    storageLen := 1#usize }

private def outOfBoxPeer : ImplPeerInput :=
  { peerRank := 0#usize
    peerCoord := 0#usize
    sendSpatialLen := 1#usize
    recvSpatialLen := 1#usize
    sendSpatialDisp := 0#usize
    recvSpatialDisp := 0#usize
    sendRegion := singletonAxisRange 1#usize 2#usize
    recvRegion := singletonAxisRange 0#usize 1#usize }

private theorem out_of_box_region_inside_wp :
    region_inside outOfBoxSourceLayout.localRanges outOfBoxPeer.sendRegion
      ⦃ fun result => result = .Err .PreparationFailed ⦄ := by
  change region_inside (singletonAxisRange 0#usize 1#usize)
      (singletonAxisRange 1#usize 2#usize) ⦃ fun result => result = .Err .PreparationFailed ⦄
  unfold region_inside region_inside_loop
  apply loop.spec_decr_nat
    (measure := fun j : Std.Usize => 1 - j.val)
    (inv := fun j : Std.Usize => j.val = 0)
  · intro j hj
    unfold region_inside_loop.body
    have hj0 : j = 0#usize := UScalar.eq_of_val_eq (by simpa using hj)
    have hlt : j < Slice.len (singletonAxisRange 1#usize 2#usize) := by
      simp [hj0, singletonAxisRange]
    simp only [hlt, ↓reduceIte]
    apply WP.spec_bind (Slice.index_usize_spec
      (singletonAxisRange 0#usize 1#usize) j (by simp [hj0, singletonAxisRange]))
    rintro localRange rfl
    apply WP.spec_bind (Slice.index_usize_spec
      (singletonAxisRange 1#usize 2#usize) j (by simp [hj0, singletonAxisRange]))
    rintro requested rfl
    simp [hj0, singletonAxisRange]
  · simp

private theorem out_of_box_region_inside_exact :
    region_inside outOfBoxSourceLayout.localRanges outOfBoxPeer.sendRegion =
      ok (.Err .PreparationFailed) := by
  obtain ⟨result, hrun, hpost⟩ := pe_wp_exists out_of_box_region_inside_wp
  rw [hpost] at hrun
  exact hrun

private theorem out_of_box_send_offsets_rejected :
    validate_region_offsets outOfBoxSourceLayout.localRanges
      outOfBoxSourceLayout.localShapeMemory outOfBoxSourceLayout.permAxes
      outOfBoxSourceLayout.localLen outOfBoxSourceLayout.storageLen
      outOfBoxPeer.sendRegion 1#usize = ok (.Err .PreparationFailed) := by
  have hlength : outOfBoxSourceLayout.localRanges.length = outOfBoxPeer.sendRegion.length := by
    simp [outOfBoxSourceLayout, outOfBoxPeer, singletonAxisRange]
  have hshape : outOfBoxSourceLayout.localShapeMemory.length = outOfBoxPeer.sendRegion.length := by
    simp [outOfBoxSourceLayout, outOfBoxPeer, singletonAxisRange]
  have hperm : outOfBoxSourceLayout.permAxes.length = outOfBoxPeer.sendRegion.length := by
    simp [outOfBoxSourceLayout, outOfBoxPeer, singletonAxisRange]
  have hspatial : region_spatial_len outOfBoxPeer.sendRegion = ok (.Ok 1#usize) := by
    apply singleton_unit_region_spatial_len
    norm_num
  unfold validate_region_offsets
  simp only [bne_iff_ne, ne_eq, pe_len_eq, hlength, hshape, hperm,
    hspatial, out_of_box_region_inside_exact, bind_ok,
    core.result.Result.Insts.CoreOpsTry.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual]
  simp

theorem mkVerifiedPlanPeer_batch_zero_vs_one_out_of_box :
    (mkVerifiedPlanPeer outOfBoxSourceLayout outOfBoxSourceLayout 0#usize outOfBoxPeer).regionBoundsOk = true /\
    regionOffsetsValid outOfBoxSourceLayout outOfBoxPeer.sendRegion 1#usize = false /\
    (mkVerifiedPlanPeer outOfBoxSourceLayout outOfBoxSourceLayout 1#usize outOfBoxPeer).regionBoundsOk =
      false := by
  have hSendSpatial : region_spatial_len outOfBoxPeer.sendRegion = ok (.Ok 1#usize) := by
    unfold outOfBoxPeer
    exact singleton_unit_region_spatial_len 1#usize 2#usize (by decide)
  have hRecvSpatial : region_spatial_len outOfBoxPeer.recvRegion = ok (.Ok 1#usize) := by
    unfold outOfBoxPeer
    exact singleton_unit_region_spatial_len 0#usize 1#usize (by decide)
  have hSendLen := (regionLenMatches_exact outOfBoxPeer.sendRegion 1#usize).2 hSendSpatial
  have hRecvLen := (regionLenMatches_exact outOfBoxPeer.recvRegion 1#usize).2 hRecvSpatial
  have hSendOffsetZero : validate_region_offsets outOfBoxSourceLayout.localRanges
      outOfBoxSourceLayout.localShapeMemory outOfBoxSourceLayout.permAxes
      outOfBoxSourceLayout.localLen outOfBoxSourceLayout.storageLen outOfBoxPeer.sendRegion
      0#usize = ok (.Ok ()) := by
    apply validate_region_offsets_extra_zero
    all_goals simp [outOfBoxSourceLayout, outOfBoxPeer, singletonAxisRange]
  have hRecvOffsetZero : validate_region_offsets outOfBoxSourceLayout.localRanges
      outOfBoxSourceLayout.localShapeMemory outOfBoxSourceLayout.permAxes
      outOfBoxSourceLayout.localLen outOfBoxSourceLayout.storageLen outOfBoxPeer.recvRegion
      0#usize = ok (.Ok ()) := by
    apply validate_region_offsets_extra_zero
    all_goals simp [outOfBoxSourceLayout, outOfBoxPeer, singletonAxisRange]
  have hSendOffsetZeroBool :=
    (regionOffsetsValid_exact outOfBoxSourceLayout outOfBoxPeer.sendRegion 0#usize).2
      hSendOffsetZero
  have hRecvOffsetZeroBool :=
    (regionOffsetsValid_exact outOfBoxSourceLayout outOfBoxPeer.recvRegion 0#usize).2
      hRecvOffsetZero
  have hAtZero := mkVerifiedPlanPeer_regionBoundsOk outOfBoxSourceLayout
    outOfBoxSourceLayout 0#usize outOfBoxPeer
    ⟨hSendLen, hSendOffsetZeroBool⟩ ⟨hRecvLen, hRecvOffsetZeroBool⟩
  have hSendOffsetOne : regionOffsetsValid outOfBoxSourceLayout outOfBoxPeer.sendRegion
      1#usize = false := by
    cases hvalid : regionOffsetsValid outOfBoxSourceLayout outOfBoxPeer.sendRegion 1#usize with
    | false => rfl
    | true =>
      have hok := (regionOffsetsValid_exact outOfBoxSourceLayout outOfBoxPeer.sendRegion
        1#usize).1 hvalid
      rw [out_of_box_send_offsets_rejected] at hok
      have hinner := Result.ok_injective hok
      cases hinner
  refine ⟨hAtZero, hSendOffsetOne, ?_⟩
  change (regionLenMatches outOfBoxPeer.sendRegion 1#usize &&
    regionLenMatches outOfBoxPeer.recvRegion 1#usize &&
    regionOffsetsValid outOfBoxSourceLayout outOfBoxPeer.sendRegion 1#usize &&
    regionOffsetsValid outOfBoxSourceLayout outOfBoxPeer.recvRegion 1#usize) = false
  rw [hSendLen, hRecvLen, hSendOffsetOne]
  simp

/-! ## `build_fused_transpose_plan` -/

/-- For any layout with `0 < L.localLen`, `L.stride a * L.ext a ≤ L.localLen`. -/
private lemma pf_stride_mul_ext_le {N : ℕ} (L : Layout N) (hpos : 0 < L.localLen) (a : Fin N) :
    L.stride a * L.ext a ≤ L.localLen := by
  have hext : ∀ b : Fin N, 0 < L.ext b := Layout.ext_pos L hpos
  let p : Fin N := L.perm.symm a
  have ha : L.perm p = a := Equiv.apply_symm_apply _ _
  rw [← ha, Layout.stride_perm, Layout.localLen_eq_memProd]
  let S : Finset (Fin N) := Finset.univ.filter (fun q : Fin N => q < p)
  have hp_not_mem : p ∉ S := by simp [S]
  have hsub : insert p S ⊆ Finset.univ := Finset.subset_univ _
  have hprod_le : ∏ q ∈ insert p S, L.memExt q ≤ ∏ q ∈ Finset.univ, L.memExt q := by
    rw [← Finset.prod_sdiff hsub]
    have hge1 : 1 ≤ ∏ q ∈ Finset.univ \ insert p S, L.memExt q :=
      Finset.one_le_prod fun q _ => hext (L.perm q)
    exact Nat.le_mul_of_pos_left _ hge1
  rw [Finset.prod_insert hp_not_mem, Nat.mul_comm] at hprod_le
  exact hprod_le

private lemma pf_take_prod_eq_stride {N : ℕ} (L : Layout N) (shape : Slice Std.Usize)
    (hshape : vals shape = List.ofFn L.memExt) (p : Fin N) :
    ((vals shape).take p.val).prod = L.stride (L.perm p) := by
  rw [hshape, Layout.stride_perm]
  have htake : (List.ofFn L.memExt).take p.val =
      List.ofFn (fun q : Fin p.val => L.memExt ⟨q.val, lt_trans q.isLt p.isLt⟩) := by
    apply List.ext_getElem
    · simp
    · intro i hi1 hi2
      simp only [List.getElem_take, List.getElem_ofFn]
  rw [htake, List.prod_ofFn]
  refine Finset.prod_bij (fun (q : Fin p.val) _ => (⟨q.val, lt_trans q.isLt p.isLt⟩ : Fin N))
    (fun q _ => by simp only [Finset.mem_filter, Finset.mem_univ, true_and, Fin.lt_def]; exact q.isLt)
    (fun q1 _ q2 _ h => Fin.ext (by simpa using congrArg Fin.val h))
    (fun q hq => by
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, Fin.lt_def] at hq
      exact ⟨⟨q.val, hq⟩, Finset.mem_univ _, rfl⟩)
    (fun _ _ => rfl)

private lemma pf_take_prod_le_localLen {N : ℕ} (L : Layout N) (hpos : 0 < L.localLen)
    (shape : Slice Std.Usize) (hshape : vals shape = List.ofFn L.memExt)
    (p : ℕ) (hp : p + 1 < N) :
    ((vals shape).take (p + 1)).prod ≤ L.localLen := by
  have htake := pf_take_prod_eq_stride L shape hshape ⟨p + 1, hp⟩
  rw [htake]
  have h1 := pf_stride_mul_ext_le L hpos (L.perm ⟨p + 1, hp⟩)
  have he : 0 < L.ext (L.perm ⟨p + 1, hp⟩) := Layout.ext_pos L hpos _
  exact Nat.le_trans (Nat.le_mul_of_pos_right _ he) h1

/-- `write_logical_strides` is panic-free on equal-length slices and preserves `out.length`. -/
private lemma pf_wls_total (mem_shape perm out : Slice Std.Usize)
    (hm : mem_shape.length = perm.length) (ho : out.length = perm.length) :
    write_logical_strides mem_shape perm out ⦃ res out' =>
      out'.length = perm.length ∧ ∀ e, res = .Err e → e = .PreparationFailed ⦄ := by
  unfold write_logical_strides write_logical_strides_loop
  apply loop.spec_decr_nat
    (measure := fun st : Slice Std.Usize × Std.Usize × Std.Usize => perm.length - st.2.2.val)
    (inv := fun st => st.1.length = perm.length ∧ st.2.2.val ≤ perm.length)
  · rintro ⟨o, stride, pos⟩ ⟨hol, hpos⟩
    dsimp only at hol hpos
    unfold write_logical_strides_loop.body
    by_cases hlt : pos.val < perm.length
    · simp only [show pos < Slice.len perm by rw [pc_lt_len]; exact hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec perm pos hlt)
      rintro ax rfl
      by_cases hge : perm.val[pos.val] >= Slice.len perm
      · simp only [hge, ↓reduceIte]
        exact (WP.spec_ok _).2 ⟨hol, fun _ h => by cases h; rfl⟩
      · have hax : (perm.val[pos.val]).val < o.length := by
          have h1 : ¬ (Slice.len perm).val ≤ (perm.val[pos.val]).val := hge
          rw [Slice.len_val] at h1
          omega
        simp only [hge, ↓reduceIte]
        apply WP.spec_bind (Slice.index_mut_usize_spec o (perm.val[pos.val]) hax)
        rintro ⟨_, back⟩ ⟨-, rfl⟩
        have := pc_len_le perm
        apply WP.spec_bind (Usize.add_spec (x := pos) (y := 1#usize) (by simp; omega))
        intro p1 hp1
        have hp1' : p1.val = pos.val + 1 := by simpa using hp1
        have hsetLen : (o.set (perm.val[pos.val]) stride).length = perm.length := by
          simpa using hol
        by_cases hnx : p1 < Slice.len perm
        · simp only [hnx, ↓reduceIte]
          apply WP.spec_bind (Slice.index_usize_spec mem_shape pos (by omega))
          intro d _
          apply WP.spec_bind (pc_lift _)
          rintro c rfl
          cases Usize.checked_mul stride d with
          | none =>
            exact (WP.spec_ok _).2 ⟨hsetLen, fun _ h => by cases h; rfl⟩
          | some next =>
            apply (WP.spec_ok _).2; dsimp only
            exact ⟨⟨hsetLen, by omega⟩, by omega⟩
        · simp only [hnx, ↓reduceIte]
          apply (WP.spec_ok _).2; dsimp only
          exact ⟨⟨hsetLen, by omega⟩, by omega⟩
    · simp only [show ¬ pos < Slice.len perm by rw [pc_lt_len]; exact hlt, ↓reduceIte]
      exact (WP.spec_ok _).2 ⟨hol, fun _ h => by cases h⟩
  · exact ⟨ho, by simp⟩

/-- Exact refinement of `write_logical_strides` against `Layout.stride`. -/
private lemma pf_wls_exact {N : ℕ} (L : Layout N) (mem_shape perm out : Slice Std.Usize)
    (hpos : 0 < L.localLen) (hmax : L.localLen ≤ Usize.max)
    (hshape : vals mem_shape = List.ofFn L.memExt)
    (hperm : vals perm = permVals L.perm)
    (hout : out.length = N) :
    write_logical_strides mem_shape perm out ⦃ res out' =>
      res = .Ok () ∧ out'.length = N ∧
      ∀ a : Fin N, (vals out')[a.val]! = L.stride a ⦄ := by
  have hpl : perm.length = N := by rw [← pc_vals_length, hperm]; simp [permVals]
  have hml : mem_shape.length = N := by rw [← pc_vals_length, hshape]; simp
  have hpv : ∀ p : Fin N, (vals perm)[p.val]! = (L.perm p).val := fun p => by
    rw [hperm, permVals, pc_ofFn_get _ _ p.isLt]
  unfold write_logical_strides write_logical_strides_loop
  apply loop.spec_decr_nat
    (measure := fun st : Slice Std.Usize × Std.Usize × Std.Usize => N - st.2.2.val)
    (inv := fun st => st.1.length = N ∧ st.2.2.val ≤ N ∧
      (st.2.2.val < N → st.2.1.val = ((vals mem_shape).take st.2.2.val).prod) ∧
      ∀ a : Fin N, (L.perm.symm a).val < st.2.2.val → (vals st.1)[a.val]! = L.stride a)
  · rintro ⟨o, stride, pos⟩ ⟨hol, hposLe, hstr, hent⟩
    dsimp only at hol hposLe hstr hent
    unfold write_logical_strides_loop.body
    by_cases hlt : pos.val < N
    · have hlt' : pos.val < perm.length := by omega
      simp only [show pos < Slice.len perm by rw [pc_lt_len]; exact hlt', ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec perm pos hlt')
      rintro ax rfl
      have hax : (perm.val[pos.val]).val = (L.perm ⟨pos.val, hlt⟩).val := by
        rw [← pc_vals_get perm pos.val hlt']
        exact hpv ⟨pos.val, hlt⟩
      have haxl : (perm.val[pos.val]).val < o.length := by
        rw [hax, hol]; exact (L.perm _).isLt
      have hnotge : ¬ (perm.val[pos.val] >= Slice.len perm) := by
        intro hge
        have h1 : (Slice.len perm).val ≤ (perm.val[pos.val]).val := hge
        rw [Slice.len_val] at h1
        omega
      simp only [hnotge, ↓reduceIte]
      apply WP.spec_bind (Slice.index_mut_usize_spec o (perm.val[pos.val]) haxl)
      rintro ⟨_, back⟩ ⟨-, rfl⟩
      have hent' : ∀ a : Fin N, (L.perm.symm a).val < pos.val + 1 →
          (vals (o.set (perm.val[pos.val]) stride))[a.val]! = L.stride a := by
        intro a ha
        rw [pc_vals_set, pc_set_get _ _ _ _ (by rw [pc_vals_length]; exact haxl), hax]
        by_cases heq : a = L.perm ⟨pos.val, hlt⟩
        · subst heq
          simp only [↓reduceIte, hstr hlt]
          exact pf_take_prod_eq_stride L mem_shape hshape ⟨pos.val, hlt⟩
        · have hne : a.val ≠ (L.perm ⟨pos.val, hlt⟩).val := fun h => heq (Fin.ext h)
          have hne' : (L.perm.symm a).val ≠ pos.val := fun h =>
            heq (by rw [← L.perm.apply_symm_apply a]; exact congrArg L.perm (Fin.ext h))
          rw [ite_eq_right hne]
          exact hent a (by omega)
      have := pc_len_le perm
      apply WP.spec_bind (Usize.add_spec (x := pos) (y := 1#usize) (by simp; omega))
      intro p1 hp1
      have hp1' : p1.val = pos.val + 1 := by simpa using hp1
      by_cases hnx : p1 < Slice.len perm
      · have hnx' : pos.val + 1 < N := by rw [pc_lt_len] at hnx; omega
        simp only [hnx, ↓reduceIte]
        have hps : pos.val < mem_shape.length := by omega
        apply WP.spec_bind (Slice.index_usize_spec mem_shape pos hps)
        rintro d rfl
        apply WP.spec_bind (pc_lift _)
        rintro c rfl
        have htake : ((vals mem_shape).take (pos.val + 1)).prod =
            stride.val * (mem_shape.val[pos.val]).val := by
          rw [List.prod_take_succ _ _ (by rw [pc_vals_length]; exact hps), hstr hlt, pc_vals_get']
        have hfit := Nat.le_trans (pf_take_prod_le_localLen L hpos mem_shape hshape pos.val hnx') hmax
        have hck := Usize.checked_mul_bv_spec stride mem_shape.val[pos.val]
        cases h : Usize.checked_mul stride mem_shape.val[pos.val] with
        | none =>
          rw [h] at hck
          omega
        | some next =>
          rw [h] at hck
          apply (WP.spec_ok _).2
          dsimp only
          refine ⟨⟨by simpa using hol, by omega, fun _ => ?_, ?_⟩, by omega⟩
          · rw [hp1', htake]; exact hck.2.1
          · rw [hp1']; exact hent'
      · have hnx' : ¬ pos.val + 1 < N := by rw [pc_lt_len] at hnx; omega
        simp only [hnx, ↓reduceIte]
        apply (WP.spec_ok _).2
        dsimp only
        refine ⟨⟨by simpa using hol, by omega, fun h => absurd h (by omega), ?_⟩, by omega⟩
        rw [hp1']; exact hent'
    · simp only [show ¬ pos < Slice.len perm by rw [pc_lt_len]; omega, ↓reduceIte]
      refine (WP.spec_ok _).2 ⟨rfl, hol, fun a => hent a (by have := (L.perm.symm a).isLt; omega)⟩
  · exact ⟨hout, by simp, fun _ => by simp, fun _ h => absurd h (Nat.not_lt_zero _)⟩

/-- `fuse_transpose_axes` is panic-free on equal-length slices and preserves output slice lengths. -/
private lemma pf_fuse_total (logical_shape dst_perm src_ls dst_ls extents src_strides dst_strides :
    Slice Std.Usize)
    (h1 : logical_shape.length = dst_perm.length) (h2 : src_ls.length = dst_perm.length)
    (h3 : dst_ls.length = dst_perm.length) (h4 : extents.length = dst_perm.length)
    (h5 : src_strides.length = dst_perm.length) (h6 : dst_strides.length = dst_perm.length) :
    fuse_transpose_axes logical_shape dst_perm src_ls dst_ls extents src_strides dst_strides ⦃
      res ext' src' dst' =>
        ext'.length = dst_perm.length ∧ src'.length = dst_perm.length ∧
        dst'.length = dst_perm.length ∧
        (∀ r, res = .Ok r → r.val ≤ dst_perm.length) ∧
        (∀ e, res = .Err e → e = .PreparationFailed) ⦄ := by
  unfold fuse_transpose_axes fuse_transpose_axes_loop
  apply loop.spec_decr_nat
    (measure := fun st : Slice Std.Usize × Slice Std.Usize × Slice Std.Usize × Std.Usize × Std.Usize =>
      dst_perm.length - st.2.2.2.2.val)
    (inv := fun st =>
      st.1.length = dst_perm.length ∧ st.2.1.length = dst_perm.length ∧
      st.2.2.1.length = dst_perm.length ∧ st.2.2.2.1.val ≤ st.2.2.2.2.val ∧
      st.2.2.2.2.val ≤ dst_perm.length)
  · rintro ⟨ext, ss, ds, rank, pos⟩ ⟨he, hs, hd, hrp, hpn⟩
    dsimp only at he hs hd hrp hpn
    unfold fuse_transpose_axes_loop.body
    by_cases hlt : pos.val < dst_perm.length
    · simp only [show pos < Slice.len dst_perm by rw [pc_lt_len]; exact hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec dst_perm pos hlt)
      rintro ax rfl
      by_cases hge : dst_perm.val[pos.val] >= Slice.len dst_perm
      · simp only [hge, ↓reduceIte]
        exact (WP.spec_ok _).2 ⟨he, hs, hd, (fun _ h => by cases h), (fun _ h => by cases h; rfl)⟩
      · have hax : (dst_perm.val[pos.val]).val < dst_perm.length := by
          have h1' : ¬ (Slice.len dst_perm).val ≤ (dst_perm.val[pos.val]).val := hge
          rw [Slice.len_val] at h1'; omega
        have haxSh : (dst_perm.val[pos.val]).val < logical_shape.length := by omega
        have haxS : (dst_perm.val[pos.val]).val < src_ls.length := by omega
        have haxD : (dst_perm.val[pos.val]).val < dst_ls.length := by omega
        simp only [hge, ↓reduceIte]
        apply WP.spec_bind (Slice.index_usize_spec logical_shape (dst_perm.val[pos.val]) haxSh)
        intro extv _
        by_cases h0 : extv = 0#usize
        · simp only [h0, ↓reduceIte]
          exact (WP.spec_ok _).2 ⟨he, hs, hd, (fun _ h => by cases h), (fun _ h => by cases h; rfl)⟩
        · rw [ite_eq_right h0]
          have := pc_len_le dst_perm
          by_cases hgt1 : extv > 1#usize
          · simp only [hgt1, ↓reduceIte]
            apply WP.spec_bind (Slice.index_usize_spec src_ls (dst_perm.val[pos.val]) haxS)
            intro ssv _
            apply WP.spec_bind (Slice.index_usize_spec dst_ls (dst_perm.val[pos.val]) haxD)
            intro dsv _
            have push_spec :
                (do
                  let s ← Slice.update ext rank extv
                  let s1 ← Slice.update ss rank ssv
                  let s2 ← Slice.update ds rank dsv
                  let rank1 ← rank + 1#usize
                  let pos1 ← pos + 1#usize
                  ok (ControlFlow.cont (s, s1, s2, rank1, pos1) :
                    ControlFlow ((Slice Std.Usize) × (Slice Std.Usize) × (Slice Std.Usize) ×
                      Std.Usize × Std.Usize)
                    ((core.result.Result Std.Usize TransposeKernelError) × (Slice Std.Usize) ×
                      (Slice Std.Usize) × (Slice Std.Usize)))) ⦃ fun cf => match cf with
                    | ControlFlow.cont st' =>
                      (st'.1.length = dst_perm.length ∧ st'.2.1.length = dst_perm.length ∧
                       st'.2.2.1.length = dst_perm.length ∧ st'.2.2.2.1.val ≤ st'.2.2.2.2.val ∧
                       st'.2.2.2.2.val ≤ dst_perm.length) ∧
                      dst_perm.length - st'.2.2.2.2.val < dst_perm.length - pos.val
                    | ControlFlow.done _ => False ⦄ := by
              apply WP.spec_bind (Slice.update_spec ext rank _ (by omega))
              rintro s1 rfl
              apply WP.spec_bind (Slice.update_spec ss rank _ (by omega))
              rintro s2 rfl
              apply WP.spec_bind (Slice.update_spec ds rank _ (by omega))
              rintro s3 rfl
              apply WP.spec_bind (Usize.add_spec (x := rank) (y := 1#usize) (by simp; omega))
              intro r1 hr1
              have hr1' : r1.val = rank.val + 1 := by simpa using hr1
              apply WP.spec_bind (Usize.add_spec (x := pos) (y := 1#usize) (by simp; omega))
              intro p1 hp1
              have hp1' : p1.val = pos.val + 1 := by simpa using hp1
              apply (WP.spec_ok _).2; dsimp only
              exact ⟨⟨by simpa using he, by simpa using hs, by simpa using hd,
                by omega, by omega⟩, by omega⟩
            by_cases hrpos : rank > 0#usize
            · simp only [hrpos, ↓reduceIte]
              have hrgt0 : 0 < rank.val := by simpa using hrpos
              apply WP.spec_bind (Usize.sub_spec (x := rank) (y := 1#usize) (by simp; omega))
              intro prev hprev
              have hprev' : prev.val = rank.val - 1 := by simpa using hprev.1
              apply WP.spec_bind (Slice.index_usize_spec ext prev (by omega))
              intro pext _
              apply WP.spec_bind (Slice.index_usize_spec ss prev (by omega))
              intro pss _
              apply WP.spec_bind (pc_lift _)
              rintro o rfl
              cases Usize.checked_mul pss pext with
              | none =>
                exact (WP.spec_ok _).2 ⟨he, hs, hd, (fun _ h => by cases h), (fun _ h => by cases h; rfl)⟩
              | some v =>
                apply WP.spec_bind (Slice.index_usize_spec ds prev (by omega))
                intro pds _
                apply WP.spec_bind (pc_lift _)
                rintro o1 rfl
                cases Usize.checked_mul pds pext with
                | none =>
                  exact (WP.spec_ok _).2 ⟨he, hs, hd, (fun _ h => by cases h), (fun _ h => by cases h; rfl)⟩
                | some v1 =>
                  dsimp only
                  by_cases hsm : ssv = v
                  · rw [ite_eq_left hsm]
                    by_cases hdm : dsv = v1
                    · rw [ite_eq_left hdm]
                      apply WP.spec_bind (pc_lift _)
                      rintro o2 rfl
                      cases Usize.checked_mul pext extv with
                      | none =>
                        exact (WP.spec_ok _).2 ⟨he, hs, hd, (fun _ h => by cases h), (fun _ h => by cases h; rfl)⟩
                      | some v2 =>
                        apply WP.spec_bind (Slice.update_spec ext prev v2 (by omega))
                        rintro s1 rfl
                        apply WP.spec_bind (Usize.add_spec (x := pos) (y := 1#usize) (by simp; omega))
                        intro p1 hp1
                        have hp1' : p1.val = pos.val + 1 := by simpa using hp1
                        apply (WP.spec_ok _).2; dsimp only
                        exact ⟨⟨by simpa using he, hs, hd, by omega, by omega⟩, by omega⟩
                    · rw [ite_eq_right hdm]
                      exact WP.spec_mono push_spec (by rintro (st | res) h; exact h; exact False.elim h)
                  · rw [ite_eq_right hsm]
                    exact WP.spec_mono push_spec (by rintro (st | res) h; exact h; exact False.elim h)
            · simp only [hrpos, ↓reduceIte]
              exact WP.spec_mono push_spec (by rintro (st | res) h; exact h; exact False.elim h)
          · simp only [hgt1, ↓reduceIte]
            apply WP.spec_bind (Usize.add_spec (x := pos) (y := 1#usize) (by simp; omega))
            intro p1 hp1
            have hp1' : p1.val = pos.val + 1 := by simpa using hp1
            apply (WP.spec_ok _).2; dsimp only
            exact ⟨⟨he, hs, hd, by omega, by omega⟩, by omega⟩
    · simp only [show ¬ pos < Slice.len dst_perm by rw [pc_lt_len]; exact hlt, ↓reduceIte]
      exact (WP.spec_ok _).2 ⟨he, hs, hd, (fun r h => by cases h; omega), (fun _ h => by cases h)⟩
  · exact ⟨h4, h5, h6, by simp, by simp⟩

/-- Exact refinement of `fuse_transpose_axes` against `Algorithm.Transpose.fuseAxes`. -/
private lemma pf_fuse_exact {N : ℕ} (Ls Ld : Layout N) (hbox : SameBox Ls Ld)
    (hpos : 0 < Ls.localLen) (hmax : Ls.localLen ≤ Usize.max)
    (logical_shape dst_perm src_ls dst_ls extents src_strides dst_strides : Slice Std.Usize)
    (hshape : vals logical_shape = List.ofFn Ls.ext)
    (hdp : vals dst_perm = permVals Ld.perm)
    (hsls_len : src_ls.length = N) (hdls_len : dst_ls.length = N)
    (hsls : ∀ a : Fin N, (vals src_ls)[a.val]! = Ls.stride a)
    (hdls : ∀ a : Fin N, (vals dst_ls)[a.val]! = Ld.stride a)
    (hext_len : extents.length = N) (hss_len : src_strides.length = N)
    (hds_len : dst_strides.length = N) :
    fuse_transpose_axes logical_shape dst_perm src_ls dst_ls extents src_strides dst_strides ⦃
      res ext' src' dst' =>
        ∃ rank, res = .Ok rank ∧ rank.val = (fuseAxes Ls Ld).length ∧
          ext'.length = N ∧ src'.length = N ∧ dst'.length = N ∧
          ∀ k < (fuseAxes Ls Ld).length,
            (vals ext')[k]! = (fuseAxes Ls Ld)[k]!.ext ∧
            (vals src')[k]! = (fuseAxes Ls Ld)[k]!.srcStride ∧
            (vals dst')[k]! = (fuseAxes Ls Ld)[k]!.dstStride ⦄ := by
  have hextPos : ∀ a : Fin N, 0 < Ls.ext a := Layout.ext_pos Ls hpos
  have hshLen : logical_shape.length = N := by rw [← pc_vals_length, hshape]; simp
  have hdpLen : dst_perm.length = N := by rw [← pc_vals_length, hdp]; simp [permVals]
  have hposD : 0 < Ld.localLen := by rwa [← hbox.localLen_eq]
  have hssPos : ∀ a : Fin N, 0 < Ls.stride a := fun a =>
    Nat.pos_of_ne_zero (Finset.prod_ne_zero_iff.mpr fun q _ => Nat.ne_of_gt (hextPos (Ls.perm q)))
  have hSbound : ∀ a : Fin N, Ls.stride a * Ls.ext a ≤ Ls.localLen :=
    fun a => pf_stride_mul_ext_le Ls hpos a
  have hDbound : ∀ a : Fin N, Ld.stride a * Ls.ext a ≤ Ls.localLen := fun a => by
    rw [hbox.ext_eq a, hbox.localLen_eq]
    exact pf_stride_mul_ext_le Ld hposD a
  let accAt : ℕ → List FusedAxis := fun k =>
    ((rawAxisTriples Ls Ld).take k).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) []
  have haccStep : ∀ (k : ℕ) (hk : k < N),
      accAt (k + 1) = fuseStep (accAt k) (Ls.ext (Ld.perm ⟨k, hk⟩))
        (Ls.stride (Ld.perm ⟨k, hk⟩)) (Ld.stride (Ld.perm ⟨k, hk⟩)) := by
    intro k hk
    simp only [accAt]
    rw [List.take_succ_eq_append_getElem (by simp [rawAxisTriples]; omega), List.foldl_append]
    simp [rawAxisTriples]
  have haccBound : ∀ k ≤ N,
      ∀ a ∈ accAt k, 0 < a.srcStride ∧ a.srcStride * a.ext ≤ Ls.localLen ∧
        a.dstStride * a.ext ≤ Ls.localLen := by
    intro k
    induction k with
    | zero => intro _ a ha; simp [accAt] at ha
    | succ k ih =>
      intro hk
      rw [haccStep k (by omega)]
      have hprev := ih (by omega)
      set ax := Ld.perm ⟨k, by omega⟩
      unfold fuseStep
      by_cases hle : Ls.ext ax ≤ 1
      · simp only [hle, ↓reduceIte]; exact hprev
      · simp only [hle, ↓reduceIte]
        cases hrev : (accAt k).reverse with
        | nil =>
          intro a ha; simp only [List.mem_singleton] at ha; subst ha
          exact ⟨hssPos ax, hSbound ax, hDbound ax⟩
        | cons last revInit =>
          have haccEq : accAt k = revInit.reverse ++ [last] := by
            have := congrArg List.reverse hrev; simpa [List.reverse_cons] using this
          by_cases hm : Ls.stride ax = last.srcStride * last.ext ∧
              Ld.stride ax = last.dstStride * last.ext
          · simp only [hm.1, hm.2, and_self, ↓reduceIte]
            intro a ha; simp only [List.mem_append, List.mem_singleton] at ha
            rcases ha with ha | rfl
            · exact hprev a (by rw [haccEq]; exact List.mem_append_left _ ha)
            · have hl := hprev last (by rw [haccEq]; simp)
              refine ⟨hl.1, ?_, ?_⟩
              · rw [← Nat.mul_assoc, ← hm.1]; exact hSbound ax
              · rw [← Nat.mul_assoc, ← hm.2]; exact hDbound ax
          · simp only [hm, ↓reduceIte]
            intro a ha; simp only [List.mem_append, List.mem_singleton] at ha
            rcases ha with ha | rfl
            · exact hprev a ha
            · exact ⟨hssPos ax, hSbound ax, hDbound ax⟩
  have haccLen : ∀ k ≤ N, (accAt k).length ≤ k := by
    intro k
    induction k with
    | zero => intro _; simp [accAt]
    | succ k ih =>
      intro hk
      rw [haccStep k (by omega)]
      exact Nat.le_trans (fuseStep_length_le _ _ _ _) (Nat.add_le_add_right (ih (by omega)) 1)
  unfold fuse_transpose_axes fuse_transpose_axes_loop
  apply loop.spec_decr_nat
    (measure := fun st : Slice Std.Usize × Slice Std.Usize × Slice Std.Usize × Std.Usize × Std.Usize =>
      N - st.2.2.2.2.val)
    (inv := fun st =>
      st.1.length = N ∧ st.2.1.length = N ∧ st.2.2.1.length = N ∧
      st.2.2.2.2.val ≤ N ∧
      st.2.2.2.1.val = (accAt st.2.2.2.2.val).length ∧
      ∀ k < (accAt st.2.2.2.2.val).length,
        (vals st.1)[k]! = (accAt st.2.2.2.2.val)[k]!.ext ∧
        (vals st.2.1)[k]! = (accAt st.2.2.2.2.val)[k]!.srcStride ∧
        (vals st.2.2.1)[k]! = (accAt st.2.2.2.2.val)[k]!.dstStride)
  · rintro ⟨ext, ss, ds, rank, pos⟩ ⟨he, hs, hd, hpn, hrank, hent⟩
    dsimp only at he hs hd hpn hrank hent
    unfold fuse_transpose_axes_loop.body
    by_cases hlt : pos.val < N
    · have hlt' : pos.val < dst_perm.length := by omega
      simp only [show pos < Slice.len dst_perm by rw [pc_lt_len]; exact hlt', ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec dst_perm pos hlt')
      rintro ax rfl
      let axFin : Fin N := Ld.perm ⟨pos.val, hlt⟩
      have haxVal : (dst_perm.val[pos.val]).val = axFin.val := by
        rw [← pc_vals_get dst_perm pos.val hlt', hdp, permVals, pc_ofFn_get _ _ hlt]
      have hnotge : ¬ (dst_perm.val[pos.val] >= Slice.len dst_perm) := by
        intro hge
        have h1' : (Slice.len dst_perm).val ≤ (dst_perm.val[pos.val]).val := hge
        rw [Slice.len_val] at h1'
        have := axFin.isLt; omega
      simp only [hnotge, ↓reduceIte]
      have haxSh : (dst_perm.val[pos.val]).val < logical_shape.length := by
        rw [haxVal, hshLen]; exact axFin.isLt
      apply WP.spec_bind (Slice.index_usize_spec logical_shape (dst_perm.val[pos.val]) haxSh)
      intro extv hextv
      have hextVal : extv.val = Ls.ext axFin := by
        rw [hextv, ← pc_vals_get logical_shape _ haxSh, haxVal, hshape, pc_ofFn_get _ _ axFin.isLt]
      have hnot0 : extv ≠ 0#usize := by
        intro h0
        have h1 := congrArg UScalar.val h0
        have h2 := hextPos axFin
        simp at h1
        omega
      rw [ite_eq_right hnot0]
      have haccNext : accAt (pos.val + 1) =
          fuseStep (accAt pos.val) (Ls.ext axFin) (Ls.stride axFin) (Ld.stride axFin) :=
        haccStep pos.val hlt
      have hrankLe : rank.val ≤ pos.val := by rw [hrank]; exact haccLen pos.val (by omega)
      have := pc_len_le dst_perm
      by_cases hgt1 : 1 < Ls.ext axFin
      · have hgt1' : extv > 1#usize := by
          change 1 < extv.val; omega
        rw [ite_eq_left hgt1']
        have haxS : (dst_perm.val[pos.val]).val < src_ls.length := by
          rw [haxVal, hsls_len]; exact axFin.isLt
        have haxD : (dst_perm.val[pos.val]).val < dst_ls.length := by
          rw [haxVal, hdls_len]; exact axFin.isLt
        apply WP.spec_bind (Slice.index_usize_spec src_ls (dst_perm.val[pos.val]) haxS)
        intro ssv hssv
        apply WP.spec_bind (Slice.index_usize_spec dst_ls (dst_perm.val[pos.val]) haxD)
        intro dsv hdsv
        have hssVal : ssv.val = Ls.stride axFin := by
          rw [hssv, ← pc_vals_get src_ls _ haxS, haxVal]; exact hsls axFin
        have hdsVal : dsv.val = Ld.stride axFin := by
          rw [hdsv, ← pc_vals_get dst_ls _ haxD, haxVal]; exact hdls axFin
        have push_ok :
            accAt (pos.val + 1) = accAt pos.val ++ [⟨Ls.ext axFin, Ls.stride axFin, Ld.stride axFin⟩] →
            (do
              let s ← Slice.update ext rank extv
              let s1 ← Slice.update ss rank ssv
              let s2 ← Slice.update ds rank dsv
              let rank1 ← rank + 1#usize
              let pos1 ← pos + 1#usize
              ok (ControlFlow.cont (s, s1, s2, rank1, pos1) :
                ControlFlow ((Slice Std.Usize) × (Slice Std.Usize) × (Slice Std.Usize) ×
                  Std.Usize × Std.Usize)
                ((core.result.Result Std.Usize TransposeKernelError) × (Slice Std.Usize) ×
                  (Slice Std.Usize) × (Slice Std.Usize)))) ⦃ fun cf => match cf with
                | ControlFlow.cont st' =>
                  (st'.1.length = N ∧ st'.2.1.length = N ∧ st'.2.2.1.length = N ∧
                   st'.2.2.2.2.val ≤ N ∧ st'.2.2.2.1.val = (accAt st'.2.2.2.2.val).length ∧
                   ∀ k < (accAt st'.2.2.2.2.val).length,
                     (vals st'.1)[k]! = (accAt st'.2.2.2.2.val)[k]!.ext ∧
                     (vals st'.2.1)[k]! = (accAt st'.2.2.2.2.val)[k]!.srcStride ∧
                     (vals st'.2.2.1)[k]! = (accAt st'.2.2.2.2.val)[k]!.dstStride) ∧
                  N - st'.2.2.2.2.val < N - pos.val
                | ControlFlow.done _ => False ⦄ := by
          intro hpush
          apply WP.spec_bind (Slice.update_spec ext rank _ (by omega))
          rintro s1 rfl
          apply WP.spec_bind (Slice.update_spec ss rank _ (by omega))
          rintro s2 rfl
          apply WP.spec_bind (Slice.update_spec ds rank _ (by omega))
          rintro s3 rfl
          apply WP.spec_bind (Usize.add_spec (x := rank) (y := 1#usize) (by simp; omega))
          intro r1 hr1
          have hr1' : r1.val = rank.val + 1 := by simpa using hr1
          apply WP.spec_bind (Usize.add_spec (x := pos) (y := 1#usize) (by simp; omega))
          intro p1 hp1
          have hp1' : p1.val = pos.val + 1 := by simpa using hp1
          apply (WP.spec_ok _).2; dsimp only
          refine ⟨⟨by simpa using he, by simpa using hs, by simpa using hd, by omega, ?_, ?_⟩, by omega⟩
          · rw [hr1', hp1', hpush, List.length_append, List.length_singleton, hrank]
          · intro k hk
            rw [hp1', hpush] at hk ⊢
            rw [pc_vals_set, pc_vals_set, pc_vals_set,
              pc_set_get _ _ _ _ (by rw [pc_vals_length]; omega),
              pc_set_get _ _ _ _ (by rw [pc_vals_length]; omega),
              pc_set_get _ _ _ _ (by rw [pc_vals_length]; omega)]
            by_cases hkr : k = rank.val
            · subst hkr
              rw [getElem!_pos (accAt pos.val ++ _) rank.val hk,
                List.getElem_append_right (by omega)]
              simp [hrank, hextVal, hssVal, hdsVal]
            · have hklt : k < (accAt pos.val).length := by
                simp only [List.length_append, List.length_singleton] at hk; omega
              rw [ite_eq_right hkr, ite_eq_right hkr, ite_eq_right hkr,
                getElem!_pos (accAt pos.val ++ _) k hk, List.getElem_append_left hklt,
                ← getElem!_pos (accAt pos.val) k hklt]
              exact hent k hklt
        by_cases hrpos : 0 < rank.val
        · have hrpos' : rank > 0#usize := by simpa using hrpos
          simp only [hrpos', ↓reduceIte]
          apply WP.spec_bind (Usize.sub_spec (x := rank) (y := 1#usize) (by simp; omega))
          intro prev hprev
          have hprev' : prev.val = rank.val - 1 := by simpa using hprev.1
          have hprevLt : prev.val < (accAt pos.val).length := by omega
          apply WP.spec_bind (Slice.index_usize_spec ext prev (by omega))
          intro pext hpext
          apply WP.spec_bind (Slice.index_usize_spec ss prev (by omega))
          intro pss hpss
          apply WP.spec_bind (pc_lift _)
          rintro o rfl
          have haccNe : accAt pos.val ≠ [] := by intro hn; rw [hn] at hrank; simp at hrank; omega
          cases hrev : (accAt pos.val).reverse with
          | nil => exact absurd (List.reverse_eq_nil_iff.mp hrev) haccNe
          | cons last revInit =>
            have haccEq : accAt pos.val = revInit.reverse ++ [last] := by
              have := congrArg List.reverse hrev; simpa [List.reverse_cons] using this
            have hrevLen : revInit.length = prev.val := by
              have := congrArg List.length haccEq
              simp only [List.length_append, List.length_reverse, List.length_singleton] at this
              omega
            have hlastAt : (accAt pos.val)[prev.val]! = last := by
              rw [getElem!_pos (accAt pos.val) prev.val hprevLt]
              simp only [haccEq]
              rw [List.getElem_append_right (by simp; omega)]
              simp [hrevLen]
            have hprevEnt := hent prev.val hprevLt
            rw [hlastAt] at hprevEnt
            have hpextVal : pext.val = last.ext := by
              rw [hpext, ← pc_vals_get ext prev.val (by omega)]; exact hprevEnt.1
            have hpssVal : pss.val = last.srcStride := by
              rw [hpss, ← pc_vals_get ss prev.val (by omega)]; exact hprevEnt.2.1
            have hlastB := haccBound pos.val (by omega) last (by rw [haccEq]; simp)
            have hck1 := Usize.checked_mul_bv_spec pss pext
            cases hc1 : Usize.checked_mul pss pext with
            | none =>
              rw [hc1] at hck1; rw [hpssVal, hpextVal] at hck1; omega
            | some v =>
              rw [hc1] at hck1
              have hvVal : v.val = last.srcStride * last.ext := by
                rw [hck1.2.1, hpssVal, hpextVal]
              apply WP.spec_bind (Slice.index_usize_spec ds prev (by omega))
              intro pds hpds
              have hpdsVal : pds.val = last.dstStride := by
                rw [hpds, ← pc_vals_get ds prev.val (by omega)]; exact hprevEnt.2.2
              apply WP.spec_bind (pc_lift _)
              rintro o1 rfl
              have hck2 := Usize.checked_mul_bv_spec pds pext
              cases hc2 : Usize.checked_mul pds pext with
              | none =>
                rw [hc2] at hck2; rw [hpdsVal, hpextVal] at hck2; omega
              | some v1 =>
                rw [hc2] at hck2
                have hv1Val : v1.val = last.dstStride * last.ext := by
                  rw [hck2.2.1, hpdsVal, hpextVal]
                dsimp only
                by_cases hsm : Ls.stride axFin = last.srcStride * last.ext
                · have hsm' : ssv = v := UScalar.eq_of_val_eq (by omega)
                  rw [ite_eq_left hsm']
                  by_cases hdm : Ld.stride axFin = last.dstStride * last.ext
                  · have hdm' : dsv = v1 := UScalar.eq_of_val_eq (by omega)
                    rw [ite_eq_left hdm']
                    apply WP.spec_bind (pc_lift _)
                    rintro o2 rfl
                    have hmulLe : last.ext * Ls.ext axFin ≤ Usize.max := by
                      have h1' : last.srcStride * (last.ext * Ls.ext axFin) ≤ Ls.localLen := by
                        rw [← Nat.mul_assoc, ← hsm]; exact hSbound axFin
                      have h2' : last.ext * Ls.ext axFin ≤ last.srcStride * (last.ext * Ls.ext axFin) :=
                        Nat.le_mul_of_pos_left _ hlastB.1
                      omega
                    have hck3 := Usize.checked_mul_bv_spec pext extv
                    cases hc3 : Usize.checked_mul pext extv with
                    | none =>
                      rw [hc3] at hck3; rw [hpextVal, hextVal] at hck3; omega
                    | some v2 =>
                      rw [hc3] at hck3
                      have hv2Val : v2.val = last.ext * Ls.ext axFin := by
                        rw [hck3.2.1, hpextVal, hextVal]
                      apply WP.spec_bind (Slice.update_spec ext prev v2 (by omega))
                      rintro s1 rfl
                      apply WP.spec_bind (Usize.add_spec (x := pos) (y := 1#usize) (by simp; omega))
                      intro p1 hp1
                      have hp1' : p1.val = pos.val + 1 := by simpa using hp1
                      have hcoalEq : accAt (pos.val + 1) =
                          revInit.reverse ++ [{ last with ext := last.ext * Ls.ext axFin }] := by
                        rw [haccNext]
                        unfold fuseStep
                        simp only [show ¬ Ls.ext axFin ≤ 1 by omega, ↓reduceIte, hrev, hsm, hdm,
                          and_self]
                      apply (WP.spec_ok _).2; dsimp only
                      refine ⟨⟨by simpa using he, hs, hd, by omega, ?_, ?_⟩, by omega⟩
                      · rw [hp1', hcoalEq, List.length_append, List.length_reverse,
                          List.length_singleton]; omega
                      · intro k hk
                        rw [hp1', hcoalEq] at hk ⊢
                        rw [pc_vals_set, pc_set_get _ _ _ _ (by rw [pc_vals_length]; omega)]
                        by_cases hkp : k = prev.val
                        · subst hkp
                          rw [ite_eq_left rfl, getElem!_pos (revInit.reverse ++ _) prev.val hk,
                            List.getElem_append_right (by simp; omega)]
                          simp only [List.length_reverse, hrevLen, Nat.sub_self,
                            List.getElem_singleton, hv2Val]
                          exact ⟨trivial, hprevEnt.2.1, hprevEnt.2.2⟩
                        · have hlenAcc : (accAt pos.val).length = revInit.length + 1 := by
                            rw [haccEq, List.length_append, List.length_reverse, List.length_singleton]
                          have hklt : k < revInit.reverse.length := by
                            rw [List.length_reverse]
                            simp only [List.length_append, List.length_reverse,
                              List.length_singleton] at hk
                            omega
                          have hkAcc : k < (accAt pos.val).length := by
                            rw [List.length_reverse] at hklt; omega
                          have hkeq : (accAt pos.val)[k]! = (revInit.reverse ++
                              [{ last with ext := last.ext * Ls.ext axFin }])[k]! := by
                            rw [getElem!_pos (accAt pos.val) k hkAcc,
                              getElem!_pos (revInit.reverse ++ _) k hk]
                            simp only [haccEq]
                            rw [List.getElem_append_left hklt, List.getElem_append_left hklt]
                          rw [ite_eq_right hkp, ← hkeq]
                          exact hent k hkAcc
                  · have hdm' : dsv ≠ v1 := by
                      intro eq; apply hdm; have := congrArg UScalar.val eq; omega
                    rw [ite_eq_right hdm']
                    have hpush : accAt (pos.val + 1) =
                        accAt pos.val ++ [⟨Ls.ext axFin, Ls.stride axFin, Ld.stride axFin⟩] := by
                      rw [haccNext]; unfold fuseStep
                      simp only [show ¬ Ls.ext axFin ≤ 1 by omega, ↓reduceIte, hrev, hdm, and_false]
                    exact WP.spec_mono (push_ok hpush) (by rintro (st | res) h; exact h; exact False.elim h)
                · have hsm' : ssv ≠ v := by
                    intro eq; apply hsm; have := congrArg UScalar.val eq; omega
                  rw [ite_eq_right hsm']
                  have hpush : accAt (pos.val + 1) =
                      accAt pos.val ++ [⟨Ls.ext axFin, Ls.stride axFin, Ld.stride axFin⟩] := by
                    rw [haccNext]; unfold fuseStep
                    simp only [show ¬ Ls.ext axFin ≤ 1 by omega, ↓reduceIte, hrev, hsm, false_and]
                  exact WP.spec_mono (push_ok hpush) (by rintro (st | res) h; exact h; exact False.elim h)
        · have hr0 : rank.val = 0 := by omega
          have hrpos' : ¬ (rank > 0#usize) := by intro h; simp at h; omega
          simp only [hrpos', ↓reduceIte]
          have haccNil : accAt pos.val = [] := List.eq_nil_of_length_eq_zero (by omega)
          have hpush : accAt (pos.val + 1) =
              accAt pos.val ++ [⟨Ls.ext axFin, Ls.stride axFin, Ld.stride axFin⟩] := by
            rw [haccNext, haccNil]; unfold fuseStep
            simp [show ¬ Ls.ext axFin ≤ 1 by omega]
          exact WP.spec_mono (push_ok hpush) (by rintro (st | res) h; exact h; exact False.elim h)
      · have hgt1' : ¬ (extv > 1#usize) := by
          intro h; change 1 < extv.val at h; omega
        simp only [hgt1', ↓reduceIte]
        apply WP.spec_bind (Usize.add_spec (x := pos) (y := 1#usize) (by simp; omega))
        intro p1 hp1
        have hp1' : p1.val = pos.val + 1 := by simpa using hp1
        have hstay : accAt (pos.val + 1) = accAt pos.val := by
          rw [haccNext]; unfold fuseStep
          have hle1 : Ls.ext axFin ≤ 1 := by omega
          rw [ite_eq_left hle1]
        apply (WP.spec_ok _).2; dsimp only
        refine ⟨⟨he, hs, hd, by omega, ?_, ?_⟩, by omega⟩
        · rw [hp1', hstay, hrank]
        · rw [hp1', hstay]; exact hent
    · simp only [show ¬ pos < Slice.len dst_perm by rw [pc_lt_len]; omega, ↓reduceIte]
      have hposN : pos.val = N := by omega
      have haccFull : accAt pos.val = fuseAxes Ls Ld := by
        simp only [accAt, fuseAxes, hposN]
        rw [List.take_of_length_le (by simp [rawAxisTriples])]
      rw [haccFull] at hrank hent
      exact (WP.spec_ok _).2 ⟨rank, rfl, hrank, he, hs, hd, hent⟩
  · exact ⟨hext_len, hss_len, hds_len, Nat.zero_le N, by simp [accAt],
      fun k hk => by simp [accAt] at hk⟩

/-- Exact refinement of `find_unit_stride`. -/
private lemma pf_find_unit_spec (strides : Slice Std.Usize) (rank : Std.Usize) :
    find_unit_stride strides rank ⦃ o =>
      o.map (·.val) =
        (List.range (min rank.val strides.length)).find? (fun k => decide ((vals strides)[k]! = 1)) ⦄ := by
  let bound : ℕ := min rank.val strides.length
  unfold find_unit_stride find_unit_stride_loop
  apply loop.spec_decr_nat
    (measure := fun k : Std.Usize => bound - k.val)
    (inv := fun k => k.val ≤ bound ∧
      ∀ j < k.val, (vals strides)[j]! ≠ 1)
  · intro k ⟨hk, hprev⟩
    unfold find_unit_stride_loop.body
    by_cases hlt : k.val < bound
    · have hkr : k < rank := by change k.val < rank.val; omega
      have hks : k < Slice.len strides := by rw [pc_lt_len]; omega
      simp only [hkr, hks, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec strides k (by omega))
      intro v hv
      by_cases h1 : v = 1#usize
      · simp only [h1, ↓reduceIte]
        apply (WP.spec_ok _).2
        have hv1 : (vals strides)[k.val]! = 1 := by
          rw [pc_vals_get strides k.val (by omega), ← hv, h1]; rfl
        have hfind : (List.range bound).find? (fun i => decide ((vals strides)[i]! = 1)) = some k.val := by
          rw [List.find?_eq_some_iff_append]
          refine ⟨by simp [hv1], List.range k.val, (List.range (bound - (k.val + 1))).map (· + (k.val + 1)), ?_, ?_⟩
          · have hsplit := List.range_add (n := k.val) (m := bound - k.val)
            rw [Nat.add_sub_of_le (by omega)] at hsplit
            rw [hsplit]
            have hsub : bound - k.val = 1 + (bound - (k.val + 1)) := by omega
            rw [hsub, List.range_add, List.map_append, List.range_one, List.map_singleton,
              Nat.add_zero, List.map_map]
            simp only [List.singleton_append]
            congr 1; congr 1
            refine List.map_congr_left fun x _ => by dsimp; omega
          · intro j hj
            simp only [List.mem_range] at hj
            rw [decide_eq_false (hprev j hj)]
            rfl
        simpa [Option.map] using hfind.symm
      · simp only [h1, ↓reduceIte]
        have hne1 : (vals strides)[k.val]! ≠ 1 := by
          rw [pc_vals_get strides k.val (by omega), ← hv]
          intro eq; exact h1 (UScalar.eq_of_val_eq (by simpa using eq))
        have := pc_len_le strides
        apply WP.spec_bind (Usize.add_spec (x := k) (y := 1#usize) (by simp; omega))
        intro k1 hk1
        have hk1' : k1.val = k.val + 1 := by simpa using hk1
        exact (WP.spec_ok _).2 ⟨⟨by omega, fun j hj => by
          by_cases hjk : j = k.val
          · subst hjk; exact hne1
          · exact hprev j (by omega)⟩, by omega⟩
    · have hkEq : k.val = bound := by omega
      have hnone : (List.range bound).find? (fun i => decide ((vals strides)[i]! = 1)) = none := by
        rw [List.find?_eq_none]
        intro j hj
        simp only [List.mem_range] at hj
        exact Bool.false_ne_true ∘ (Eq.trans (decide_eq_false (hprev j (by omega))).symm)
      by_cases hkr : k < rank
      · have hks : ¬ (k < Slice.len strides) := by
          rw [pc_lt_len]; change k.val < rank.val at hkr; omega
        simp only [hkr, hks, ↓reduceIte]
        exact (WP.spec_ok _).2 hnone.symm
      · simp only [hkr, ↓reduceIte]
        exact (WP.spec_ok _).2 hnone.symm
  · exact ⟨Nat.zero_le _, fun _ h => absurd h (Nat.not_lt_zero _)⟩

/-- `build_fused_transpose_plan` rejects any slice length mismatch before modifying slices. -/
theorem build_fused_transpose_plan_length_mismatch (local_len : Std.Usize)
    (logical_shape src_mem_shape src_perm dst_mem_shape dst_perm
      src_logical_strides dst_logical_strides extents src_strides dst_strides : Slice Std.Usize)
    (h : ¬ (src_mem_shape.length = logical_shape.length ∧
      src_perm.length = logical_shape.length ∧
      dst_mem_shape.length = logical_shape.length ∧
      dst_perm.length = logical_shape.length ∧
      src_logical_strides.length = logical_shape.length ∧
      dst_logical_strides.length = logical_shape.length ∧
      extents.length = logical_shape.length ∧
      src_strides.length = logical_shape.length ∧
      dst_strides.length = logical_shape.length)) :
    build_fused_transpose_plan local_len logical_shape src_mem_shape src_perm dst_mem_shape dst_perm
      src_logical_strides dst_logical_strides extents src_strides dst_strides =
        ok (.Err .LengthMismatch, src_logical_strides, dst_logical_strides,
          extents, src_strides, dst_strides) := by
  unfold build_fused_transpose_plan
  simp only [bne_iff_ne, ne_eq, pe_len_eq]
  by_cases h1 : src_mem_shape.length = logical_shape.length
  · by_cases h2 : src_perm.length = logical_shape.length
    · by_cases h3 : dst_mem_shape.length = logical_shape.length
      · by_cases h4 : dst_perm.length = logical_shape.length
        · by_cases h5 : src_logical_strides.length = logical_shape.length
          · by_cases h6 : dst_logical_strides.length = logical_shape.length
            · by_cases h7 : extents.length = logical_shape.length
              · by_cases h8 : src_strides.length = logical_shape.length
                · have h9 : dst_strides.length ≠ logical_shape.length :=
                    fun h9 => h ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9⟩
                  simp [h1, h2, h3, h4, h5, h6, h7, h8, h9]
                · simp [h1, h2, h3, h4, h5, h6, h7, h8]
              · simp [h1, h2, h3, h4, h5, h6, h7]
            · simp [h1, h2, h3, h4, h5, h6]
          · simp [h1, h2, h3, h4, h5]
        · simp [h1, h2, h3, h4]
      · simp [h1, h2, h3]
    · simp [h1, h2]
  · simp [h1]

/-- Empty local box (`local_len = 0`) returns rank 0 and `src_unit_axis = none`. -/
theorem build_fused_transpose_plan_empty
    (logical_shape src_mem_shape src_perm dst_mem_shape dst_perm
      src_logical_strides dst_logical_strides extents src_strides dst_strides : Slice Std.Usize)
    (h1 : src_mem_shape.length = logical_shape.length)
    (h2 : src_perm.length = logical_shape.length)
    (h3 : dst_mem_shape.length = logical_shape.length)
    (h4 : dst_perm.length = logical_shape.length)
    (h5 : src_logical_strides.length = logical_shape.length)
    (h6 : dst_logical_strides.length = logical_shape.length)
    (h7 : extents.length = logical_shape.length)
    (h8 : src_strides.length = logical_shape.length)
    (h9 : dst_strides.length = logical_shape.length) :
    build_fused_transpose_plan 0#usize logical_shape src_mem_shape src_perm dst_mem_shape dst_perm
      src_logical_strides dst_logical_strides extents src_strides dst_strides =
        ok (.Ok { rank := 0#usize, src_unit_axis := none },
          src_logical_strides, dst_logical_strides, extents, src_strides, dst_strides) := by
  unfold build_fused_transpose_plan
  simp [bne_iff_ne, ne_eq, pe_len_eq, h1, h2, h3, h4, h5, h6, h7, h8, h9]

/-- Panic freedom on every input: `build_fused_transpose_plan` returns an outer `ok`,
preserves every mutable slice length, and only ever reports `LengthMismatch` or
`PreparationFailed`. -/
theorem build_fused_transpose_plan_total (local_len : Std.Usize)
    (logical_shape src_mem_shape src_perm dst_mem_shape dst_perm
      src_logical_strides dst_logical_strides extents src_strides dst_strides : Slice Std.Usize) :
    ∃ res sls' dls' ext' ss' ds',
      build_fused_transpose_plan local_len logical_shape src_mem_shape src_perm
        dst_mem_shape dst_perm src_logical_strides dst_logical_strides
        extents src_strides dst_strides = ok (res, sls', dls', ext', ss', ds') ∧
      sls'.length = src_logical_strides.length ∧
      dls'.length = dst_logical_strides.length ∧
      ext'.length = extents.length ∧
      ss'.length = src_strides.length ∧
      ds'.length = dst_strides.length ∧
      (∀ err, res = .Err err → err = .LengthMismatch ∨ err = .PreparationFailed) := by
  by_cases hlen : src_mem_shape.length = logical_shape.length ∧
      src_perm.length = logical_shape.length ∧
      dst_mem_shape.length = logical_shape.length ∧
      dst_perm.length = logical_shape.length ∧
      src_logical_strides.length = logical_shape.length ∧
      dst_logical_strides.length = logical_shape.length ∧
      extents.length = logical_shape.length ∧
      src_strides.length = logical_shape.length ∧
      dst_strides.length = logical_shape.length
  · obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9⟩ := hlen
    by_cases h0 : local_len = 0#usize
    · subst h0
      exact ⟨_, _, _, _, _, _, build_fused_transpose_plan_empty _ _ _ _ _ _ _ _ _ _
        h1 h2 h3 h4 h5 h6 h7 h8 h9, rfl, rfl, rfl, rfl, rfl, fun _ h => by cases h⟩
    · have hwp : build_fused_transpose_plan local_len logical_shape src_mem_shape src_perm
          dst_mem_shape dst_perm src_logical_strides dst_logical_strides
          extents src_strides dst_strides ⦃ res sls' dls' ext' ss' ds' =>
            sls'.length = src_logical_strides.length ∧
            dls'.length = dst_logical_strides.length ∧
            ext'.length = extents.length ∧
            ss'.length = src_strides.length ∧
            ds'.length = dst_strides.length ∧
            (∀ err, res = .Err err → err = .LengthMismatch ∨ err = .PreparationFailed) ⦄ := by
        unfold build_fused_transpose_plan
        simp only [bne_iff_ne, ne_eq, pe_len_eq, h1, h2, h3, h4, h5, h6, h7, h8, h9, h0,
          not_true_eq_false, ↓reduceIte]
        apply WP.spec_bind (pf_wls_total src_mem_shape src_perm src_logical_strides
          (by omega) (by omega))
        rintro ⟨r1, sls1⟩ ⟨hsls1, herr1⟩
        cases r1 with
        | Err e =>
          apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Err.spec e)
          rintro cf rfl
          apply WP.spec_bind
            (core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual_Err.spec
              FusedPlanSummary (core.convert.FromSame TransposeKernelError) e e rfl)
          rintro out rfl
          exact (WP.spec_ok _).2 ⟨by omega, by omega, by omega, by omega, by omega,
            fun err he => by cases he; exact Or.inr (herr1 _ rfl)⟩
        | Ok u1 =>
          apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Ok.spec u1)
          rintro cf rfl
          apply WP.spec_bind (pf_wls_total dst_mem_shape dst_perm dst_logical_strides
            (by omega) (by omega))
          rintro ⟨r2, dls1⟩ ⟨hdls1, herr2⟩
          cases r2 with
          | Err e =>
            apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Err.spec e)
            rintro cf rfl
            apply WP.spec_bind
              (core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual_Err.spec
                FusedPlanSummary (core.convert.FromSame TransposeKernelError) e e rfl)
            rintro out rfl
            exact (WP.spec_ok _).2 ⟨by omega, by omega, by omega, by omega, by omega,
              fun err he => by cases he; exact Or.inr (herr2 _ rfl)⟩
          | Ok u2 =>
            apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Ok.spec u2)
            rintro cf rfl
            apply WP.spec_bind (pf_fuse_total logical_shape dst_perm sls1 dls1 extents
              src_strides dst_strides (by omega) (by omega) (by omega) (by omega)
              (by omega) (by omega))
            rintro ⟨r3, ext1, ss1, ds1⟩ ⟨he1, hs1, hd1, -, herr3⟩
            cases r3 with
            | Err e =>
              apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Err.spec e)
              rintro cf rfl
              apply WP.spec_bind
                (core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual_Err.spec
                  FusedPlanSummary (core.convert.FromSame TransposeKernelError) e e rfl)
              rintro out rfl
              exact (WP.spec_ok _).2 ⟨by omega, by omega, by omega, by omega, by omega,
                fun err he => by cases he; exact Or.inr (herr3 _ rfl)⟩
            | Ok rank =>
              apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Ok.spec rank)
              rintro cf rfl
              apply WP.spec_bind (pf_find_unit_spec ss1 rank)
              rintro unit _
              exact (WP.spec_ok _).2 ⟨by omega, by omega, by omega, by omega, by omega,
                fun _ h => by cases h⟩
      obtain ⟨⟨res, sls', dls', ext', ss', ds'⟩, hrun, hpost⟩ := pe_wp_exists hwp
      exact ⟨res, sls', dls', ext', ss', ds', hrun, hpost⟩
  · exact ⟨_, _, _, _, _, _, build_fused_transpose_plan_length_mismatch local_len _ _ _ _ _ _ _ _ _ _
      hlen, rfl, rfl, rfl, rfl, rfl, fun _ h => by cases h; exact Or.inl rfl⟩

/-- **Exact refinement of `build_fused_transpose_plan`.** Under the layout invariants of two
layouts over the same non-empty box fitting `usize`, the extracted Rust kernel succeeds,
computes `Algorithm.Transpose.fuseAxes Ls Ld` and `fusedSrcUnitAxis`, guarantees
`dst_strides[0] = 1` and `src_unit_axis = some u` with `src_strides[u] = 1` whenever the
fused rank is non-zero, and its mathematical offset enumeration `fusedOffsetPairs`
visits `(Ls.off g, Ld.off g)` for every in-box coordinate `g`. (The Rust copy loops
`FusedPlan::copy` / `copy_leading_contiguous` / `copy_tiled_general` /
`copy_2d_oblivious_clone` themselves remain outside Aeneas extraction.) -/
theorem build_fused_transpose_plan_refines_spec {N : ℕ} (local_len : Std.Usize)
    (logical_shape src_mem_shape src_perm dst_mem_shape dst_perm
      src_logical_strides dst_logical_strides extents src_strides dst_strides : Slice Std.Usize)
    (Ls Ld : Layout N) (hbox : SameBox Ls Ld)
    (hpos : 0 < Ls.localLen) (hmax : Ls.localLen ≤ Usize.max)
    (hlen : local_len.val = Ls.localLen)
    (hshape : vals logical_shape = List.ofFn Ls.ext)
    (hsm : vals src_mem_shape = List.ofFn Ls.memExt)
    (hsp : vals src_perm = permVals Ls.perm)
    (hdm : vals dst_mem_shape = List.ofFn Ld.memExt)
    (hdp : vals dst_perm = permVals Ld.perm)
    (hsls : src_logical_strides.length = N) (hdls : dst_logical_strides.length = N)
    (hext : extents.length = N) (hss : src_strides.length = N) (hds : dst_strides.length = N) :
    ∃ summary sls' dls' ext' ss' ds',
      build_fused_transpose_plan local_len logical_shape src_mem_shape src_perm
        dst_mem_shape dst_perm src_logical_strides dst_logical_strides
        extents src_strides dst_strides = ok (.Ok summary, sls', dls', ext', ss', ds') ∧
      summary.rank.val = (fuseAxes Ls Ld).length ∧
      summary.src_unit_axis.map (·.val) = fusedSrcUnitAxis (fuseAxes Ls Ld) ∧
      (∀ k < (fuseAxes Ls Ld).length,
        (vals ext')[k]! = (fuseAxes Ls Ld)[k]!.ext ∧
        (vals ss')[k]! = (fuseAxes Ls Ld)[k]!.srcStride ∧
        (vals ds')[k]! = (fuseAxes Ls Ld)[k]!.dstStride) ∧
      (0 < summary.rank.val →
        (vals ds')[0]! = 1 ∧
        ∃ u : Std.Usize, summary.src_unit_axis = some u ∧ u.val < summary.rank.val ∧
          (vals ss')[u.val]! = 1) ∧
      (∀ g, Ls.inBox g →
        ∃ hlt : Ld.off g < (fusedOffsetPairs (fuseAxes Ls Ld)).length,
          (fusedOffsetPairs (fuseAxes Ls Ld))[Ld.off g]'hlt = (Ls.off g, Ld.off g)) := by
  have hN : logical_shape.length = N := by rw [← pc_vals_length, hshape]; simp
  have h1 : src_mem_shape.length = logical_shape.length := by
    rw [← pc_vals_length, hsm, hN]; simp
  have h2 : src_perm.length = logical_shape.length := by
    rw [← pc_vals_length, hsp, hN]; simp [permVals]
  have h3 : dst_mem_shape.length = logical_shape.length := by
    rw [← pc_vals_length, hdm, hN]; simp
  have h4 : dst_perm.length = logical_shape.length := by
    rw [← pc_vals_length, hdp, hN]; simp [permVals]
  have h5 : src_logical_strides.length = logical_shape.length := by omega
  have h6 : dst_logical_strides.length = logical_shape.length := by omega
  have h7 : extents.length = logical_shape.length := by omega
  have h8 : src_strides.length = logical_shape.length := by omega
  have h9 : dst_strides.length = logical_shape.length := by omega
  have hnot0 : local_len ≠ 0#usize := by
    intro h0; have := congrArg UScalar.val h0; simp [hlen] at this; omega
  have hposD : 0 < Ld.localLen := by rwa [← hbox.localLen_eq]
  have hmaxD : Ld.localLen ≤ Usize.max := by rwa [← hbox.localLen_eq]
  have hwp : build_fused_transpose_plan local_len logical_shape src_mem_shape src_perm
      dst_mem_shape dst_perm src_logical_strides dst_logical_strides
      extents src_strides dst_strides ⦃ res sls' dls' ext' ss' ds' =>
        ∃ summary, res = .Ok summary ∧
          summary.rank.val = (fuseAxes Ls Ld).length ∧
          summary.src_unit_axis.map (·.val) = fusedSrcUnitAxis (fuseAxes Ls Ld) ∧
          ∀ k < (fuseAxes Ls Ld).length,
            (vals ext')[k]! = (fuseAxes Ls Ld)[k]!.ext ∧
            (vals ss')[k]! = (fuseAxes Ls Ld)[k]!.srcStride ∧
            (vals ds')[k]! = (fuseAxes Ls Ld)[k]!.dstStride ⦄ := by
    unfold build_fused_transpose_plan
    simp only [bne_iff_ne, ne_eq, pe_len_eq, h1, h2, h3, h4, h5, h6, h7, h8, h9, hnot0,
      not_true_eq_false, ↓reduceIte]
    apply WP.spec_bind (pf_wls_exact Ls src_mem_shape src_perm src_logical_strides hpos hmax
      hsm hsp hsls)
    rintro ⟨r1, sls1⟩ ⟨rfl, hsls1_len, hsls1⟩
    apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Ok.spec ())
    rintro cf rfl
    apply WP.spec_bind (pf_wls_exact Ld dst_mem_shape dst_perm dst_logical_strides hposD hmaxD
      hdm hdp hdls)
    rintro ⟨r2, dls1⟩ ⟨rfl, hdls1_len, hdls1⟩
    apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Ok.spec ())
    rintro cf rfl
    apply WP.spec_bind (pf_fuse_exact Ls Ld hbox hpos hmax logical_shape dst_perm sls1 dls1
      extents src_strides dst_strides hshape hdp hsls1_len hdls1_len hsls1 hdls1 hext hss hds)
    rintro ⟨r3, ext1, ss1, ds1⟩ ⟨rank, rfl, hrankEq, hext1, hss1, hds1, hent1⟩
    apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Ok.spec rank)
    rintro cf rfl
    apply WP.spec_bind (pf_find_unit_spec ss1 rank)
    rintro unit hunit
    apply (WP.spec_ok _).2
    refine ⟨{ rank := rank, src_unit_axis := unit }, rfl, hrankEq, ?_, hent1⟩
    have hrankLeN : (fuseAxes Ls Ld).length ≤ N := by
      have hlenRaw : (rawAxisTriples Ls Ld).length = N := by simp [rawAxisTriples]
      have go : ∀ (xs : List (ℕ × ℕ × ℕ)) (acc : List FusedAxis),
          (xs.foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) acc).length ≤
            acc.length + xs.length := by
        intro xs
        induction xs with
        | nil => intro acc; simp
        | cons t xs ih =>
          intro acc
          have h1' := ih (fuseStep acc t.1 t.2.1 t.2.2)
          have h2' := fuseStep_length_le acc t.1 t.2.1 t.2.2
          simp only [List.foldl_cons, List.length_cons]; omega
      simpa [fuseAxes, hlenRaw] using go (rawAxisTriples Ls Ld) []
    have hmin : min rank.val ss1.length = (fuseAxes Ls Ld).length := by omega
    rw [hunit, hmin]
    unfold fusedSrcUnitAxis
    refine List.find?_congr ?_
    intro k hk
    simp only [List.mem_range] at hk
    rw [(hent1 k hk).2.1]
  obtain ⟨⟨res, sls', dls', ext', ss', ds'⟩, hrun, summary, hok, hrankEq, hunitEq, hent⟩ :=
    pe_wp_exists hwp
  subst hok
  refine ⟨summary, sls', dls', ext', ss', ds', hrun, hrankEq, hunitEq, hent, ?_,
    fun g hg => fuseAxes_offsetPairs_getElem Ls Ld hbox g hg⟩
  intro hrpos
  have hne : fuseAxes Ls Ld ≠ [] := by intro hn; rw [hn] at hrankEq; simp at hrankEq; omega
  have h0lt : 0 < (fuseAxes Ls Ld).length := by omega
  have hhead : ((fuseAxes Ls Ld).head hne).dstStride = 1 :=
    fuseAxes_head_dstStride_one Ls Ld hbox hpos hne
  have hd0 : (vals ds')[0]! = 1 := by
    rw [(hent 0 h0lt).2.2, getElem!_pos (fuseAxes Ls Ld) 0 h0lt, ← List.head_eq_getElem_zero hne, hhead]
  obtain ⟨k, hklt, hfind, hsk⟩ := fusedSrcUnitAxis_isSome Ls Ld hpos hne
  rw [hfind] at hunitEq
  cases hu : summary.src_unit_axis with
  | none => simp [hu] at hunitEq
  | some u =>
    have huVal : u.val = k := by simpa [hu] using hunitEq
    refine ⟨hd0, u, rfl, by omega, ?_⟩
    rw [huVal, (hent k hklt).2.1, hsk]

end PencilSpec.Impl.TransposeKernelRefinement
