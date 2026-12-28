import Aeneas
import PencilSpec.Spec.Array.ArrayConstruction
import PencilSpec.Algorithm.Array.Construction
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.TransposeKernel
import PencilSpec.Impl.Array.Transpose.Shared

/-! Refinement of `validate_axes`, `invert_permutation`, `validate_decomposition_rank`,
`complete_axes` and `single_changed_axis`: acceptance exactly for duplicate-free in-range axes, the
scratch flags at the first bad axis, the inverse of a bijection, and exact results. -/
namespace PencilSpec.Impl.Array.Transpose.Axes

open Aeneas Aeneas.Std Result

open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.TransposeKernel
open Transpose.Shared

/-! ## Axes: `validate_axes`, `invert_permutation`, `validate_decomposition_rank`,
`complete_axes`, `single_changed_axis` -/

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
  wp_slice_loop clear_flags clear_flags_loop body clear_flags_loop.body
    measure (fun st : Slice Bool × Std.Usize => seen.length - st.2.val)
    inv (fun st : Slice Bool × Std.Usize => st.1.length = seen.length ∧
      st.2.val ≤ seen.length ∧ ∀ x < st.2.val, st.1.val[x]! = false)
    as ⟨s, j⟩ ⟨hl, hj, hv⟩ if hlt' | hge
  · wp_upd s j false as s2 rfl
    wp_step_i s j as j1 hj1
    simp only [WP.spec_ok]
    refine ⟨⟨by simp [hl], by omega, ?_⟩, by omega⟩
    intro x hx
    by_cases hxj : x = j.val
    · subst hxj
      simp [hlt']
    · have := hv x (by omega)
      simp only [List.getElem!_eq_getElem?_getD, Slice.set_val_eq] at this ⊢
      rw [List.getElem?_set_ne (Ne.symm hxj), this]
  · simp only [WP.spec_ok]
    exact ⟨hl, fun x hx => hv x (by omega)⟩

private lemma pa_mark_axes_spec (dims : Std.Usize) (axes : Slice Std.Usize) (seen : Slice Bool)
    (hl : seen.length = dims.val) (hf : ∀ x < dims.val, seen.val[x]! = false) :
    mark_axes axes seen ⦃ pa_va_post dims axes ⦄ := by
  wp_slice_loop' mark_axes mark_axes_loop body mark_axes_loop.body
    measure (fun st : Slice Bool × Std.Usize => axes.length - st.2.val)
    inv (fun st : Slice Bool × Std.Usize => st.1.length = dims.val ∧
      st.2.val ≤ axes.length ∧ (∀ t < st.2.val, ¬ pa_bad dims.val (vals axes) t) ∧
      ∀ x < dims.val, st.1.val[x]! = decide (x ∈ (vals axes).take st.2.val))
    as ⟨s, j⟩ ⟨hs, hj, hg, hv⟩ if hlt' | hge
  · wp_idx axes j as axis rfl
    have hax : (vals axes)[j.val]! = (axes.val[j.val]).val := vals_get axes j.val hlt'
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
      wp_bind (Slice.index_usize_spec s _ hlt3) as b rfl
      have hb : s.val[(axes.val[j.val]).val] =
          decide ((axes.val[j.val]).val ∈ (vals axes).take j.val) := by
        rw [← hv _ hlt2, getElem!_pos]
      by_cases hdup : (axes.val[j.val]).val ∈ (vals axes).take j.val
      · simp only [hb, hdup, decide_true, ↓reduceIte, WP.spec_ok, pa_va_post]
        rw [pa_fba_some _ _ j.val (by simpa using hlt') (Or.inr (by rw [hax]; exact hdup)) hg]
        exact ⟨hs, ⟨_, hsome, by simp [Nat.not_le.2 hlt2]⟩, hv⟩
      · simp only [hb, hdup, decide_false, Bool.false_eq_true, ↓reduceIte]
        wp_bind (Slice.update_spec s _ true (by omega)) as s2 rfl
        wp_step_i axes j as j1 hj1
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
  · simp only [WP.spec_ok, pa_va_post]
    have hj' : j.val = axes.length := by omega
    rw [pa_fba_none _ _ (by simpa [hj'] using hg)]
    refine ⟨hs, trivial, fun x hx => ?_⟩
    rw [hv x hx, hj', ← vals_length, List.take_length]
  · exact ⟨hl, by simp, fun t ht => absurd ht (by simp), fun x hx => by simp [hf x hx]⟩

private lemma pa_validate_axes_spec (dims : Std.Usize) (axes : Slice Std.Usize)
    (seen : Slice Bool) (h : seen.length = dims.val) :
    validate_axes dims axes seen ⦃ pa_va_post dims axes ⦄ := by
  unfold validate_axes
  have h' : seen.val.length = dims.val := h
  simp only [usize_bne_false (x := Slice.len seen) (y := dims) (by simpa using h'),
    Bool.false_eq_true, ↓reduceIte]
  wp_bind (pa_clear_flags_spec seen) as s ⟨hl, hf⟩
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

private lemma pa_write_inverse_spec (axes inverse : Slice Std.Usize)
    (hb : ∀ a ∈ vals axes, a < inverse.length) (hnd : (vals axes).Nodup) :
    write_inverse axes inverse ⦃ inv' => inv'.length = inverse.length ∧
      ∀ p < axes.length, (vals inv')[(vals axes)[p]!]! = p ⦄ := by
  wp_slice_loop write_inverse write_inverse_loop body write_inverse_loop.body
    measure (fun st : Slice Std.Usize × Std.Usize => axes.length - st.2.val)
    inv (fun st : Slice Std.Usize × Std.Usize => st.1.length = inverse.length ∧
      st.2.val ≤ axes.length ∧ ∀ p < st.2.val, (vals st.1)[(vals axes)[p]!]! = p)
    as ⟨v, j⟩ ⟨hl, hj, hv⟩ if hlt' | hge
  · wp_idx axes j as axis rfl
    have hax : (vals axes)[j.val]! = (axes.val[j.val]).val := vals_get axes j.val hlt'
    have hin : (axes.val[j.val]).val < v.length := by
      rw [hl, ← hax]
      apply hb
      rw [getElem!_pos (vals axes) j.val (by simpa using hlt')]
      exact List.getElem_mem _
    wp_bind (Slice.update_spec v _ j hin) as v2 rfl
    wp_step_i axes j as j1 hj1
    simp only [WP.spec_ok]
    refine ⟨⟨by simp [hl], by omega, ?_⟩, by omega⟩
    intro p hp
    rw [hj1] at hp
    rw [vals_set, List.getElem!_eq_getElem?_getD]
    rcases Nat.lt_succ_iff_lt_or_eq.1 hp with hp | rfl
    · have hne : (vals axes)[p]! ≠ (axes.val[j.val]).val := by
        rw [← hax, getElem!_pos (vals axes) p (by rw [vals_length]; omega),
          getElem!_pos (vals axes) j.val (by simpa using hlt')]
        intro he
        have := (List.Nodup.getElem_inj_iff hnd).1 he
        omega
      rw [List.getElem?_set_ne (Ne.symm hne), ← List.getElem!_eq_getElem?_getD]
      exact hv p hp
    · rw [hax, List.getElem?_set_self (by simpa using hin)]
      rfl
  · simp only [WP.spec_ok]
    exact ⟨hl, fun p hp => hv p (by omega)⟩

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
  obtain ⟨⟨r, seen'⟩, hr, hp⟩ := wp_spec_to_exists (pa_validate_axes_spec dims axes seen h)
  exact ⟨r, seen', hr, hp⟩

/-- `validate_axes` accepts exactly the duplicate-free axis lists inside `0 ..< dims`. -/
theorem validate_axes_refines_nodup (dims : Std.Usize) (axes : Slice Std.Usize)
    (seen : Slice Bool) (h : seen.length = dims.val) :
    ∃ r seen', validate_axes dims axes seen = ok (r, seen') ∧
      ((∃ u, r = .Ok u) ↔ (∀ a ∈ vals axes, a < dims.val) ∧ (vals axes).Nodup) := by
  obtain ⟨⟨r, seen'⟩, hr, hp⟩ := wp_spec_to_exists (pa_validate_axes_spec dims axes seen h)
  exact ⟨r, seen', hr, pa_va_post_ok dims axes r seen' hp⟩

theorem validate_axes_exact_refines_array_construction (dims : Std.Usize)
    (axes : Slice Std.Usize) (seen : Slice Bool) (h : seen.length = dims.val) :
    ∃ r seen', validate_axes dims axes seen = ok (r, seen') ∧
      ((∃ u, r = .Ok u) ↔
        PencilSpec.Spec.Array.ArrayConstruction.firstAxisError dims.val (vals axes) = none) ∧
      PencilSpec.Spec.Array.ArrayConstruction.firstAxisError dims.val (vals axes) =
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
  have hSpec := PencilSpec.Spec.Array.ArrayConstruction.firstAxisError_none_iff dims.val (vals axes)
  have hExactOutcome :
      PencilSpec.Spec.Array.ArrayConstruction.firstAxisError dims.val (vals axes) =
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
        have hIndexSlice : index < axes.length := by simpa [vals_length] using hIndexVal
        have hbad : pa_bad dims.val (vals axes) index := by simpa [pa_bad] using hBadAt
        have hgood : ∀ i, i < index → ¬ pa_bad dims.val (vals axes) i := by
          intro i hi
          simpa [pa_bad] using hGoodBefore i hi
        have hprefixNone := pa_fba_take_none dims.val (vals axes) index hIndexVal hgood
        have hprefixProps := (pa_fba_none_iff dims.val ((vals axes).take index)).1 hprefixNone
        have hSpecBad := PencilSpec.Spec.Array.ArrayConstruction.firstAxisError_eq_at_bad_index
          dims.val (vals axes) index hIndexVal hprefixProps.1 hprefixProps.2 hbad
        have hvalsAxis : (vals axes)[index]! = axis.val := by
          have hvalsGet := vals_get axes index hIndexSlice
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
  rcases h with h | h <;> simp [invert_permutation, slice_len_ne_true h]

/-- A failed validation is returned as is, with `inverse` untouched. -/
theorem invert_permutation_validate_err (axes : Slice Std.Usize) (seen : Slice Bool)
    (inverse : Slice Std.Usize) (hs : seen.length = axes.length)
    (hi : inverse.length = axes.length) {e : TransposeKernelError} {seen' : Slice Bool}
    (hv : validate_axes (Slice.len axes) axes seen = ok (.Err e, seen')) :
    invert_permutation axes seen inverse = ok (.Err e, seen', inverse) := by
  unfold invert_permutation
  simp only [usize_bne_false (x := Slice.len seen) (y := Slice.len axes) (by simpa using hs),
    usize_bne_false (x := Slice.len inverse) (y := Slice.len axes) (by simpa using hi),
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
    obtain ⟨⟨r, s', i'⟩, h1, h2⟩ := wp_spec_to_exists hsp
    exact ⟨r, s', i', h1, h2⟩
  unfold invert_permutation
  simp only [usize_bne_false (x := Slice.len seen) (y := Slice.len axes) (by simpa using hs),
    usize_bne_false (x := Slice.len inverse) (y := Slice.len axes) (by simpa using hi),
    Bool.false_eq_true, ↓reduceIte]
  wp_bind (pa_validate_axes_spec (Slice.len axes) axes seen (by simpa using hs)) as ⟨r, seen1⟩ hp
  have hiff := pa_va_post_ok _ _ r seen1 hp
  simp only [Slice.len_val] at hiff
  cases r with
  | Ok u =>
    obtain ⟨hb, hnd⟩ := hiff.1 ⟨u, rfl⟩
    wp_try_ok u
    wp_bind
      (pa_write_inverse_spec axes inverse (fun a ha => by
      have := hb a ha; omega) hnd)
      as inv' ⟨hl, hv⟩
    simp only [WP.spec_ok]
    refine ⟨by omega, ⟨fun _ => ⟨hb, hnd⟩, fun _ => ⟨u, trivial⟩⟩, fun _ => ⟨hv, fun a ha => ?_⟩⟩
    obtain ⟨p, hp, rfl⟩ := List.mem_iff_getElem.1
      (pa_mem_of_nodup (vals axes) (by simpa using hb) hnd a (by simpa using ha))
    have hp' : p < axes.length := by simpa using hp
    have := hv p hp'
    rw [getElem!_pos (vals axes) p hp] at this
    rw [this, getElem!_pos (vals axes) p hp]
  | Err e =>
    wp_try_err Unit TransposeKernelError e
    simp only [WP.spec_ok]
    refine ⟨hi, ?_, fun ⟨_, h⟩ => absurd h (by simp)⟩
    rw [← hiff]

theorem invert_permutation_bijection_refines_array_construction (axes : Slice Std.Usize)
    (seen : Slice Bool) (inverse : Slice Std.Usize)
    (hSeen : seen.length = axes.length) (hInverse : inverse.length = axes.length) :
    ∃ r seen' inverse', invert_permutation axes seen inverse = ok (r, seen', inverse') ∧
      inverse'.length = axes.length ∧
      ((∃ u, r = .Ok u) ↔
        (PencilSpec.Spec.Array.ArrayConstruction.validatePermutation axes.length (vals axes)
          (by simp [vals_length])).isOk = true) ∧
      ((∃ u, r = .Ok u) →
        (∀ position < axes.length,
          (vals inverse')[(vals axes)[position]!]! = position) ∧
        (∀ axis < axes.length,
          (vals axes)[(vals inverse')[axis]!]! = axis)) := by
  obtain ⟨r, seen', inverse', hrun, hlen, haccept, hinverse⟩ :=
    invert_permutation_bijection axes seen inverse hSeen hInverse
  have hSpecValid :
      (PencilSpec.Spec.Array.ArrayConstruction.validatePermutation axes.length (vals axes)
        (by simp [vals_length])).isOk = true ↔
        (∀ axis ∈ vals axes, axis < axes.length) ∧ (vals axes).Nodup := by
    rw [PencilSpec.Spec.Array.ArrayConstruction.validatePermutation_isOk_iff,
      PencilSpec.Spec.Array.ArrayConstruction.firstAxisError_none_iff]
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
      (if (PencilSpec.Spec.Array.ArrayConstruction.validateDecompositionRank n.val m.val).isSome
        then .Err .InvalidDecompositionRank else .Ok ()) := by
  rw [validate_decomposition_rank_spec]
  by_cases hbad : m.val = 0 ∨ n.val < m.val <;>
    simp [PencilSpec.Spec.Array.ArrayConstruction.validateDecompositionRank, hbad]

/-! ### `complete_axes` -/

private lemma pa_scatter_spec (axes values o0 : Slice Std.Usize)
    (h : axes.length = values.length) (hb : ∀ a ∈ vals axes, a < o0.length) :
    scatter axes values o0 ⦃ o => vals o = ((vals axes).zip (vals values)).foldl
      (fun acc p => acc.set p.1 p.2) (vals o0) ⦄ := by
  wp_slice_loop scatter scatter_loop body scatter_loop.body
    measure (fun st : Slice Std.Usize × Std.Usize => axes.length - st.2.val)
    inv (fun st : Slice Std.Usize × Std.Usize => st.1.length = o0.length ∧
      st.2.val ≤ axes.length ∧ vals st.1 =
        (((vals axes).zip (vals values)).take st.2.val).foldl
          (fun acc p => acc.set p.1 p.2) (vals o0))
    as ⟨o, j⟩ ⟨hl, hj, hv⟩ if hlt | hlt
  · have hltv' : j.val < values.length := by omega
    wp_idx values j as x rfl
    wp_idx axes j as axis rfl
    have hax : (vals axes)[j.val]! = (axes.val[j.val]).val := vals_get axes j.val hlt
    have hin : (axes.val[j.val]).val < o.length := by
      rw [hl, ← hax]
      apply hb
      rw [getElem!_pos (vals axes) j.val (by simpa using hlt)]
      exact List.getElem_mem _
    wp_bind (Slice.update_spec o _ _ hin) as o2 rfl
    wp_step_i axes j as j1 hj1
    simp only [WP.spec_ok]
    refine ⟨⟨by simp [hl], by omega, ?_⟩, by omega⟩
    rw [vals_set, hv, hj1, List.take_add_one, List.foldl_append]
    have hz : ((vals axes).zip (vals values))[j.val]? =
        some ((axes.val[j.val]).val, (values.val[j.val]).val) := by
      simp [vals, hlt, hltv']
    rw [hz]
    rfl
  · simp only [WP.spec_ok]
    rw [hv, List.take_of_length_le (by simp only [List.length_zip, vals_length]; omega)]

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
  have h' := usize_bne_false (x := Slice.len axes) (y := Slice.len values) (by simpa using h)
  obtain ⟨r, hr, hp⟩ := wp_spec_to_exists (pa_axes_below_spec axes (Slice.len out))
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
    obtain ⟨⟨r, o⟩, h1, rfl, h3⟩ := wp_spec_to_exists hsp
    exact ⟨o, h1, h3⟩
  have h' := usize_bne_false (x := Slice.len axes) (y := Slice.len values) (by simpa using h)
  unfold complete_axes
  simp only [h', Bool.false_eq_true, ↓reduceIte]
  wp_bind (pa_axes_below_spec axes (Slice.len out)) => r hp
  have hnone : firstAxisNotBelow (Slice.len out).val (vals axes) = none := by
    unfold firstAxisNotBelow
    rw [List.find?_range_eq_none]
    intro t ht
    have ht' : t < (vals axes).length := by simpa using ht
    have := hb _ (List.getElem_mem ht')
    simpa [getElem!_pos (vals axes) t ht'] using this
  rcases hp with ⟨rfl, -⟩ | ⟨k, a, -, hk, -⟩
  · wp_try_ok ()
    wp_bind (pa_fill_spec out d) as o1 ⟨hl1, hv1⟩
    wp_bind (pa_scatter_spec axes values o1 h (by rw [hl1]; exact hb)) => o2 hv2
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
  rw [vals_length] at hl
  have hfst : ((vals axes).zip (vals values)).map Prod.fst = vals axes :=
    List.map_fst_zip (by simp [h])
  refine ⟨o, h1, hl, fun i hi => ?_, fun a ha hna => ?_⟩
  · have hi' : i < (vals axes).length := by rw [vals_length]; exact hi
    have hiv : i < (vals values).length := by rw [vals_length]; omega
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
      (vals values)[t.val]'(by rw [vals_length, ← hLen]; exact t.isLt)
    ∃ output, complete_axes axes values default out = ok (.Ok (), output) ∧
      output.length = out.length ∧
      ∀ t, (vals output)[(decomp t).val]! =
        PencilSpec.Spec.Array.ArrayConstruction.completeProcessCoords decomp coordsAt (decomp t) := by
  let decomp : Fin axes.length → Fin out.length := fun t =>
    ⟨(vals axes)[t.val]'(by simp), hBound _ (List.getElem_mem (by simp))⟩
  let coordsAt : Fin axes.length → Nat := fun t =>
    (vals values)[t.val]'(by rw [vals_length, ← hLen]; exact t.isLt)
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
      (by rw [vals_length, ← hLen]; exact t.isLt)).symm
  calc
    (vals output)[(decomp t).val]! = (vals output)[(vals axes)[t.val]!]! := by rw [haxis]
    _ = (vals values)[t.val]! := hwritten
    _ = coordsAt t := hcoords.symm
    _ = PencilSpec.Spec.Array.ArrayConstruction.completeProcessCoords decomp coordsAt (decomp t) :=
      (PencilSpec.Spec.Array.ArrayConstruction.completeProcessCoords_on_decomposed_axis
        decomp hdecompInjective coordsAt t).symm

/-! ### `single_changed_axis` -/

private lemma pa_fsc_spec (src dst : Slice Std.Usize) (h : src.length = dst.length) :
    find_single_change src dst ⦃ o => ∀ k, (∃ u : Std.Usize, o = some u ∧ u.val = k) ↔
        (k < src.length ∧ (vals src)[k]! ≠ (vals dst)[k]! ∧
          ∀ j < src.length, (vals src)[j]! ≠ (vals dst)[j]! → j = k) ⦄ := by
  wp_slice_loop find_single_change find_single_change_loop body find_single_change_loop.body
    measure (fun st : Option Std.Usize × Std.Usize => src.length - st.2.val)
    inv (fun st : Option Std.Usize × Std.Usize => st.2.val ≤ src.length ∧
      (∀ j < st.2.val, (vals src)[j]! ≠ (vals dst)[j]! → ∃ u, st.1 = some u ∧ u.val = j) ∧
      (∀ u, st.1 = some u → u.val < st.2.val ∧ (vals src)[u.val]! ≠ (vals dst)[u.val]!))
    as ⟨c, j⟩ ⟨hj, hall, hc⟩ if hlt' | hge
  · have hltd : j.val < dst.length := by omega
    wp_idx src j as x rfl
    wp_idx dst j as y rfl
    have hs := vals_get src j.val hlt'
    have hd := vals_get dst j.val hltd
    by_cases hne : (src.val[j.val]).val = (dst.val[j.val]).val
    · simp only [usize_bne_false hne, Bool.false_eq_true, ↓reduceIte]
      wp_step_i src j as j1 hj1
      simp only [WP.spec_ok]
      refine ⟨⟨by omega, fun t ht hdiff => ?_, fun u hu => ?_⟩, by omega⟩
      · rcases Nat.lt_succ_iff_lt_or_eq.1 (hj1 ▸ ht) with ht | rfl
        · exact hall t ht hdiff
        · exact absurd (by rw [hs, hd, hne]) hdiff
      · obtain ⟨h1, h2⟩ := hc u hu
        exact ⟨by omega, h2⟩
    · have hdiff : (vals src)[j.val]! ≠ (vals dst)[j.val]! := by rw [hs, hd]; exact hne
      simp only [usize_bne_true hne, ↓reduceIte]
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
        wp_step_i src j as j1 hj1
        simp only [WP.spec_ok]
        refine ⟨⟨by omega, fun t ht hd' => ?_, fun u hu => ?_⟩, by omega⟩
        · rcases Nat.lt_succ_iff_lt_or_eq.1 (hj1 ▸ ht) with ht | rfl
          · obtain ⟨u, hu, -⟩ := hall t ht hd'
            cases hu
          · exact ⟨j, rfl, rfl⟩
        · cases hu
          exact ⟨by omega, hdiff⟩
  · simp only [WP.spec_ok]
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
  have h' := usize_bne_false (x := Slice.len src) (y := Slice.len dst) (by simpa using h)
  unfold single_changed_axis
  simp only [h', Bool.false_eq_true, ↓reduceIte]
  obtain ⟨o, ho, hp⟩ := wp_spec_to_exists (pa_fsc_spec src dst h)
  rw [ho]
  exact ⟨o, by simp, hp⟩

/-! ## Coverage finals (#445) -/

/-- `validate_axes` on every input: `LengthMismatch` with `seen` unchanged for a wrong scratch
length, else the first error of `markAxes` from cleared flags. -/
theorem validate_axes_final (dims : Std.Usize) (axes : Slice Std.Usize) (seen : Slice Bool) :
    ∃ r seen', validate_axes dims axes seen = ok (r, seen') ∧
      if seen.length = dims.val then
        ((∃ u, r = .Ok u) ↔ PencilSpec.Algorithm.Array.Construction.markAxes dims.val
          (fun _ => false) (vals axes) = none) ∧
        PencilSpec.Algorithm.Array.Construction.markAxes dims.val (fun _ => false) (vals axes) =
          validateAxesResultToSpec dims.val r
      else r = .Err .LengthMismatch ∧ seen' = seen := by
  by_cases h : seen.length = dims.val
  · obtain ⟨r, seen', hrun, hiff, hspec, -⟩ :=
      validate_axes_exact_refines_array_construction dims axes seen h
    refine ⟨r, seen', hrun, ?_⟩
    rw [ite_eq_left h, PencilSpec.Algorithm.Array.Construction.markAxes_eq]
    exact ⟨hiff, hspec⟩
  · exact ⟨_, _, validate_axes_length_mismatch dims axes seen h, by rw [ite_eq_right h]; simp⟩

/-- `invert_permutation` with scratch and output of the right length (`AxisPermutation::new`
passes `[false; N]` and `[0; N]`): the error of `validate_axes` as `firstAxisError` reports it,
and for axes listing a permutation, `inverse'` is `logicalToMemory` of it. -/
theorem invert_permutation_final (axes : Slice Std.Usize) (seen : Slice Bool)
    (inverse : Slice Std.Usize) (hs : seen.length = axes.length)
    (hi : inverse.length = axes.length) :
    ∃ r seen' inverse', invert_permutation axes seen inverse = ok (r, seen', inverse') ∧
      PencilSpec.Spec.Array.ArrayConstruction.firstAxisError axes.length (vals axes) =
        validateAxesResultToSpec axes.length r ∧
      ∀ perm : Equiv.Perm (Fin axes.length), vals axes = List.ofFn (fun p => (perm p).val) →
        r = .Ok () ∧ ∀ (out : Fin axes.length → Fin axes.length) (a : Fin axes.length),
          (vals inverse')[a.val]! =
            (PencilSpec.Algorithm.Array.Construction.logicalToMemory perm out a).val := by
  have hvalid : ∀ perm : Equiv.Perm (Fin axes.length),
      vals axes = List.ofFn (fun p => (perm p).val) →
      PencilSpec.Spec.Array.ArrayConstruction.firstAxisError axes.length (vals axes) = none := by
    intro perm hperm
    rw [PencilSpec.Spec.Array.ArrayConstruction.firstAxisError_none_iff, hperm]
    refine ⟨fun a ha => ?_, List.nodup_ofFn.2 fun p q h => perm.injective (Fin.ext h)⟩
    obtain ⟨p, rfl⟩ := List.mem_ofFn.1 ha
    exact (perm p).isLt
  obtain ⟨r0, s0, hv, hiff0, hspec0, -⟩ :=
    validate_axes_exact_refines_array_construction (Slice.len axes) axes seen (by simpa using hs)
  simp only [Slice.len_val] at hiff0 hspec0
  cases r0 with
  | Err e =>
    refine ⟨_, _, _, invert_permutation_validate_err axes seen inverse hs hi hv, hspec0,
      fun perm hperm => absurd (hiff0.2 (hvalid perm hperm)) (by simp)⟩
  | Ok u =>
    obtain ⟨r, seen', inverse', hrun, -, hacc, hinv⟩ :=
      invert_permutation_bijection axes seen inverse hs hi
    have hnone := hiff0.1 ⟨u, rfl⟩
    have hok : ∃ u, r = .Ok u := hacc.2
      ((PencilSpec.Spec.Array.ArrayConstruction.firstAxisError_none_iff _ _).1 hnone)
    obtain ⟨u', rfl⟩ := hok
    refine ⟨_, _, _, hrun, by rw [hnone]; rfl, fun perm hperm => ⟨rfl, fun out a => ?_⟩⟩
    rw [PencilSpec.Algorithm.Array.Construction.logicalToMemory_eq]
    have hax : (vals axes)[(perm.symm a).val]! = a.val := by
      rw [hperm, getElem!_pos _ _ (by simp), List.getElem_ofFn, Equiv.apply_symm_apply]
    have := (hinv ⟨u', rfl⟩).1 (perm.symm a).val (perm.symm a).isLt
    rw [hax] at this
    rw [this]
    rfl

/-- `complete_axes` with the axes and values of a decomposition (equal lengths, distinct axes
below the output length: `Decomposition::new` validates them) writes `Construction.scatter` of the
values over the default. -/
theorem complete_axes_final (axes values : Slice Std.Usize) (default : Std.Usize)
    (out : Slice Std.Usize) (hLen : axes.length = values.length)
    (hBound : ∀ axis ∈ vals axes, axis < out.length) (hNodup : (vals axes).Nodup) :
    let decomp : Fin axes.length → Fin out.length := fun t =>
      ⟨(vals axes)[t.val]'(by simp), hBound _ (List.getElem_mem (by simp))⟩
    let valuesAt : Fin axes.length → ℕ := fun t =>
      (vals values)[t.val]'(by rw [vals_length, ← hLen]; exact t.isLt)
    ∃ output, complete_axes axes values default out = ok (.Ok (), output) ∧
      output.length = out.length ∧
      (fun a : Fin out.length => (vals output)[a.val]!) =
        PencilSpec.Algorithm.Array.Construction.scatter decomp valuesAt (fun _ => default.val) := by
  intro decomp valuesAt
  have hinj : Function.Injective decomp := by
    intro i j hij
    apply Fin.ext
    exact (List.Nodup.getElem_inj_iff hNodup).1 (congrArg Fin.val hij)
  obtain ⟨output, hrun, hlen, hwritten, hdefault⟩ :=
    complete_axes_refines_spec axes values default out hLen hBound hNodup
  refine ⟨output, hrun, hlen, funext fun a => ?_⟩
  by_cases hcut : ∃ t, decomp t = a
  · obtain ⟨t, rfl⟩ := hcut
    rw [PencilSpec.Algorithm.Array.Construction.scatter_at decomp hinj]
    have := hwritten t.val (by simp)
    rw [getElem!_pos (vals axes) t.val (by simp)] at this
    rw [show (decomp t).val = (vals axes)[t.val]'(by simp) from rfl, this,
      getElem!_pos (vals values) t.val (by rw [vals_length, ← hLen]; exact t.isLt)]
  · rw [PencilSpec.Algorithm.Array.Construction.scatter_off decomp hinj _ _ a
      fun t h => hcut ⟨t, h⟩]
    refine hdefault a.val a.isLt fun hmem => hcut ?_
    obtain ⟨i, hi, hval⟩ := List.mem_iff_getElem.1 hmem
    exact ⟨⟨i, by simpa using hi⟩, Fin.ext hval⟩

end PencilSpec.Impl.Array.Transpose.Axes
