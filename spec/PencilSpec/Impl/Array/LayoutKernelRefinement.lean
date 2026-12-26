import Aeneas
import PencilSpec.Spec.Array.Distribution
import PencilSpec.Spec.Array.ArrayOps
import PencilSpec.Spec.Array.ArrayConstruction
import PencilSpec.Algorithm.Array.ArrayLayout
import PencilSpec.Algorithm.Array.RegionWalk.Core
import PencilSpec.Algorithm.Array.ArrayOps.Pointwise
import PencilSpec.Algorithm.Array.ArrayOps.GridAndGuards
import PencilSpec.Algorithm.Array.ArrayOps.Norms
import PencilSpec.Impl.LayoutKernel
import PencilSpec.Impl.RefinementCommon

/-!
# Refinement of the Aeneas-extracted `layout_kernel.rs`

Every public kernel returns an outer `ok` on all inputs and both `usize` widths. The theorems
give the exact `Ok` values, `Err` variants and mutable-slice post-states:
- `checked_product`: the zero-first checked product.
- `column_major_offset`: (a) sequential error completeness, (b) soundness against
  `Algorithm.Array.ArrayLayout.colMajorOffset`, (c) guaranteed success, with witnesses showing
  which hypotheses are needed.
- `write_strides`: `Algorithm.Array.ArrayOps.Pointwise.extraStrides`, and the exact `out` after an overflow.
- `validate_extents`: `Algorithm.Array.ArrayOps.Pointwise.validateExtents`.
- `broadcast_linear_index`: `Algorithm.Array.ArrayOps.Pointwise.broadcastLinearRust`, in bounds for the input.
- `advance_memory_indices`: `Algorithm.Array.ArrayOps.GridAndGuards.advanceMemoryIndices` and the zero-stride
  `Algorithm.Array.RegionWalk.Core.advanceOuter`; every `Err` leaves the indices unchanged.
-/

namespace PencilSpec.Impl.Array.LayoutKernelRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Algorithm.Array.ArrayLayout
open PencilSpec.Impl.LayoutKernel
open PencilSpec.Impl.RefinementCommon

/-! ## Helpers -/

/-- The natural-number contents of a `usize` slice. -/
def vals (s : Slice Std.Usize) : List ℕ := s.val.map (·.val)

@[simp] lemma vals_length (s : Slice Std.Usize) : (vals s).length = s.length := by
  simp [vals]

lemma vals_get (s : Slice Std.Usize) (i : ℕ) (hi : i < (vals s).length) :
    (vals s)[i] = (s.val[i]'(by simpa using hi)).val := by
  simp [vals]

lemma vals_drop (s : Slice Std.Usize) (j : ℕ) (hj : j < s.length) :
    (vals s).drop j = (s.val[j]'hj).val :: (vals s).drop (j + 1) :=
  slice_map_drop s (·.val) j hj

private lemma vals_getD (s : Slice Std.Usize) (a : ℕ) (ha : a < s.length) :
    (vals s).getD a 0 = (s.val[a]'ha).val := by
  simp [vals, ha]

/-! ## `checked_product` -/

private lemma contains_zero_loop_spec (values : Slice Std.Usize) (i : Std.Usize) :
    contains_zero_loop values i ⦃ b => b = decide (0 ∈ (vals values).drop i.val) ⦄ := by
  wp_loop contains_zero_loop
    measure (fun j : Std.Usize => values.length - j.val)
    inv (fun j : Std.Usize =>
      decide (0 ∈ (vals values).drop j.val) = decide (0 ∈ (vals values).drop i.val))
  · intro j hj
    unfold contains_zero_loop.body
    wp_if_lt hlt hlt' | hge
    · wp_bind (Slice.index_usize_spec values j hlt') as x rfl
      rw [vals_drop values j.val hlt'] at hj
      by_cases hz : values.val[j.val] = 0#usize
      · simp only [hz, ↓reduceIte, WP.spec_ok]; rw [← hj, hz]; simp
      · simp only [hz, ↓reduceIte]
        have hz' : (values.val[j.val]).val ≠ 0 := by rwa [ne_eq, ← usize_eq_zero_iff]
        wp_add_one_slice values j hlt' as j1 hj1'
        wp_ok ⟨by rw [← hj, hj1']; simp [Ne.symm hz'], by omega⟩
    · simp only [WP.spec_ok]; rw [← hj, List.drop_of_length_le (by simpa using hge)]; simp
  · rfl

private lemma checked_product_loop_spec (values : Slice Std.Usize) (product i : Std.Usize)
    (hnz : 0 ∉ vals values) (hp : product.val = ((vals values).take i.val).prod) :
    checked_product_loop values product i ⦃ r =>
      match r with
      | .Ok p => (vals values).prod ≤ Usize.max ∧ p.val = (vals values).prod
      | .Err e => Usize.max < (vals values).prod ∧ e = .SizeOverflow ⦄ := by
  wp_loop checked_product_loop
    measure (fun st : Std.Usize × Std.Usize => values.length - st.2.val)
    inv (fun st : Std.Usize × Std.Usize => st.1.val = ((vals values).take st.2.val).prod)
  · rintro ⟨q, j⟩ hq
    dsimp only at hq
    unfold checked_product_loop.body
    wp_if_lt hlt hlt' | hge
    · wp_bind (Slice.index_usize_spec values j hlt') as x rfl
      have htake : ((vals values).take (j.val + 1)).prod = q.val * (values.val[j.val]).val := by
        rw [List.prod_take_succ _ _ (by simpa using hlt'), vals_get, hq]
      wp_checked_mul hchk | z hz
      · have := prod_take_le_of_no_zero (vals values) hnz (j.val + 1)
        wp_ok ⟨by omega, rfl⟩
      · wp_add_one_slice values j hlt' as j1 hj1'
        wp_ok ⟨by rw [hj1', htake, hz], by omega⟩
    · rw [List.take_of_length_le (by simpa using hge)] at hq
      wp_ok ⟨hq ▸ usize_val_le_max q, hq⟩
  · exact hp

/-- `checked_product` is total and computes the exact product of its input; any zero entry
makes the result `0` even when a prefix product overflows (zero-first), and otherwise it
reports `SizeOverflow` exactly when the product exceeds `usize::MAX`. -/
theorem checked_product_refines_spec (values : Slice Std.Usize) :
    ∃ r, checked_product values = ok r ∧
      match r with
      | .Ok p => (vals values).prod ≤ Usize.max ∧ p.val = (vals values).prod
      | .Err e => Usize.max < (vals values).prod ∧ e = .SizeOverflow := by
  apply wp_spec_to_exists
  unfold checked_product contains_zero
  wp_bind (contains_zero_loop_spec values 0#usize) as b rfl
  have h0 : ((0#usize : Std.Usize).val) = 0 := rfl
  rw [h0, List.drop_zero]
  by_cases hz : 0 ∈ vals values
  · simp only [hz, decide_true, ↓reduceIte, WP.spec_ok]
    have : (vals values).prod = 0 := List.prod_eq_zero hz
    simp [this]
  · simp only [hz, decide_false, Bool.false_eq_true, ↓reduceIte]
    exact checked_product_loop_spec values 1#usize 0#usize hz (by simp)

theorem checked_product_refines_array_construction (values : Slice Std.Usize) :
    ∃ result, checked_product values = ok result ∧
      match result with
      | .Ok product =>
          PencilSpec.Spec.Array.ArrayConstruction.validateExtraShape Usize.max (vals values) =
            some product.val
      | .Err error =>
          PencilSpec.Spec.Array.ArrayConstruction.validateExtraShape Usize.max (vals values) = none ∧
            error = .SizeOverflow := by
  obtain ⟨result, hresult, hspec⟩ := checked_product_refines_spec values
  refine ⟨result, hresult, ?_⟩
  cases result with
  | Ok product =>
    obtain ⟨hfits, hproduct⟩ := hspec
    unfold PencilSpec.Spec.Array.ArrayConstruction.validateExtraShape
    by_cases hzero : 0 ∈ vals values
    · simp [hzero, show product.val = 0 by have := List.prod_eq_zero hzero; omega]
    · simp [hzero, hfits, hproduct]
  | Err error =>
    obtain ⟨hoverflow, herr⟩ := hspec
    have hnz : 0 ∉ vals values := fun hz => by have := List.prod_eq_zero hz; omega
    simp [PencilSpec.Spec.Array.ArrayConstruction.validateExtraShape, hnz,
      Nat.not_le_of_gt hoverflow, herr]

/-- Zero-first: a zero entry short-circuits to `Ok 0` before any multiplication. -/
theorem checked_product_zero_first (values : Slice Std.Usize) (hz : 0 ∈ vals values) :
    checked_product values = ok (.Ok 0#usize) := by
  obtain ⟨r, hr, hspec⟩ := checked_product_refines_spec values
  have h0 : (vals values).prod = 0 := List.prod_eq_zero hz
  cases r with
  | Ok p => rwa [(usize_eq_zero_iff p).2 (hspec.2.trans h0)] at hr
  | Err e => exfalso; omega

/-! ## `column_major_offset` -/

/-- Every per-axis check of Rust's `column_major_offset` passes at axis `b`. -/
def CmoStepOk (shape indices : List ℕ) (b : ℕ) : Prop :=
  indices.getD b 0 < shape.getD b 0 ∧
  indices.getD b 0 * (shape.take b).prod ≤ Usize.max ∧
  colMajorOffset (shape.take (b + 1)) (indices.take (b + 1)) ≤ Usize.max ∧
  (b + 1 < shape.length → (shape.take (b + 1)).prod ≤ Usize.max)

private lemma cmo_take_succ (s : Slice Std.Usize) (a : ℕ) (ha : a < s.length) :
    (vals s).take (a + 1) = (vals s).take a ++ [(s.val[a]'ha).val] := by
  rw [list_take_succ _ _ (by simpa using ha), vals_get]

private lemma cmo_max_ge : 3 ≤ Usize.max := by simpa using usize_val_le_max 3#usize

private def cmo_Post (shape indices : Slice Std.Usize) :
    core.result.Result Std.Usize LayoutKernelError → Prop
  | .Ok off => (∀ b < shape.length, CmoStepOk (vals shape) (vals indices) b) ∧
      off.val = colMajorOffset (vals shape) (vals indices)
  | .Err (.IndexOutOfBounds axis index extent) => ∃ a < shape.length,
      (∀ b < a, CmoStepOk (vals shape) (vals indices) b) ∧
      (vals shape).getD a 0 ≤ (vals indices).getD a 0 ∧ axis.val = a ∧
      index.val = (vals indices).getD a 0 ∧ extent.val = (vals shape).getD a 0
  | .Err .SizeOverflow => ∃ a < shape.length,
      (∀ b < a, CmoStepOk (vals shape) (vals indices) b) ∧
      (vals indices).getD a 0 < (vals shape).getD a 0 ∧
      ¬ CmoStepOk (vals shape) (vals indices) a
  | .Err _ => False

private def cmo_Inv (shape indices : Slice Std.Usize) (st : Std.Usize × Std.Usize × Std.Usize) :
    Prop :=
  st.2.2.val ≤ shape.length ∧ (∀ b < st.2.2.val, CmoStepOk (vals shape) (vals indices) b) ∧
    st.1.val = colMajorOffset ((vals shape).take st.2.2.val) ((vals indices).take st.2.2.val) ∧
    (st.2.2.val < shape.length → st.2.1.val = ((vals shape).take st.2.2.val).prod)

private lemma cmo_loop_spec (shape indices : Slice Std.Usize)
    (hlen : shape.length = indices.length) :
    column_major_offset_loop shape indices 0#usize 1#usize 0#usize ⦃ cmo_Post shape indices ⦄ := by
  wp_loop column_major_offset_loop
    measure (fun st : Std.Usize × Std.Usize × Std.Usize => shape.length - st.2.2.val)
    inv (cmo_Inv shape indices)
  · rintro ⟨o, s, j⟩ ⟨hle, hprev, ho, hs⟩
    dsimp only at hle hprev ho hs ⊢
    unfold column_major_offset_loop.body
    wp_if_lt hlt hlt' | hge
    · have hlti : j.val < indices.length := hlen ▸ hlt'
      have hs' := hs hlt'
      wp_bind (Slice.index_usize_spec shape j hlt') as e rfl
      wp_bind (Slice.index_usize_spec indices j hlti) as x rfl
      have hgs := vals_getD shape j.val hlt'
      have hgi := vals_getD indices j.val hlti
      by_cases hge : indices.val[j.val] ≥ shape.val[j.val]
      · simp only [hge, ↓reduceIte]
        wp_ok ⟨j.val, hlt', hprev, by rw [hgs, hgi]; simpa using hge, rfl, hgi.symm, hgs.symm⟩
      · have hin : (vals indices).getD j.val 0 < (vals shape).getD j.val 0 := by
          rw [hgs, hgi]; simpa using hge
        simp only [hge, ↓reduceIte]
        have hin' : (indices.val[j.val]).val < (shape.val[j.val]).val := by rwa [hgs, hgi] at hin
        have hts := cmo_take_succ shape j.val hlt'
        have hti := cmo_take_succ indices j.val hlti
        have hprodS : ((vals shape).take (j.val + 1)).prod =
            ((vals shape).take j.val).prod * (shape.val[j.val]).val := by
          rw [hts, List.prod_append, List.prod_singleton]
        have hoffS : colMajorOffset ((vals shape).take (j.val + 1))
            ((vals indices).take (j.val + 1)) =
            o.val + (indices.val[j.val]).val * ((vals shape).take j.val).prod := by
          rw [hts, hti, cmo_append _ _ _ _ (by simp [hlen]), ho]
        have hstep : CmoStepOk (vals shape) (vals indices) j.val ↔
            ((indices.val[j.val]).val * s.val ≤ Usize.max ∧
              o.val + (indices.val[j.val]).val * s.val ≤ Usize.max ∧
              (j.val + 1 < shape.length → s.val * (shape.val[j.val]).val ≤ Usize.max)) := by
          unfold CmoStepOk; rw [hgs, hgi, hprodS, hoffS, ← hs', vals_length]
          exact and_iff_right hin'
        have herr (hf : ¬ CmoStepOk (vals shape) (vals indices) j.val) :
            cmo_Post shape indices (.Err .SizeOverflow) := ⟨j.val, hlt', hprev, hin, hf⟩
        wp_checked_mul' hc1 | v hv hle1
        · wp_ok (herr fun h => by have := (hstep.1 h).1; omega)
        · wp_checked_add' hc2 | w hw hle2
          · wp_ok (herr fun h => by have := (hstep.1 h).2.1; omega)
          · wp_add_one_slice shape j hlt' as j1 hj1'
            have hoffW : w.val = colMajorOffset ((vals shape).take j1.val)
                ((vals indices).take j1.val) := by rw [hj1', hoffS, hw, hv, hs']
            have hprevW (hok : CmoStepOk (vals shape) (vals indices) j.val) :
                ∀ b < j1.val, CmoStepOk (vals shape) (vals indices) b := fun b hb => by
              rcases Nat.lt_or_ge b j.val with h | h
              · exact hprev b h
              · exact (show b = j.val by omega) ▸ hok
            wp_if_lt hlt2 hlt2_raw | hge2_raw
            · wp_checked_mul' hc3 | z hz hle3
              · wp_ok (herr fun h => by have := (hstep.1 h).2.2 (hj1' ▸ hlt2_raw); omega)
              · simp only [WP.spec_ok, cmo_Inv]
                have hok := hstep.2 ⟨hle1, hv ▸ hle2, fun _ => hle3⟩
                exact ⟨⟨by omega, hprevW hok, hoffW, fun _ => by rw [hj1', hprodS, hz, hs']⟩,
                  by omega⟩
            · simp only [WP.spec_ok, cmo_Inv]
              have hok := hstep.2 ⟨hle1, hv ▸ hle2, fun h => by omega⟩
              exact ⟨⟨by omega, hprevW hok, hoffW, fun h => by omega⟩, by omega⟩
    · simp only [WP.spec_ok, cmo_Post]
      have hj : j.val = shape.length := by omega
      refine ⟨hj ▸ hprev, ?_⟩
      rw [ho, List.take_of_length_le (by rw [vals_length]; omega),
        List.take_of_length_le (by rw [vals_length]; omega)]
  · refine ⟨by simp, by simp, by simp [colMajorOffset], fun _ => by simp⟩

private lemma cmo_exists (shape indices : Slice Std.Usize)
    (hlen : shape.length = indices.length) :
    ∃ r, column_major_offset shape indices = ok r ∧ cmo_Post shape indices r := by
  apply wp_spec_to_exists
  unfold column_major_offset
  simp only [slice_len_eq_false hlen, Bool.false_eq_true, ↓reduceIte]
  exact cmo_loop_spec shape indices hlen

private lemma cmo_unique (shape indices : Slice Std.Usize) (a a' : ℕ)
    (hprev : ∀ b < a, CmoStepOk (vals shape) (vals indices) b)
    (hfa : ¬ CmoStepOk (vals shape) (vals indices) a)
    (hprev' : ∀ b < a', CmoStepOk (vals shape) (vals indices) b)
    (hfa' : ¬ CmoStepOk (vals shape) (vals indices) a') : a = a' := by
  rcases Nat.lt_trichotomy a a' with h | h | h
  · exact absurd (hprev' a h) hfa
  · exact h
  · exact absurd (hprev a' h) hfa'

private lemma cmo_forall₂ (shape indices : Slice Std.Usize)
    (hlen : shape.length = indices.length)
    (hin : ∀ a < shape.length, (vals indices).getD a 0 < (vals shape).getD a 0) :
    List.Forall₂ (· < ·) (vals indices) (vals shape) := by
  refine List.forall₂_iff_get.2 ⟨by simp [hlen], fun i h1 h2 => ?_⟩
  have := hin i (by simpa using h2)
  rwa [List.getD_eq_getElem _ _ h1, List.getD_eq_getElem _ _ h2] at this

private lemma cmo_off_succ (shape indices : Slice Std.Usize)
    (hlen : shape.length = indices.length) (b : ℕ) (hb : b < shape.length) :
    colMajorOffset ((vals shape).take (b + 1)) ((vals indices).take (b + 1)) =
      colMajorOffset ((vals shape).take b) ((vals indices).take b) +
        (vals indices).getD b 0 * ((vals shape).take b).prod := by
  rw [cmo_take_succ shape b hb, cmo_take_succ indices b (hlen ▸ hb),
    cmo_append _ _ _ _ (by simp [hlen]), vals_getD indices b (hlen ▸ hb)]

/-- (a) The rank check comes first. -/
theorem column_major_offset_rank_mismatch (shape indices : Slice Std.Usize)
    (h : shape.length ≠ indices.length) :
    column_major_offset shape indices =
      ok (.Err (.RankMismatch (Slice.len shape) (Slice.len indices))) := by
  simp [column_major_offset, slice_len_ne_true h]

/-- `column_major_offset` always returns `ok`. -/
theorem column_major_offset_total (shape indices : Slice Std.Usize) :
    ∃ r, column_major_offset shape indices = ok r := by
  by_cases hlen : shape.length = indices.length
  · exact let ⟨r, hr, _⟩ := cmo_exists shape indices hlen; ⟨r, hr⟩
  · exact ⟨_, column_major_offset_rank_mismatch shape indices hlen⟩

/-- (a) The first failing axis decides; there the bound check precedes overflow. -/
theorem column_major_offset_out_of_bounds (shape indices : Slice Std.Usize)
    (hlen : shape.length = indices.length) (a : ℕ) (ha : a < shape.length)
    (hprev : ∀ b < a, CmoStepOk (vals shape) (vals indices) b)
    (hoob : (vals shape).getD a 0 ≤ (vals indices).getD a 0) :
    ∃ axis index extent : Std.Usize, axis.val = a ∧
      index.val = (vals indices).getD a 0 ∧ extent.val = (vals shape).getD a 0 ∧
      column_major_offset shape indices = ok (.Err (.IndexOutOfBounds axis index extent)) := by
  obtain ⟨r, hr, hp⟩ := cmo_exists shape indices hlen
  have hfa : ¬ CmoStepOk (vals shape) (vals indices) a := fun h => by have := h.1; omega
  rcases r with off | e
  · exact absurd (hp.1 a ha) hfa
  · rcases e with _ | ⟨axis, index, extent⟩ | _ | _ | _ | _ <;> simp only [cmo_Post] at hp
    · obtain ⟨a', _, hprev', hoob', hax, hidx, hext⟩ := hp
      obtain rfl := cmo_unique shape indices a a' hprev hfa hprev'
        (fun h => by have := h.1; omega)
      exact ⟨axis, index, extent, hax, hidx, hext, hr⟩
    · obtain ⟨a', _, hprev', hin', hf'⟩ := hp
      obtain rfl := cmo_unique shape indices a a' hprev hfa hprev' hf'
      omega

/-- (a) An in-bounds first failing axis yields `SizeOverflow`. -/
theorem column_major_offset_overflow (shape indices : Slice Std.Usize)
    (hlen : shape.length = indices.length) (a : ℕ) (ha : a < shape.length)
    (hprev : ∀ b < a, CmoStepOk (vals shape) (vals indices) b)
    (hin : (vals indices).getD a 0 < (vals shape).getD a 0)
    (hfail : ¬ CmoStepOk (vals shape) (vals indices) a) :
    column_major_offset shape indices = ok (.Err .SizeOverflow) := by
  obtain ⟨r, hr, hp⟩ := cmo_exists shape indices hlen
  rcases r with off | e
  · exact absurd (hp.1 a ha) hfail
  · rcases e with _ | ⟨axis, index, extent⟩ | _ | _ | _ | _ <;> simp only [cmo_Post] at hp
    · obtain ⟨a', _, hprev', hoob', -⟩ := hp
      obtain rfl := cmo_unique shape indices a a' hprev hfail hprev'
        (fun h => by have := h.1; omega)
      omega
    · exact hr

/-- (a) With equal ranks the call succeeds exactly when every axis passes. -/
theorem column_major_offset_ok_iff (shape indices : Slice Std.Usize)
    (hlen : shape.length = indices.length) :
    (∃ off, column_major_offset shape indices = ok (.Ok off)) ↔
      ∀ b < shape.length, CmoStepOk (vals shape) (vals indices) b := by
  obtain ⟨r, hr, hp⟩ := cmo_exists shape indices hlen
  rw [hr]
  constructor
  · rintro ⟨off, h⟩
    obtain rfl := Result.ok_injective h
    exact hp.1
  · intro hall
    rcases r with off | e
    · exact ⟨off, rfl⟩
    · rcases e with _ | ⟨axis, index, extent⟩ | _ | _ | _ | _ <;> simp only [cmo_Post] at hp
      · obtain ⟨a, ha, -, hoob, -⟩ := hp
        have := (hall a ha).1
        omega
      · obtain ⟨a, ha, -, -, hf⟩ := hp
        exact absurd (hall a ha) hf

/-- (b) Soundness: a returned offset is the column-major offset of in-bounds indices. -/
theorem column_major_offset_sound (shape indices : Slice Std.Usize) (off : Std.Usize)
    (h : column_major_offset shape indices = ok (.Ok off)) :
    shape.length = indices.length ∧
      List.Forall₂ (· < ·) (vals indices) (vals shape) ∧
      off.val = colMajorOffset (vals shape) (vals indices) := by
  by_cases hlen : shape.length = indices.length
  · obtain ⟨r, hr, hp⟩ := cmo_exists shape indices hlen
    rw [hr] at h
    obtain rfl := Result.ok_injective h
    exact ⟨hlen, cmo_forall₂ shape indices hlen fun a ha => (hp.1 a ha).1, hp.2⟩
  · rw [column_major_offset_rank_mismatch shape indices hlen] at h
    cases Result.ok_injective h

/-- (c) Guaranteed success. -/
theorem column_major_offset_complete (shape indices : Slice Std.Usize)
    (hlen : shape.length = indices.length)
    (hin : ∀ a < shape.length, (vals indices).getD a 0 < (vals shape).getD a 0)
    (hstride : ∀ a, a + 1 < shape.length → ((vals shape).take (a + 1)).prod ≤ Usize.max)
    (hoff : colMajorOffset (vals shape) (vals indices) ≤ Usize.max) :
    ∃ off : Std.Usize, column_major_offset shape indices = ok (.Ok off) ∧
      off.val = colMajorOffset (vals shape) (vals indices) := by
  have hall : ∀ b < shape.length, CmoStepOk (vals shape) (vals indices) b := by
    intro b hb
    have h1 := cmo_take_le (vals shape) (vals indices) (b + 1)
    have h2 := cmo_off_succ shape indices hlen b hb
    exact ⟨hin b hb, by omega, by omega, by simpa using hstride b⟩
  obtain ⟨off, h⟩ := (column_major_offset_ok_iff shape indices hlen).2 hall
  exact ⟨off, h, (column_major_offset_sound shape indices off h).2.2⟩

/-- (c) Stronger sufficient condition: the whole product fits. -/
theorem column_major_offset_complete_of_prod (shape indices : Slice Std.Usize)
    (hlen : shape.length = indices.length)
    (hin : ∀ a < shape.length, (vals indices).getD a 0 < (vals shape).getD a 0)
    (hprod : (vals shape).prod ≤ Usize.max) :
    ∃ off : Std.Usize, column_major_offset shape indices = ok (.Ok off) ∧
      off.val = colMajorOffset (vals shape) (vals indices) := by
  have hnz : 0 ∉ vals shape := fun h0 => by
    obtain ⟨a, ha, h⟩ := List.mem_iff_getElem.1 h0
    have := hin a (by simpa using ha)
    rw [List.getD_eq_getElem _ _ ha, h] at this
    omega
  have hlt := colMajorOffset_lt_prod (vals shape) (vals indices)
    (cmo_forall₂ shape indices hlen hin)
  exact column_major_offset_complete shape indices hlen hin
    (fun a _ => le_trans (prod_take_le_of_no_zero _ hnz _) hprod) (by omega)

/-- `hstride` is needed: `[usize::MAX, 2, 1]` overflows the stride although the offset is 0. -/
theorem column_major_offset_stride_witness (shape indices : Slice Std.Usize)
    (hs : vals shape = [Usize.max, 2, 1]) (hi : vals indices = [0, 0, 0]) :
    colMajorOffset (vals shape) (vals indices) = 0 ∧
      column_major_offset shape indices = ok (.Err .SizeOverflow) := by
  have hm := cmo_max_ge
  have h3 : shape.length = 3 := by rw [← vals_length, hs]; rfl
  have h3' : indices.length = 3 := by rw [← vals_length, hi]; rfl
  refine ⟨by simp [hs, hi, colMajorOffset],
    column_major_offset_overflow shape indices (by omega) 1 (by omega) (fun b hb => ?_)
      (by simp [hs, hi]) (by simp [CmoStepOk, hs, hi]; omega)⟩
  obtain rfl : b = 0 := by omega
  simp [CmoStepOk, hs, hi, colMajorOffset]; omega

/-- `hoff` is needed: in `[2, usize::MAX]` every stride fits but the offset does not. -/
theorem column_major_offset_offset_witness (shape indices : Slice Std.Usize)
    (hs : vals shape = [2, Usize.max]) (hi : vals indices = [1, Usize.max - 1]) :
    ((vals shape).take 1).prod ≤ Usize.max ∧
      column_major_offset shape indices = ok (.Err .SizeOverflow) := by
  have hm := cmo_max_ge
  have h2 : shape.length = 2 := by rw [← vals_length, hs]; rfl
  have h2' : indices.length = 2 := by rw [← vals_length, hi]; rfl
  refine ⟨by simp [hs]; omega,
    column_major_offset_overflow shape indices (by omega) 1 (by omega) (fun b hb => ?_)
      (by simp [hs, hi]; omega) (by simp [CmoStepOk, hs, hi]; omega)⟩
  obtain rfl : b = 0 := by omega
  simp [CmoStepOk, hs, hi, colMajorOffset]; omega

/-- `hprod` is not necessary: `[usize::MAX, 2]` succeeds although its product overflows. -/
theorem column_major_offset_prod_witness (shape indices : Slice Std.Usize)
    (hs : vals shape = [Usize.max, 2]) (hi : vals indices = [0, 0]) :
    Usize.max < (vals shape).prod ∧ column_major_offset shape indices = ok (.Ok 0#usize) := by
  have hm := cmo_max_ge
  have h2 : shape.length = 2 := by rw [← vals_length, hs]; rfl
  have h2' : indices.length = 2 := by rw [← vals_length, hi]; rfl
  obtain ⟨off, h, hoff⟩ := column_major_offset_complete shape indices (by omega)
    (fun a ha => by
      obtain rfl | rfl : a = 0 ∨ a = 1 := by omega
      · simp [hs, hi]; omega
      · simp [hs, hi])
    (fun a ha => by
      obtain rfl : a = 0 := by omega
      simp [hs])
    (by simp [hs, hi, colMajorOffset])
  exact ⟨by simp [hs]; omega,
    by rwa [(usize_eq_zero_iff off).2 (by simpa [hs, hi, colMajorOffset] using hoff)] at h⟩

/-! ## `write_strides` -/

private lemma ws_vals_set (o : Slice Std.Usize) (j x : Std.Usize) :
    vals (o.set j x) = (vals o).set j.val x.val :=
  slice_map_set o (·.val) j x

private def ws_post (dims out : Slice Std.Usize) :
    core.result.Result Unit LayoutKernelError × Slice Std.Usize → Prop
  | (.Ok _, o') => (∀ i ≤ dims.length, ((vals dims).take i).prod ≤ Usize.max) ∧
      vals o' = PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides (vals dims)
  | (.Err e, o') => e = .SizeOverflow ∧ ∃ k < dims.length,
      (∀ i ≤ k, ((vals dims).take i).prod ≤ Usize.max) ∧
      Usize.max < ((vals dims).take (k + 1)).prod ∧
      vals o' = (PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides (vals dims)).take (k + 1) ++
        (vals out).drop (k + 1)

private lemma ws_loop_spec (dims out : Slice Std.Usize) (hlen : dims.length = out.length) :
    write_strides_loop dims out 1#usize 0#usize ⦃ ws_post dims out ⦄ := by
  wp_loop write_strides_loop
    measure (fun st : Slice Std.Usize × Std.Usize × Std.Usize => dims.length - st.2.2.val)
    inv (fun st : Slice Std.Usize × Std.Usize × Std.Usize =>
      st.1.length = out.length ∧ st.2.2.val ≤ dims.length ∧
      vals st.1 = (PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides (vals dims)).take st.2.2.val ++
        (vals out).drop st.2.2.val ∧
      st.2.1.val = ((vals dims).take st.2.2.val).prod ∧
      ∀ i ≤ st.2.2.val, ((vals dims).take i).prod ≤ Usize.max)
  · rintro ⟨o, s, j⟩ ⟨hol, hj, ho, hs, hfit⟩
    dsimp only at hol hj ho hs hfit
    unfold write_strides_loop.body
    wp_if_lt hlt hlt' | hge
    · wp_bind (Slice.index_mut_usize_spec o j (by omega)) as ⟨x, back⟩ ⟨_, rfl⟩
      wp_bind (Slice.index_usize_spec dims j hlt') as d rfl
      have hE : (PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides (vals dims))[j.val]'(by simpa) =
          s.val := by rw [PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides_get _ _ (by simpa), hs]
      have hset : vals (o.set j s) =
          (PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides (vals dims)).take (j.val + 1) ++
            (vals out).drop (j.val + 1) := by
        rw [ws_vals_set, ho]
        exact list_set_step _ _ _ _ (by simpa) (by rw [vals_length]; omega) hE.symm
      have htake : ((vals dims).take (j.val + 1)).prod = s.val * (dims.val[j.val]).val := by
        rw [List.prod_take_succ _ _ (by simpa using hlt'), vals_get, hs]
      wp_checked_mul' hchk | z hz hz1
      · wp_ok ⟨rfl, j.val, hlt', hfit, by omega, hset⟩
      · wp_add_one_slice dims j hlt' as j1 hj1'
        wp_ok
        refine ⟨⟨by simp [hol], by omega, by rw [hj1']; exact hset, by rw [hj1', htake, hz],
          fun i hi => ?_⟩, by omega⟩
        rcases Nat.lt_or_ge i (j.val + 1) with h | h
        · exact hfit i (by omega)
        · rw [show i = j.val + 1 by omega, htake]; exact hz1
    · have hje : j.val = dims.length := by omega
      wp_ok ⟨hje ▸ hfit, by
        rw [ho, hje, List.take_of_length_le (by simp),
          List.drop_of_length_le (by rw [vals_length]; omega), List.append_nil]⟩
  · refine ⟨rfl, by simp, by simp, by simp, fun i hi => ?_⟩
    obtain rfl : i = 0 := by simpa using hi
    simpa using usize_val_le_max 1#usize

private lemma ws_spec (dims out : Slice Std.Usize) :
    write_strides dims out ⦃ r => (dims.length ≠ out.length ∧
      r = (.Err .LengthMismatch, out)) ∨ (dims.length = out.length ∧ ws_post dims out r) ⦄ := by
  unfold write_strides
  by_cases h : dims.length = out.length
  · simp only [slice_len_eq_false h, Bool.false_eq_true, ↓reduceIte]
    exact WP.spec_mono (ws_loop_spec dims out h) (fun r hr => Or.inr ⟨h, hr⟩)
  · simp only [slice_len_ne_true h, ↓reduceIte]; wp_ok (Or.inl ⟨h, rfl⟩)

/-- `write_strides` always returns `ok`. -/
theorem write_strides_total (dims out : Slice Std.Usize) : ∃ r, write_strides dims out = ok r :=
  let ⟨r, hr, _⟩ := wp_spec_to_exists (ws_spec dims out); ⟨r, hr⟩

/-- Mismatched lengths give `LengthMismatch` and leave `out` unchanged. -/
theorem write_strides_length_mismatch (dims out : Slice Std.Usize)
    (h : dims.length ≠ out.length) :
    write_strides dims out = ok (.Err .LengthMismatch, out) := by
  obtain ⟨r, hr, hspec⟩ := wp_spec_to_exists (ws_spec dims out)
  rcases hspec with ⟨_, rfl⟩ | ⟨h', _⟩
  · exact hr
  · exact absurd h' h

/-- Success: `out` becomes exactly `extraStrides dims`. -/
theorem write_strides_refines_spec (dims out : Slice Std.Usize)
    (hlen : dims.length = out.length)
    (hfit : ∀ i ≤ dims.length, ((vals dims).take i).prod ≤ Usize.max) :
    ∃ out' : Slice Std.Usize, write_strides dims out = ok (.Ok (), out') ∧
      vals out' = PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides (vals dims) := by
  obtain ⟨⟨r, out'⟩, hr, hspec⟩ := wp_spec_to_exists (ws_spec dims out)
  rcases hspec with ⟨h', _⟩ | ⟨_, hpost⟩
  · exact absurd hlen h'
  · cases r with
    | Ok u => exact ⟨out', hr, hpost.2⟩
    | Err e =>
      obtain ⟨_, k, hk, _, hover, _⟩ := hpost
      have := hfit (k + 1) hk
      omega

/-- Overflow at axis `k` (the first prefix product that does not fit is `take (k + 1)`):
`out'[0..=k]` holds the prefix products, `out'[k+1..]` is unchanged. -/
theorem write_strides_overflow (dims out : Slice Std.Usize)
    (hlen : dims.length = out.length) (k : ℕ) (hk : k < dims.length)
    (hfit : ∀ i ≤ k, ((vals dims).take i).prod ≤ Usize.max)
    (hover : Usize.max < ((vals dims).take (k + 1)).prod) :
    ∃ out' : Slice Std.Usize, write_strides dims out = ok (.Err .SizeOverflow, out') ∧
      vals out' = (PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides (vals dims)).take (k + 1) ++
        (vals out).drop (k + 1) := by
  obtain ⟨⟨r, out'⟩, hr, hspec⟩ := wp_spec_to_exists (ws_spec dims out)
  rcases hspec with ⟨h', _⟩ | ⟨_, hpost⟩
  · exact absurd hlen h'
  · cases r with
    | Ok u =>
      have := hpost.1 (k + 1) hk
      omega
    | Err e =>
      obtain ⟨rfl, k', _, hfit', hover', hvals⟩ := hpost
      have hkk : k' = k := by
        rcases Nat.lt_trichotomy k' k with h | h | h
        · have := hfit (k' + 1) h; omega
        · exact h
        · have := hfit' (k + 1) h; omega
      subst hkk
      exact ⟨out', hr, hvals⟩

/-- Every error and its post-state (converse direction). -/
theorem write_strides_err (dims out out' : Slice Std.Usize) (e : LayoutKernelError)
    (h : write_strides dims out = ok (.Err e, out')) :
    (dims.length ≠ out.length ∧ e = .LengthMismatch ∧ out' = out) ∨
      (dims.length = out.length ∧ e = .SizeOverflow ∧ ∃ k < dims.length,
        (∀ i ≤ k, ((vals dims).take i).prod ≤ Usize.max) ∧
        Usize.max < ((vals dims).take (k + 1)).prod ∧
        vals out' = (PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides (vals dims)).take (k + 1) ++
          (vals out).drop (k + 1)) := by
  obtain ⟨r, hr, hspec⟩ := wp_spec_to_exists (ws_spec dims out)
  obtain rfl := Result.ok_injective (hr.symm.trans h)
  rcases hspec with ⟨hne, hres⟩ | ⟨heq, hpost⟩
  · cases hres
    exact Or.inl ⟨hne, rfl, rfl⟩
  · exact Or.inr ⟨heq, hpost⟩

/-! ## `advance_memory_indices` -/

private def ami_good (shape idx : Slice Std.Usize) (b : ℕ) : Prop :=
  0 < (vals shape).getD b 0 ∧ (vals idx).getD b 0 + 1 = (vals shape).getD b 0

private def ami_carry_post (shape idx : Slice Std.Usize) :
    core.result.Result Std.Usize LayoutKernelError → Prop
  | .Ok p => p.val ≤ shape.length ∧ (∀ b < p.val, ami_good shape idx b) ∧
      (p.val < shape.length →
        0 < (vals shape).getD p.val 0 ∧ (vals idx).getD p.val 0 + 1 < (vals shape).getD p.val 0)
  | .Err e => ∃ a < shape.length, (∀ b < a, ami_good shape idx b) ∧
      (((vals shape).getD a 0 = 0 ∧ e = .ZeroExtent) ∨
       (0 < (vals shape).getD a 0 ∧ (vals shape).getD a 0 ≤ (vals idx).getD a 0 ∧
        ∃ axis index extent : Std.Usize, axis.val = a ∧
          index.val = (vals idx).getD a 0 ∧ extent.val = (vals shape).getD a 0 ∧
          e = .IndexOutOfBounds axis index extent))

private lemma ami_carry_spec (shape idx : Slice Std.Usize) (hlen : shape.length = idx.length) :
    carry_position shape idx ⦃ ami_carry_post shape idx ⦄ := by
  wp_loop carry_position carry_position_loop
    measure (fun j : Std.Usize => shape.length - j.val)
    inv (fun j : Std.Usize => j.val ≤ shape.length ∧ ∀ b < j.val, ami_good shape idx b)
  · rintro j ⟨hj, hgood⟩
    unfold carry_position_loop.body
    wp_if_lt hlt hlt' | hge
    · wp_bind (Slice.index_usize_spec shape j hlt') as x rfl
      wp_bind (Slice.index_usize_spec idx j (by omega)) as y rfl
      have hS := vals_getD shape j.val hlt'
      have hI := vals_getD idx j.val (by omega)
      by_cases hz : shape.val[j.val] = 0#usize
      · simp only [hz, ↓reduceIte]
        wp_ok ⟨j.val, hlt', hgood, Or.inl ⟨by rw [hS, hz]; rfl, rfl⟩⟩
      · have hz' : 0 < (shape.val[j.val]).val :=
          Nat.pos_of_ne_zero (by rwa [ne_eq, ← usize_eq_zero_iff])
        simp only [hz, ↓reduceIte]
        by_cases hge : idx.val[j.val] ≥ shape.val[j.val]
        · have hge' : (shape.val[j.val]).val ≤ (idx.val[j.val]).val := by simpa using hge
          simp only [hge, ↓reduceIte]
          wp_ok ⟨j.val, hlt', hgood, Or.inr ⟨by omega, by omega, _, _, _, rfl, hI.symm, hS.symm,
            rfl⟩⟩
        · have hlt2 : (idx.val[j.val]).val < (shape.val[j.val]).val := by simpa using hge
          simp only [hge, ↓reduceIte]
          wp_bind (Usize.sub_spec (y := 1#usize) (by simp; omega)) => m hm
          have hm' : m.val = (shape.val[j.val]).val - 1 := by simp at hm; exact hm.1
          by_cases hl : idx.val[j.val] < m
          · have hl' : (idx.val[j.val]).val < m.val := by simpa using hl
            simp only [hl, ↓reduceIte]; wp_ok ⟨by omega, hgood, fun _ => ⟨by omega, by omega⟩⟩
          · have hl' : m.val ≤ (idx.val[j.val]).val := by simpa using hl
            simp only [hl, ↓reduceIte]
            wp_add_one_slice shape j hlt' as j1 hj1'
            wp_ok
            refine ⟨⟨by omega, fun b hb => ?_⟩, by omega⟩
            rcases Nat.lt_or_ge b j.val with h | h
            · exact hgood b h
            · exact (show b = j.val by omega) ▸ ⟨by omega, by omega⟩
    · wp_ok ⟨hj, hgood, fun h => absurd h (by omega)⟩
  · exact ⟨by simp, fun b hb => absurd hb (by simp)⟩

private lemma ami_zero_prefix_spec (m : Slice Std.Usize) (e : Std.Usize) (he : e.val ≤ m.length) :
    zero_prefix m e ⦃ m' => m'.length = m.length ∧
      vals m' = (List.replicate m.length 0).take e.val ++ (vals m).drop e.val ⦄ := by
  wp_loop zero_prefix zero_prefix_loop
    measure (fun st : Slice Std.Usize × Std.Usize => e.val - st.2.val)
    inv (fun st : Slice Std.Usize × Std.Usize => st.1.length = m.length ∧ st.2.val ≤ e.val ∧
      vals st.1 = (List.replicate m.length 0).take st.2.val ++ (vals m).drop st.2.val)
  · rintro ⟨m1, j⟩ ⟨hl, hj, hv⟩
    dsimp only at hl hj hv
    unfold zero_prefix_loop.body
    wp_if_ult hlt hlt' | hge
    · wp_bind (Slice.update_spec m1 j 0#usize (by omega)) as m2 rfl
      have := usize_val_le_max e
      wp_add_one j as j1 hj1'
      have hjm : j.val < m.length := by omega
      wp_ok ⟨⟨by simp [hl], by omega, by
        rw [ws_vals_set, hv, hj1']
        exact list_set_step _ _ _ _ (by simpa using hjm) (by simpa using hjm) (by simp)⟩, by omega⟩
    · rw [show j.val = e.val by omega] at hv; wp_ok ⟨hl, hv⟩
  · exact ⟨rfl, by simp, by simp⟩

/-- List-level odometer step: bump the first coordinate that is not last, zero the ones before. -/
private def ami_odo : List ℕ → List ℕ → List ℕ
  | e :: es, c :: cs => if c + 1 < e then (c + 1) :: cs else 0 :: ami_odo es cs
  | _, _ => []

private lemma ami_odo_eq (S I : List ℕ) (h : S.length = I.length) (p : ℕ) (hp : p ≤ S.length)
    (hgood : ∀ b < p, I.getD b 0 + 1 = S.getD b 0)
    (hstop : p < S.length → I.getD p 0 + 1 < S.getD p 0) :
    ami_odo S I = (List.replicate S.length 0).take p ++
      (if p < S.length then I.set p (I.getD p 0 + 1) else I).drop p := by
  induction S generalizing I p with
  | nil => cases I with | nil => simp [ami_odo] | cons _ _ => simp at h
  | cons e es ih =>
    cases I with
    | nil => simp at h
    | cons c cs =>
      cases p with
      | zero => have := hstop (by simp); simp [ami_odo, show c + 1 < e by simpa using this]
      | succ q =>
        have h0 : c + 1 = e := by simpa using hgood 0 (by omega)
        have hq := ih cs (by simpa using h) q (by simpa using hp)
          (fun b hb => by simpa using hgood (b + 1) (by omega))
          (fun hb => by simpa using hstop (by simpa using hb))
        simp only [ami_odo, show ¬ c + 1 < e by omega, ↓reduceIte, hq, List.length_cons,
          List.replicate_succ, List.take_succ_cons, List.cons_append, List.getD_cons_succ]
        congr 1; split_ifs <;> first | rfl | omega

private lemma ami_outer (n : ℕ) (ext cur : Fin n → ℕ) :
    PencilSpec.Algorithm.Array.RegionWalk.Core.advanceOuter n ext (fun _ => 0) ⟨cur, 0⟩ =
      ⟨fun a => (ami_odo (List.ofFn ext) (List.ofFn cur)).getD a 0, 0⟩ := by
  induction n with
  | zero => simp only [PencilSpec.Algorithm.Array.RegionWalk.Core.advanceOuter]; congr 1; funext a; exact a.elim0
  | succ n ih =>
    simp only [PencilSpec.Algorithm.Array.RegionWalk.Core.advanceOuter, List.ofFn_succ, ami_odo,
      mul_zero, Nat.sub_zero, Nat.add_zero]
    split_ifs with h <;> (try rw [ih]) <;> congr 1 <;> funext a <;>
      exact Fin.cases (by simp) (fun _ => by simp) a

private lemma ami_ofFn (L : List ℕ) (n : ℕ) (h : L.length = n) :
    List.ofFn (fun a : Fin n => L.getD a 0) = L := by
  subst h; apply List.ext_getElem <;> simp

private def ami_post (shape idx : Slice Std.Usize) :
    core.result.Result Bool LayoutKernelError × Slice Std.Usize → Prop
  | (.Ok w, idx') => ∃ p ≤ shape.length, (∀ b < p, ami_good shape idx b) ∧
      (p < shape.length →
        0 < (vals shape).getD p 0 ∧ (vals idx).getD p 0 + 1 < (vals shape).getD p 0) ∧
      (w = true ↔ p = shape.length) ∧ idx'.length = shape.length ∧
      vals idx' = (List.replicate shape.length 0).take p ++
        (if p < shape.length then (vals idx).set p ((vals idx).getD p 0 + 1)
         else vals idx).drop p
  | (.Err e, idx') => idx' = idx ∧ ami_carry_post shape idx (.Err e)

private lemma ws_len_eq' (p : Std.Usize) (a : Slice Std.Usize) :
    p = Slice.len a ↔ p.val = a.length :=
  ⟨fun h => by simp [h], fun h => UScalar.eq_of_val_eq (by simpa using h)⟩

private lemma ami_step_spec (shape idx : Slice Std.Usize) (h : shape.length = idx.length) :
    step_first_axis shape idx ⦃ b idx1 =>
      (b = true ∧ 0 < shape.length ∧ 0 < (vals shape).getD 0 0 ∧
        (vals idx).getD 0 0 + 1 < (vals shape).getD 0 0 ∧ idx1.length = idx.length ∧
        vals idx1 = (vals idx).set 0 ((vals idx).getD 0 0 + 1)) ∨
      (b = false ∧ idx1 = idx) ⦄ := by
  unfold step_first_axis
  wp_bind (core.slice.Slice.is_empty_spec shape) as b hb
  by_cases he : shape.length = 0
  · simp only [(Iff.of_eq hb).2 he, ↓reduceIte]; wp_ok (Or.inr ⟨rfl, rfl⟩)
  have hbf : b = false := by cases b <;> simp_all
  simp only [hbf, Bool.false_eq_true, ↓reduceIte]
  have h0s : 0 < shape.length := Nat.pos_of_ne_zero he
  have h0i : 0 < idx.length := h ▸ h0s
  have hS := vals_getD shape 0 h0s
  have hI := vals_getD idx 0 h0i
  wp_bind (Slice.index_usize_spec shape 0#usize (by simpa using h0s)) as e rfl
  by_cases hz : shape.val[(0#usize : Std.Usize).val] = 0#usize
  · simp only [hz, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]; wp_ok (Or.inr ⟨rfl, rfl⟩)
  have hz_val : (shape.val[0]'h0s).val ≠ 0 := fun h0 => hz ((usize_eq_zero_iff _).2 h0)
  simp only [bne_iff_ne, ne_eq, hz, not_false_eq_true, ↓reduceIte]
  wp_bind (Slice.index_usize_spec idx 0#usize (by simpa using h0i)) as x rfl
  wp_bind (Usize.sub_spec (x := shape.val[(0#usize : Std.Usize).val]) (y := 1#usize)
    (by simp; omega)) => e1 he1
  have he1' : e1.val = (shape.val[0]'h0s).val - 1 := by simpa using he1.1
  by_cases hl : idx.val[(0#usize : Std.Usize).val] < e1
  · have hl' : (idx.val[0]'h0i).val < (shape.val[0]'h0s).val - 1 := by
      have : (idx.val[(0#usize : Std.Usize).val]).val < e1.val := hl
      simpa [he1'] using this
    simp only [hl, ↓reduceIte]
    have := usize_val_le_max (shape.val[0]'h0s)
    wp_bind (Usize.add_spec (y := 1#usize) (by simp; omega)) => i2 hi2
    wp_bind (Slice.update_spec idx 0#usize i2 (by simpa using h0i)) as m rfl
    wp_ok (Or.inl ⟨rfl, h0s, by omega, by omega, by simp, by rw [ws_vals_set, hI]; simp [hi2]⟩)
  · simp only [hl, ↓reduceIte]; wp_ok (Or.inr ⟨rfl, rfl⟩)

private lemma ami_spec (shape idx : Slice Std.Usize) :
    advance_memory_indices shape idx ⦃ r => (shape.length ≠ idx.length ∧
      r = (.Err .LengthMismatch, idx)) ∨ (shape.length = idx.length ∧ ami_post shape idx r) ⦄ := by
  unfold advance_memory_indices
  by_cases h : shape.length = idx.length
  · simp only [slice_len_eq_false h, Bool.false_eq_true, ↓reduceIte]
    wp_bind (ami_step_spec shape idx h) as ⟨b, idx1⟩ hb
    rcases hb with ⟨rfl, hpos, h0, hlt, hl1, hv1⟩ | ⟨rfl, hid⟩
    · wp_ok (Or.inr ⟨h, 0, Nat.zero_le _, fun b hb => absurd hb (Nat.not_lt_zero b),
        fun _ => ⟨h0, hlt⟩, by simp only [Bool.false_eq_true, false_iff]; omega,
        by omega, by simp [hv1, hpos]⟩)
    subst idx1
    wp_bind (ami_carry_spec shape idx h) => r hr
    cases r with
    | Ok p =>
      wp_try_ok p
      obtain ⟨hp, hgood, hstop⟩ := hr
      apply WP.spec_bind (Pₘ := fun m1 : Slice Std.Usize => m1.length = idx.length ∧
        vals m1 = if p.val < shape.length then
          (vals idx).set p.val ((vals idx).getD p.val 0 + 1) else vals idx)
      · wp_if_lt hpl hps | hge
        · have hpl' : p.val < idx.length := h ▸ hps
          wp_bind (Slice.index_usize_spec idx p hpl') as x rfl
          obtain ⟨_, hlt⟩ := hstop hps
          have hI := vals_getD idx p.val hpl'
          have := usize_val_le_max (shape.val[p.val]'hps)
          have hS := vals_getD shape p.val hps
          wp_bind (Usize.add_spec (y := 1#usize) (by simp; omega)) => i4 h4
          apply WP.spec_mono (Slice.update_spec idx p i4 hpl')
          rintro m rfl
          simp only [hps, ↓reduceIte]
          exact ⟨by simp, by rw [ws_vals_set, hI]; congr 1⟩
        · wp_ok ⟨rfl, by simp [Nat.not_lt.2 hge]⟩
      · rintro m1 ⟨hl1, hv1⟩
        wp_bind (ami_zero_prefix_spec m1 p (by omega)) as m2 ⟨hl2, hv2⟩
        wp_ok (Or.inr ⟨h, p.val, hp, hgood, hstop,
          by rw [decide_eq_true_iff, ws_len_eq' p shape], by omega, by rw [hv2, hv1, hl1, ← h]⟩)
    | Err e =>
      wp_try_err_ok Bool LayoutKernelError e
      exact Or.inr ⟨h, rfl, hr⟩
  · simp only [slice_len_ne_true h, ↓reduceIte]; wp_ok (Or.inl ⟨h, rfl⟩)

/-- `advance_memory_indices` always returns `ok`. -/
theorem advance_memory_indices_total (shape idx : Slice Std.Usize) :
    ∃ r, advance_memory_indices shape idx = ok r :=
  let ⟨r, hr, _⟩ := wp_spec_to_exists (ami_spec shape idx); ⟨r, hr⟩

/-- Every error leaves `memory_indices` unchanged and comes from the first visited bad axis. -/
theorem advance_memory_indices_err (shape idx idx' : Slice Std.Usize) (e : LayoutKernelError)
    (h : advance_memory_indices shape idx = ok (.Err e, idx')) :
    idx' = idx ∧
      ((shape.length ≠ idx.length ∧ e = .LengthMismatch) ∨
       (shape.length = idx.length ∧ ∃ a < shape.length,
          (∀ b < a, 0 < (vals shape).getD b 0 ∧
            (vals idx).getD b 0 + 1 = (vals shape).getD b 0) ∧
          (((vals shape).getD a 0 = 0 ∧ e = .ZeroExtent) ∨
           (0 < (vals shape).getD a 0 ∧ (vals shape).getD a 0 ≤ (vals idx).getD a 0 ∧
            ∃ axis index extent : Std.Usize, axis.val = a ∧
              index.val = (vals idx).getD a 0 ∧ extent.val = (vals shape).getD a 0 ∧
              e = .IndexOutOfBounds axis index extent)))) := by
  obtain ⟨r, hr, hspec⟩ := wp_spec_to_exists (ami_spec shape idx)
  obtain rfl := Result.ok_injective (hr.symm.trans h)
  rcases hspec with ⟨hne, hres⟩ | ⟨heq, hidx, hpost⟩
  · cases hres
    exact ⟨rfl, Or.inl ⟨hne, rfl⟩⟩
  · exact ⟨hidx, Or.inr ⟨heq, hpost⟩⟩

/-- Valid odometer state: exact agreement with `Algorithm.Array.ArrayOps.GridAndGuards.advanceMemoryIndices` and the
zero-stride `Algorithm.Array.RegionWalk.Core.advanceOuter`; `wrapped` iff every coordinate was last. -/
theorem advance_memory_indices_refines_spec (shape idx : Slice Std.Usize)
    (hlen : shape.length = idx.length)
    (hvalid : ∀ a < shape.length,
      0 < (vals shape).getD a 0 ∧ (vals idx).getD a 0 < (vals shape).getD a 0) :
    ∃ (wrapped : Bool) (idx' : Slice Std.Usize),
      advance_memory_indices shape idx = ok (.Ok wrapped, idx') ∧
      idx'.length = shape.length ∧
      (fun a : Fin shape.length => (vals idx').getD a 0) =
        PencilSpec.Algorithm.Array.ArrayOps.GridAndGuards.advanceMemoryIndices
          (fun a : Fin shape.length => (vals shape).getD a 0)
          (fun a : Fin shape.length => (vals idx).getD a 0) ∧
      PencilSpec.Algorithm.Array.RegionWalk.Core.advanceOuter shape.length
          (fun a : Fin shape.length => (vals shape).getD a 0) (fun _ => 0)
          ⟨fun a => (vals idx).getD a 0, 0⟩ =
        ⟨fun a => (vals idx').getD a 0, 0⟩ ∧
      (wrapped = true ↔
        ∀ a < shape.length, (vals idx).getD a 0 = (vals shape).getD a 0 - 1) := by
  obtain ⟨⟨res, idx'⟩, hr, hspec⟩ := wp_spec_to_exists (ami_spec shape idx)
  rcases hspec with ⟨hne, _⟩ | ⟨_, hpost⟩
  · exact absurd hlen hne
  cases res with
  | Err e =>
    obtain ⟨_, a, ha, _, hbad⟩ := hpost
    have := hvalid a ha
    rcases hbad with ⟨h0, _⟩ | ⟨_, hle, _⟩ <;> omega
  | Ok w =>
    obtain ⟨p, hp, hgood, hstop, hw, hl, hv⟩ := hpost
    have hodo : ami_odo (vals shape) (vals idx) = vals idx' := by
      rw [hv, ami_odo_eq _ _ (by simp [hlen]) p (by simpa using hp)
        (fun b hb => (hgood b hb).2) (fun hb => (hstop (by simpa using hb)).2), vals_length]
    have hout := ami_outer shape.length (fun a => (vals shape).getD a 0)
      (fun a => (vals idx).getD a 0)
    rw [ami_ofFn _ _ (vals_length _), ami_ofFn _ _ (by simp [hlen]), hodo] at hout
    refine ⟨w, idx', hr, hl, ?_, hout, ?_⟩
    · rw [PencilSpec.Algorithm.Array.ArrayOps.GridAndGuards.advanceMemoryIndices, hout]
    · rw [hw]
      constructor
      · intro hpn a ha
        have := (hgood a (by omega)).2
        omega
      · intro hall
        by_contra hpn
        have hlt : p < shape.length := by omega
        have := hall p hlt
        have := hstop hlt
        omega

/-! ## `validate_extents` -/

private def ve_step : (ℕ × ℕ) × ℕ → Option PencilSpec.Spec.Array.ArrayOps.PointwiseError :=
  fun ((i, o), axis) => if i = o ∨ i = 1 then none else some (.extent none axis i o)

private def ve_rest (input output : List ℕ) (j : ℕ) :
    Option PencilSpec.Spec.Array.ArrayOps.PointwiseError :=
  (((input.drop j).zip (output.drop j)).zipIdx j).findSome? ve_step

private def ve_post (t : Option PencilSpec.Spec.Array.ArrayOps.PointwiseError) :
    core.result.Result Unit LayoutKernelError → Prop
  | .Ok () => t = none
  | .Err (.ExtentMismatch axis out inp) => t = some (.extent none axis.val inp.val out.val)
  | .Err _ => False

private lemma ve_loop_spec (input output : Slice Std.Usize) (hlen : input.length = output.length)
    (j : Std.Usize) :
    validate_extents_loop input output j
      ⦃ ve_post (ve_rest (vals input) (vals output) j.val) ⦄ := by
  wp_loop validate_extents_loop
    measure (fun k : Std.Usize => input.length - k.val)
    inv (fun k : Std.Usize =>
      ve_rest (vals input) (vals output) k.val = ve_rest (vals input) (vals output) j.val)
  · intro k hk
    unfold validate_extents_loop.body
    wp_if_lt hlt hlt' | hge
    · have hlo : k.val < output.length := hlen ▸ hlt'
      wp_bind (Slice.index_usize_spec input k hlt') as x rfl
      wp_bind (Slice.index_usize_spec output k hlo) as y rfl
      have hcons : ve_rest (vals input) (vals output) k.val =
          (ve_step ((input.val[k.val].val, output.val[k.val].val), k.val)).or
            (ve_rest (vals input) (vals output) (k.val + 1)) := by
        rw [ve_rest, vals_drop input k.val hlt', vals_drop output k.val hlo, List.zip_cons_cons,
          List.zipIdx_cons, List.findSome?_cons]
        cases ve_step ((input.val[k.val].val, output.val[k.val].val), k.val) <;> rfl
      have hmax : k.val + (1#usize : Std.Usize).val ≤ Usize.max := by
        have := slice_len_le_max input; simp; omega
      have hnext (hn : ve_step ((input.val[k.val].val, output.val[k.val].val), k.val) = none) :
          (k + 1#usize) ⦃ k1 => ve_rest (vals input) (vals output) k1.val =
          ve_rest (vals input) (vals output) j.val ∧ input.length - k1.val < input.length - k.val ⦄
          := by
        apply WP.spec_mono (Usize.add_spec hmax)
        intro k1 hk1
        have hk1' : k1.val = k.val + 1 := by simpa using hk1
        refine ⟨?_, by omega⟩
        rw [← hk, hcons, hn, hk1', Option.none_or]
      by_cases heq : input.val[k.val] = output.val[k.val]
      · have hn : ve_step ((input.val[k.val].val, output.val[k.val].val), k.val) = none := by
          simp [ve_step, heq]
        simp only [heq, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
        exact WP.spec_bind (hnext hn) (fun k1 h => by simpa using h)
      · simp only [bne_iff_ne, ne_eq, heq, not_false_eq_true, ↓reduceIte]
        by_cases h1 : input.val[k.val] = 1#usize
        · have hn : ve_step ((input.val[k.val].val, output.val[k.val].val), k.val) = none := by
            simp [ve_step, h1]
          simp only [h1, not_true_eq_false, ↓reduceIte]
          exact WP.spec_bind (hnext hn) (fun k1 h => by simpa using h)
        · simp only [h1, not_false_eq_true, ↓reduceIte, WP.spec_ok]
          have hv : input.val[k.val].val ≠ output.val[k.val].val :=
            fun h => heq (UScalar.eq_of_val_eq h)
          have hv1 : input.val[k.val].val ≠ 1 :=
            fun h => h1 (UScalar.eq_of_val_eq (by simpa using h))
          rw [← hk, hcons]
          simp [ve_post, ve_step, hv, hv1]
    · simp only [WP.spec_ok]
      rw [← hk, ve_rest, List.drop_of_length_le (by simpa using hge)]
      simp [ve_post]
  · rfl

private lemma ve_rest_zero (input output : List ℕ) (h : input.length = output.length) :
    PencilSpec.Algorithm.Array.ArrayOps.Pointwise.validateExtents none input output = ve_rest input output 0 := by
  simp only [PencilSpec.Algorithm.Array.ArrayOps.Pointwise.validateExtents, h, ne_eq, not_true_eq_false,
    ↓reduceIte, ve_rest, List.drop_zero]
  rfl

/-- Exact agreement with `Algorithm.Array.ArrayOps.Pointwise.validateExtents` (no index tag). -/
theorem validate_extents_refines_spec (input output : Slice Std.Usize) :
    ∃ r, validate_extents input output = ok r ∧
      match r with
      | .Ok () =>
          PencilSpec.Algorithm.Array.ArrayOps.Pointwise.validateExtents none (vals input) (vals output) = none
      | .Err (.RankMismatch expected actual) =>
          PencilSpec.Algorithm.Array.ArrayOps.Pointwise.validateExtents none (vals input) (vals output) =
            some (.rank none expected.val actual.val)
      | .Err (.ExtentMismatch axis out inp) =>
          PencilSpec.Algorithm.Array.ArrayOps.Pointwise.validateExtents none (vals input) (vals output) =
            some (.extent none axis.val inp.val out.val)
      | .Err _ => False := by
  apply wp_spec_to_exists
  unfold validate_extents
  by_cases hl : input.length = output.length
  · simp only [slice_len_eq_false hl, Bool.false_eq_true, ↓reduceIte]
    apply WP.spec_mono (ve_loop_spec input output hl 0#usize)
    intro r hr
    rw [ve_rest_zero _ _ (by simpa using hl)]
    rcases r with _ | e
    · exact hr
    · cases e <;> first | exact hr | exact hr.elim
  · simp only [slice_len_ne_true hl, ↓reduceIte, WP.spec_ok]
    simp [PencilSpec.Algorithm.Array.ArrayOps.Pointwise.validateExtents, hl]

/-- `validate_extents` succeeds exactly on broadcast-compatible extents. -/
theorem validate_extents_ok_iff (input output : Slice Std.Usize) :
    validate_extents input output = ok (.Ok ()) ↔
      PencilSpec.Spec.Array.ArrayOps.BroadcastCompatible (vals input) (vals output) := by
  obtain ⟨r, hr, hspec⟩ := validate_extents_refines_spec input output
  rw [hr, ← PencilSpec.Algorithm.Array.ArrayOps.Pointwise.validateExtents_ok none]
  rcases r with _ | e
  · simpa using hspec
  · cases e <;> simp_all

/-! ## `broadcast_linear_index` -/

/-- Any slice length differing from `output_dims` gives `LengthMismatch` before indexing. -/
theorem broadcast_linear_index_length_mismatch (out : Std.Usize)
    (output_dims dims strides output_strides : Slice Std.Usize)
    (h : ¬ (dims.length = output_dims.length ∧ strides.length = output_dims.length ∧
      output_strides.length = output_dims.length)) :
    broadcast_linear_index out output_dims dims strides output_strides =
      ok (.Err .LengthMismatch) := by
  unfold broadcast_linear_index
  by_cases hd : dims.length = output_dims.length <;>
    by_cases hs : strides.length = output_dims.length <;>
    by_cases ho : output_strides.length = output_dims.length
  · exact (h ⟨hd, hs, ho⟩).elim
  all_goals simp [slice_len_eq_false, slice_len_ne_true, *]

private def bl_term (out : ℕ) (od dims s os : List ℕ) (a : ℕ) : ℕ :=
  (if dims.getD a 0 = 1 then 0 else out / os.getD a 0 % od.getD a 0) * s.getD a 0

private lemma bl_coord_spec (dk idx : Std.Usize) :
    (if dk = 1#usize then ok 0#usize else ok idx : Result Std.Usize)
      ⦃ c => c.val = if dk.val = 1 then 0 else idx.val ⦄ := by
  by_cases h : dk = 1#usize
  · simp [h, WP.spec_ok]
  · simp [h, show dk.val ≠ 1 from fun e => h (UScalar.eq_of_val_eq (by simpa using e)), WP.spec_ok]

private lemma bl_body_spec (out : Std.Usize)
    (output_dims dims strides output_strides : Slice Std.Usize)
    (hd : dims.length = output_dims.length) (hs : strides.length = output_dims.length)
    (ho : output_strides.length = output_dims.length) (lin k : Std.Usize) :
    broadcast_linear_sum_loop.body out output_dims dims strides output_strides lin k ⦃ r =>
      if k.val < output_dims.length then
        match r with
        | .cont (l1, k1) => k1.val = k.val + 1 ∧
            l1.val = lin.val + bl_term out.val (vals output_dims) (vals dims)
              (vals strides) (vals output_strides) k.val
        | .done _ => (vals output_dims).getD k.val 0 = 0 ∨
            (vals output_strides).getD k.val 0 = 0 ∨
            Usize.max < lin.val + bl_term out.val (vals output_dims) (vals dims)
              (vals strides) (vals output_strides) k.val
      else r = .done (.Ok lin) ⦄ := by
  unfold broadcast_linear_sum_loop.body
  wp_if_lt hlt hlt' | hge
  · simp only [hlt', ↓reduceIte]
    have hko : k.val < output_strides.length := ho ▸ hlt'
    have hkd : k.val < dims.length := hd ▸ hlt'
    have hks : k.val < strides.length := hs ▸ hlt'
    wp_bind (Slice.index_usize_spec output_dims k hlt') as e rfl
    wp_bind (Slice.index_usize_spec output_strides k hko) as os rfl
    by_cases he0 : output_dims.val[k.val] = 0#usize
    · simp only [he0, ↓reduceIte]; wp_ok (Or.inl (by rw [vals_getD _ _ hlt', he0]; rfl))
    by_cases ho0 : output_strides.val[k.val] = 0#usize
    · simp only [he0, ho0, ↓reduceIte]; wp_ok (Or.inr (Or.inl (by rw [vals_getD _ _ hko, ho0]; rfl)))
    simp only [he0, ho0, ↓reduceIte]
    have he0' : output_dims.val[k.val].val ≠ 0 := by rwa [ne_eq, ← usize_eq_zero_iff]
    have ho0' : output_strides.val[k.val].val ≠ 0 := by rwa [ne_eq, ← usize_eq_zero_iff]
    wp_bind (Usize.div_spec out ho0') as q hq
    wp_bind (Usize.rem_spec q he0') as idx hidx
    wp_bind (Slice.index_usize_spec dims k hkd) as dk rfl
    wp_bind (bl_coord_spec dims.val[k.val] idx) as c hc
    wp_bind (Slice.index_usize_spec strides k hks) as sk rfl
    have hterm : bl_term out.val (vals output_dims) (vals dims) (vals strides)
        (vals output_strides) k.val = c.val * strides.val[k.val].val := by
      rw [bl_term, vals_getD _ _ hlt', vals_getD _ _ hkd, vals_getD _ _ hks, vals_getD _ _ hko, hc,
        hidx, hq]
    wp_checked_mul hmul | t ht
    · wp_ok (Or.inr (Or.inr (by omega)))
    · wp_checked_add hadd | l1 hl1
      · wp_ok (Or.inr (Or.inr (by omega)))
      · wp_add_one_slice output_dims k hlt' as k1 hk1'
        wp_ok ⟨hk1', by rw [hl1, ht, hterm]⟩
  · simp [Nat.not_lt.2 hge, WP.spec_ok]

private lemma bl_loop_total (out : Std.Usize)
    (output_dims dims strides output_strides : Slice Std.Usize)
    (hd : dims.length = output_dims.length) (hs : strides.length = output_dims.length)
    (ho : output_strides.length = output_dims.length) (linear axis : Std.Usize) :
    broadcast_linear_sum_loop out output_dims dims strides output_strides linear axis
      ⦃ _ => True ⦄ := by
  wp_loop broadcast_linear_sum_loop
    measure (fun st : Std.Usize × Std.Usize => output_dims.length - st.2.val)
    inv (fun _ => True)
  · rintro ⟨lin, k⟩ -
    apply WP.spec_mono (bl_body_spec out output_dims dims strides output_strides hd hs ho lin k)
    intro r hr; split_ifs at hr with hlt
    · rcases r with ⟨l1, k1⟩ | _
      · exact ⟨trivial, by dsimp only; omega⟩
      · trivial
    · subst hr; trivial
  · trivial

/-- `broadcast_linear_index` never panics or diverges, for arbitrary inputs. -/
theorem broadcast_linear_index_total (out : Std.Usize)
    (output_dims dims strides output_strides : Slice Std.Usize) :
    ∃ r, broadcast_linear_index out output_dims dims strides output_strides = ok r := by
  by_cases h : dims.length = output_dims.length ∧ strides.length = output_dims.length ∧
      output_strides.length = output_dims.length
  · obtain ⟨hd, hs, ho⟩ := h
    obtain ⟨r, hr, -⟩ := wp_spec_to_exists
      (bl_loop_total out output_dims dims strides output_strides hd hs ho 0#usize 0#usize)
    exact ⟨r, by simpa [broadcast_linear_index, slice_len_eq_false hd, slice_len_eq_false hs,
      slice_len_eq_false ho] using hr⟩
  · exact ⟨_, broadcast_linear_index_length_mismatch out output_dims dims strides output_strides h⟩

private lemma bl_ne_zero (s : Slice Std.Usize) (h : 0 ∉ vals s) (k : ℕ) (hk : k < s.length) :
    (s.val[k]'hk).val ≠ 0 := fun e =>
  h (e ▸ vals_get s k (by simpa using hk) ▸ List.getElem_mem _)

private lemma bl_loop_spec (out : Std.Usize)
    (output_dims dims strides output_strides : Slice Std.Usize)
    (hd : dims.length = output_dims.length) (hs : strides.length = output_dims.length)
    (ho : output_strides.length = output_dims.length)
    (hzd : 0 ∉ vals output_dims) (hzo : 0 ∉ vals output_strides)
    (hbound : ∑ a ∈ Finset.range output_dims.length,
      bl_term out.val (vals output_dims) (vals dims) (vals strides) (vals output_strides) a ≤
        Usize.max) :
    broadcast_linear_sum_loop out output_dims dims strides output_strides 0#usize 0#usize
      ⦃ r => ∃ v : Std.Usize, r = .Ok v ∧ v.val = ∑ a ∈ Finset.range output_dims.length,
        bl_term out.val (vals output_dims) (vals dims) (vals strides) (vals output_strides) a ⦄
      := by
  set S := fun j => ∑ a ∈ Finset.range j,
    bl_term out.val (vals output_dims) (vals dims) (vals strides) (vals output_strides) a
    with hS
  have hmono : ∀ j ≤ output_dims.length, S j ≤ Usize.max := fun j hj =>
    (Finset.sum_le_sum_of_subset (Finset.range_subset_range.2 hj)).trans hbound
  wp_loop broadcast_linear_sum_loop
    measure (fun st : Std.Usize × Std.Usize => output_dims.length - st.2.val)
    inv (fun st : Std.Usize × Std.Usize => st.2.val ≤ output_dims.length ∧ st.1.val = S st.2.val)
  · rintro ⟨lin, k⟩ ⟨hkn, hlin⟩
    dsimp only at hkn hlin
    apply WP.spec_mono (bl_body_spec out output_dims dims strides output_strides hd hs ho lin k)
    intro r hr; split_ifs at hr with hlt
    · have hsucc : S (k.val + 1) = lin.val + bl_term out.val (vals output_dims) (vals dims)
          (vals strides) (vals output_strides) k.val := by
        rw [hlin]; simp only [hS, Finset.sum_range_succ]
      have hle := hmono (k.val + 1) (by omega)
      rcases r with ⟨l1, k1⟩ | y
      · exact ⟨⟨by dsimp only; omega, by dsimp only; rw [hr.1, hsucc, hr.2]⟩, by dsimp only; omega⟩
      · rcases hr with h0 | h0 | hov
        · rw [vals_getD _ _ hlt] at h0; exact (bl_ne_zero output_dims hzd k.val hlt h0).elim
        · rw [vals_getD _ _ (ho ▸ hlt)] at h0; exact (bl_ne_zero output_strides hzo k.val (ho ▸ hlt) h0).elim
        · omega
    · subst hr; exact ⟨lin, rfl, by rw [hlin, show k.val = output_dims.length by omega]⟩
  · exact ⟨by simp, by simp [hS]⟩

private lemma bl_rust_eq_range (out : ℕ) (od dims s os : List ℕ)
    (hd : dims.length = od.length) (hi : s.length = dims.length) (ho : os.length = od.length) :
    PencilSpec.Algorithm.Array.ArrayOps.Pointwise.broadcastLinearRust out od dims s os hd hi ho =
      ∑ a ∈ Finset.range od.length, bl_term out od dims s os a := by
  rw [PencilSpec.Algorithm.Array.ArrayOps.Pointwise.broadcastLinearRust, ← Fin.sum_univ_eq_sum_range]
  apply Finset.sum_congr rfl
  intro a _
  have ha : a.val < dims.length := by rw [hd]; exact a.isLt
  have hb : a.val < os.length := by rw [ho]; exact a.isLt
  have hc : a.val < s.length := by rw [hi]; exact ha
  rw [bl_term, List.getD_eq_getElem _ _ ha, List.getD_eq_getElem _ _ hb,
    List.getD_eq_getElem _ _ a.isLt, List.getD_eq_getElem _ _ hc]

private lemma bl_rust_eq_slot (out : ℕ) (od dims s os : List ℕ)
    (hd : dims.length = od.length) (hi : s.length = dims.length) (ho : os.length = od.length)
    (hs : s = PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides dims)
    (hos : os = PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides od) :
    PencilSpec.Algorithm.Array.ArrayOps.Pointwise.broadcastLinearRust out od dims s os hd hi ho =
      PencilSpec.Algorithm.Array.ArrayOps.Pointwise.broadcastSlot dims od hd out := by
  subst hs hos
  rfl

private lemma bl_strides_ne_zero (l : List ℕ) (h : 0 ∉ l) :
    0 ∉ PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides l := by
  intro hm
  obtain ⟨i, hi, he⟩ := List.mem_iff_getElem.1 hm
  have hi' : i < l.length := by simpa using hi
  rw [PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides_get l i hi'] at he
  exact h (List.mem_of_mem_take (List.prod_eq_zero_iff.1 he))

/-- Exact agreement with `broadcastLinearRust`, and the result is the column-major offset of
the broadcast coordinate, in bounds for the input. -/
theorem broadcast_linear_index_refines_spec (out : Std.Usize)
    (output_dims dims strides output_strides : Slice Std.Usize)
    (hcompat : PencilSpec.Spec.Array.ArrayOps.BroadcastCompatible (vals dims) (vals output_dims))
    (hs : vals strides = PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides (vals dims))
    (hos : vals output_strides = PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides (vals output_dims))
    (hout : out.val < (vals output_dims).prod) (hfit : (vals dims).prod ≤ Usize.max) :
    ∃ idx : Std.Usize,
      broadcast_linear_index out output_dims dims strides output_strides = ok (.Ok idx) ∧
      idx.val = PencilSpec.Algorithm.Array.ArrayOps.Pointwise.broadcastLinearRust out.val (vals output_dims)
        (vals dims) (vals strides) (vals output_strides) hcompat.length_eq
        (by rw [hs]; simp) (by rw [hos]; simp) ∧
      idx.val = colMajorOffset (vals dims)
        (PencilSpec.Spec.Array.ArrayOps.broadcastIndex (vals dims)
          (colMajorDecode (vals output_dims) out.val)) ∧
      idx.val < (vals dims).prod := by
  have hd : dims.length = output_dims.length := by simpa using hcompat.length_eq
  have hsl : strides.length = output_dims.length := by
    rw [← hd, ← vals_length, hs]; simp
  have hol : output_strides.length = output_dims.length := by
    rw [← vals_length, hos]; simp
  have hzd : 0 ∉ vals output_dims := fun h => by
    rw [List.prod_eq_zero h] at hout; omega
  have hzo : 0 ∉ vals output_strides := hos ▸ bl_strides_ne_zero _ hzd
  have hslot := PencilSpec.Algorithm.Array.ArrayOps.Pointwise.broadcastLinearRust_eq_colMajorOffset hcompat hout
  have heq := bl_rust_eq_slot out.val (vals output_dims) (vals dims) (vals strides)
    (vals output_strides) hcompat.length_eq (by rw [hs]; simp) (by rw [hos]; simp) hs hos
  have hrange := (bl_rust_eq_range out.val (vals output_dims) (vals dims) (vals strides)
    (vals output_strides) hcompat.length_eq (by rw [hs]; simp) (by rw [hos]; simp)).trans
    (by rw [vals_length])
  obtain ⟨r, hr, v, rfl, hv⟩ := wp_spec_to_exists
    (bl_loop_spec out output_dims dims strides output_strides hd hsl hol hzd hzo
      (by rw [← hrange, heq]; omega))
  refine ⟨v, ?_, by rw [hv, hrange], ?_, ?_⟩
  · simpa [broadcast_linear_index, slice_len_eq_false hd, slice_len_eq_false hsl, slice_len_eq_false hol] using hr
  · rw [hv, ← hrange, heq, hslot.1]
  · rw [hv, ← hrange, heq]; exact hslot.2

end PencilSpec.Impl.Array.LayoutKernelRefinement
