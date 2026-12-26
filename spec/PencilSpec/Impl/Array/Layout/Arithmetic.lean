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

/-! Refinement of the arithmetic kernels of `layout_kernel.rs`. Every public kernel returns an
outer `ok` on all inputs and both `usize` widths.
- `checked_product`: the zero-first checked product.
- `column_major_offset`: sequential error completeness, soundness against `colMajorOffset`, and
  guaranteed success, with witnesses showing which hypotheses are needed.
- `write_strides`: `extraStrides`, and the exact `out` after an overflow. -/
namespace PencilSpec.Impl.Array.Layout.Arithmetic

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Algorithm.Array.ArrayLayout
open PencilSpec.Impl.LayoutKernel
open PencilSpec.Impl.RefinementCommon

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
        rw [List.prod_take_succ _ _ (by simpa using hlt'), vals_getElem, hq]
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
  rw [list_take_succ _ _ (by simpa using ha), vals_getElem]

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
          rw [hts, hti, colMajorOffset_append _ _ _ _ (by simp [hlen]), ho]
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
    colMajorOffset_append _ _ _ _ (by simp [hlen]), vals_getD indices b (hlen ▸ hb)]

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
    have h1 := colMajorOffset_take_le (vals shape) (vals indices) (b + 1)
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
        rw [vals_set, ho]
        exact list_set_step _ _ _ _ (by simpa) (by rw [vals_length]; omega) hE.symm
      have htake : ((vals dims).take (j.val + 1)).prod = s.val * (dims.val[j.val]).val := by
        rw [List.prod_take_succ _ _ (by simpa using hlt'), vals_getElem, hs]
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

end PencilSpec.Impl.Array.Layout.Arithmetic
