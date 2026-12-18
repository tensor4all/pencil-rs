import Aeneas
import PencilSpec.Spec.ArrayOps
import PencilSpec.Spec.IoPersistence
import PencilSpec.Algorithm.ArrayLayout
import PencilSpec.Algorithm.IoFormat
import PencilSpec.Impl.ScalarCodeKernel
import PencilSpec.Impl.FormatKernel
import PencilSpec.Impl.IndexDecodeKernel

/-!
# Rust-to-Algorithm-to-Spec refinement for the `pencil-io` format kernels

Connects the Aeneas extractions of `crates/pencil-io/src/scalar_code_kernel.rs`,
`format_kernel.rs` and `index_decode_kernel.rs` to `Algorithm.IoFormat`,
`Algorithm.ArrayLayout` and `Spec.IoPersistence`. Every theorem holds for both 32-bit and
64-bit `usize` and proves the outer Aeneas `ok` (no panic, no overflow):
- `element_count_refines_spec`, `element_count_u64_two_refines_spec`: zero-first checked
  products equal `elementCountImpl` and `ZeroFirstCheckedProductSpec` at `usize::MAX` and
  `u64::MAX`.
- `valid_shape_refines_spec`: non-empty shapes whose zero-first product exists.
- `is_permutation_refines_spec`: exactly `isPermutationImpl`, including `n ≤ 1024`, the
  empty permutation, and rejection of `[2^32]` without 32-bit truncation.
- `scalar_tables_refines_public`: the supported and retired tables and their
  per-format classification into `PublicScalarCodes`.
- `set_indices_column_major_refines_colMajorDecode`: exact `Err` variants with unchanged
  `indices`, and `colMajorDecode` with its `colMajorOffset` round trip on success.
-/

namespace PencilSpec.Impl.FormatKernelRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Spec.IoPersistence
open PencilSpec.Algorithm.ArrayLayout PencilSpec.Algorithm.IoFormat
open PencilSpec.Impl.ScalarCodeKernel PencilSpec.Impl.FormatKernel
  PencilSpec.Impl.IndexDecodeKernel

/-! ## WP helpers -/

private lemma wp_spec_to_exists {α : Type} {m : Result α} {P : α → Prop} (h : m ⦃ P ⦄) :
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

private lemma lift_wp {α : Type} (x : α) : lift x ⦃ y => x = y ⦄ := by
  simp [lift, WP.spec_ok]

private lemma usize_max_pos : 0 < Usize.max := by
  simp only [Usize.max, Usize.numBits, UScalarTy.Usize_numBits_eq]
  cases System.Platform.numBits_eq with
  | inl h => rw [h]; norm_num
  | inr h => rw [h]; norm_num

private lemma u64_max_pos : 0 < U64.max := by
  simp only [U64.max, U64.numBits, UScalarTy.U64_numBits_eq]; norm_num

private lemma usize_val_le_max (x : Std.Usize) : x.val ≤ Usize.max := by
  have h : x.val < 2 ^ System.Platform.numBits := x.hBounds
  simp only [Usize.max, Usize.numBits, UScalarTy.Usize_numBits_eq]
  omega

private lemma u64_val_le_max (x : Std.U64) : x.val ≤ U64.max := by
  have h : x.val < 2 ^ 64 := by simpa using x.hBounds
  simp only [U64.max, U64.numBits, UScalarTy.U64_numBits_eq]
  omega

private lemma usize_le_u64_max (x : Std.Usize) : x.val ≤ U64.max := by
  have h1 : x.val < 2 ^ System.Platform.numBits := x.hBounds
  simp only [U64.max, U64.numBits, UScalarTy.U64_numBits_eq]
  cases System.Platform.numBits_eq with
  | inl h32 => rw [h32] at h1; omega
  | inr h64 => rw [h64] at h1; omega

private lemma usize_eq_zero_iff (x : Std.Usize) : x = 0#usize ↔ x.val = 0 := by
  constructor
  · rintro rfl; rfl
  · intro h; exact UScalar.eq_of_val_eq (by simpa using h)

private lemma u64_eq_zero_iff (x : Std.U64) : x = 0#u64 ↔ x.val = 0 := by
  constructor
  · rintro rfl; rfl
  · intro h; exact UScalar.eq_of_val_eq (by simpa using h)

/-- A prefix product of positive factors never exceeds the full product. -/
private lemma prod_take_le {L : List ℕ} (hpos : 0 ∉ L) (k : ℕ) : (L.take k).prod ≤ L.prod := by
  rw [← List.prod_take_mul_prod_drop L k]
  have : 0 < (L.drop k).prod :=
    List.prod_pos (fun a ha => Nat.pos_of_ne_zero fun h => hpos (h ▸ List.mem_of_mem_drop ha))
  exact Nat.le_mul_of_pos_right _ this

/-! ## Zero scans -/

private lemma contains_zero_spec (dims : Slice Std.Usize) :
    contains_zero dims ⦃ b => b = decide (0 ∈ dims.val.map (·.val)) ⦄ := by
  unfold contains_zero contains_zero_loop
  apply loop.spec_decr_nat (measure := fun a : Std.Usize => dims.length - a.val)
    (inv := fun a => a.val ≤ dims.length ∧ ∀ y ∈ dims.val.take a.val, y.val ≠ 0)
  · rintro a ⟨ha, hpre⟩
    unfold contains_zero_loop.body
    by_cases hlt : a.val < dims.length
    · have hlt' : a < Slice.len dims := by simpa using hlt
      simp only [hlt', ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec dims a hlt)
      intro x hx
      by_cases hz : x.val = 0
      · simp only [(usize_eq_zero_iff x).2 hz, ↓reduceIte, WP.spec_ok]
        symm
        simp only [decide_eq_true_eq, List.mem_map]
        exact ⟨x, hx ▸ List.getElem_mem hlt, hz⟩
      · simp only [mt (usize_eq_zero_iff x).1 hz, ↓reduceIte]
        apply WP.spec_bind (Usize.add_spec (x := a) (y := 1#usize)
          (by have h1 := Slice.length_ineq dims; have h2 : a.val < dims.val.length := hlt; simp; omega))
        intro a1 ha1
        simp only [WP.spec_ok]
        have ha1' : a1.val = a.val + 1 := by simpa using ha1
        refine ⟨⟨by omega, ?_⟩, by omega⟩
        rw [ha1', List.take_add_one, List.getElem?_eq_getElem hlt]
        intro y hy
        rcases List.mem_append.1 hy with hy | hy
        · exact hpre y hy
        · simp only [Option.toList_some, List.mem_singleton] at hy
          exact hy ▸ hx ▸ hz
    · have hge : ¬ a < Slice.len dims := by simpa using hlt
      simp only [hge, ↓reduceIte, WP.spec_ok]
      have hall : dims.val.take a.val = dims.val := List.take_of_length_le (by simp at *; omega)
      rw [hall] at hpre
      symm
      simp only [decide_eq_false_iff_not, List.mem_map, not_exists, not_and]
      exact fun y hy h => hpre y hy h
  · exact ⟨by simp, by simp⟩

private lemma contains_zero_u64_spec (values : Slice Std.U64) :
    contains_zero_u64 values ⦃ b => b = decide (0 ∈ values.val.map (·.val)) ⦄ := by
  unfold contains_zero_u64 contains_zero_u64_loop
  apply loop.spec_decr_nat (measure := fun a : Std.Usize => values.length - a.val)
    (inv := fun a => a.val ≤ values.length ∧ ∀ y ∈ values.val.take a.val, y.val ≠ 0)
  · rintro a ⟨ha, hpre⟩
    unfold contains_zero_u64_loop.body
    by_cases hlt : a.val < values.length
    · have hlt' : a < Slice.len values := by simpa using hlt
      simp only [hlt', ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec values a hlt)
      intro x hx
      by_cases hz : x.val = 0
      · simp only [(u64_eq_zero_iff x).2 hz, ↓reduceIte, WP.spec_ok]
        symm
        simp only [decide_eq_true_eq, List.mem_map]
        exact ⟨x, hx ▸ List.getElem_mem hlt, hz⟩
      · simp only [mt (u64_eq_zero_iff x).1 hz, ↓reduceIte]
        apply WP.spec_bind (Usize.add_spec (x := a) (y := 1#usize)
          (by have h1 := Slice.length_ineq values; have h2 : a.val < values.val.length := hlt; simp; omega))
        intro a1 ha1
        simp only [WP.spec_ok]
        have ha1' : a1.val = a.val + 1 := by simpa using ha1
        refine ⟨⟨by omega, ?_⟩, by omega⟩
        rw [ha1', List.take_add_one, List.getElem?_eq_getElem hlt]
        intro y hy
        rcases List.mem_append.1 hy with hy | hy
        · exact hpre y hy
        · simp only [Option.toList_some, List.mem_singleton] at hy
          exact hy ▸ hx ▸ hz
    · have hge : ¬ a < Slice.len values := by simpa using hlt
      simp only [hge, ↓reduceIte, WP.spec_ok]
      have hall : values.val.take a.val = values.val := List.take_of_length_le (by simp at *; omega)
      rw [hall] at hpre
      symm
      simp only [decide_eq_false_iff_not, List.mem_map, not_exists, not_and]
      exact fun y hy h => hpre y hy h
  · exact ⟨by simp, by simp⟩

/-! ## Checked products -/

/-- The value of an `element_count` result, with the overflow error as `none`. -/
def okVal : core.result.Result Std.Usize FormatKernelError → Option ℕ
  | .Ok n => some n.val
  | .Err _ => none

private lemma element_count_loop_spec (dims : Slice Std.Usize)
    (hnz : 0 ∉ dims.val.map (·.val)) (product axis : Std.Usize)
    (hax : axis.val ≤ dims.length)
    (hprod : product.val = ((dims.val.map (·.val)).take axis.val).prod) :
    element_count_loop dims product axis ⦃ r =>
      okVal r = if (dims.val.map (·.val)).prod ≤ Usize.max
        then some (dims.val.map (·.val)).prod else none ⦄ := by
  unfold element_count_loop
  apply loop.spec_decr_nat (measure := fun st : Std.Usize × Std.Usize => dims.length - st.2.val)
    (inv := fun st => st.2.val ≤ dims.length ∧
      st.1.val = ((dims.val.map (·.val)).take st.2.val).prod)
  · rintro ⟨p, a⟩ ⟨ha, hp⟩
    dsimp only at ha hp ⊢
    unfold element_count_loop.body
    by_cases hlt : a.val < dims.length
    · have hlt' : a < Slice.len dims := by simpa using hlt
      simp only [hlt', ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec dims a hlt)
      intro x hx
      apply WP.spec_bind (lift_wp _)
      intro o ho
      have hchk := Usize.checked_mul_bv_spec p x
      rw [ho] at hchk
      have hlen : a.val < (dims.val.map (·.val)).length := by simpa using hlt
      have htake : ((dims.val.map (·.val)).take (a.val + 1)).prod = p.val * x.val := by
        rw [List.prod_take_succ _ _ hlen, hp, List.getElem_map, hx]
      cases o with
      | none =>
        simp only [WP.spec_ok, okVal]
        have hover : Usize.max < (dims.val.map (·.val)).prod :=
          lt_of_lt_of_le hchk (htake ▸ prod_take_le hnz (a.val + 1))
        simp [not_le.2 hover]
      | some next =>
        obtain ⟨_, hnext, _⟩ := hchk
        apply WP.spec_bind (Usize.add_spec (x := a) (y := 1#usize)
          (by have h1 := Slice.length_ineq dims; have h2 : a.val < dims.val.length := hlt
              simp; omega))
        intro a1 ha1
        simp only [WP.spec_ok]
        have ha1' : a1.val = a.val + 1 := by simpa using ha1
        exact ⟨⟨by omega, by rw [ha1', htake, hnext]⟩, by omega⟩
    · have hge : ¬ a < Slice.len dims := by simpa using hlt
      simp only [hge, ↓reduceIte, WP.spec_ok, okVal]
      have hall : (dims.val.map (·.val)).take a.val = dims.val.map (·.val) :=
        List.take_of_length_le (by simp at *; omega)
      rw [hall] at hp
      have hle : (dims.val.map (·.val)).prod ≤ Usize.max := hp ▸ usize_val_le_max p
      simp [hle, hp]
  · exact ⟨hax, hprod⟩

theorem element_count_spec (dims : Slice Std.Usize) :
    element_count dims ⦃ r => okVal r = elementCountImpl Usize.max (dims.val.map (·.val)) ⦄ := by
  have hspec := elementCountImpl_refines_spec usize_max_pos (dims.val.map (·.val))
  unfold ZeroFirstCheckedProductSpec at hspec
  rw [hspec]
  unfold element_count
  apply WP.spec_bind (contains_zero_spec dims)
  intro b hb
  by_cases hz : 0 ∈ dims.val.map (·.val)
  · simp [hb, hz, WP.spec_ok, okVal]
  · simp only [hb, hz, decide_false, Bool.false_eq_true, ↓reduceIte]
    exact element_count_loop_spec dims hz 1#usize 0#usize (by simp) (by simp)

private lemma checked_product_u64_spec (values : Slice Std.U64)
    (hnz : 0 ∉ values.val.map (·.val)) (start : Std.U64) :
    checked_product_u64 start values ⦃ r =>
      r.map (·.val) = if start.val * (values.val.map (·.val)).prod ≤ U64.max
        then some (start.val * (values.val.map (·.val)).prod) else none ⦄ := by
  unfold checked_product_u64 checked_product_u64_loop
  apply loop.spec_decr_nat (measure := fun st : Std.U64 × Std.Usize => values.length - st.2.val)
    (inv := fun st => st.2.val ≤ values.length ∧
      st.1.val = start.val * ((values.val.map (·.val)).take st.2.val).prod)
  · rintro ⟨p, a⟩ ⟨ha, hp⟩
    dsimp only at ha hp ⊢
    unfold checked_product_u64_loop.body
    by_cases hlt : a.val < values.length
    · have hlt' : a < Slice.len values := by simpa using hlt
      simp only [hlt', ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec values a hlt)
      intro x hx
      apply WP.spec_bind (lift_wp _)
      intro o ho
      have hchk := U64.checked_mul_bv_spec p x
      rw [ho] at hchk
      have hlen : a.val < (values.val.map (·.val)).length := by simpa using hlt
      have htake : start.val * ((values.val.map (·.val)).take (a.val + 1)).prod = p.val * x.val := by
        rw [List.prod_take_succ _ _ hlen, hp, List.getElem_map, hx, mul_assoc]
      cases o with
      | none =>
        simp only [WP.spec_ok, Option.map_none]
        have hover : U64.max < start.val * (values.val.map (·.val)).prod :=
          lt_of_lt_of_le hchk
            (htake ▸ Nat.mul_le_mul_left _ (prod_take_le hnz (a.val + 1)))
        simp [not_le.2 hover]
      | some next =>
        obtain ⟨_, hnext, _⟩ := hchk
        apply WP.spec_bind (Usize.add_spec (x := a) (y := 1#usize)
          (by have h1 := Slice.length_ineq values; have h2 : a.val < values.val.length := hlt
              simp; omega))
        intro a1 ha1
        simp only [WP.spec_ok]
        have ha1' : a1.val = a.val + 1 := by simpa using ha1
        exact ⟨⟨by omega, by rw [ha1', htake, hnext]⟩, by omega⟩
    · have hge : ¬ a < Slice.len values := by simpa using hlt
      simp only [hge, ↓reduceIte, WP.spec_ok, Option.map_some]
      have hall : (values.val.map (·.val)).take a.val = values.val.map (·.val) :=
        List.take_of_length_le (by simp at *; omega)
      rw [hall] at hp
      have hle : start.val * (values.val.map (·.val)).prod ≤ U64.max := hp ▸ u64_val_le_max p
      simp [hle, hp]
  · exact ⟨by simp, by simp⟩

theorem element_count_u64_two_spec (first second : Slice Std.U64) :
    element_count_u64_two first second ⦃ r =>
      r.map (·.val) = elementCountImpl U64.max ((first.val ++ second.val).map (·.val)) ⦄ := by
  have hspec := elementCountImpl_refines_spec u64_max_pos ((first.val ++ second.val).map (·.val))
  unfold ZeroFirstCheckedProductSpec at hspec
  rw [hspec, List.map_append, List.prod_append]
  unfold element_count_u64_two
  apply WP.spec_bind (contains_zero_u64_spec first)
  intro b1 hb1
  by_cases hz1 : 0 ∈ first.val.map (·.val)
  · simp [hb1, hz1, WP.spec_ok]
  simp only [hb1, hz1, decide_false, Bool.false_eq_true, ↓reduceIte]
  apply WP.spec_bind (contains_zero_u64_spec second)
  intro b2 hb2
  by_cases hz2 : 0 ∈ second.val.map (·.val)
  · simp [hb2, hz2, WP.spec_ok]
  simp only [hb2, hz1, hz2, decide_false, Bool.false_eq_true, ↓reduceIte, List.mem_append,
    or_self]
  apply WP.spec_bind (checked_product_u64_spec first hz1 1#u64)
  intro o ho
  have hpos2 : 0 < (second.val.map (·.val)).prod :=
    List.prod_pos (fun a ha => Nat.pos_of_ne_zero fun h => hz2 (h ▸ ha))
  cases o with
  | none =>
    simp only [WP.spec_ok]
    have hover : ¬ (first.val.map (·.val)).prod ≤ U64.max := by
      intro h; simp [h] at ho
    have : ¬ (first.val.map (·.val)).prod * (second.val.map (·.val)).prod ≤ U64.max :=
      fun h => hover (le_trans (Nat.le_mul_of_pos_right _ hpos2) h)
    simp [this]
  | some p =>
    have hp : p.val = (first.val.map (·.val)).prod := by
      by_cases h : (first.val.map (·.val)).prod ≤ U64.max <;> simp [h] at ho; exact ho
    simp only
    rw [← hp]
    exact checked_product_u64_spec second hz2 p

theorem valid_shape_spec (values : Slice Std.U64) :
    valid_shape values ⦃ b => (b = true ↔ values.val ≠ [] ∧
      ∃ n, ZeroFirstCheckedProductSpec U64.max (values.val.map (·.val)) (some n)) ⦄ := by
  unfold valid_shape
  apply WP.spec_bind (core.slice.Slice.is_empty_spec values)
  intro e he'
  by_cases he : values.val = []
  · simp [he', he, WP.spec_ok]
  · have hl : ¬ values.length = 0 := by simpa using he
    simp only [he', hl, ↓reduceIte]
    apply WP.spec_bind (lift_wp _)
    intro s hs
    apply WP.spec_bind (element_count_u64_two_spec values s)
    intro o ho
    simp only [WP.spec_ok]
    have hs' : s.val = [] := by rw [← hs]; rfl
    rw [hs', List.append_nil] at ho
    have hsp := elementCountImpl_refines_spec u64_max_pos (values.val.map (·.val))
    unfold ZeroFirstCheckedProductSpec at hsp ⊢
    simp only [core.option.Option.is_some, ne_eq, he, not_false_eq_true, true_and]
    rw [← hsp, ← ho]
    cases o <;> simp

/-! ### Exact refinement theorems for the product kernels -/

/-- `element_count` returns `Ok n` exactly when `Algorithm.IoFormat.elementCountImpl`
returns `some n.val`, and `Err SizeOverflow` exactly when it returns `none`; both agree
with `Spec.IoPersistence.ZeroFirstCheckedProductSpec` at `usize::MAX` on every
pointer width. -/
theorem element_count_refines_spec (dims : Slice Std.Usize) :
    0 < Usize.max ∧
    ∃ r, element_count dims = ok r ∧
      okVal r = elementCountImpl Usize.max (dims.val.map (·.val)) ∧
      ZeroFirstCheckedProductSpec Usize.max (dims.val.map (·.val)) (okVal r) := by
  obtain ⟨r, hr, hv⟩ := wp_spec_to_exists (element_count_spec dims)
  exact ⟨usize_max_pos, r, hr, hv,
    hv ▸ elementCountImpl_refines_spec usize_max_pos (dims.val.map (·.val))⟩

/-- `element_count_u64_two first second` computes the zero-first checked `u64` product of
the concatenation `first ++ second`. -/
theorem element_count_u64_two_refines_spec (first second : Slice Std.U64) :
    0 < U64.max ∧
    ∃ r, element_count_u64_two first second = ok r ∧
      r.map (·.val) = elementCountImpl U64.max ((first.val ++ second.val).map (·.val)) ∧
      ZeroFirstCheckedProductSpec U64.max ((first.val ++ second.val).map (·.val))
        (r.map (·.val)) := by
  obtain ⟨r, hr, hv⟩ := wp_spec_to_exists (element_count_u64_two_spec first second)
  exact ⟨u64_max_pos, r, hr, hv,
    hv ▸ elementCountImpl_refines_spec u64_max_pos ((first.val ++ second.val).map (·.val))⟩

/-- `valid_shape` accepts exactly the non-empty shapes whose zero-first `u64` product
exists; in particular `valid_shape [] = ok false`. -/
theorem valid_shape_refines_spec (values : Slice Std.U64) (b : Bool) :
    valid_shape values = ok b ↔ (b = true ↔ values.val ≠ [] ∧
      ∃ n, ZeroFirstCheckedProductSpec U64.max (values.val.map (·.val)) (some n)) := by
  obtain ⟨v, hv, hP⟩ := wp_spec_to_exists (valid_shape_spec values)
  rw [hv, Result.ok.injEq, ← hP]
  cases b <;> cases v <;> simp

theorem valid_shape_empty (values : Slice Std.U64) (h : values.val = []) :
    valid_shape values = ok false :=
  (valid_shape_refines_spec values false).2 (by simp [h])

/-- HDF5 checks `valid_shape(global)` separately from the combined product: with
`global = [2^32, 2^32]` and `extra = [0]` the payload is empty, yet the global shape
alone overflows `u64` and is rejected. -/
theorem hdf5_global_overflow_witness (global extra : Slice Std.U64)
    (hg : global.val.map (·.val) = [2 ^ 32, 2 ^ 32]) (he : extra.val.map (·.val) = [0]) :
    (∃ z : Std.U64, element_count_u64_two global extra = ok (some z) ∧ z.val = 0) ∧
    valid_shape global = ok false := by
  have hmax : U64.max = 2 ^ 64 - 1 := by simp [U64.max, U64.numBits]
  refine ⟨?_, ?_⟩
  · obtain ⟨_, r, hr, hv, _⟩ := element_count_u64_two_refines_spec global extra
    rw [List.map_append, hg, he, hmax] at hv
    have hc : elementCountImpl (2 ^ 64 - 1) [2 ^ 32, 2 ^ 32, 0] = some 0 :=
      overflowing_prefix.1
    rw [show [2 ^ 32, 2 ^ 32] ++ [0] = [2 ^ 32, 2 ^ 32, 0] from rfl, hc] at hv
    cases r with
    | none => simp at hv
    | some z => exact ⟨z, hr, by simpa using hv⟩
  · rw [valid_shape_refines_spec]
    simp only [Bool.false_eq_true, false_iff, not_and, not_exists]
    intro _ n h
    unfold ZeroFirstCheckedProductSpec at h
    rw [hg, hmax] at h
    norm_num at h

/-! ## Axis permutation -/

private lemma seen_set (P : List ℕ) (x : ℕ) :
    ((List.range 1024).map (fun j => decide (j ∈ P))).set x true =
      (List.range 1024).map (fun j => decide (j ∈ P ++ [x])) := by
  apply List.ext_getElem (by simp)
  intro j h1 h2
  simp only [List.getElem_set, List.getElem_map, List.getElem_range, List.mem_append,
    List.mem_singleton]
  by_cases hj : x = j
  · subst hj; simp
  · simp [hj, Ne.symm hj]

private lemma is_permutation_loop_spec (values : Slice Std.U64) (n : Std.Usize)
    (hn : n.val ≤ 1024) :
    is_permutation_loop values n (Array.repeat 1024#usize false) 0#usize ⦃ b =>
      (b = true ↔ (values.val.map (·.val)).Nodup ∧ ∀ x ∈ values.val.map (·.val), x < n.val) ⦄ := by
  unfold is_permutation_loop
  apply loop.spec_decr_nat
    (measure := fun st : Array Bool 1024#usize × Std.Usize => values.length - st.2.val)
    (inv := fun st => st.2.val ≤ values.length ∧
      ((values.val.map (·.val)).take st.2.val).Nodup ∧
      (∀ x ∈ (values.val.map (·.val)).take st.2.val, x < n.val) ∧
      st.1.val = (List.range 1024).map
        (fun j => decide (j ∈ (values.val.map (·.val)).take st.2.val)))
  · rintro ⟨seen, a⟩ ⟨ha, hnd, hlt_n, hseen⟩
    dsimp only at ha hnd hlt_n hseen ⊢
    unfold is_permutation_loop.body
    by_cases hlt : a.val < values.length
    · have hlt' : a < Slice.len values := by simpa using hlt
      simp only [hlt', ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec values a hlt)
      intro x hx
      apply WP.spec_bind (UScalar.cast_inBounds_spec .U64 n
        (by have := usize_le_u64_max n; simpa [U64.max, UScalar.max, U64.numBits] using this))
      intro i2 hi2
      have hlenV : a.val < (values.val.map (·.val)).length := by simpa using hlt
      have hVa : (values.val.map (·.val))[a.val] = x.val := by
        rw [List.getElem_map, hx]
      have hxV : x.val ∈ values.val.map (·.val) := hVa ▸ List.getElem_mem hlenV
      have htake : (values.val.map (·.val)).take (a.val + 1) =
          (values.val.map (·.val)).take a.val ++ [x.val] := by
        rw [List.take_add_one, List.getElem?_eq_getElem hlenV, hVa]; rfl
      by_cases hge : n.val ≤ x.val
      · have hge' : x ≥ i2 := by show i2.val ≤ x.val; omega
        simp only [hge', ↓reduceIte, WP.spec_ok, Bool.false_eq_true, false_iff, not_and]
        exact fun _ hall => absurd (hall _ hxV) (by omega)
      · have hge' : ¬ x ≥ i2 := by show ¬ i2.val ≤ x.val; omega
        simp only [hge', ↓reduceIte]
        have hxmax : x.val ≤ UScalar.max .Usize := by
          have := usize_val_le_max n
          rw [UScalar.max_USize_eq]; omega
        apply WP.spec_bind (UScalar.cast_inBounds_spec .Usize x hxmax)
        intro index hindex
        have hseen_len : seen.val.length = 1024 := by rw [hseen]; simp
        have hidx : index.val < seen.length := by
          show index.val < seen.val.length
          rw [hseen_len, hindex]; omega
        apply WP.spec_bind (Array.index_usize_spec seen index hidx)
        intro b hb
        have hb' : b = decide (x.val ∈ (values.val.map (·.val)).take a.val) := by
          rw [hb]
          simp only [hseen, List.getElem_map, List.getElem_range, hindex]
        by_cases hdup : x.val ∈ (values.val.map (·.val)).take a.val
        · simp only [hb', hdup, decide_true, ↓reduceIte, WP.spec_ok, Bool.false_eq_true,
            false_iff, not_and]
          intro hnodup
          have hsub := (hnodup.sublist (List.take_sublist (a.val + 1) _))
          rw [htake, List.nodup_append] at hsub
          exact absurd rfl (hsub.2.2 _ hdup _ (List.mem_singleton_self _))
        · simp only [hb', hdup, decide_false, Bool.false_eq_true, ↓reduceIte]
          apply WP.spec_bind (Array.update_spec seen index true hidx)
          intro seen1 hseen1
          apply WP.spec_bind (Usize.add_spec (x := a) (y := 1#usize)
            (by have h1 := Slice.length_ineq values; have h2 : a.val < values.val.length := hlt
                simp; omega))
          intro a1 ha1
          simp only [WP.spec_ok]
          have ha1' : a1.val = a.val + 1 := by simpa using ha1
          refine ⟨⟨by omega, ?_, ?_, ?_⟩, by omega⟩
          · rw [ha1', htake, List.nodup_append]
            exact ⟨hnd, List.nodup_singleton _, fun y hy z hz => by
              rw [List.mem_singleton] at hz; subst hz; exact fun h => hdup (h ▸ hy)⟩
          · rw [ha1', htake]
            intro y hy
            rcases List.mem_append.1 hy with hy | hy
            · exact hlt_n y hy
            · rw [List.mem_singleton] at hy; omega
          · rw [hseen1, Array.set_val_eq, hseen, hindex, ha1', htake]
            exact seen_set _ _
    · have hge : ¬ a < Slice.len values := by simpa using hlt
      simp only [hge, ↓reduceIte, WP.spec_ok, true_iff]
      have hall : (values.val.map (·.val)).take a.val = values.val.map (·.val) :=
        List.take_of_length_le (by simp at *; omega)
      rw [hall] at hnd hlt_n
      exact ⟨hnd, hlt_n⟩
  · refine ⟨by simp, by simp, by simp, ?_⟩
    simp [List.map_const']

/-- `is_permutation values n` is exactly `Algorithm.IoFormat.isPermutationImpl`: it holds
iff `n ≤ 1024`, `values.len() == n`, and `values` lists `0..n` without repetition. The
`u64` comparison precedes the `usize` cast, so no value is truncated on 32-bit targets. -/
theorem is_permutation_refines_spec (values : Slice Std.U64) (n : Std.Usize) :
    is_permutation values n = ok (isPermutationImpl n.val (values.val.map (·.val))) := by
  have hiff := isPermutationImpl_iff_bijective n.val (values.val.map (·.val))
  have hmax : MAX_PROTOCOL_RANK = 1024#usize := by unfold MAX_PROTOCOL_RANK; rfl
  unfold is_permutation
  rw [hmax]
  by_cases hn : 1024 < n.val
  · have hgt : n > 1024#usize := hn
    simp only [hgt, ↓reduceIte, Result.ok.injEq]
    symm
    simp only [Bool.eq_false_iff, ne_eq, hiff]
    omega
  · have hgt : ¬ n > 1024#usize := hn
    simp only [hgt, ↓reduceIte]
    by_cases hl : values.length = n.val
    · have heq : Slice.len values = n := UScalar.eq_of_val_eq (by simp [hl])
      simp only [heq, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
      obtain ⟨b, hb, hP⟩ := wp_spec_to_exists (is_permutation_loop_spec values n (by omega))
      rw [hb, Result.ok.injEq]
      apply Bool.eq_iff_iff.2
      rw [hP, hiff]
      simp only [List.length_map]
      constructor
      · rintro ⟨h1, h2⟩; exact ⟨by omega, hl, h1, h2⟩
      · rintro ⟨_, _, h1, h2⟩; exact ⟨h1, h2⟩
    · have hne : Slice.len values ≠ n := fun h => hl (by rw [← h]; simp)
      simp only [bne_iff_ne, ne_eq, hne, not_false_eq_true, ↓reduceIte, Result.ok.injEq]
      symm
      simp only [Bool.eq_false_iff, ne_eq, hiff, List.length_map]
      exact fun h => hl h.2.1

/-- `n = 0` accepts the empty list. -/
theorem is_permutation_empty (values : Slice Std.U64) (h : values.val = []) :
    is_permutation values 0#usize = ok true := by
  rw [is_permutation_refines_spec, h]
  exact congrArg ok permutation_limits.1

/-- `[2^32]` is rejected for every `n` on both pointer widths: a 32-bit `as usize` would
have truncated it to `[0]`, which is a permutation of `0..1`. -/
theorem is_permutation_rejects_two_pow_32 (values : Slice Std.U64) (n : Std.Usize)
    (h : values.val.map (·.val) = [2 ^ 32]) :
    is_permutation values n = ok false := by
  rw [is_permutation_refines_spec, h, Result.ok.injEq, Bool.eq_false_iff, ne_eq,
    isPermutationImpl_iff_bijective]
  rintro ⟨hn, _, _, hall⟩
  have := hall _ List.mem_cons_self
  omega

theorem is_permutation_bounded (values : Slice Std.U64) (n : Std.Usize)
    (h : is_permutation values n = ok true) : n.val ≤ 1024 := by
  rw [is_permutation_refines_spec, Result.ok.injEq, isPermutationImpl_iff_bijective] at h
  exact h.1

/-! ## Scalar code tables -/

private lemma scalar_width_lookup (code : Std.U64) :
    ∃ w, scalar_width code = ok w ∧ w.map (·.val) = supported.lookup code.val := by
  unfold scalar_width
  split
  all_goals try exact ⟨_, rfl, rfl⟩
  rename_i h5 h7 h9 h10 h11 h12
  have v : ∀ k : Std.U64, (code = k → False) → code.val ≠ k.val :=
    fun k h e => h (UScalar.eq_of_val_eq e)
  have c5 : code.val ≠ 5 := v _ h5
  have c7 : code.val ≠ 7 := v _ h7
  have c9 : code.val ≠ 9 := v _ h9
  have c10 : code.val ≠ 10 := v _ h10
  have c11 : code.val ≠ 11 := v _ h11
  have c12 : code.val ≠ 12 := v _ h12
  refine ⟨none, rfl, ?_⟩
  simp only [supported, List.lookup, beq_false_of_ne c5, beq_false_of_ne c7,
    beq_false_of_ne c9, beq_false_of_ne c10, beq_false_of_ne c11, beq_false_of_ne c12, Option.map_none]

private lemma retired_scalar_width_lookup (code : Std.U64) :
    ∃ r, retired_scalar_width code = ok r ∧ r.map (·.val) = retired.lookup code.val := by
  unfold retired_scalar_width
  split
  all_goals try exact ⟨_, rfl, rfl⟩
  rename_i h1 h2 h3 h4 h6 h8
  have v : ∀ k : Std.U64, (code = k → False) → code.val ≠ k.val :=
    fun k h e => h (UScalar.eq_of_val_eq e)
  have c1 : code.val ≠ 1 := v _ h1
  have c2 : code.val ≠ 2 := v _ h2
  have c3 : code.val ≠ 3 := v _ h3
  have c4 : code.val ≠ 4 := v _ h4
  have c6 : code.val ≠ 6 := v _ h6
  have c8 : code.val ≠ 8 := v _ h8
  refine ⟨none, rfl, ?_⟩
  simp only [retired, List.lookup, beq_false_of_ne c1, beq_false_of_ne c2,
    beq_false_of_ne c3, beq_false_of_ne c4, beq_false_of_ne c6, beq_false_of_ne c8,
    Option.map_none]

private lemma mem_of_lookup {l : List (ℕ × ℕ)} {c v : ℕ} (h : l.lookup c = some v) :
    (c, v) ∈ l := by
  induction l with
  | nil => simp [List.lookup] at h
  | cons p ps ih =>
    obtain ⟨k, w⟩ := p
    by_cases hk : c = k
    · subst hk
      simp only [List.lookup, beq_self_eq_true, Option.some.injEq] at h
      subst h; exact List.mem_cons_self
    · simp only [List.lookup, beq_false_of_ne hk] at h
      exact List.mem_cons_of_mem _ (ih h)

/-- The two kernel tables are exactly `Algorithm.IoFormat.supported` and `retired`
(so every supported, retired and unknown code is covered), they are disjoint, and the
reader classification built from them is `Spec.IoPersistence.PublicScalarCodes` for every
format. The named MPI reader alone also compares the stored width with the retired one,
so `(1, 4)` is unknown there but retired for MPI v1, chunked and HDF5 v4. -/
theorem scalar_tables_refines_public :
    (∀ code : Std.U64, ∃ w r, scalar_width code = ok w ∧ retired_scalar_width code = ok r ∧
      w.map (·.val) = supported.lookup code.val ∧ r.map (·.val) = retired.lookup code.val ∧
      ¬ (w.isSome ∧ r.isSome) ∧
      ∀ (fmt : Format) (width : ℕ),
        (if w.map (·.val) = some width then ScalarStatus.supported
          else match r with
            | some historical =>
              if fmt = .namedMpi ∧ width ≠ historical.val then .unknown else .retired
            | none => .unknown) = PublicScalarCodes fmt code.val width) ∧
    (PublicScalarCodes .namedMpi 1 4 = .unknown ∧ PublicScalarCodes .mpiV1 1 4 = .retired ∧
      PublicScalarCodes .chunked 1 4 = .retired ∧
      PublicScalarCodes .parallelHdf5 1 4 = .retired) := by
  refine ⟨fun code => ?_, by decide⟩
  obtain ⟨w, hw, hwv⟩ := scalar_width_lookup code
  obtain ⟨r, hr, hrv⟩ := retired_scalar_width_lookup code
  refine ⟨w, r, hw, hr, hwv, hrv, ?_, fun fmt width => ?_⟩
  · rintro ⟨hws, hrs⟩
    obtain ⟨a, ha⟩ := Option.isSome_iff_exists.1 hws
    obtain ⟨b, hb⟩ := Option.isSome_iff_exists.1 hrs
    rw [ha, Option.map_some] at hwv
    rw [hb, Option.map_some] at hrv
    have hsup : (code.val, a.val) ∈ supported := mem_of_lookup hwv.symm
    exact scalarTables_disjoint _ hsup
      (List.mem_map.2 ⟨(code.val, b.val), mem_of_lookup hrv.symm, rfl⟩)
  · rw [← scalarStatus_refines_spec, scalarStatusImpl, ← hwv, ← hrv]
    cases r <;> rfl

private def kernelScalarStatus (fmt : Format) (width : ℕ)
    (w r : Option Std.Usize) : ScalarStatus :=
  if w.map (·.val) = some width then .supported
  else match r with
    | some historical =>
      if fmt = .namedMpi ∧ width ≠ historical.val then .unknown else .retired
    | none => .unknown

private def kernelCatalogScalarOutcome (kind : CatalogKind) (width : ℕ)
    (namedRecordValid : Bool) (w r : Option Std.Usize) : CatalogScalarOutcome :=
  if (kind = .namedMpiPath ∨ kind = .namedMpiSession) ∧ namedRecordValid = false then
    .invalidTail
  else match kernelScalarStatus kind.format width w r with
    | .supported => .accept
    | .retired => .unsupportedScalar
    | .unknown => match kind with
      | .mpiV1 => .malformedType
      | .chunked => .invalidFile
      | .namedMpiPath | .namedMpiSession => .invalidTail
      | .parallelHdf5 | .hdf5Session => .collectivePrecondition

theorem scalar_tables_refine_catalog_contract (code : Std.U64) :
    ∃ w r, scalar_width code = ok w ∧ retired_scalar_width code = ok r ∧
      (∀ (fmt : Format) (width : ℕ),
        kernelScalarStatus fmt width w r = PublicScalarCodes fmt code.val width) ∧
      (∀ kind width namedRecordValid,
        CatalogScalarContract kind code.val width namedRecordValid
          (kernelCatalogScalarOutcome kind width namedRecordValid w r)) := by
  obtain ⟨all, _⟩ := scalar_tables_refines_public
  obtain ⟨w, r, hw, hr, _, _, _, classification⟩ := all code
  refine ⟨w, r, hw, hr, ?_, ?_⟩
  · intro fmt width
    exact classification fmt width
  · intro kind width namedRecordValid
    have hstatus : kernelScalarStatus kind.format width w r =
        PublicScalarCodes kind.format code.val width := classification kind.format width
    unfold CatalogScalarContract kernelCatalogScalarOutcome
    rw [← hstatus]
    rfl

/-! ## Column-major index decoding -/

private lemma take_succ_set {l : List ℕ} {a : ℕ} (v : ℕ) (h : a < l.length) :
    (l.set a v).take (a + 1) = l.take a ++ [v] := by
  rw [List.take_add_one, List.take_set_of_le (Nat.le_refl a), List.getElem?_set_self h]
  rfl

private lemma decode_loop_spec (dims indices : Slice Std.Usize) (flat : Std.Usize)
    (hlen : indices.length = dims.length) (hpos : ∀ d ∈ dims.val, 0 < d.val) :
    set_indices_column_major_loop0_loop0 dims indices flat 0#usize ⦃ s =>
      s.val.map (·.val) = colMajorDecode (dims.val.map (·.val)) flat.val ⦄ := by
  unfold set_indices_column_major_loop0_loop0
  apply loop.spec_decr_nat
    (measure := fun st : Slice Std.Usize × Std.Usize × Std.Usize => dims.length - st.2.2.val)
    (inv := fun st => st.2.2.val ≤ dims.length ∧ st.1.length = dims.length ∧
      colMajorDecode (dims.val.map (·.val)) flat.val =
        (st.1.val.map (·.val)).take st.2.2.val ++
          colMajorDecode ((dims.val.map (·.val)).drop st.2.2.val) st.2.1.val)
  · rintro ⟨ind, rem, a⟩ ⟨ha, hl, hdec⟩
    dsimp only at ha hl hdec ⊢
    unfold set_indices_column_major_loop0_loop0.body
    by_cases hlt : a.val < dims.length
    · have hlt' : a < Slice.len dims := by simpa using hlt
      simp only [hlt', ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec dims a hlt)
      intro d hd
      have hdpos : 0 < d.val := hpos d (hd ▸ List.getElem_mem hlt)
      apply WP.spec_bind (Usize.rem_spec rem (y := d) (by omega))
      intro r hr
      have hind : a.val < ind.length := by omega
      apply WP.spec_bind (Slice.update_spec ind a r hind)
      intro s hs
      apply WP.spec_bind (Usize.div_spec rem (y := d) (by simp; omega))
      intro q hq
      apply WP.spec_bind (Usize.add_spec (x := a) (y := 1#usize)
        (by have h1 := Slice.length_ineq dims; have h2 : a.val < dims.val.length := hlt
            simp; omega))
      intro a1 ha1
      simp only [WP.spec_ok]
      have ha1' : a1.val = a.val + 1 := by simpa using ha1
      have hsv : s.val = ind.val.set a.val r := by rw [hs]; exact Slice.set_val_eq ind a r
      have hlenV : a.val < (dims.val.map (·.val)).length := by simpa using hlt
      refine ⟨⟨by omega, by simp [Slice.length, hsv]; omega, ?_⟩, by omega⟩
      rw [hdec, ha1', hsv, List.map_set,
        take_succ_set _ (by simpa using hind), List.drop_eq_getElem_cons hlenV, colMajorDecode,
        List.getElem_map, ← hd, hr, hq, List.append_assoc, List.singleton_append]
    · have hge : ¬ a < Slice.len dims := by simpa using hlt
      simp only [hge, ↓reduceIte, WP.spec_ok]
      have hae : a.val = dims.length := by omega
      rw [hdec, hae, List.take_of_length_le (by simp [Slice.length] at hl ⊢; omega),
        List.drop_of_length_le (by simp), colMajorDecode, List.append_nil]
  · exact ⟨by simp, hlen, by simp⟩

/-- Outer zero scan: an `Err ZeroExtent` leaves `indices` unchanged; otherwise the decode
loop writes `colMajorDecode`. -/
private lemma zero_scan_decode_spec (dims indices : Slice Std.Usize) (flat : Std.Usize)
    (hlen : indices.length = dims.length) :
    set_indices_column_major_loop0 flat dims indices 0#usize ⦃ r =>
      (0 ∈ dims.val.map (·.val) →
        r = (core.result.Result.Err IndexDecodeKernelError.ZeroExtent, indices)) ∧
      (0 ∉ dims.val.map (·.val) → r.1 = core.result.Result.Ok () ∧
        r.2.val.map (·.val) = colMajorDecode (dims.val.map (·.val)) flat.val) ⦄ := by
  unfold set_indices_column_major_loop0
  apply loop.spec_decr_nat (measure := fun a : Std.Usize => dims.length - a.val)
    (inv := fun a => a.val ≤ dims.length ∧ ∀ y ∈ dims.val.take a.val, y.val ≠ 0)
  · rintro a ⟨ha, hpre⟩
    unfold set_indices_column_major_loop0.body
    by_cases hlt : a.val < dims.length
    · have hlt' : a < Slice.len dims := by simpa using hlt
      simp only [hlt', ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec dims a hlt)
      intro x hx
      by_cases hz : x.val = 0
      · simp only [(usize_eq_zero_iff x).2 hz, ↓reduceIte, WP.spec_ok]
        refine ⟨fun _ => trivial, fun hnz => absurd ?_ hnz⟩
        exact List.mem_map.2 ⟨x, hx ▸ List.getElem_mem hlt, hz⟩
      · simp only [mt (usize_eq_zero_iff x).1 hz, ↓reduceIte]
        apply WP.spec_bind (Usize.add_spec (x := a) (y := 1#usize)
          (by have h1 := Slice.length_ineq dims; have h2 : a.val < dims.val.length := hlt
              simp; omega))
        intro a1 ha1
        simp only [WP.spec_ok]
        have ha1' : a1.val = a.val + 1 := by simpa using ha1
        refine ⟨⟨by omega, ?_⟩, by omega⟩
        rw [ha1', List.take_add_one, List.getElem?_eq_getElem hlt]
        intro y hy
        rcases List.mem_append.1 hy with hy | hy
        · exact hpre y hy
        · simp only [Option.toList_some, List.mem_singleton] at hy
          exact hy ▸ hx ▸ hz
    · have hge : ¬ a < Slice.len dims := by simpa using hlt
      simp only [hge, ↓reduceIte]
      have hall : dims.val.take a.val = dims.val := List.take_of_length_le (by simp at *; omega)
      rw [hall] at hpre
      have hnz : 0 ∉ dims.val.map (·.val) := by
        simp only [List.mem_map, not_exists, not_and]
        exact fun y hy h => hpre y hy h
      apply WP.spec_bind (decode_loop_spec dims indices flat hlen
        (fun d hd => Nat.pos_of_ne_zero (hpre d hd)))
      intro s hs
      simp only [WP.spec_ok]
      exact ⟨fun h => absurd h hnz, fun _ => ⟨trivial, hs⟩⟩
  · exact ⟨by simp, by simp⟩

/-- `set_indices_column_major` validates before writing: a length mismatch or a zero
extent returns the matching `Err` with `indices` unchanged. With equal lengths and
positive extents it writes exactly `Algorithm.ArrayLayout.colMajorDecode` (equivalently
`Algorithm.IoFormat.setIndicesColMajor`), and below the extent product the written
coordinates re-encode to `flat` (`colMajorOffset_decode`). -/
theorem set_indices_column_major_refines_colMajorDecode
    (flat : Std.Usize) (dims indices : Slice Std.Usize) :
    (dims.length ≠ indices.length →
      set_indices_column_major flat dims indices =
        ok (core.result.Result.Err IndexDecodeKernelError.LengthMismatch, indices)) ∧
    (dims.length = indices.length → (∃ d ∈ dims.val, d.val = 0) →
      set_indices_column_major flat dims indices =
        ok (core.result.Result.Err IndexDecodeKernelError.ZeroExtent, indices)) ∧
    (dims.length = indices.length → (∀ d ∈ dims.val, 0 < d.val) →
      ∃ indices' : Slice Std.Usize,
        set_indices_column_major flat dims indices = ok (core.result.Result.Ok (), indices') ∧
        indices'.val.map (·.val) = colMajorDecode (dims.val.map (·.val)) flat.val ∧
        indices'.val.map (·.val) = setIndicesColMajor (dims.val.map (·.val)) flat.val ∧
        (flat.val < (dims.val.map (·.val)).prod →
          colMajorOffset (dims.val.map (·.val)) (indices'.val.map (·.val)) = flat.val)) := by
  refine ⟨fun hne => ?_, fun heq hz => ?_, fun heq hpos => ?_⟩
  · have hne' : Slice.len dims ≠ Slice.len indices :=
      fun h => hne (by simpa using congrArg UScalar.val h)
    simp [set_indices_column_major, hne']
  all_goals
    have heq' : Slice.len dims = Slice.len indices := UScalar.eq_of_val_eq (by simpa using heq)
    obtain ⟨r, hr, hzero, hok⟩ :=
      wp_spec_to_exists (zero_scan_decode_spec dims indices flat heq.symm)
    have hcall : set_indices_column_major flat dims indices = ok r := by
      simp only [set_indices_column_major, heq', bne_self_eq_false, Bool.false_eq_true,
        ↓reduceIte, hr]
  · obtain ⟨d, hd, hd0⟩ := hz
    rw [hcall, hzero (List.mem_map.2 ⟨d, hd, hd0⟩)]
  · have hnz : 0 ∉ dims.val.map (·.val) := by
      simp only [List.mem_map, not_exists, not_and]
      exact fun d hd h => by have := hpos d hd; omega
    obtain ⟨h1, h2⟩ := hok hnz
    obtain ⟨res, ind'⟩ := r
    dsimp only at h1 h2
    subst h1
    refine ⟨ind', hcall, h2, by rw [setIndicesColMajor_eq_colMajorDecode]; exact h2,
      fun hflat => ?_⟩
    rw [h2]
    exact colMajorOffset_decode _ _ hflat

end PencilSpec.Impl.FormatKernelRefinement
