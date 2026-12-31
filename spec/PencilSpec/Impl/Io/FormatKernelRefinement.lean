import Aeneas
import PencilSpec.Spec.Io.IoPersistence
import PencilSpec.Algorithm.Array.ArrayLayout
import PencilSpec.Algorithm.Io.IoFormat
import PencilSpec.Impl.ScalarCodeKernel
import PencilSpec.Impl.FormatKernel
import PencilSpec.Impl.IndexDecodeKernel
import PencilSpec.Impl.RefinementCommon

/-!
# Rust-to-Algorithm-to-Spec refinement for `pencil-io` format kernels
Connects `Impl.{ScalarCodeKernel,FormatKernel,IndexDecodeKernel}` (32/64-bit `usize`,
panic/overflow-free `ok`) to `Algorithm.Io.IoFormat`, `Algorithm.Array.ArrayLayout` and `Spec.Io.IoPersistence`.
-/

namespace PencilSpec.Impl.Io.FormatKernelRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Spec.Io.IoPersistence
open PencilSpec.Algorithm.Array.ArrayLayout PencilSpec.Algorithm.Io.IoFormat
open PencilSpec.Impl.ScalarCodeKernel PencilSpec.Impl.FormatKernel
  PencilSpec.Impl.IndexDecodeKernel
open PencilSpec.Impl.RefinementCommon

/-! ## Zero scans -/

private lemma take_nonzero_step {α : Type} {f : α → ℕ} {s : List α} {k : ℕ} {x : α}
    (hk : k < s.length) (hpre : ∀ y ∈ s.take k, f y ≠ 0) (hx : x = s[k]) (hz : f x ≠ 0) :
    ∀ y ∈ s.take (k + 1), f y ≠ 0 := by
  rw [List.take_add_one, List.getElem?_eq_getElem hk]
  intro y hy; rcases List.mem_append.1 hy with hy | hy
  · exact hpre y hy
  · simp only [Option.toList_some, List.mem_singleton] at hy; exact hy ▸ hx ▸ hz

local macro "prove_contains_zero" fn:ident lp:ident bd:ident ziff:ident s:ident : tactic =>
  `(tactic| (
    wp_slice_loop $fn $lp body $bd
      measure (fun a : Std.Usize => ($s).length - a.val)
      inv (fun a => a.val ≤ ($s).length ∧ ∀ y ∈ ($s).val.take a.val, y.val ≠ 0)
      as a ⟨ha, hpre⟩ if hlt | hge
    · wp_idx $s a as x hx
      by_cases hz : x.val = 0
      · simp only [($ziff x).2 hz, ↓reduceIte, WP.spec_ok]
        exact (decide_eq_true (List.mem_map.2 ⟨x, hx ▸ List.getElem_mem hlt, hz⟩)).symm
      · simp only [mt ($ziff x).1 hz, ↓reduceIte]
        wp_step_i $s a as a1 ha1'
        wp_ok ⟨⟨by omega, ha1' ▸ take_nonzero_step hlt hpre hx hz⟩, by omega⟩
    · rw [slice_take_eq_self $s hge] at hpre
      wp_ok (decide_eq_false fun h => by obtain ⟨y, hy, hy0⟩ := List.mem_map.1 h; exact hpre y hy hy0).symm))

lemma contains_zero_spec (dims : Slice Std.Usize) :
    contains_zero dims ⦃ b => b = decide (0 ∈ dims.val.map (·.val)) ⦄ := by
  prove_contains_zero contains_zero contains_zero_loop contains_zero_loop.body usize_eq_zero_iff dims

private lemma contains_zero_u64_spec (values : Slice Std.U64) :
    contains_zero_u64 values ⦃ b => b = decide (0 ∈ values.val.map (·.val)) ⦄ := by
  prove_contains_zero contains_zero_u64 contains_zero_u64_loop contains_zero_u64_loop.body
    u64_eq_zero_iff values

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
  wp_slice_loop' element_count_loop body element_count_loop.body
    measure (fun st : Std.Usize × Std.Usize => dims.length - st.2.val)
    inv (fun st => st.2.val ≤ dims.length ∧
      st.1.val = ((dims.val.map (·.val)).take st.2.val).prod)
    as ⟨p, a⟩ ⟨ha, hp⟩ if hlt | hge
  · wp_idx dims a as x hx
    have htake : ((dims.val.map (·.val)).take (a.val + 1)).prod = p.val * x.val := by
      rw [List.prod_take_succ _ _ (by simpa using hlt), hp, List.getElem_map, hx]
    wp_checked_mul hchk | next hnext
    · have hover := lt_of_lt_of_le hchk (htake ▸ prod_take_le_of_no_zero _ hnz (a.val + 1))
      wp_ok (by simp [okVal, not_le.2 hover])
    · wp_step_i dims a as a1 ha1'
      wp_ok ⟨⟨by omega, by rw [ha1', htake, hnext]⟩, by omega⟩
  · rw [slice_map_take_eq_self dims _ hge] at hp
    wp_ok (by simp [okVal, hp ▸ usize_val_le_max p, hp])
  · exact ⟨hax, hprod⟩

theorem element_count_spec (dims : Slice Std.Usize) :
    element_count dims ⦃ r => okVal r = elementCountImpl Usize.max (dims.val.map (·.val)) ⦄ := by
  have hspec := elementCountImpl_refines_spec usize_max_pos (dims.val.map (·.val))
  unfold ZeroFirstCheckedProductSpec at hspec
  rw [hspec]
  unfold element_count
  wp_bind (contains_zero_spec dims) => b hb
  by_cases hz : 0 ∈ dims.val.map (·.val)
  · simp [hb, hz, WP.spec_ok, okVal]
  · simp only [hb, hz, decide_false, Bool.false_eq_true, ↓reduceIte]
    exact element_count_loop_spec dims hz 1#usize 0#usize (by simp) (by simp)

private lemma checked_product_u64_spec (values : Slice Std.U64)
    (hnz : 0 ∉ values.val.map (·.val)) (start : Std.U64) :
    checked_product_u64 start values ⦃ r =>
      r.map (·.val) = if start.val * (values.val.map (·.val)).prod ≤ U64.max
        then some (start.val * (values.val.map (·.val)).prod) else none ⦄ := by
  wp_slice_loop checked_product_u64 checked_product_u64_loop body checked_product_u64_loop.body
    measure (fun st : Std.U64 × Std.Usize => values.length - st.2.val)
    inv (fun st => st.2.val ≤ values.length ∧
      st.1.val = start.val * ((values.val.map (·.val)).take st.2.val).prod)
    as ⟨p, a⟩ ⟨ha, hp⟩ if hlt | hge
  · wp_idx values a as x hx
    have htake : start.val * ((values.val.map (·.val)).take (a.val + 1)).prod = p.val * x.val := by
      rw [List.prod_take_succ _ _ (by simpa using hlt), hp, List.getElem_map, hx, mul_assoc]
    wp_u64_checked_mul hchk | next hnext _hle
    · have hover := lt_of_lt_of_le hchk
        (htake ▸ Nat.mul_le_mul_left _ (prod_take_le_of_no_zero _ hnz (a.val + 1)))
      wp_ok (by simp [not_le.2 hover])
    · wp_step_i values a as a1 ha1'
      wp_ok ⟨⟨by omega, by rw [ha1', htake, hnext]⟩, by omega⟩
  · rw [slice_map_take_eq_self values _ hge] at hp
    wp_ok (by simp [hp ▸ u64_val_le_max p, hp])

theorem element_count_u64_two_spec (first second : Slice Std.U64) :
    element_count_u64_two first second ⦃ r =>
      r.map (·.val) = elementCountImpl U64.max ((first.val ++ second.val).map (·.val)) ⦄ := by
  have hspec := elementCountImpl_refines_spec u64_max_pos ((first.val ++ second.val).map (·.val))
  unfold ZeroFirstCheckedProductSpec at hspec
  rw [hspec, List.map_append, List.prod_append]
  unfold element_count_u64_two
  wp_bind (contains_zero_u64_spec first) => b1 hb1
  by_cases hz1 : 0 ∈ first.val.map (·.val)
  · simp [hb1, hz1, WP.spec_ok]
  simp only [hb1, hz1, decide_false, Bool.false_eq_true, ↓reduceIte]
  wp_bind (contains_zero_u64_spec second) => b2 hb2
  by_cases hz2 : 0 ∈ second.val.map (·.val)
  · simp [hb2, hz2, WP.spec_ok]
  simp only [hb2, hz1, hz2, decide_false, Bool.false_eq_true, ↓reduceIte, List.mem_append,
    or_self]
  wp_bind (checked_product_u64_spec first hz1 1#u64) => o ho
  have hpos2 : 0 < (second.val.map (·.val)).prod :=
    List.prod_pos (fun a ha => Nat.pos_of_ne_zero fun h => hz2 (h ▸ ha))
  cases o with
  | none =>
    wp_ok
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
  wp_bind (core.slice.Slice.is_empty_spec values) => e he'
  by_cases he : values.val = []
  · simp [he', he, WP.spec_ok]
  · have hl : ¬ values.length = 0 := by simpa using he
    simp only [he', hl, ↓reduceIte]
    wp_bind (lift_wp _) => s hs
    wp_bind (element_count_u64_two_spec values s) => o ho
    wp_ok
    have hs' : s.val = [] := by rw [← hs]; rfl
    rw [hs', List.append_nil] at ho
    have hsp := elementCountImpl_refines_spec u64_max_pos (values.val.map (·.val))
    unfold ZeroFirstCheckedProductSpec at hsp ⊢
    simp only [core.option.Option.is_some, ne_eq, he, not_false_eq_true, true_and]
    rw [← hsp, ← ho]
    cases o <;> simp

/-! ### Exact refinement theorems for the product kernels -/

/-- `element_count` returns `Ok n` exactly when `Algorithm.Io.IoFormat.elementCountImpl`
returns `some n.val`, and `Err SizeOverflow` exactly when it returns `none`; both agree
with `Spec.Io.IoPersistence.ZeroFirstCheckedProductSpec` at `usize::MAX` on every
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
  wp_slice_loop' is_permutation_loop body is_permutation_loop.body
    measure (fun st : Array Bool 1024#usize × Std.Usize => values.length - st.2.val)
    inv (fun st => st.2.val ≤ values.length ∧
      ((values.val.map (·.val)).take st.2.val).Nodup ∧
      (∀ x ∈ (values.val.map (·.val)).take st.2.val, x < n.val) ∧
      st.1.val = (List.range 1024).map
        (fun j => decide (j ∈ (values.val.map (·.val)).take st.2.val)))
    as ⟨seen, a⟩ ⟨ha, hnd, hlt_n, hseen⟩ if hlt | hge
  · wp_idx values a as x hx
    wp_bind (UScalar.cast_inBounds_spec .U64 n (by
      have := usize_val_le_u64_max n; simpa [U64.max, UScalar.max, U64.numBits] using this)) => i2 hi2
    have hxV : x.val ∈ values.val.map (·.val) := List.mem_map.2 ⟨x, hx ▸ List.getElem_mem hlt, rfl⟩
    have htake := hx ▸ slice_map_take_succ values (·.val) a.val hlt
    by_cases hge : n.val ≤ x.val
    · simp only [show x ≥ i2 by show i2.val ≤ x.val; omega, ↓reduceIte, WP.spec_ok,
        Bool.false_eq_true, false_iff, not_and]
      exact fun _ hall => absurd (hall _ hxV) (by omega)
    · simp only [show ¬ x ≥ i2 by show ¬ i2.val ≤ x.val; omega, ↓reduceIte]
      wp_bind (UScalar.cast_inBounds_spec .Usize x
        (by have := usize_val_le_max n; rw [UScalar.max_USize_eq]; omega)) => index hindex
      have hidx : index.val < seen.length := by
        show index.val < seen.val.length; rw [hseen, hindex]; simp; omega
      wp_bind (Array.index_usize_spec seen index hidx) => b hb
      have hb' : b = decide (x.val ∈ (values.val.map (·.val)).take a.val) := by
        simp [hb, hseen, hindex]
      by_cases hdup : x.val ∈ (values.val.map (·.val)).take a.val
      · simp only [hb', hdup, decide_true, ↓reduceIte, WP.spec_ok, Bool.false_eq_true, false_iff]
        intro ⟨hnodup, _⟩
        have hsub := hnodup.sublist (List.take_sublist (a.val + 1) _)
        rw [htake, List.nodup_append] at hsub
        exact hsub.2.2 _ hdup _ (List.mem_singleton_self _) rfl
      · simp only [hb', hdup, decide_false, Bool.false_eq_true, ↓reduceIte]
        wp_bind (Array.update_spec seen index true hidx) => seen1 hseen1
        wp_step_i values a as a1 ha1'
        wp_ok; refine ⟨⟨by omega, ?_, ?_, ?_⟩, by omega⟩
        · rw [ha1', htake, List.nodup_append]
          exact ⟨hnd, List.nodup_singleton _, fun y hy z hz => by
            rw [List.mem_singleton] at hz; subst hz; exact fun h => hdup (h ▸ hy)⟩
        · rw [ha1', htake]; intro y hy
          rcases List.mem_append.1 hy with hy | hy
          · exact hlt_n y hy
          · rw [List.mem_singleton] at hy; omega
        · rw [hseen1, Array.set_val_eq, hseen, hindex, ha1', htake]; exact seen_set _ _
  · rw [slice_map_take_eq_self values _ hge] at hnd hlt_n
    simp only [WP.spec_ok, true_iff]; exact ⟨hnd, hlt_n⟩
  · exact ⟨by simp, by simp, by simp, by simp [List.map_const']⟩

/-- `is_permutation values n` is exactly `Algorithm.Io.IoFormat.isPermutationImpl`: it holds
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
    · simp only [usize_bne_false (x := Slice.len values) (y := n) (by simpa using hl),
        Bool.false_eq_true, ↓reduceIte]
      obtain ⟨b, hb, hP⟩ := wp_spec_to_exists (is_permutation_loop_spec values n (by omega))
      rw [hb, Result.ok.injEq, Bool.eq_iff_iff, hP, hiff]
      simp [hl]; omega
    · simp only [usize_bne_true (x := Slice.len values) (y := n) (by simpa using hl),
        ↓reduceIte, Result.ok.injEq]
      exact (Bool.eq_false_iff.2 fun h => hl (by simpa using (hiff.1 h).2.1)).symm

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

private lemma beq_ne {c k : Std.U64} (n : ℕ) (h : c = k → False) (hk : k.val = n := by rfl) :
    (c.val == n) = false := beq_false_of_ne (hk ▸ fun e => h (UScalar.eq_of_val_eq e))

private lemma scalar_width_lookup (code : Std.U64) :
    ∃ w, scalar_width code = ok w ∧ w.map (·.val) = supported.lookup code.val := by
  unfold scalar_width; split; all_goals try exact ⟨_, rfl, rfl⟩
  rename_i h5 h7 h9 h10 h11 h12
  exact ⟨none, rfl, by simp only [supported, List.lookup, beq_ne 5 h5, beq_ne 7 h7, beq_ne 9 h9,
    beq_ne 10 h10, beq_ne 11 h11, beq_ne 12 h12, Option.map_none]⟩

private lemma retired_scalar_width_lookup (code : Std.U64) :
    ∃ r, retired_scalar_width code = ok r ∧ r.map (·.val) = retired.lookup code.val := by
  unfold retired_scalar_width; split; all_goals try exact ⟨_, rfl, rfl⟩
  rename_i h1 h2 h3 h4 h6 h8
  exact ⟨none, rfl, by simp only [retired, List.lookup, beq_ne 1 h1, beq_ne 2 h2, beq_ne 3 h3,
    beq_ne 4 h4, beq_ne 6 h6, beq_ne 8 h8, Option.map_none]⟩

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

/-- The two kernel tables are exactly `Algorithm.Io.IoFormat.supported` and `retired`
(so every supported, retired and unknown code is covered), they are disjoint, and the
reader classification built from them is `Spec.Io.IoPersistence.PublicScalarCodes` for every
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

private lemma decode_loop_spec (dims indices : Slice Std.Usize) (flat : Std.Usize)
    (hlen : indices.length = dims.length) (hpos : ∀ d ∈ dims.val, 0 < d.val) :
    set_indices_column_major_loop0_loop0 dims indices flat 0#usize ⦃ s =>
      s.val.map (·.val) = colMajorDecode (dims.val.map (·.val)) flat.val ⦄ := by
  wp_slice_loop' set_indices_column_major_loop0_loop0 body set_indices_column_major_loop0_loop0.body
    measure (fun st : Slice Std.Usize × Std.Usize × Std.Usize => dims.length - st.2.2.val)
    inv (fun st => st.2.2.val ≤ dims.length ∧ st.1.length = dims.length ∧
      colMajorDecode (dims.val.map (·.val)) flat.val =
        (st.1.val.map (·.val)).take st.2.2.val ++
          colMajorDecode ((dims.val.map (·.val)).drop st.2.2.val) st.2.1.val)
    as ⟨ind, rem, a⟩ ⟨ha, hl, hdec⟩ if hlt | hge
  · wp_idx dims a as d hd
    have hdpos : 0 < d.val := hpos d (hd ▸ List.getElem_mem hlt)
    wp_bind (Usize.rem_spec rem (y := d) (by omega)) => r hr
    wp_bind (Slice.update_spec ind a r (by omega)) => s hs
    wp_bind (Usize.div_spec rem (y := d) (by simp; omega)) => q hq
    wp_step_i dims a as a1 ha1'
    wp_ok; refine ⟨⟨by omega, by simp [hs, hl], ?_⟩, by omega⟩
    rw [hdec, ha1', hs, slice_map_set, list_take_set _ _ _ (by simp [Slice.length] at hl hlt ⊢; omega),
      slice_map_drop dims (·.val) a.val hlt, colMajorDecode, ← hd, hr, hq, List.append_assoc,
      List.singleton_append]
  · wp_ok (by rw [hdec, slice_map_take_eq_self ind _ (by omega),
      slice_map_drop_eq_nil dims _ hge, colMajorDecode, List.append_nil])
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
  wp_slice_loop set_indices_column_major_loop0 body set_indices_column_major_loop0.body
    measure (fun a : Std.Usize => dims.length - a.val)
    inv (fun a => a.val ≤ dims.length ∧ ∀ y ∈ dims.val.take a.val, y.val ≠ 0)
    as a ⟨ha, hpre⟩ if hlt | hge
  · wp_idx dims a as x hx
    by_cases hz : x.val = 0
    · simp only [(usize_eq_zero_iff x).2 hz, ↓reduceIte, WP.spec_ok]
      exact ⟨fun _ => trivial, fun hnz => absurd (List.mem_map.2 ⟨x, hx ▸ List.getElem_mem hlt, hz⟩) hnz⟩
    · simp only [mt (usize_eq_zero_iff x).1 hz, ↓reduceIte]
      wp_step_i dims a as a1 ha1'
      wp_ok ⟨⟨by omega, ha1' ▸ take_nonzero_step hlt hpre hx hz⟩, by omega⟩
  · rw [slice_take_eq_self dims hge] at hpre
    have hnz : 0 ∉ dims.val.map (·.val) := fun h => by
      obtain ⟨y, hy, hy0⟩ := List.mem_map.1 h; exact hpre y hy hy0
    wp_bind (decode_loop_spec dims indices flat hlen fun d hd => Nat.pos_of_ne_zero (hpre d hd)) => s hs
    wp_ok ⟨fun h => absurd h hnz, fun _ => ⟨rfl, hs⟩⟩

/-- `set_indices_column_major` validates before writing: a length mismatch or a zero
extent returns the matching `Err` with `indices` unchanged. With equal lengths and
positive extents it writes exactly `Algorithm.Array.ArrayLayout.colMajorDecode`, and below the
extent product the written coordinates re-encode to `flat` (`colMajorOffset_decode`). -/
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
        (flat.val < (dims.val.map (·.val)).prod →
          colMajorOffset (dims.val.map (·.val)) (indices'.val.map (·.val)) = flat.val)) := by
  refine ⟨fun hne => by simp [set_indices_column_major, slice_len_ne_true hne],
    fun heq hz => ?_, fun heq hpos => ?_⟩
  all_goals
    obtain ⟨r, hr, hzero, hok⟩ :=
      wp_spec_to_exists (zero_scan_decode_spec dims indices flat heq.symm)
    have hcall : set_indices_column_major flat dims indices = ok r := by
      simp [set_indices_column_major, slice_len_eq_false heq, hr]
  · obtain ⟨d, hd, hd0⟩ := hz
    rw [hcall, hzero (List.mem_map.2 ⟨d, hd, hd0⟩)]
  · have hnz : 0 ∉ dims.val.map (·.val) := by
      simp only [List.mem_map, not_exists, not_and]
      exact fun d hd h => by have := hpos d hd; omega
    obtain ⟨h1, h2⟩ := hok hnz
    obtain ⟨res, ind'⟩ := r
    dsimp only at h1 h2
    subst h1
    refine ⟨ind', hcall, h2, fun hflat => ?_⟩
    rw [h2]
    exact colMajorOffset_decode _ _ hflat

/-! ## Coverage finals (#445): one theorem per kernel over every input -/

/-- `is_permutation` on every input: `isPermutationImpl`, the length and rank-limit checks
followed by the range and seen-set loop `checkAxes`. -/
theorem is_permutation_final (values : Slice Std.U64) (n : Std.Usize) :
    is_permutation values n = ok (isPermutationImpl n.val (values.val.map (·.val))) ∧
      isPermutationImpl n.val (values.val.map (·.val)) =
        ((values.val.map (·.val)).length == n.val && decide (n.val ≤ 1024) &&
          checkAxes n.val [] (values.val.map (·.val))) :=
  ⟨is_permutation_refines_spec values n, rfl⟩

/-- On the inputs `valid_writer_provenance` receives (the permutation is read with expected length
`n`, and `n ≤ 1024`), `is_permutation` returns exactly `checkAxes n [] values` (#445 final). -/
theorem checkAxes_final (values : Slice Std.U64) (n : Std.Usize) (len : values.length = n.val)
    (bound : n.val ≤ 1024) :
    is_permutation values n = ok (checkAxes n.val [] (values.val.map (·.val))) := by
  rw [is_permutation_refines_spec, isPermutationImpl]
  have hl : (values.val.map (·.val)).length = n.val := by simpa [Slice.length] using len
  simp [hl, bound]

end PencilSpec.Impl.Io.FormatKernelRefinement
