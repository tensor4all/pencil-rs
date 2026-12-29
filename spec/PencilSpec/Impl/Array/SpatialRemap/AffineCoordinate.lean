import Aeneas
import PencilSpec.Algorithm.Array.SpatialRemap.AffineAndOwner
import PencilSpec.Impl.ScalarKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Array.ScalarKernelRefinement

/-!
# The affine coordinate loop: `affine_coordinate`

`spatial_remap.rs::affine_coordinate` passes a destination coordinate, the source global shape,
the signs and the offsets (all `N` long) to the extracted `affine_coordinate`, which maps each axis
with `affine_coordinate_axis` and stops at the first failing axis; the wrapper turns every kernel
error into `StructuralInconsistency` and drops the output array.

- `affineCoordEquiv_final`: on equal lengths, the first axis with a zero extent or a sign other
  than `±1` decides the error; otherwise every output axis is `affineAxis`, and for a destination
  inside the box the output is `AffineAndOwner.affineCoordEquiv` of it.
-/

namespace PencilSpec.Impl.Array.SpatialRemap.AffineCoordinate

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Algorithm.Array.SpatialRemap.AffineAndOwner
open PencilSpec.Impl.ScalarKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.Array.ScalarKernelRefinement (affine_coordinate_axis_final)

/-- An axis `affine_coordinate_axis` rejects: zero extent or a sign other than `±1`. -/
def BadAxis (extent : ℕ) (sign : ℤ) : Prop := extent = 0 ∨ ¬(sign = 1 ∨ sign = -1)

/-- The loop from axis `0` on equal lengths, with `ℕ` axes: the first bad axis decides the error,
else every output axis is `affineAxis`. Invariant: axes below `k` are good and already written. -/
private lemma loop_spec (destination shape : Slice Std.Usize) (signs : Slice Std.I8)
    (offsets : Slice Std.I128) (source : Slice Std.Usize)
    (hd : destination.length = source.length) (hsh : shape.length = source.length)
    (hsg : signs.length = source.length) (hof : offsets.length = source.length) :
    affine_coordinate_loop destination shape signs offsets source (Slice.len source) 0#usize
      ⦃ out =>
        (∃ a < source.length, BadAxis (shape.val[a]!).val (signs.val[a]!).val ∧
          (∀ b < a, ¬BadAxis (shape.val[b]!).val (signs.val[b]!).val) ∧
          out.1 = .Err (if (shape.val[a]!).val = 0 then .InvalidExtent else .InvalidSign)) ∨
        ((∀ a < source.length, ¬BadAxis (shape.val[a]!).val (signs.val[a]!).val) ∧
          out.1 = .Ok () ∧ out.2.length = source.length ∧
          ∀ a < source.length, (out.2.val[a]!).val = affineAxis (destination.val[a]!).val
            (shape.val[a]!).val (signs.val[a]!).val (offsets.val[a]!).val) ⦄ := by
  wp_usize_loop affine_coordinate_loop body affine_coordinate_loop.body
    measure (fun st : Slice Std.Usize × Std.Usize => source.length - st.2.val)
    inv (fun st : Slice Std.Usize × Std.Usize => st.2.val ≤ source.length ∧
      st.1.length = source.length ∧
      ∀ a < st.2.val, ¬BadAxis (shape.val[a]!).val (signs.val[a]!).val ∧
        (st.1.val[a]!).val = affineAxis (destination.val[a]!).val (shape.val[a]!).val
          (signs.val[a]!).val (offsets.val[a]!).val)
    as ⟨s, k⟩ ⟨hk, hs, hpre⟩ if hlt | hge
  · have hn : k.val < source.length := by simpa using hlt
    have : k.val < destination.length := by omega
    have : k.val < shape.length := by omega
    have : k.val < signs.length := by omega
    have : k.val < offsets.length := by omega
    have hks : k.val < s.length := by omega
    wp_idx destination k as x hx
    wp_idx shape k as y hy
    wp_idx signs k as z hz
    wp_idx offsets k as w hw
    obtain rfl : x = destination.val[k.val]! := hx.trans (getElem_eq_getElem! _ _ _)
    obtain rfl : y = shape.val[k.val]! := hy.trans (getElem_eq_getElem! _ _ _)
    obtain rfl : z = signs.val[k.val]! := hz.trans (getElem_eq_getElem! _ _ _)
    obtain rfl : w = offsets.val[k.val]! := hw.trans (getElem_eq_getElem! _ _ _)
    obtain ⟨r, hr, hcase⟩ := affine_coordinate_axis_final destination.val[k.val]!
      shape.val[k.val]! signs.val[k.val]! offsets.val[k.val]!
    simp only [hr, bind_ok]
    by_cases h0 : (shape.val[k.val]!).val = 0
    · rw [ite_eq_left h0] at hcase; subst hcase
      wp_try_err Unit AffineKernelError AffineKernelError.InvalidExtent
      wp_ok (Or.inl ⟨k.val, hn, Or.inl h0, fun b hb => (hpre b hb).1, by rw [ite_eq_left h0]⟩)
    by_cases hsign : (signs.val[k.val]!).val = 1 ∨ (signs.val[k.val]!).val = -1
    · rw [ite_eq_right h0, ite_eq_left hsign] at hcase
      obtain ⟨src, rfl, hsrc⟩ := hcase
      wp_try_ok src
      wp_upd s k src as s1 rfl
      have := slice_len_le_max source
      wp_add_one k as k1 hk1
      wp_ok
      refine ⟨⟨by omega, by simp [hs], fun a ha => ?_⟩, by omega⟩
      have hset : (s.set k src).val[a]! = if k.val = a then src else s.val[a]! := by
        rw [Slice.set_val_eq]; exact getElem!_set_eq _ _ _ _ hks
      rcases Nat.lt_succ_iff_lt_or_eq.1 (hk1 ▸ ha) with ha | rfl
      · rw [hset, ite_eq_right (by omega)]; exact hpre a ha
      · rw [hset, ite_eq_left rfl]; exact ⟨by unfold BadAxis; tauto, hsrc⟩
    · rw [ite_eq_right h0, ite_eq_right hsign] at hcase; subst hcase
      wp_try_err Unit AffineKernelError AffineKernelError.InvalidSign
      wp_ok (Or.inl ⟨k.val, hn, Or.inr hsign, fun b hb => (hpre b hb).1, by rw [ite_eq_right h0]⟩)
  · have : source.length ≤ k.val := by simpa using hge
    wp_ok (Or.inr ⟨fun a ha => (hpre a (by omega)).1, rfl, hs, fun a ha => (hpre a (by omega)).2⟩)
  · exact ⟨by simp, rfl, by simp⟩

/-- `affine_coordinate` on every input. Slices of different lengths give `LengthMismatch` with
`source` unchanged. Otherwise, with `extent`, `sign`, `offset` and `d` read from the slices: if
some axis is bad, the first bad axis `a` gives `InvalidExtent` (zero extent) or `InvalidSign`;
if none is, the result is `Ok` and output axis `a` is `affineAxis (d a) (extent a) (sign a)
(offset a)`, which for `d` inside the box is `affineCoordEquiv extent sign offset he hs d`. -/
theorem affineCoordEquiv_final (destination shape : Slice Std.Usize) (signs : Slice Std.I8)
    (offsets : Slice Std.I128) (source : Slice Std.Usize) :
    ∃ res source', affine_coordinate destination shape signs offsets source = ok (res, source') ∧
      if destination.length ≠ source.length ∨ shape.length ≠ source.length ∨
          signs.length ≠ source.length ∨ offsets.length ≠ source.length then
        res = .Err .LengthMismatch ∧ source' = source
      else
        let extent : Fin source.length → ℕ := fun a => (shape.val[a.val]!).val
        let sign : Fin source.length → ℤ := fun a => (signs.val[a.val]!).val
        let offset : Fin source.length → ℤ := fun a => (offsets.val[a.val]!).val
        let d : Fin source.length → ℕ := fun a => (destination.val[a.val]!).val
        (∃ a, BadAxis (extent a) (sign a) ∧ (∀ b < a, ¬BadAxis (extent b) (sign b)) ∧
          res = .Err (if extent a = 0 then .InvalidExtent else .InvalidSign)) ∨
        ((∀ a, ¬BadAxis (extent a) (sign a)) ∧ res = .Ok () ∧ source'.length = source.length ∧
          (∀ a, (source'.val[a.val]!).val = affineAxis (d a) (extent a) (sign a) (offset a)) ∧
          ∀ (he : ∀ a, 0 < extent a) (hs : ∀ a, sign a * sign a = 1) (g : BoundedBox extent),
            (∀ a, (g a).val = d a) →
              ∀ a, (source'.val[a.val]!).val = (affineCoordEquiv extent sign offset he hs g a).val) := by
  by_cases hlen : destination.length ≠ source.length ∨ shape.length ≠ source.length ∨
      signs.length ≠ source.length ∨ offsets.length ≠ source.length
  · refine ⟨_, _, ?_, by rw [ite_eq_left hlen]; exact ⟨rfl, rfl⟩⟩
    unfold affine_coordinate
    dsimp only
    split_ifs with h1 h2 h3 h4 <;> try rfl
    simp only [slice_len_bne_iff] at h1 h2 h3 h4
    omega
  simp only [not_or, ne_eq, not_not] at hlen
  obtain ⟨h1, h2, h3, h4⟩ := hlen
  have hcall : affine_coordinate destination shape signs offsets source =
      affine_coordinate_loop destination shape signs offsets source (Slice.len source) 0#usize := by
    simp only [affine_coordinate, slice_len_eq_false h1, slice_len_eq_false h2,
      slice_len_eq_false h3, slice_len_eq_false h4, Bool.false_eq_true, ↓reduceIte]
  obtain ⟨⟨res, src'⟩, hres, hpost⟩ :=
    wp_spec_to_exists (loop_spec destination shape signs offsets source h1 h2 h3 h4)
  refine ⟨res, src', hcall.trans hres, ?_⟩
  rw [ite_eq_right (by omega)]
  intro extent sign offset d
  rcases hpost with ⟨a, ha, hbad, hfirst, hres⟩ | ⟨hgood, hok, hlen, hval⟩
  · exact Or.inl ⟨⟨a, ha⟩, hbad, fun b hb => hfirst b.val hb, hres⟩
  · refine Or.inr ⟨fun a => hgood a.val a.isLt, hok, hlen, fun a => hval a.val a.isLt, ?_⟩
    intro he hs g hg a
    have hequiv : (affineCoordEquiv extent sign offset he hs g a).val =
        affineAxis (d a) (extent a) (sign a) (offset a) := by
      rw [← hg a]; rfl
    exact (hval a.val a.isLt).trans hequiv.symm

end PencilSpec.Impl.Array.SpatialRemap.AffineCoordinate
