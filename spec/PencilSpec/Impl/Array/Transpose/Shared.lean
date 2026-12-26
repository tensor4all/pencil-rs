import Aeneas
import PencilSpec.Spec.Io.IoPersistence
import PencilSpec.Spec.Array.ArrayConstruction
import PencilSpec.Spec.Array.Transpose
import PencilSpec.Algorithm.Array.ArrayLayout
import PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
import PencilSpec.Algorithm.Array.Transpose.FusedPlan
import PencilSpec.Algorithm.Array.TransposeDistributed
import PencilSpec.Algorithm.Array.TransposeExchange
import PencilSpec.Algorithm.Array.RegionWalk.Core
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.TransposeKernel

/-! Slice contents, reference predicates and the `axes_below` and `fill` loops shared by the
refinements of the Aeneas-extracted `transpose_kernel.rs`. Every public kernel returns an outer
`ok` on all inputs and both `usize` widths. -/
namespace PencilSpec.Impl.Array.Transpose.Shared

open Aeneas Aeneas.Std Result
open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
  PencilSpec.Algorithm.Array.Transpose.FusedPlan PencilSpec.Algorithm.Array.TransposeDistributed
open PencilSpec.Algorithm.Array.RegionWalk.Core
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.TransposeKernel

/-! ## Slice contents as lists of naturals -/

/-- The `start` fields of an `AxisRange` slice. -/
def starts (s : Slice AxisRange) : List ℕ := s.val.map (·.start.val)

/-- The `end` fields of an `AxisRange` slice. -/
def ends (s : Slice AxisRange) : List ℕ := s.val.map (·.«end».val)

/-- The first index of `axes` that is out of range for `n` or repeats an earlier entry:
the index where `mark_axes` stops. -/
def firstBadAxis (n : ℕ) (axes : List ℕ) : Option ℕ :=
  (List.range axes.length).find? (fun i => decide (n ≤ axes[i]! ∨ axes[i]! ∈ axes.take i))

def validateAxesErrorToSpec (dimensions : ℕ) : TransposeKernelError →
    Option PencilSpec.Spec.Array.ArrayConstruction.AxisValidationError
  | .OutOfBounds axis => some (.outOfBounds axis.val dimensions)
  | .Duplicate axis => some (.duplicate axis.val)
  | _ => none

def validateAxesResultToSpec (dimensions : ℕ)
    (result : core.result.Result Unit TransposeKernelError) :
    Option PencilSpec.Spec.Array.ArrayConstruction.AxisValidationError :=
  match result with
  | .Ok _ => none
  | .Err error => validateAxesErrorToSpec dimensions error

/-- The first index of `axes` that is not below `bound`: where `axes_below` stops. -/
def firstAxisNotBelow (bound : ℕ) (axes : List ℕ) : Option ℕ :=
  (List.range axes.length).find? (fun i => decide (bound ≤ axes[i]!))

/-- `perm_axes` holds a layout's permutation: entry `p` is the logical axis at memory
position `p`. -/
def permVals {N : ℕ} (perm : Equiv.Perm (Fin N)) : List ℕ := List.ofFn (fun p => (perm p).val)

lemma starts_length (s : Slice AxisRange) : (starts s).length = s.length := by
  simp [starts, Slice.length]

lemma ends_length (s : Slice AxisRange) : (ends s).length = s.length := by
  simp [ends, Slice.length]

lemma starts_get (s : Slice AxisRange) (a : ℕ) (h : a < s.length) :
    (starts s)[a]! = (s.val[a]'h).start.val := slice_map_get! s (·.start.val) a h

lemma ends_get (s : Slice AxisRange) (a : ℕ) (h : a < s.length) :
    (ends s)[a]! = (s.val[a]'h).«end».val := slice_map_get! s (·.«end».val) a h

/-! ## `axes_below` and `fill` -/

private def pa_ab_post (axes : Slice Std.Usize) (bound : Std.Usize)
    (r : core.result.Result Unit TransposeKernelError) : Prop :=
  (r = .Ok () ∧ firstAxisNotBelow bound.val (vals axes) = none) ∨
    ∃ k a, axes.val[k]? = some a ∧ firstAxisNotBelow bound.val (vals axes) = some k ∧
      r = .Err (.OutOfBounds a)

lemma pa_axes_below_spec (axes : Slice Std.Usize) (bound : Std.Usize) :
    axes_below axes bound ⦃ pa_ab_post axes bound ⦄ := by
  wp_loop axes_below axes_below_loop
    measure (fun j : Std.Usize => axes.length - j.val)
    inv (fun j : Std.Usize => j.val ≤ axes.length ∧
      ∀ t < j.val, (vals axes)[t]! < bound.val)
  · rintro j ⟨hj, hg⟩
    unfold axes_below_loop.body
    wp_if_lt hlt hlt' | hge
    · wp_bind (Slice.index_usize_spec axes j hlt') as axis rfl
      have hax : (vals axes)[j.val]! = (axes.val[j.val]).val := vals_get axes j.val hlt'
      by_cases hge : axes.val[j.val] >= bound
      · have hge' : bound.val ≤ (axes.val[j.val]).val := by simpa using hge
        simp only [hge, ↓reduceIte, WP.spec_ok, pa_ab_post]
        refine Or.inr ⟨j.val, _, List.getElem?_eq_getElem _, ?_, rfl⟩
        unfold firstAxisNotBelow
        rw [List.find?_range_eq_some]
        exact ⟨by simp [hax, hge'], by simpa using hlt', fun t ht => by simpa using hg t ht⟩
      · have hlt2 : (axes.val[j.val]).val < bound.val := by simpa using hge
        simp only [hge, ↓reduceIte]
        wp_bind (add_one_spec axes j hlt') => j1 hj1
        simp only [WP.spec_ok]
        refine ⟨⟨by omega, fun t ht => ?_⟩, by omega⟩
        rw [hj1] at ht
        rcases Nat.lt_succ_iff_lt_or_eq.1 ht with ht | rfl
        · exact hg t ht
        · rw [hax]; exact hlt2
    · simp only [WP.spec_ok, pa_ab_post]
      refine Or.inl ⟨trivial, ?_⟩
      unfold firstAxisNotBelow
      rw [List.find?_range_eq_none]
      intro t ht
      simpa using hg t (by rw [vals_length] at ht; omega)
  · exact ⟨by simp, fun t ht => absurd ht (by simp)⟩

lemma pa_fill_spec (out : Slice Std.Usize) (d : Std.Usize) :
    fill out d ⦃ o => o.length = out.length ∧ vals o = List.replicate out.length d.val ⦄ := by
  wp_loop fill fill_loop
    measure (fun st : Slice Std.Usize × Std.Usize => out.length - st.2.val)
    inv (fun st : Slice Std.Usize × Std.Usize => st.1.length = out.length ∧
      st.2.val ≤ out.length ∧
      vals st.1 = (List.replicate out.length d.val).take st.2.val ++ (vals out).drop st.2.val)
  · rintro ⟨o, j⟩ ⟨hl, hj, hv⟩
    dsimp only at hl hj hv
    unfold fill_loop.body
    wp_if_lt hlt hlt' | hge
    · wp_bind (Slice.update_spec o j d hlt') as o2 rfl
      wp_bind (add_one_spec o j hlt') => j1 hj1
      simp only [WP.spec_ok]
      refine ⟨⟨by simp [hl], by omega, ?_⟩, by omega⟩
      rw [vals_set, hv, hj1]
      exact list_set_step _ _ _ _ (by rw [List.length_replicate]; omega)
        (by rw [vals_length]; omega) (by simp)
    · simp only [WP.spec_ok]
      refine ⟨hl, ?_⟩
      rw [hv, List.take_of_length_le (by rw [List.length_replicate]; omega),
        List.drop_of_length_le (by rw [vals_length]; omega), List.append_nil]
  · exact ⟨rfl, by simp, by simp⟩

end PencilSpec.Impl.Array.Transpose.Shared
