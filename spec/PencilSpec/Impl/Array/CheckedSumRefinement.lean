import Aeneas
import PencilSpec.Algorithm.Array.Collectives
import PencilSpec.Impl.ScalarKernel
import PencilSpec.Impl.RefinementCommon

/-!
# Checked integer sums: `checked_add_i32`/`_i64` and `checked_sum_i32`/`_i64`

`IntSumAcc::push` (`collectives.rs`) steps with `checked_add_*`; `IntSumAcc::sum_slice`, used by
`global_sum` for the local fold and by `SupportedScalar::local_sum` for the fold over the
gathered rank partials, calls `checked_sum_*`. Both widths refine
`Algorithm.Array.Collectives.Reduction` with `bits = 31` (`i32`) and `bits = 63` (`i64`).

- `checkedAdd_final`: each step kernel returns `checkedAdd bits acc value`.
- `checkedSum_final`: each fold kernel returns `checkedSum bits values`, so it fails at the first
  overflowing prefix even when the full sum fits.
-/

namespace PencilSpec.Impl.Array.CheckedSumRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Algorithm.Array.Collectives.Reduction
open PencilSpec.Impl.ScalarKernel
open PencilSpec.Impl.RefinementCommon

/-- Signed `checked_add` on `ty` is `checkedAdd` with `ty.numBits - 1` value bits. -/
private lemma checked_add_IScalar_model {ty : IScalarTy} (x y : IScalar ty) :
    (core.num.checked_add_IScalar x y).map (·.val) = checkedAdd (ty.numBits - 1) x.val y.val := by
  have h := core.num.checked_add_IScalar_bv_spec x y
  rw [IScalar.min_def, IScalar.max_def] at h
  unfold checkedAdd fits
  split at h <;> simp_all <;> omega

private lemma checkedAdd_i32 (x y : Std.I32) :
    (I32.checked_add x y).map (·.val) = checkedAdd 31 x.val y.val := checked_add_IScalar_model x y

private lemma checkedAdd_i64 (x y : Std.I64) :
    (I64.checked_add x y).map (·.val) = checkedAdd 63 x.val y.val := checked_add_IScalar_model x y

/-- `checked_add_i32` and `checked_add_i64` on every input: `checkedAdd 31` and `checkedAdd 63`
of the two values. -/
theorem checkedAdd_final :
    (∀ acc value : Std.I32, ∃ o, checked_add_i32 acc value = ok o ∧
      o.map (·.val) = checkedAdd 31 acc.val value.val) ∧
    (∀ acc value : Std.I64, ∃ o, checked_add_i64 acc value = ok o ∧
      o.map (·.val) = checkedAdd 63 acc.val value.val) :=
  ⟨fun acc value => ⟨_, rfl, checkedAdd_i32 acc value⟩,
    fun acc value => ⟨_, rfl, checkedAdd_i64 acc value⟩⟩

private lemma checked_sum_i32_loop_spec (values : Slice Std.I32) (sum : Std.I32) (i : Std.Usize)
    (h : ((values.val.map (·.val)).drop i.val).foldlM (checkedAdd 31) sum.val =
      checkedSum 31 (values.val.map (·.val))) :
    checked_sum_i32_loop values sum i ⦃ o =>
      o.map (·.val) = checkedSum 31 (values.val.map (·.val)) ⦄ := by
  wp_slice_loop' checked_sum_i32_loop body checked_sum_i32_loop.body
    measure (fun st : Std.I32 × Std.Usize => values.length - st.2.val)
    inv (fun st : Std.I32 × Std.Usize => ((values.val.map (·.val)).drop st.2.val).foldlM
      (checkedAdd 31) st.1.val = checkedSum 31 (values.val.map (·.val)))
    as ⟨s, j⟩ hs if hlt | hge
  · wp_idx values j as x rfl
    rw [slice_map_drop values _ j.val hlt, List.foldlM_cons, ← checkedAdd_i32] at hs
    simp only [checked_add_i32, bind_ok]
    cases hc : I32.checked_add s values.val[j.val] <;> simp only [hc] at hs ⊢
    · wp_ok; simpa using hs
    · wp_add_one_slice values j hlt as j1 hj1
      wp_ok ⟨by simpa [hj1] using hs, by omega⟩
  · rw [slice_map_drop_eq_nil values _ hge] at hs
    wp_ok; simpa using hs
  · exact h

private lemma checked_sum_i64_loop_spec (values : Slice Std.I64) (sum : Std.I64) (i : Std.Usize)
    (h : ((values.val.map (·.val)).drop i.val).foldlM (checkedAdd 63) sum.val =
      checkedSum 63 (values.val.map (·.val))) :
    checked_sum_i64_loop values sum i ⦃ o =>
      o.map (·.val) = checkedSum 63 (values.val.map (·.val)) ⦄ := by
  wp_slice_loop' checked_sum_i64_loop body checked_sum_i64_loop.body
    measure (fun st : Std.I64 × Std.Usize => values.length - st.2.val)
    inv (fun st : Std.I64 × Std.Usize => ((values.val.map (·.val)).drop st.2.val).foldlM
      (checkedAdd 63) st.1.val = checkedSum 63 (values.val.map (·.val)))
    as ⟨s, j⟩ hs if hlt | hge
  · wp_idx values j as x rfl
    rw [slice_map_drop values _ j.val hlt, List.foldlM_cons, ← checkedAdd_i64] at hs
    simp only [checked_add_i64, bind_ok]
    cases hc : I64.checked_add s values.val[j.val] <;> simp only [hc] at hs ⊢
    · wp_ok; simpa using hs
    · wp_add_one_slice values j hlt as j1 hj1
      wp_ok ⟨by simpa [hj1] using hs, by omega⟩
  · rw [slice_map_drop_eq_nil values _ hge] at hs
    wp_ok; simpa using hs
  · exact h

/-- `checked_sum_i32` and `checked_sum_i64` on every slice: `checkedSum 31` and `checkedSum 63` of
its values in order. -/
theorem checkedSum_final :
    (∀ values : Slice Std.I32, ∃ o, checked_sum_i32 values = ok o ∧
      o.map (·.val) = checkedSum 31 (values.val.map (·.val))) ∧
    (∀ values : Slice Std.I64, ∃ o, checked_sum_i64 values = ok o ∧
      o.map (·.val) = checkedSum 63 (values.val.map (·.val))) :=
  ⟨fun values => wp_spec_to_exists (checked_sum_i32_loop_spec values 0#i32 0#usize rfl),
    fun values => wp_spec_to_exists (checked_sum_i64_loop_spec values 0#i64 0#usize rfl)⟩

end PencilSpec.Impl.Array.CheckedSumRefinement
