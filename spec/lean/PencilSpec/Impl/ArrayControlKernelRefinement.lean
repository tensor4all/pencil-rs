import Aeneas
import PencilSpec.Spec.Collectives
import PencilSpec.Algorithm.Collectives
import PencilSpec.Algorithm.ArrayOps
import PencilSpec.Algorithm.FloatCollectives
import PencilSpec.Impl.ArrayControlKernel
import PencilSpec.Impl.LayoutKernelRefinement

/-!
# Refinement of the Aeneas-extracted `array_control_kernel.rs`

Every public kernel returns an outer `ok` on all inputs and both `usize` widths, and every
`Err` leaves the output slice unchanged.

- `validate_grid_nonzero_spec`, `validate_grid_dims_against_comm_spec`: exact results.
- `validate_grid_refines_spec`: `MpiTopology::validate_grid` composed with
  `LayoutKernel.checked_product` reports `ZeroExtent`, `SizeOverflow`, negative-size
  `CountOverflow` and `CommunicatorSizeMismatch` in that order; its extent-conversion
  `CountOverflow` is unreachable (`extent_le_of_prod`), while the standalone kernel still
  rejects extents above `i32::MAX` for an uncoupled `grid_size` (`grid_extent_overflow_witness`).
- `validate_rank_coords_refines_spec`: first failing axis, `CoordinateOutOfBounds` before
  `CountOverflow` on each axis, and in-box output coordinates.
- `validate_subcomm_axis_spec`: the axis bound.
- `merge_nonfinite_flags_monoid`: a commutative, associative, idempotent merge with identity
  `[0; 6]`, refining the pairwise `or` and `reduceFlags` of `Algorithm.ArrayOps.NonFiniteFlags`.
- `resolve_sum_nonfinite_refines_floatCollectives`: exactly
  `Algorithm.FloatCollectives.sumComponentResolve`.
-/

namespace PencilSpec.Impl.ArrayControlKernelRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Impl.ArrayControlKernel
open PencilSpec.Impl.LayoutKernelRefinement (vals vals_length vals_get checked_product_refines_spec)

/-! ## Helpers -/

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

private lemma usize_max_ge : 2147483647 < Usize.max := by
  simp only [Usize.max, Usize.numBits, UScalarTy.Usize_numBits_eq]
  cases System.Platform.numBits_eq with
  | inl h => rw [h]; norm_num
  | inr h => rw [h]; norm_num

private lemma i32_max_usize : (IScalar.hcast .Usize core.num.I32.MAX : Std.Usize).val = 2147483647 := by
  have h := IScalar.hcast_inBounds_spec (tgt_ty := .Usize) core.num.I32.MAX
    ⟨by simp [core.num.I32.MAX, I32.rMax], by
      have := usize_max_ge
      rw [UScalar.max_USize_eq]
      simp [core.num.I32.MAX, I32.rMax]; omega⟩
  simp only [lift, WP.spec_ok] at h
  have h2 : ((IScalar.hcast .Usize core.num.I32.MAX : Std.Usize).val : ℤ) = 2147483647 := by
    rw [h]; simp [core.num.I32.MAX, I32.rMax]
  omega

private lemma hcast_usize_i32 (x : Std.Usize) (hx : x.val ≤ 2147483647) :
    (UScalar.hcast .I32 x : Std.I32).val = x.val := by
  have h := UScalar.hcast_inBounds_spec (tgt_ty := .I32) x
    (by rw [IScalar.max_IScalarTy_I32_eq, I32.max_eq]; omega)
  simpa [lift, WP.spec_ok] using h

private lemma hcast_i32_usize (c : Std.I32) (hc : 0 ≤ c.val) :
    (IScalar.hcast .Usize c : Std.Usize).val = c.val.toNat := by
  have hb := c.hBounds
  have h := IScalar.hcast_inBounds_spec (tgt_ty := .Usize) c
    ⟨hc, by have := usize_max_ge; rw [UScalar.max_USize_eq]; scalar_tac⟩
  simp only [lift, WP.spec_ok] at h
  omega

private lemma slice_len_le (s : Slice Std.Usize) : s.length ≤ Usize.max := Slice.length_ineq s

private theorem getElem!_set_eq {α : Type} [Inhabited α] (l : List α) (i j : ℕ) (x : α)
    (hi : i < l.length) : (l.set i x)[j]! = if i = j then x else l[j]! := by
  simp only [List.getElem!_eq_getElem?_getD, List.getElem?_set, hi, ↓reduceIte]
  split <;> rfl

private lemma getElem!_eq {α : Type} [Inhabited α] (l : List α) (i : ℕ) (h : i < l.length) :
    l[i] = l[i]! := by simp [getElem!_pos l i h]

/-! ## `validate_grid_nonzero` -/

/-- `Ok` when every extent is positive, else `ZeroExtent` at the first zero axis. -/
def NonzeroPost (g : Slice Std.Usize) : core.result.Result Unit ArrayControlKernelError → Prop
  | .Ok _ => ∀ j < g.length, g.val[j]!.val ≠ 0
  | .Err e => ∃ a : Std.Usize, e = .ZeroExtent a ∧ a.val < g.length ∧ g.val[a.val]!.val = 0 ∧
      ∀ j < a.val, g.val[j]!.val ≠ 0

theorem validate_grid_nonzero_spec (g : Slice Std.Usize) :
    ∃ r, validate_grid_nonzero g = ok r ∧ NonzeroPost g r := by
  apply wp_spec_to_exists
  unfold validate_grid_nonzero validate_grid_nonzero_loop
  apply loop.spec_decr_nat (measure := fun j : Std.Usize => g.length - j.val)
    (inv := fun j : Std.Usize => j.val ≤ g.length ∧ ∀ k < j.val, g.val[k]!.val ≠ 0)
  · rintro j ⟨hj, hpre⟩
    unfold validate_grid_nonzero_loop.body
    by_cases hlt : j < Slice.len g
    · have hlt' : j.val < g.length := by simpa using hlt
      simp only [hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec g j hlt')
      rintro x rfl
      rw [getElem!_eq _ _ hlt']
      by_cases hz : g.val[j.val]! = 0#usize
      · simp only [hz, ↓reduceIte, WP.spec_ok]
        exact ⟨j, by trivial, hlt', by simp [hz], hpre⟩
      · simp only [hz, ↓reduceIte]
        have hz' : g.val[j.val]!.val ≠ 0 := fun h => hz (UScalar.eq_of_val_eq (by simpa using h))
        apply WP.spec_bind (Usize.add_spec (x := j) (y := 1#usize)
          (by have := slice_len_le g; simp; omega))
        intro j1 hj1
        simp only [WP.spec_ok]
        have hj1' : j1.val = j.val + 1 := by simpa using hj1
        refine ⟨⟨by omega, fun k hk => ?_⟩, by omega⟩
        rcases Nat.lt_succ_iff_lt_or_eq.1 (hj1' ▸ hk) with hk | rfl
        · exact hpre k hk
        · exact hz'
    · have hge : g.length ≤ j.val := by simpa using hlt
      simp only [hlt, ↓reduceIte, WP.spec_ok]
      exact fun k hk => hpre k (by omega)
  · exact ⟨by simp, fun k hk => by simp at hk⟩

/-! ## `validate_grid_dims_against_comm` -/

private lemma check_grid_extents_i32_spec (g : Slice Std.Usize) :
    check_grid_extents_i32 g ⦃ r =>
      (r = .Ok () ∧ ∀ j < g.length, g.val[j]!.val ≤ 2147483647) ∨
      (r = .Err .CountOverflow ∧ ∃ j < g.length, 2147483647 < g.val[j]!.val) ⦄ := by
  unfold check_grid_extents_i32 check_grid_extents_i32_loop
  apply loop.spec_decr_nat (measure := fun j : Std.Usize => g.length - j.val)
    (inv := fun j : Std.Usize => j.val ≤ g.length ∧ ∀ k < j.val, g.val[k]!.val ≤ 2147483647)
  · rintro j ⟨hj, hpre⟩
    unfold check_grid_extents_i32_loop.body
    by_cases hlt : j < Slice.len g
    · have hlt' : j.val < g.length := by simpa using hlt
      simp only [hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec g j hlt')
      rintro x rfl
      rw [getElem!_eq _ _ hlt']
      simp only [lift, bind_ok]
      by_cases hbig : 2147483647 < g.val[j.val]!.val
      · have : g.val[j.val]! > IScalar.hcast .Usize core.num.I32.MAX := by
          rw [gt_iff_lt, UScalar.lt_equiv, i32_max_usize]; exact hbig
        simp only [this, ↓reduceIte, WP.spec_ok]
        exact Or.inr ⟨by trivial, j.val, hlt', hbig⟩
      · have : ¬ g.val[j.val]! > IScalar.hcast .Usize core.num.I32.MAX := by
          rw [gt_iff_lt, UScalar.lt_equiv, i32_max_usize]; exact hbig
        simp only [this, ↓reduceIte]
        apply WP.spec_bind (Usize.add_spec (x := j) (y := 1#usize)
          (by have := slice_len_le g; simp; omega))
        intro j1 hj1
        simp only [WP.spec_ok]
        have hj1' : j1.val = j.val + 1 := by simpa using hj1
        refine ⟨⟨by omega, fun k hk => ?_⟩, by omega⟩
        rcases Nat.lt_succ_iff_lt_or_eq.1 (hj1' ▸ hk) with hk | rfl
        · exact hpre k hk
        · omega
    · have hge : g.length ≤ j.val := by simpa using hlt
      simp only [hlt, ↓reduceIte, WP.spec_ok]
      exact Or.inl ⟨by trivial, fun k hk => hpre k (by omega)⟩
  · exact ⟨by simp, fun k hk => by simp at hk⟩

private lemma write_dims_loop_spec (g : Slice Std.Usize) (out : Slice Std.I32)
    (hlen : g.length = out.length) (hsmall : ∀ j < g.length, g.val[j]!.val ≤ 2147483647) :
    validate_grid_dims_against_comm_loop g out 0#usize ⦃ out' =>
      out'.val.map (·.val) = g.val.map (fun d => (d.val : ℤ)) ⦄ := by
  unfold validate_grid_dims_against_comm_loop
  apply loop.spec_decr_nat
    (measure := fun st : Slice Std.I32 × Std.Usize => g.length - st.2.val)
    (inv := fun st : Slice Std.I32 × Std.Usize => st.2.val ≤ g.length ∧
      st.1.length = g.length ∧ ∀ k < st.2.val, (st.1.val[k]!.val : ℤ) = g.val[k]!.val)
  · rintro ⟨o, j⟩ ⟨hj, hol, hpre⟩
    dsimp only at hj hol hpre
    unfold validate_grid_dims_against_comm_loop.body
    by_cases hlt : j < Slice.len g
    · have hlt' : j.val < g.length := by simpa using hlt
      simp only [hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec g j hlt')
      rintro x rfl
      simp only [lift, bind_ok]
      apply WP.spec_bind (Slice.update_spec o j _ (by omega))
      rintro o1 rfl
      apply WP.spec_bind (Usize.add_spec (x := j) (y := 1#usize)
        (by have := slice_len_le g; simp; omega))
      intro j1 hj1
      simp only [WP.spec_ok]
      have hj1' : j1.val = j.val + 1 := by simpa using hj1
      have hcast := hcast_usize_i32 (g.val[j.val]) (by rw [getElem!_eq _ _ hlt']; exact hsmall _ hlt')
      have hjo : j.val < o.val.length := by
        have h1 : o.length = g.length := hol
        simp only [Slice.length] at h1 hlt'; omega
      refine ⟨⟨by omega, by simp [Slice.length] at hol ⊢; omega, fun k hk => ?_⟩, by omega⟩
      simp only [Slice.set_val_eq]
      rcases Nat.lt_succ_iff_lt_or_eq.1 (hj1' ▸ hk) with hk | rfl
      · rw [getElem!_set_eq _ _ _ _ hjo]
        simp only [show j.val ≠ k by omega, ↓reduceIte]
        exact hpre k hk
      · rw [getElem!_set_eq _ _ _ _ hjo]
        simp only [↓reduceIte]
        rw [hcast, getElem!_eq _ _ hlt']
    · have hge : g.length ≤ j.val := by simpa using hlt
      simp only [hlt, ↓reduceIte, WP.spec_ok]
      apply List.ext_getElem (by simp [Slice.length] at hol ⊢; omega)
      intro k h1 h2
      simp only [List.getElem_map]
      have := hpre k (by simp [Slice.length] at hge h2; omega)
      rw [getElem!_eq _ _ (by simpa using h1), getElem!_eq _ _ (by simpa using h2)]
      exact this
  · exact ⟨by simp, by simp [Slice.length] at hlen ⊢; omega, fun k hk => by simp at hk⟩

/-- The exact result of `validate_grid_dims_against_comm`, in Rust's check order. Every error
leaves `out_dims` unchanged. -/
def GridDimsPost (g : Slice Std.Usize) (gs : Std.Usize) (c : Std.I32) (out : Slice Std.I32)
    (res : core.result.Result Unit ArrayControlKernelError × Slice Std.I32) : Prop :=
  if g.length ≠ out.length then res = (.Err .LengthMismatch, out)
  else if c.val < 0 then res = (.Err .CountOverflow, out)
  else if (gs.val : ℤ) ≠ c.val then
    ∃ cs : Std.Usize, (cs.val : ℤ) = c.val ∧ res = (.Err (.CommunicatorSizeMismatch gs cs), out)
  else if ∃ j < g.length, 2147483647 < g.val[j]!.val then res = (.Err .CountOverflow, out)
  else res.1 = .Ok () ∧ res.2.val.map (·.val) = g.val.map (fun d => (d.val : ℤ))

theorem validate_grid_dims_against_comm_spec (g : Slice Std.Usize) (gs : Std.Usize)
    (c : Std.I32) (out : Slice Std.I32) :
    ∃ res, validate_grid_dims_against_comm g gs c out = ok res ∧ GridDimsPost g gs c out res := by
  apply wp_spec_to_exists
  unfold validate_grid_dims_against_comm GridDimsPost
  by_cases hl : g.length = out.length
  · have hl' : (Slice.len g != Slice.len out) = false := by
      simp only [bne_eq_false_iff_eq, UScalar.eq_equiv, Slice.len_val]; exact hl
    simp only [eq_false (not_not.mpr hl), ↓reduceIte]
    simp only [hl', Bool.false_eq_true, ↓reduceIte]
    by_cases hneg : c.val < 0
    · have : c < 0#i32 := by rw [IScalar.lt_equiv]; simpa using hneg
      simp only [eq_true hneg, ↓reduceIte]
      simp only [this, ↓reduceIte, WP.spec_ok]
    · have : ¬ c < 0#i32 := by rw [IScalar.lt_equiv]; simpa using hneg
      have hcast := hcast_i32_usize c (by omega)
      simp only [eq_false hneg, ↓reduceIte]
      simp only [this, ↓reduceIte, lift, bind_ok]
      by_cases hsz : (gs.val : ℤ) = c.val
      · have : (gs != IScalar.hcast .Usize c) = false := by
          simp only [bne_eq_false_iff_eq]; apply UScalar.eq_of_val_eq; omega
        simp only [eq_false (not_not.mpr hsz), ↓reduceIte]
        simp only [this, Bool.false_eq_true, ↓reduceIte]
        apply WP.spec_bind (check_grid_extents_i32_spec g)
        rintro r (⟨rfl, hsmall⟩ | ⟨rfl, hbig⟩)
        · have hnb : ¬ ∃ j < g.length, 2147483647 < g.val[j]!.val := by
            rintro ⟨j, hj, hb⟩; have := hsmall j hj; omega
          simp only [eq_false hnb, ↓reduceIte]
          simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
          apply WP.spec_bind (write_dims_loop_spec g out hl hsmall)
          intro out' hout
          simp only [WP.spec_ok]
          exact ⟨by trivial, hout⟩
        · simp only [eq_true hbig, ↓reduceIte]
          simp [core.result.Result.Insts.CoreOpsTry.branch,
            core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual]
      · have : (gs != IScalar.hcast .Usize c) = true := by
          simp only [bne_iff_ne, ne_eq]; intro h; apply hsz; rw [h, hcast]; omega
        simp only [eq_true hsz, ↓reduceIte]
        simp only [this, ↓reduceIte, WP.spec_ok]
        exact ⟨_, by omega, rfl⟩
  · have hl' : (Slice.len g != Slice.len out) = true := by
      simp only [bne_iff_ne, ne_eq, UScalar.eq_equiv, Slice.len_val]; exact hl
    simp only [eq_true hl, ↓reduceIte]
    simp only [hl', ↓reduceIte, WP.spec_ok]

theorem validate_grid_dims_against_comm_err_unchanged (g : Slice Std.Usize) (gs : Std.Usize)
    (c : Std.I32) (out : Slice Std.I32) (e : ArrayControlKernelError) (out' : Slice Std.I32)
    (h : validate_grid_dims_against_comm g gs c out = ok (.Err e, out')) : out' = out := by
  obtain ⟨res, hres, hpost⟩ := validate_grid_dims_against_comm_spec g gs c out
  rw [hres] at h
  obtain rfl := Result.ok_injective h
  unfold GridDimsPost at hpost
  split_ifs at hpost <;> first
    | (obtain ⟨_, _, hp⟩ := hpost; cases hp; rfl)
    | (cases hpost; rfl)
    | (obtain ⟨hp, _⟩ := hpost; cases hp)

/-! ## `validate_grid`: the composed `MpiTopology::validate_grid` pipeline -/

private lemma getElem!_mem_vals (g : Slice Std.Usize) (j : ℕ) (hj : j < g.length) :
    g.val[j]!.val ∈ vals g := by
  rw [← getElem!_eq _ _ hj]
  exact List.mem_map_of_mem (List.getElem_mem hj)

private lemma mem_vals (g : Slice Std.Usize) (d : ℕ) (hd : d ∈ vals g) :
    ∃ j < g.length, g.val[j]!.val = d := by
  obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hd
  obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.1 hx
  exact ⟨j, hj, by rw [← getElem!_eq _ _ hj]⟩

/-- With positive extents, every extent divides and so is at most the grid size. -/
theorem extent_le_of_prod (l : List ℕ) (hpos : ∀ d ∈ l, 0 < d) (d : ℕ) (hd : d ∈ l) :
    d ≤ l.prod :=
  Nat.le_of_dvd (List.prod_pos hpos) (List.dvd_prod hd)

/-- `validate_grid`'s kernel calls in order: `validate_grid_nonzero`, then
`LayoutKernel.checked_product` (its error in `Sum.inr`), then `validate_grid_dims_against_comm`
with that product. -/
def validateGrid (g : Slice Std.Usize) (c : Std.I32) (out : Slice Std.I32) :
    Result (core.result.Result Unit
      (ArrayControlKernelError ⊕ LayoutKernel.LayoutKernelError) × Slice Std.I32) := do
  let r ← validate_grid_nonzero g
  match r with
  | .Err e => ok (.Err (.inl e), out)
  | .Ok _ =>
    let p ← LayoutKernel.checked_product g
    match p with
    | .Err e => ok (.Err (.inr e), out)
    | .Ok gs =>
      let res ← validate_grid_dims_against_comm g gs c out
      match res.1 with
      | .Err e => ok (.Err (.inl e), res.2)
      | .Ok u => ok (.Ok u, res.2)

/-- The exact result of `validateGrid`: `ZeroExtent` at the first zero axis, then
`SizeOverflow`, then negative-size `CountOverflow`, then `CommunicatorSizeMismatch`, else `Ok`.
There is no fifth outcome: the extent-conversion `CountOverflow` cannot occur. -/
def GridPost (g : Slice Std.Usize) (c : Std.I32) (out : Slice Std.I32)
    (res : core.result.Result Unit
      (ArrayControlKernelError ⊕ LayoutKernel.LayoutKernelError) × Slice Std.I32) : Prop :=
  if ∃ j < g.length, g.val[j]!.val = 0 then
    ∃ a : Std.Usize, res = (.Err (.inl (.ZeroExtent a)), out) ∧ a.val < g.length ∧
      g.val[a.val]!.val = 0 ∧ ∀ j < a.val, g.val[j]!.val ≠ 0
  else if Usize.max < (vals g).prod then res = (.Err (.inr .SizeOverflow), out)
  else if c.val < 0 then res = (.Err (.inl .CountOverflow), out)
  else if ((vals g).prod : ℤ) ≠ c.val then
    ∃ gs cs : Std.Usize, gs.val = (vals g).prod ∧ (cs.val : ℤ) = c.val ∧
      res = (.Err (.inl (.CommunicatorSizeMismatch gs cs)), out)
  else res.1 = .Ok () ∧ res.2.val.map (·.val) = g.val.map (fun d => (d.val : ℤ)) ∧
    (∀ d ∈ vals g, 0 < d) ∧ ((vals g).prod : ℤ) = c.val

theorem validate_grid_refines_spec (g : Slice Std.Usize) (c : Std.I32) (out : Slice Std.I32)
    (hlen : g.length = out.length) :
    ∃ res, validateGrid g c out = ok res ∧ GridPost g c out res := by
  obtain ⟨r, hr, hpost⟩ := validate_grid_nonzero_spec g
  unfold validateGrid GridPost
  rw [hr, bind_ok]
  cases r with
  | Err e =>
    obtain ⟨a, rfl, ha, h0, hpre⟩ := hpost
    have hz : ∃ j < g.length, g.val[j]!.val = 0 := ⟨a.val, ha, h0⟩
    simp only [eq_true hz, ↓reduceIte]
    exact ⟨_, rfl, a, rfl, ha, h0, hpre⟩
  | Ok u =>
    have hz : ¬ ∃ j < g.length, g.val[j]!.val = 0 := by
      rintro ⟨j, hj, h0⟩; exact hpost j hj h0
    have hpos : ∀ d ∈ vals g, 0 < d := by
      intro d hd
      obtain ⟨j, hj, rfl⟩ := mem_vals g d hd
      exact Nat.pos_of_ne_zero (hpost j hj)
    simp only [eq_false hz, ↓reduceIte]
    obtain ⟨p, hp, hpp⟩ := checked_product_refines_spec g
    rw [hp, bind_ok]
    cases p with
    | Err e =>
      obtain ⟨hbig, rfl⟩ := hpp
      simp only [eq_true hbig, ↓reduceIte]
      exact ⟨_, rfl, rfl⟩
    | Ok gs =>
      obtain ⟨hsmall, hgs⟩ := hpp
      simp only [eq_false (not_lt.2 hsmall), ↓reduceIte]
      obtain ⟨res, hres, hgd⟩ := validate_grid_dims_against_comm_spec g gs c out
      rw [hres, bind_ok]
      unfold GridDimsPost at hgd
      simp only [eq_false (not_not.mpr hlen), ↓reduceIte] at hgd
      by_cases hneg : c.val < 0
      · simp only [eq_true hneg, ↓reduceIte] at hgd ⊢
        subst hgd
        exact ⟨_, rfl, rfl⟩
      · simp only [eq_false hneg, ↓reduceIte] at hgd ⊢
        by_cases hsz : ((vals g).prod : ℤ) = c.val
        · have hsz' : (gs.val : ℤ) = c.val := by rw [hgs]; exact hsz
          have hfit : ¬ ∃ j < g.length, 2147483647 < g.val[j]!.val := by
            rintro ⟨j, hj, hb⟩
            have hle := extent_le_of_prod _ hpos _ (getElem!_mem_vals g j hj)
            have hc : c.val ≤ 2147483647 := by scalar_tac
            omega
          simp only [eq_false (not_not.mpr hsz'), eq_false hfit, ↓reduceIte] at hgd
          simp only [eq_false (not_not.mpr hsz), ↓reduceIte]
          obtain ⟨⟨r1, o1⟩, rfl⟩ : ∃ x, res = x := ⟨_, rfl⟩
          obtain ⟨h1, h2⟩ := hgd
          dsimp only at h1 h2
          subst h1
          exact ⟨_, rfl, rfl, h2, hpos, hsz⟩
        · have hsz' : ¬ (gs.val : ℤ) = c.val := by rw [hgs]; exact hsz
          simp only [eq_true hsz', ↓reduceIte] at hgd
          simp only [eq_true hsz, ↓reduceIte]
          obtain ⟨cs, hcs, rfl⟩ := hgd
          exact ⟨_, rfl, gs, cs, hgs, hcs, rfl⟩

private lemma one_le_usize_max : [()].length ≤ Usize.max := by
  have := usize_max_ge; simp; omega

/-- The standalone kernel still rejects an extent above `i32::MAX` when `grid_size` is not the
grid product. -/
theorem grid_extent_overflow_witness :
    let out : Slice Std.I32 := Slice.from [0#i32] one_le_usize_max
    validate_grid_dims_against_comm (Slice.from [2147483648#usize] one_le_usize_max) 1#usize 1#i32
      out = ok (.Err .CountOverflow, out) := by
  intro out
  obtain ⟨res, hres, hpost⟩ := validate_grid_dims_against_comm_spec
    (Slice.from [2147483648#usize] one_le_usize_max) 1#usize 1#i32 out
  rw [hres]
  unfold GridDimsPost at hpost
  have hbig : ∃ j < (Slice.from [2147483648#usize] one_le_usize_max).length,
      2147483647 < (Slice.from [2147483648#usize] one_le_usize_max).val[j]!.val :=
    ⟨0, by simp, by simp⟩
  have hl : (Slice.from [2147483648#usize] one_le_usize_max).length = out.length := by simp [out]
  simp only [eq_false (not_not.mpr hl), eq_true hbig, ↓reduceIte] at hpost
  simp at hpost
  rw [hpost]

/-! ## `validate_rank_coords` -/

/-- Axis `j` passes both checks of `check_rank_coords_valid`. -/
abbrev CoordOk (g coords : Slice Std.Usize) (j : ℕ) : Prop :=
  coords.val[j]!.val < g.val[j]!.val ∧ coords.val[j]!.val ≤ 2147483647

/-- The error for a failing axis: `CoordinateOutOfBounds` before `CountOverflow`. -/
def coordError (g coords : Slice Std.Usize) (a : Std.Usize) : ArrayControlKernelError :=
  if g.val[a.val]!.val ≤ coords.val[a.val]!.val then
    .CoordinateOutOfBounds a coords.val[a.val]! g.val[a.val]!
  else .CountOverflow

private lemma check_rank_coords_valid_spec (g coords : Slice Std.Usize)
    (hlen : coords.length = g.length) :
    check_rank_coords_valid g coords ⦃ r =>
      match r with
      | .Ok _ => ∀ j < coords.length, CoordOk g coords j
      | .Err e => ∃ a : Std.Usize, a.val < coords.length ∧ (∀ j < a.val, CoordOk g coords j) ∧
          ¬ CoordOk g coords a.val ∧ e = coordError g coords a ⦄ := by
  unfold check_rank_coords_valid check_rank_coords_valid_loop
  apply loop.spec_decr_nat (measure := fun j : Std.Usize => coords.length - j.val)
    (inv := fun j : Std.Usize => j.val ≤ coords.length ∧ ∀ k < j.val, CoordOk g coords k)
  · rintro j ⟨hj, hpre⟩
    unfold check_rank_coords_valid_loop.body
    by_cases hlt : j < Slice.len coords
    · have hlt' : j.val < coords.length := by simpa using hlt
      have hlg' : j.val < g.length := by omega
      have hlg : j < Slice.len g := by simpa using hlg'
      simp only [hlt, hlg, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec coords j hlt')
      rintro x rfl
      apply WP.spec_bind (Slice.index_usize_spec g j hlg')
      rintro y rfl
      rw [getElem!_eq _ _ hlt', getElem!_eq _ _ hlg']
      by_cases hoob : g.val[j.val]!.val ≤ coords.val[j.val]!.val
      · have : coords.val[j.val]! ≥ g.val[j.val]! := by rw [ge_iff_le, UScalar.le_equiv]; exact hoob
        simp only [this, ↓reduceIte, WP.spec_ok]
        refine ⟨j, hlt', hpre, fun h => by omega, ?_⟩
        simp only [coordError, eq_true hoob, ↓reduceIte]
      · have : ¬ coords.val[j.val]! ≥ g.val[j.val]! := by
          rw [ge_iff_le, UScalar.le_equiv]; exact hoob
        simp only [this, ↓reduceIte, lift, bind_ok]
        by_cases hbig : 2147483647 < coords.val[j.val]!.val
        · have : coords.val[j.val]! > IScalar.hcast .Usize core.num.I32.MAX := by
            rw [gt_iff_lt, UScalar.lt_equiv, i32_max_usize]; exact hbig
          simp only [this, ↓reduceIte, WP.spec_ok]
          refine ⟨j, hlt', hpre, fun h => by omega, ?_⟩
          simp only [coordError, eq_false hoob, ↓reduceIte]
        · have : ¬ coords.val[j.val]! > IScalar.hcast .Usize core.num.I32.MAX := by
            rw [gt_iff_lt, UScalar.lt_equiv, i32_max_usize]; exact hbig
          simp only [this, ↓reduceIte]
          apply WP.spec_bind (Usize.add_spec (x := j) (y := 1#usize)
            (by have := slice_len_le coords; simp; omega))
          intro j1 hj1
          simp only [WP.spec_ok]
          have hj1' : j1.val = j.val + 1 := by simpa using hj1
          refine ⟨⟨by omega, fun k hk => ?_⟩, by omega⟩
          rcases Nat.lt_succ_iff_lt_or_eq.1 (hj1' ▸ hk) with hk | rfl
          · exact hpre k hk
          · exact ⟨by omega, by omega⟩
    · have hge : coords.length ≤ j.val := by simpa using hlt
      simp only [hlt, ↓reduceIte, WP.spec_ok]
      exact fun k hk => hpre k (by omega)
  · exact ⟨by simp, fun k hk => by simp at hk⟩

private lemma write_coords_loop_eq (s : Slice Std.Usize) (o : Slice Std.I32) (i : Std.Usize) :
    validate_rank_coords_loop s o i = validate_grid_dims_against_comm_loop s o i := rfl

/-- The exact result of `validate_rank_coords`. Every error leaves `out_mpi_coords` unchanged. -/
def RankCoordsPost (g coords : Slice Std.Usize) (out : Slice Std.I32)
    (res : core.result.Result Unit ArrayControlKernelError × Slice Std.I32) : Prop :=
  if coords.length ≠ g.length ∨ out.length ≠ coords.length then res = (.Err .LengthMismatch, out)
  else if ∀ j < coords.length, CoordOk g coords j then
    res.1 = .Ok () ∧ res.2.val.map (·.val) = coords.val.map (fun x => (x.val : ℤ))
  else ∃ a : Std.Usize, a.val < coords.length ∧ (∀ j < a.val, CoordOk g coords j) ∧
    ¬ CoordOk g coords a.val ∧ res = (.Err (coordError g coords a), out)

theorem validate_rank_coords_spec (g coords : Slice Std.Usize) (out : Slice Std.I32) :
    ∃ res, validate_rank_coords g coords out = ok res ∧ RankCoordsPost g coords out res := by
  apply wp_spec_to_exists
  unfold validate_rank_coords RankCoordsPost
  by_cases hl : coords.length ≠ g.length ∨ out.length ≠ coords.length
  · simp only [eq_true hl, ↓reduceIte]
    by_cases h1 : coords.length = g.length
    · have h2 : out.length ≠ coords.length := by tauto
      have e1 : (Slice.len coords != Slice.len g) = false := by
        simp only [bne_eq_false_iff_eq, UScalar.eq_equiv, Slice.len_val]; exact h1
      have e2 : (Slice.len out != Slice.len coords) = true := by
        simp only [bne_iff_ne, ne_eq, UScalar.eq_equiv, Slice.len_val]; exact h2
      simp only [e1, e2, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    · have e1 : (Slice.len coords != Slice.len g) = true := by
        simp only [bne_iff_ne, ne_eq, UScalar.eq_equiv, Slice.len_val]; exact h1
      simp only [e1, ↓reduceIte, WP.spec_ok]
  · have h1 : coords.length = g.length := by tauto
    have h2 : out.length = coords.length := by tauto
    have e1 : (Slice.len coords != Slice.len g) = false := by
      simp only [bne_eq_false_iff_eq, UScalar.eq_equiv, Slice.len_val]; exact h1
    have e2 : (Slice.len out != Slice.len coords) = false := by
      simp only [bne_eq_false_iff_eq, UScalar.eq_equiv, Slice.len_val]; exact h2
    simp only [eq_false hl, e1, e2, Bool.false_eq_true, ↓reduceIte]
    apply WP.spec_bind (check_rank_coords_valid_spec g coords h1)
    rintro r hr
    cases r with
    | Ok u =>
      simp only [eq_true hr, ↓reduceIte, core.result.Result.Insts.CoreOpsTry.branch, bind_ok,
        write_coords_loop_eq]
      apply WP.spec_bind (write_dims_loop_spec coords out h2.symm (fun j hj => (hr j hj).2))
      intro out' hout
      simp only [WP.spec_ok]
      exact ⟨by trivial, hout⟩
    | Err e =>
      obtain ⟨a, ha, hpre, hbad, rfl⟩ := hr
      have hnot : ¬ ∀ j < coords.length, CoordOk g coords j := fun h => hbad (h a.val ha)
      simp only [eq_false hnot, ↓reduceIte]
      simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
        core.convert.FromSame.from]
      simp only [bind_tc_ok]
      apply WP.spec_bind (Pₘ := fun r => r = core.result.Result.Err (coordError g coords a))
        ((WP.spec_ok _).2 rfl)
      rintro r1 rfl
      exact (WP.spec_ok _).2 ⟨a, ha, hpre, hbad, rfl⟩

/-- `validate_rank_coords`: exact result, unchanged output on every error, and on `Ok` every
written coordinate lies in its process-grid box `0 ≤ c < extent`. -/
theorem validate_rank_coords_refines_spec (g coords : Slice Std.Usize) (out : Slice Std.I32) :
    ∃ res, validate_rank_coords g coords out = ok res ∧ RankCoordsPost g coords out res ∧
      (∀ e, res.1 = .Err e → res.2 = out) ∧
      (res.1 = .Ok () → res.2.length = g.length ∧
        ∀ j < res.2.length, 0 ≤ res.2.val[j]!.val ∧ res.2.val[j]!.val < g.val[j]!.val) := by
  obtain ⟨res, hres, hpost⟩ := validate_rank_coords_spec g coords out
  refine ⟨res, hres, hpost, ?_, ?_⟩ <;> unfold RankCoordsPost at hpost
  · intro e he
    split_ifs at hpost with h1 h2
    · rw [hpost]
    · rw [hpost.1] at he; cases he
    · obtain ⟨a, -, -, -, rfl⟩ := hpost; rfl
  · intro hok
    split_ifs at hpost with h1 h2
    · rw [hpost] at hok; cases hok
    · have hl : res.2.length = coords.length := by
        have := congrArg List.length hpost.2; simpa using this
      refine ⟨by simp only [not_or, not_not] at h1; omega, fun j hj => ?_⟩
      have hj' : j < coords.length := by omega
      have hv : (res.2.val[j]'(by simpa using hj)).val = ((coords.val[j]'hj').val : ℤ) := by
        have := congrArg (fun l => l[j]?) hpost.2
        simpa [List.getElem?_map, List.getElem?_eq_getElem (by simpa using hj),
          List.getElem?_eq_getElem hj'] using this
      rw [← getElem!_eq _ _ (by simpa using hj), hv, getElem!_eq _ _ hj']
      exact ⟨by omega, by have := (h2 j hj').1; omega⟩
    · obtain ⟨a, -, -, -, rfl⟩ := hpost; cases hok

/-! ## `validate_subcomm_axis` -/

theorem validate_subcomm_axis_spec (axis dimensions : Std.Usize) :
    validate_subcomm_axis axis dimensions =
      ok (if dimensions.val ≤ axis.val then .Err (.AxisOutOfBounds axis dimensions) else .Ok ()) := by
  unfold validate_subcomm_axis
  by_cases h : dimensions.val ≤ axis.val
  · have : axis ≥ dimensions := by rw [ge_iff_le, UScalar.le_equiv]; exact h
    simp [this, h]
  · have : ¬ axis ≥ dimensions := by rw [ge_iff_le, UScalar.le_equiv]; exact h
    simp [this, h]

/-! ## `merge_nonfinite_flags` -/

abbrev Flags := Std.Array Std.U32 6#usize

private lemma flags_len (a : Flags) : a.val.length = 6 := by
  rw [Std.Array.property]; rfl

private lemma flags_ext (a b : Flags) (h : ∀ i < 6, a.val[i]!.val = b.val[i]!.val) : a = b := by
  apply Std.Array.ext
  apply List.ext_getElem (by rw [flags_len, flags_len])
  intro i h1 h2
  have hi : i < 6 := by rwa [flags_len] at h1
  apply UScalar.eq_of_val_eq
  rw [getElem!_eq _ _ h1, getElem!_eq _ _ h2]
  exact h i hi

private lemma merge_loop_spec (l r : Flags) :
    merge_nonfinite_flags_loop l r 0#usize ⦃ m =>
      ∀ i < 6, m.val[i]!.val = max l.val[i]!.val r.val[i]!.val ⦄ := by
  unfold merge_nonfinite_flags_loop
  apply loop.spec_decr_nat
    (measure := fun st : Flags × Std.Usize => 6 - st.2.val)
    (inv := fun st : Flags × Std.Usize => st.2.val ≤ 6 ∧
      (∀ i < st.2.val, st.1.val[i]!.val = max l.val[i]!.val r.val[i]!.val) ∧
      ∀ i, st.2.val ≤ i → st.1.val[i]! = l.val[i]!)
  · rintro ⟨m, k⟩ ⟨hk, hdone, hrest⟩
    dsimp only at hk hdone hrest
    unfold merge_nonfinite_flags_loop.body
    by_cases hlt : k < 6#usize
    · have hlt' : k.val < 6 := by simpa using hlt
      simp only [hlt, ↓reduceIte]
      have hkm : k.val < m.val.length := by rw [flags_len]; omega
      have hkr : k.val < r.val.length := by rw [flags_len]; omega
      apply WP.spec_bind (Array.index_usize_spec m k hkm)
      rintro x rfl
      apply WP.spec_bind (Array.index_usize_spec r k hkr)
      rintro y rfl
      rw [getElem!_eq _ _ hkm, getElem!_eq _ _ hkr, hrest k.val le_rfl]
      apply WP.spec_bind (Pₘ := fun z : Std.U32 => z.val = max l.val[k.val]!.val r.val[k.val]!.val)
      · by_cases hc : l.val[k.val]! ≥ r.val[k.val]!
        · have hc' : r.val[k.val]!.val ≤ l.val[k.val]!.val := hc
          simp only [hc, ↓reduceIte, WP.spec_ok]
          omega
        · have hc' : ¬ r.val[k.val]!.val ≤ l.val[k.val]!.val := hc
          simp only [hc, ↓reduceIte, WP.spec_ok]
          omega
      intro z hz
      apply WP.spec_bind (Array.update_spec m k z (by rw [Std.Array.length, flags_len]; omega))
      rintro m1 rfl
      apply WP.spec_bind (Usize.add_spec (x := k) (y := 1#usize)
        (by have := usize_max_ge; simp; omega))
      intro k1 hk1
      have hk1' : k1.val = k.val + 1 := by simpa using hk1
      simp only [WP.spec_ok]
      have hset : ∀ i, (m.set k z).val[i]! = if k.val = i then z else m.val[i]! := by
        intro i
        simp only [Array.set_val_eq]
        exact getElem!_set_eq _ _ _ _ hkm
      refine ⟨⟨by omega, fun i hi => ?_, fun i hi => ?_⟩, by omega⟩
      · rw [hset]
        rcases Nat.lt_succ_iff_lt_or_eq.1 (hk1' ▸ hi) with hi | rfl
        · simp only [show k.val ≠ i by omega, ↓reduceIte]; exact hdone i hi
        · simp only [↓reduceIte]; exact hz
      · rw [hset]
        simp only [show k.val ≠ i by omega, ↓reduceIte]; exact hrest i (by omega)
    · have hge : ¬ k.val < 6 := by simpa using hlt
      simp only [hlt, ↓reduceIte, WP.spec_ok]
      exact fun i hi => hdone i (by omega)
  · exact ⟨by simp, fun i hi => by simp at hi, fun i _ => rfl⟩

theorem merge_nonfinite_flags_spec (l r : Flags) :
    ∃ m, merge_nonfinite_flags l r = ok m ∧
      ∀ i < 6, m.val[i]!.val = max l.val[i]!.val r.val[i]!.val :=
  wp_spec_to_exists (merge_loop_spec l r)

/-- `[0; 6]`. -/
def zeroFlags : Flags := Std.Array.repeat 6#usize 0#u32

/-- A Rust flag word read as `Algorithm.ArrayOps.NonFiniteFlags`: set iff nonzero. -/
def toFlags (a : Flags) : PencilSpec.Algorithm.ArrayOps.NonFiniteFlags :=
  fun i => decide (a.val[i.val]!.val ≠ 0)

/-- `merge_nonfinite_flags` is a commutative, associative, idempotent merge with identity
`[0; 6]`, and on the nonzero reading it is the pairwise `or` of `NonFiniteFlags`, which is
`reduceFlags` over the two operands. -/
theorem merge_nonfinite_flags_monoid (a b c : Flags) :
    merge_nonfinite_flags a b = merge_nonfinite_flags b a ∧
    (∀ ab bc, merge_nonfinite_flags a b = ok ab → merge_nonfinite_flags b c = ok bc →
      merge_nonfinite_flags ab c = merge_nonfinite_flags a bc) ∧
    merge_nonfinite_flags a a = ok a ∧
    merge_nonfinite_flags zeroFlags a = ok a ∧ merge_nonfinite_flags a zeroFlags = ok a ∧
    ∃ m, merge_nonfinite_flags a b = ok m ∧
      toFlags m = (fun i => toFlags a i || toFlags b i) ∧
      toFlags m = PencilSpec.Algorithm.ArrayOps.reduceFlags (Finset.univ : Finset (Fin 2))
        ![toFlags a, toFlags b] := by
  have hz : ∀ i < 6, zeroFlags.val[i]!.val = 0 := by
    intro i hi
    simp only [zeroFlags, Std.Array.repeat_val]
    rw [List.getElem!_eq_getElem?_getD, List.getElem?_replicate]
    simp [hi]
  obtain ⟨ab, hab, hab'⟩ := merge_nonfinite_flags_spec a b
  obtain ⟨ba, hba, hba'⟩ := merge_nonfinite_flags_spec b a
  obtain ⟨bc, hbc, hbc'⟩ := merge_nonfinite_flags_spec b c
  obtain ⟨abc, habc, habc'⟩ := merge_nonfinite_flags_spec ab c
  obtain ⟨abc', habc2, habc2'⟩ := merge_nonfinite_flags_spec a bc
  obtain ⟨aa, haa, haa'⟩ := merge_nonfinite_flags_spec a a
  obtain ⟨za, hza, hza'⟩ := merge_nonfinite_flags_spec zeroFlags a
  obtain ⟨az, haz, haz'⟩ := merge_nonfinite_flags_spec a zeroFlags
  have hor : toFlags ab = fun i => toFlags a i || toFlags b i := by
    funext i
    have := hab' i.val i.isLt
    simp only [toFlags]
    rw [Bool.eq_iff_iff]
    simp only [Bool.or_eq_true, decide_eq_true_eq, this]
    omega
  refine ⟨?_, ?_, ?_, ?_, ?_, ab, hab, hor, ?_⟩
  · rw [hab, hba]; congr 1
    exact flags_ext _ _ fun i hi => by rw [hab' i hi, hba' i hi, max_comm]
  · intro ab1 bc1 h1 h2
    rw [hab] at h1; rw [hbc] at h2
    obtain rfl := Result.ok_injective h1
    obtain rfl := Result.ok_injective h2
    rw [habc, habc2]; congr 1
    exact flags_ext _ _ fun i hi => by
      rw [habc' i hi, habc2' i hi, hab' i hi, hbc' i hi, max_assoc]
  · rw [haa]; congr 1
    exact flags_ext _ _ fun i hi => by rw [haa' i hi, max_self]
  · rw [hza]; congr 1
    exact flags_ext _ _ fun i hi => by rw [hza' i hi, hz i hi]; simp
  · rw [haz]; congr 1
    exact flags_ext _ _ fun i hi => by rw [haz' i hi, hz i hi]; simp
  · rw [hor]
    funext i
    rw [Bool.eq_iff_iff]
    simp [PencilSpec.Algorithm.ArrayOps.reduceFlags, Fin.exists_fin_two]

/-! ## `resolve_sum_nonfinite` -/

open PencilSpec.Algorithm.FloatCollectives in
/-- What `sum_component_f32`/`_f64` return for each outcome. -/
def applyOutcome : SumNonFiniteOutcome → FloatSumVal → FloatSumVal
  | .UseReduced, reduced => reduced
  | .PosInf, _ => .posInf
  | .NegInf, _ => .negInf
  | .Nan, _ => .nan

open PencilSpec.Algorithm.FloatCollectives in
/-- `resolve_sum_nonfinite` followed by the IEEE value construction is
`sumComponentResolve` on the nonzero reading of the three flags, for every reduced value. -/
theorem resolve_sum_nonfinite_refines_floatCollectives (nan positive negative : Std.U32) :
    ∃ o, resolve_sum_nonfinite nan positive negative = ok o ∧ ∀ reduced,
      applyOutcome o reduced = sumComponentResolve reduced (decide (nan.val ≠ 0))
        (decide (positive.val ≠ 0)) (decide (negative.val ≠ 0)) := by
  unfold resolve_sum_nonfinite
  have e : ∀ x : Std.U32, (x != 0#u32) = decide (x.val ≠ 0) := by
    intro x
    by_cases h : x.val = 0
    · have : x = 0#u32 := UScalar.eq_of_val_eq (by simpa using h)
      simp [this]
    · have : x ≠ 0#u32 := fun e => h (by simp [e])
      simp [this, h]
  simp only [e]
  cases decide (nan.val ≠ 0) <;> cases decide (positive.val ≠ 0) <;>
    cases decide (negative.val ≠ 0) <;>
    simp [applyOutcome, sumComponentResolve]

end PencilSpec.Impl.ArrayControlKernelRefinement
