import Aeneas
import PencilSpec.Spec.Array.ArrayConstruction
import PencilSpec.Algorithm.Array.ArrayOps.Norms
import PencilSpec.Algorithm.Array.FloatCollectives
import PencilSpec.Algorithm.Array.Construction
import PencilSpec.Impl.ArrayControlKernel
import PencilSpec.Impl.Array.Layout.Arithmetic
import PencilSpec.Impl.RefinementCommon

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
  `[0; 6]`, refining the pairwise `or` and `reduceFlags` of `Algorithm.Array.ArrayOps.Norms.NonFiniteFlags`.
- `resolve_sum_nonfinite_refines_floatCollectives`: exactly
  `Algorithm.Array.FloatCollectives.sumComponentResolve`.
-/

namespace PencilSpec.Impl.Array.ArrayControlKernelRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Impl.ArrayControlKernel
open PencilSpec.Impl.Array.Layout.Arithmetic (checked_product_refines_spec)
open PencilSpec.Impl.RefinementCommon

/-! ## `validate_grid_nonzero` -/

/-- `Ok` when every extent is positive, else `ZeroExtent` at the first zero axis. -/
def NonzeroPost (g : Slice Std.Usize) : core.result.Result Unit ArrayControlKernelError → Prop
  | .Ok _ => ∀ j < g.length, g.val[j]!.val ≠ 0
  | .Err e => ∃ a : Std.Usize, e = .ZeroExtent a ∧ a.val < g.length ∧ g.val[a.val]!.val = 0 ∧
      ∀ j < a.val, g.val[j]!.val ≠ 0

theorem validate_grid_nonzero_spec (g : Slice Std.Usize) :
    ∃ r, validate_grid_nonzero g = ok r ∧ NonzeroPost g r := by
  apply wp_spec_to_exists
  wp_slice_loop validate_grid_nonzero validate_grid_nonzero_loop
    body validate_grid_nonzero_loop.body
    measure (fun j : Std.Usize => g.length - j.val)
    inv (fun j : Std.Usize => j.val ≤ g.length ∧ ∀ k < j.val, g.val[k]!.val ≠ 0)
    as j ⟨hj, hpre⟩ if hlt' | hge
  · wp_idx g j as x rfl
    rw [getElem_eq_getElem! _ _ hlt']
    by_cases hz : g.val[j.val]! = 0#usize
    · simp only [hz, ↓reduceIte]; wp_ok ⟨j, rfl, hlt', by simp [hz], hpre⟩
    · simp only [hz, ↓reduceIte]
      have hz' : g.val[j.val]!.val ≠ 0 := by rwa [ne_eq, ← usize_eq_zero_iff]
      have := slice_len_le_max g
      wp_add_one j as j1 hj1'
      wp_ok; refine ⟨⟨by omega, fun k hk => ?_⟩, by omega⟩
      rcases Nat.lt_succ_iff_lt_or_eq.1 (hj1' ▸ hk) with hk | rfl
      · exact hpre k hk
      · exact hz'
  · wp_ok (fun k hk => hpre k (by omega))

/-! ## `validate_grid_dims_against_comm` -/

private lemma check_grid_extents_i32_spec (g : Slice Std.Usize) :
    check_grid_extents_i32 g ⦃ r =>
      (r = .Ok () ∧ ∀ j < g.length, g.val[j]!.val ≤ 2147483647) ∨
      (r = .Err .CountOverflow ∧ ∃ j < g.length, 2147483647 < g.val[j]!.val) ⦄ := by
  wp_slice_loop check_grid_extents_i32 check_grid_extents_i32_loop
    body check_grid_extents_i32_loop.body
    measure (fun j : Std.Usize => g.length - j.val)
    inv (fun j : Std.Usize => j.val ≤ g.length ∧ ∀ k < j.val, g.val[k]!.val ≤ 2147483647)
    as j ⟨hj, hpre⟩ if hlt' | hge
  · wp_idx g j as x rfl
    rw [getElem_eq_getElem! _ _ hlt']
    simp only [lift, bind_ok]
    by_cases hbig : 2147483647 < g.val[j.val]!.val
    · have : g.val[j.val]! > IScalar.hcast .Usize core.num.I32.MAX := by
        rw [gt_iff_lt, UScalar.lt_equiv, i32_max_usize]; exact hbig
      simp only [this, ↓reduceIte]; wp_ok (Or.inr ⟨rfl, j.val, hlt', hbig⟩)
    · have : ¬ g.val[j.val]! > IScalar.hcast .Usize core.num.I32.MAX := by
        rw [gt_iff_lt, UScalar.lt_equiv, i32_max_usize]; exact hbig
      simp only [this, ↓reduceIte]
      have := slice_len_le_max g
      wp_add_one j as j1 hj1'
      wp_ok; refine ⟨⟨by omega, fun k hk => ?_⟩, by omega⟩
      rcases Nat.lt_succ_iff_lt_or_eq.1 (hj1' ▸ hk) with hk | rfl
      · exact hpre k hk
      · omega
  · wp_ok (Or.inl ⟨rfl, fun k hk => hpre k (by omega)⟩)

private lemma write_dims_loop_spec (g : Slice Std.Usize) (out : Slice Std.I32)
    (hlen : g.length = out.length) (hsmall : ∀ j < g.length, g.val[j]!.val ≤ 2147483647) :
    validate_grid_dims_against_comm_loop g out 0#usize ⦃ out' =>
      out'.val.map (·.val) = g.val.map (fun d => (d.val : ℤ)) ⦄ := by
  wp_slice_loop' validate_grid_dims_against_comm_loop body validate_grid_dims_against_comm_loop.body
    measure (fun st : Slice Std.I32 × Std.Usize => g.length - st.2.val)
    inv (fun st : Slice Std.I32 × Std.Usize => st.2.val ≤ g.length ∧
      st.1.length = g.length ∧ ∀ k < st.2.val, (st.1.val[k]!.val : ℤ) = g.val[k]!.val)
    as ⟨o, j⟩ ⟨hj, hol, hpre⟩ if hlt' | hge
  · wp_idx g j as x rfl
    simp only [lift, bind_ok]
    wp_upd o j _ as o1 rfl
    have := slice_len_le_max g
    wp_add_one j as j1 hj1'
    wp_ok
    have hcast := hcast_usize_i32 (g.val[j.val]) (by rw [getElem_eq_getElem! _ _ hlt']; exact hsmall _ hlt')
    have hjo : j.val < o.val.length := by simp only [Slice.length] at hol hlt'; omega
    refine ⟨⟨by omega, by simp [Slice.length] at hol ⊢; omega, fun k hk => ?_⟩, by omega⟩
    simp only [Slice.set_val_eq, getElem!_set_eq _ _ _ _ hjo]
    rcases Nat.lt_succ_iff_lt_or_eq.1 (hj1' ▸ hk) with hk | rfl
    · simp only [show j.val ≠ k by omega, ↓reduceIte]; exact hpre k hk
    · simp only [↓reduceIte]; rw [hcast, getElem_eq_getElem! _ _ hlt']
  · wp_ok
    refine List.ext_getElem (by simp [Slice.length] at hol ⊢; omega) fun k h1 h2 => ?_
    simp only [List.getElem_map]
    rw [getElem_eq_getElem! _ _ (by simpa using h1), getElem_eq_getElem! _ _ (by simpa using h2)]
    exact hpre k (by simp [Slice.length] at hge h2; omega)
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
  · simp only [eq_false (not_not.mpr hl), slice_len_eq_false hl, Bool.false_eq_true, ↓reduceIte]
    by_cases hneg : c.val < 0
    · have : c < 0#i32 := by rw [IScalar.lt_equiv]; simpa using hneg
      simp only [eq_true hneg, this, ↓reduceIte, WP.spec_ok]
    · have : ¬ c < 0#i32 := by rw [IScalar.lt_equiv]; simpa using hneg
      have hcast := hcast_i32_usize c (by omega)
      simp only [eq_false hneg, this, ↓reduceIte, lift, bind_ok]
      by_cases hsz : (gs.val : ℤ) = c.val
      · simp only [eq_false (not_not.mpr hsz), usize_bne_false (x := gs) (y := IScalar.hcast .Usize c) (by omega),
          Bool.false_eq_true, ↓reduceIte]
        wp_bind (check_grid_extents_i32_spec g) as r (⟨rfl, hsmall⟩ | ⟨rfl, hbig⟩)
        · have hnb : ¬ ∃ j < g.length, 2147483647 < g.val[j]!.val := fun ⟨j, hj, hb⟩ => by
            have := hsmall j hj; omega
          simp only [eq_false hnb, ↓reduceIte, core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
          wp_bind (write_dims_loop_spec g out hl hsmall) => out' hout
          wp_ok ⟨rfl, hout⟩
        · simp only [eq_true hbig, ↓reduceIte]
          simp [core.result.Result.Insts.CoreOpsTry.branch,
            core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual]
      · simp only [eq_true hsz, usize_bne_true (x := gs) (y := IScalar.hcast .Usize c) (by omega),
          ↓reduceIte, WP.spec_ok]
        exact ⟨_, by omega, rfl⟩
  · simp only [eq_true hl, slice_len_ne_true hl, ↓reduceIte, WP.spec_ok]

theorem validate_grid_dims_against_comm_err_unchanged (g : Slice Std.Usize) (gs : Std.Usize)
    (c : Std.I32) (out : Slice Std.I32) (e : ArrayControlKernelError) (out' : Slice Std.I32)
    (h : validate_grid_dims_against_comm g gs c out = ok (.Err e, out')) : out' = out := by
  obtain ⟨res, hres, hpost⟩ := validate_grid_dims_against_comm_spec g gs c out
  obtain rfl := Result.ok_injective (hres.symm.trans h)
  unfold GridDimsPost at hpost
  split_ifs at hpost <;> first
    | (obtain ⟨_, _, hp⟩ := hpost; cases hp; rfl)
    | (cases hpost; rfl)
    | cases hpost.1

/-! ## `validate_grid`: the composed `MpiTopology::validate_grid` pipeline -/

private lemma getElem!_mem_vals (g : Slice Std.Usize) (j : ℕ) (hj : j < g.length) :
    g.val[j]!.val ∈ vals g := by
  rw [← getElem_eq_getElem! _ _ hj]; exact List.mem_map_of_mem (List.getElem_mem hj)

private lemma mem_vals (g : Slice Std.Usize) (d : ℕ) (hd : d ∈ vals g) :
    ∃ j < g.length, g.val[j]!.val = d := by
  obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hd
  obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.1 hx
  exact ⟨j, hj, by rw [← getElem_eq_getElem! _ _ hj]⟩

private lemma vals_get! (s : Slice Std.Usize) (i : ℕ) (hi : i < s.length) :
    (vals s)[i]! = s.val[i]!.val := by
  rw [vals, slice_map_get! s _ i hi, getElem_eq_getElem! _ _ hi]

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

def gridErrorToTopologyLocal
    (error : ArrayControlKernelError ⊕ LayoutKernel.LayoutKernelError) :
    Option PencilSpec.Spec.Array.ArrayConstruction.TopologyLocalError :=
  match error with
  | .inl (.ZeroExtent axis) => some (.zeroExtent axis.val)
  | .inl .CountOverflow => some .countOverflow
  | .inl (.CommunicatorSizeMismatch gridSize communicatorSize) =>
      some (.communicatorSizeMismatch gridSize.val communicatorSize.val)
  | .inr .SizeOverflow => some .sizeOverflow
  | _ => none

private theorem firstZeroAxis_none_of_no_zero (dimensions : List ℕ)
    (hzero : 0 ∉ dimensions) :
    PencilSpec.Spec.Array.ArrayConstruction.firstZeroAxis dimensions = none := by
  induction dimensions with
  | nil => rfl
  | cons extent rest ih =>
    cases extent with
    | zero => simp at hzero
    | succ n => simp [PencilSpec.Spec.Array.ArrayConstruction.firstZeroAxis, ih (by simpa using hzero)]

private theorem firstZeroAxis_eq_some_of_first_zero (dimensions : List ℕ) (axis : ℕ)
    (haxis : axis < dimensions.length) (hzero : dimensions[axis]! = 0)
    (hbefore : ∀ j, j < axis → dimensions[j]! ≠ 0) :
    PencilSpec.Spec.Array.ArrayConstruction.firstZeroAxis dimensions = some axis := by
  induction axis generalizing dimensions with
  | zero =>
    cases dimensions with
    | nil => simp at haxis
    | cons extent rest =>
      obtain rfl : extent = 0 := by simpa using hzero
      simp [PencilSpec.Spec.Array.ArrayConstruction.firstZeroAxis]
  | succ axis ih =>
    cases dimensions with
    | nil => simp at haxis
    | cons extent rest =>
      cases extent with
      | zero => exact absurd rfl (hbefore 0 (by omega))
      | succ _ =>
        simp [PencilSpec.Spec.Array.ArrayConstruction.firstZeroAxis,
          ih rest (by simpa using haxis) (by simpa using hzero)
            (fun j hj => by simpa using hbefore (j + 1) (by omega))]

theorem validate_grid_refines_array_construction (g : Slice Std.Usize)
    (c : Std.I32) (out : Slice Std.I32)
    (result : core.result.Result Unit
      (ArrayControlKernelError ⊕ LayoutKernel.LayoutKernelError) × Slice Std.I32)
    (hpost : GridPost g c out result) :
    PencilSpec.Spec.Array.ArrayConstruction.validateGridLocal Usize.max 2147483647
      (vals g) c.val =
        match result.1 with
        | .Ok _ => none
        | .Err error => gridErrorToTopologyLocal error := by
  unfold GridPost at hpost
  have hfzn (hz : ¬ ∃ j < g.length, g.val[j]!.val = 0) :
      PencilSpec.Spec.Array.ArrayConstruction.firstZeroAxis (vals g) = none :=
    firstZeroAxis_none_of_no_zero _ fun hmem => let ⟨j, hj, hv⟩ := mem_vals g 0 hmem; hz ⟨j, hj, hv⟩
  split_ifs at hpost with hzero hsize hnegative hmismatch
  · obtain ⟨axis, hresult, haxis, hzeroAt, hbefore⟩ := hpost
    have hfirstZero := firstZeroAxis_eq_some_of_first_zero (vals g) axis.val
      (by simpa [vals_length] using haxis) (by rwa [vals_get! g _ haxis])
      (fun j hj => by rw [vals_get! g j (by omega)]; exact hbefore j hj)
    simp [PencilSpec.Spec.Array.ArrayConstruction.validateGridLocal, hfirstZero, hresult, gridErrorToTopologyLocal]
  · simp [PencilSpec.Spec.Array.ArrayConstruction.validateGridLocal, hfzn hzero, hsize, hpost, gridErrorToTopologyLocal]
  · simp [PencilSpec.Spec.Array.ArrayConstruction.validateGridLocal, hfzn hzero, hsize, hnegative, hpost, gridErrorToTopologyLocal]
  · obtain ⟨gridSize, commSize, hgridSize, hcommSize, hresult⟩ := hpost
    have hnot : (vals g).prod ≠ commSize.val := fun heq =>
      hmismatch (by rw [← hcommSize]; exact_mod_cast heq)
    simp [PencilSpec.Spec.Array.ArrayConstruction.validateGridLocal, hfzn hzero, hsize, hnegative,
      hnot, hgridSize, show c.val.toNat = commSize.val by omega, hresult, gridErrorToTopologyLocal]
  · obtain ⟨hok, -, hpositive, hproduct⟩ := hpost
    rw [PencilSpec.Spec.Array.ArrayConstruction.validateGridLocal_extent_overflow_unreachable
      Usize.max 2147483647 (vals g) c.val
      (fun _ haxis => hpositive _ (List.getElem_mem (by simpa [vals_length] using haxis)))
      (Nat.le_of_not_gt hsize) (by omega) (by omega) (by scalar_tac)]
    simp [hok]

private lemma one_le_usize_max : [()].length ≤ Usize.max := usize_max_pos

/-- The standalone kernel still rejects an extent above `i32::MAX` when `grid_size` is not the
grid product. -/
theorem grid_extent_overflow_witness :
    let out : Slice Std.I32 := Slice.from [0#i32] one_le_usize_max
    validate_grid_dims_against_comm (Slice.from [2147483648#usize] one_le_usize_max) 1#usize 1#i32
      out = ok (.Err .CountOverflow, out) := by
  intro out
  obtain ⟨res, hres, hpost⟩ := validate_grid_dims_against_comm_spec
    (Slice.from [2147483648#usize] one_le_usize_max) 1#usize 1#i32 out
  unfold GridDimsPost at hpost
  have hbig : ∃ j < (Slice.from [2147483648#usize] one_le_usize_max).length,
      2147483647 < (Slice.from [2147483648#usize] one_le_usize_max).val[j]!.val := ⟨0, by simp, by simp⟩
  have hl : (Slice.from [2147483648#usize] one_le_usize_max).length = out.length := by simp [out]
  simp only [eq_false (not_not.mpr hl), eq_true hbig, ↓reduceIte] at hpost
  simp at hpost; rw [hres, hpost]

/-! ## `validate_rank_coords` -/

/-- Axis `j` passes both checks of `check_rank_coords_valid`. -/
abbrev CoordOk (g coords : Slice Std.Usize) (j : ℕ) : Prop :=
  coords.val[j]!.val < g.val[j]!.val ∧ coords.val[j]!.val ≤ 2147483647

/-- The error for a failing axis: `CoordinateOutOfBounds` before `CountOverflow`. -/
def coordError (g coords : Slice Std.Usize) (a : Std.Usize) : ArrayControlKernelError :=
  if g.val[a.val]!.val ≤ coords.val[a.val]!.val then
    .CoordinateOutOfBounds a coords.val[a.val]! g.val[a.val]!
  else .CountOverflow

def rankCoordsErrorToTopologyQuery (error : ArrayControlKernelError) :
    Option PencilSpec.Spec.Array.ArrayConstruction.TopologyQueryError :=
  match error with
  | .LengthMismatch => some .lengthMismatch
  | .CoordinateOutOfBounds axis coordinate extent =>
      some (.coordinateOutOfBounds axis.val coordinate.val extent.val)
  | .CountOverflow => some .countOverflow
  | _ => none

private theorem validateRankCoordsAux_error_at (countMax axis : ℕ) (grid coordinates : List ℕ)
    (bad : ℕ) (hlen : grid.length = coordinates.length) (hbadIndex : bad < grid.length)
    (hpre : ∀ j, j < bad → coordinates[j]! < grid[j]! ∧ coordinates[j]! ≤ countMax)
    (hbad : ¬ (coordinates[bad]! < grid[bad]! ∧ coordinates[bad]! ≤ countMax)) :
    PencilSpec.Spec.Array.ArrayConstruction.validateRankCoordsAux countMax axis grid coordinates =
      some (if grid[bad]! ≤ coordinates[bad]! then
        .coordinateOutOfBounds (axis + bad) coordinates[bad]! grid[bad]!
      else .countOverflow) := by
  induction bad generalizing axis grid coordinates with
  | zero =>
    cases grid with
    | nil => simp at hbadIndex
    | cons extent gridRest =>
      cases coordinates with
      | nil => simp at hlen
      | cons coordinate coordinateRest =>
        by_cases hbound : extent ≤ coordinate
        · simp [PencilSpec.Spec.Array.ArrayConstruction.validateRankCoordsAux, hbound]
        · have hover : countMax < coordinate := by simpa [Nat.lt_of_not_ge hbound] using hbad
          simp [PencilSpec.Spec.Array.ArrayConstruction.validateRankCoordsAux, hbound, hover]
  | succ bad ih =>
    cases grid with
    | nil => simp at hbadIndex
    | cons extent gridRest =>
      cases coordinates with
      | nil => simp at hlen
      | cons coordinate coordinateRest =>
        have hhead : coordinate < extent ∧ coordinate ≤ countMax := by simpa using hpre 0 (by omega)
        have hrec := ih (axis + 1) gridRest coordinateRest (by simpa using hlen)
          (by simpa using hbadIndex)
          (fun j hj => by simpa [List.getElem!_cons_succ] using hpre (j + 1) (by omega))
          (by simpa [List.getElem!_cons_succ] using hbad)
        rw [show axis + 1 + bad = axis + (bad + 1) by omega] at hrec
        simp only [PencilSpec.Spec.Array.ArrayConstruction.validateRankCoordsAux,
          ite_eq_right (Nat.not_le_of_gt hhead.1), ite_eq_right (show ¬ countMax < coordinate by omega)]
        simpa only [List.getElem!_cons_succ] using hrec

private lemma check_rank_coords_valid_spec (g coords : Slice Std.Usize)
    (hlen : coords.length = g.length) :
    check_rank_coords_valid g coords ⦃ r =>
      match r with
      | .Ok _ => ∀ j < coords.length, CoordOk g coords j
      | .Err e => ∃ a : Std.Usize, a.val < coords.length ∧ (∀ j < a.val, CoordOk g coords j) ∧
          ¬ CoordOk g coords a.val ∧ e = coordError g coords a ⦄ := by
  wp_slice_loop check_rank_coords_valid check_rank_coords_valid_loop
    body check_rank_coords_valid_loop.body
    measure (fun j : Std.Usize => coords.length - j.val)
    inv (fun j : Std.Usize => j.val ≤ coords.length ∧ ∀ k < j.val, CoordOk g coords k)
    as j ⟨hj, hpre⟩ if hlt' | hge
  · have hlg' : j.val < g.length := by omega
    have hlg : j < Slice.len g := by simpa using hlg'
    simp only [hlg, ↓reduceIte]
    wp_idx coords j as x rfl
    wp_idx g j as y rfl
    rw [getElem_eq_getElem! _ _ hlt', getElem_eq_getElem! _ _ hlg']
    by_cases hoob : g.val[j.val]!.val ≤ coords.val[j.val]!.val
    · have : coords.val[j.val]! ≥ g.val[j.val]! := by rw [ge_iff_le, UScalar.le_equiv]; exact hoob
      simp only [this, ↓reduceIte]
      wp_ok ⟨j, hlt', hpre, fun h => by omega, by simp only [coordError, eq_true hoob, ↓reduceIte]⟩
    · have : ¬ coords.val[j.val]! ≥ g.val[j.val]! := by rw [ge_iff_le, UScalar.le_equiv]; exact hoob
      simp only [this, ↓reduceIte, lift, bind_ok]
      by_cases hbig : 2147483647 < coords.val[j.val]!.val
      · have : coords.val[j.val]! > IScalar.hcast .Usize core.num.I32.MAX := by
          rw [gt_iff_lt, UScalar.lt_equiv, i32_max_usize]; exact hbig
        simp only [this, ↓reduceIte]
        wp_ok ⟨j, hlt', hpre, fun h => by omega, by simp only [coordError, eq_false hoob, ↓reduceIte]⟩
      · have : ¬ coords.val[j.val]! > IScalar.hcast .Usize core.num.I32.MAX := by
          rw [gt_iff_lt, UScalar.lt_equiv, i32_max_usize]; exact hbig
        simp only [this, ↓reduceIte]
        have := slice_len_le_max coords
        wp_add_one j as j1 hj1'
        wp_ok; refine ⟨⟨by omega, fun k hk => ?_⟩, by omega⟩
        rcases Nat.lt_succ_iff_lt_or_eq.1 (hj1' ▸ hk) with hk | rfl
        · exact hpre k hk
        · exact ⟨by omega, by omega⟩
  · wp_ok (fun k hk => hpre k (by omega))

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
    · simp only [slice_len_eq_false h1, slice_len_ne_true (show out.length ≠ coords.length by tauto),
        Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    · simp only [slice_len_ne_true h1, ↓reduceIte, WP.spec_ok]
  · have h1 : coords.length = g.length := by tauto
    have h2 : out.length = coords.length := by tauto
    simp only [eq_false hl, slice_len_eq_false h1, slice_len_eq_false h2, Bool.false_eq_true, ↓reduceIte]
    wp_bind (check_rank_coords_valid_spec g coords h1) as (u | e) hr
    · simp only [eq_true hr, ↓reduceIte, core.result.Result.Insts.CoreOpsTry.branch, bind_ok,
        write_coords_loop_eq]
      wp_bind (write_dims_loop_spec coords out h2.symm (fun j hj => (hr j hj).2)) => out' hout
      wp_ok ⟨rfl, hout⟩
    · obtain ⟨a, ha, hpre, hbad, rfl⟩ := hr
      have hnot : ¬ ∀ j < coords.length, CoordOk g coords j := fun h => hbad (h a.val ha)
      simp only [eq_false hnot, ↓reduceIte, core.result.Result.Insts.CoreOpsTry.branch, bind_ok,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
        core.convert.FromSame.from]; simp only [bind_tc_ok]
      apply WP.spec_bind (Pₘ := fun r => r = core.result.Result.Err (coordError g coords a))
        ((WP.spec_ok _).2 rfl)
      rintro r1 rfl; exact (WP.spec_ok _).2 ⟨a, ha, hpre, hbad, rfl⟩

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
      rw [← getElem_eq_getElem! _ _ (by simpa using hj), hv, getElem_eq_getElem! _ _ hj']
      exact ⟨by omega, by have := (h2 j hj').1; omega⟩
    · obtain ⟨a, -, -, -, rfl⟩ := hpost; cases hok

theorem validate_rank_coords_refines_array_construction
    (g coords : Slice Std.Usize) (out : Slice Std.I32) :
    ∀ result, validate_rank_coords g coords out = ok result →
      PencilSpec.Spec.Array.ArrayConstruction.validateRankCoordsWithOutputLength 2147483647
        (vals g) (vals coords) out.length =
          (match result.1 with
          | .Ok _ => none
          | .Err error => rankCoordsErrorToTopologyQuery error) := by
  intro result hrun
  obtain ⟨actual, hactual, hpost⟩ := validate_rank_coords_spec g coords out
  obtain rfl := Result.ok_injective (hactual.symm.trans hrun)
  unfold RankCoordsPost at hpost
  by_cases hbadLength : coords.length ≠ g.length ∨ out.length ≠ coords.length
  · simp only [eq_true hbadLength, ↓reduceIte] at hpost; rw [hpost]
    have hguard : ¬ ((vals g).length = (vals coords).length ∧ out.length = (vals coords).length) := by
      rcases hbadLength with h | h <;> simp only [vals_length] <;> tauto
    change PencilSpec.Spec.Array.ArrayConstruction.validateRankCoordsWithOutputLength 2147483647
      (vals g) (vals coords) out.length = some .lengthMismatch
    unfold PencilSpec.Spec.Array.ArrayConstruction.validateRankCoordsWithOutputLength
    exact ite_eq_right hguard
  · simp only [eq_false hbadLength, ↓reduceIte] at hpost
    have hCoordsG : coords.length = g.length := by tauto
    have hOut : out.length = coords.length := by tauto
    have hGridLen : (vals coords).length = (vals g).length := by simp [vals_length, hCoordsG]
    have hOutLen : out.length = (vals coords).length := by simpa [vals_length] using hOut
    rw [PencilSpec.Spec.Array.ArrayConstruction.validateRankCoordsWithOutputLength_eq_validateRankCoords
      2147483647 (vals g) (vals coords) out.length hGridLen hOutLen]
    split_ifs at hpost with hall
    · rw [hpost.1]
      refine PencilSpec.Spec.Array.ArrayConstruction.validateRankCoords_none_of_bounds
        2147483647 (vals g) (vals coords) hGridLen fun i hi => ?_
      have hiG : i < g.length := by simpa [vals_length] using hi
      have hiC : i < coords.length := hCoordsG ▸ hiG
      rw [getElem_eq_getElem! (vals coords) i, getElem_eq_getElem! (vals g) i,
        vals_get! coords i hiC, vals_get! g i hiG]
      exact hall i hiC
    · obtain ⟨axis, haxis, hpre, hbad, hresult⟩ := hpost
      have haxisG : axis.val < g.length := hCoordsG ▸ haxis
      have haux := validateRankCoordsAux_error_at 2147483647 0 (vals g) (vals coords) axis.val
        hGridLen.symm (by simpa [vals_length] using haxisG)
        (fun j hj => by rw [vals_get! coords j (by omega), vals_get! g j (by omega)]; exact hpre j hj)
        (by rw [vals_get! coords _ haxis, vals_get! g _ haxisG]; exact hbad)
      rw [hresult]
      have herr : rankCoordsErrorToTopologyQuery (coordError g coords axis) =
          some (if (vals g)[axis.val]! ≤ (vals coords)[axis.val]! then
            .coordinateOutOfBounds axis.val (vals coords)[axis.val]! (vals g)[axis.val]!
          else .countOverflow) := by
        rw [vals_get! g _ haxisG, vals_get! coords _ haxis]
        unfold rankCoordsErrorToTopologyQuery coordError; split_ifs <;> rfl
      simpa [PencilSpec.Spec.Array.ArrayConstruction.validateRankCoords, hGridLen, herr] using haux

theorem validate_rank_coords_spec_refines_array_construction
    (g coords : Slice Std.Usize) (out : Slice Std.I32)
    (result : core.result.Result Unit ArrayControlKernelError × Slice Std.I32)
    (hCoordsG : coords.length = g.length) (hOut : out.length = coords.length)
    (hrun : validate_rank_coords g coords out = ok result) :
    PencilSpec.Spec.Array.ArrayConstruction.validateRankCoords 2147483647
      (vals g) (vals coords) (by simp [vals_length, hCoordsG]) =
        match result.1 with
        | .Ok _ => none
        | .Err error => rankCoordsErrorToTopologyQuery error := by
  rw [← PencilSpec.Spec.Array.ArrayConstruction.validateRankCoordsWithOutputLength_eq_validateRankCoords
    2147483647 (vals g) (vals coords) out.length (by simp [vals_length, hCoordsG])
    (by simpa [vals_length] using hOut)]
  exact validate_rank_coords_refines_array_construction g coords out result hrun

theorem rank_coords_output_length_counterexample :
    let g : Slice Std.Usize := Slice.from [2#usize] one_le_usize_max
    let coords : Slice Std.Usize := Slice.from [2#usize] one_le_usize_max
    let out : Slice Std.I32 := Slice.from [] (by simp)
    validate_rank_coords g coords out = ok (.Err .LengthMismatch, out) ∧
    PencilSpec.Spec.Array.ArrayConstruction.validateRankCoords 2147483647 [2] [2] (by decide) =
      some (.coordinateOutOfBounds 0 2 2) ∧
    PencilSpec.Spec.Array.ArrayConstruction.validateRankCoordsWithOutputLength
      2147483647 [2] [2] 0 = some .lengthMismatch := by
  intro g coords out; exact ⟨by simp [validate_rank_coords, g, coords, out], by decide, by decide⟩

/-! ## `validate_subcomm_axis` -/

theorem validate_subcomm_axis_spec (axis dimensions : Std.Usize) :
    validate_subcomm_axis axis dimensions =
      ok (if dimensions.val ≤ axis.val then .Err (.AxisOutOfBounds axis dimensions) else .Ok ()) := by
  unfold validate_subcomm_axis
  by_cases h : dimensions.val ≤ axis.val <;>
    simp [show (axis ≥ dimensions) ↔ dimensions.val ≤ axis.val from UScalar.le_equiv _ _, h]

theorem validate_subcomm_axis_refines_array_construction
    (axis dimensions : Std.Usize) (subcommunicatorSize : ℤ) :
    (validate_subcomm_axis axis dimensions = ok (.Err (.AxisOutOfBounds axis dimensions)) ↔
      PencilSpec.Spec.Array.ArrayConstruction.subcommunicatorSizeOutcome
        dimensions.val subcommunicatorSize axis.val =
          .error (.axisOutOfBounds axis.val dimensions.val)) ∧
    (validate_subcomm_axis axis dimensions = ok (.Ok ()) ↔
      PencilSpec.Spec.Array.ArrayConstruction.subcommunicatorSizeOutcome
        dimensions.val subcommunicatorSize axis.val ≠
          .error (.axisOutOfBounds axis.val dimensions.val)) := by
  rw [validate_subcomm_axis_spec]
  by_cases h : dimensions.val ≤ axis.val
  · simp [PencilSpec.Spec.Array.ArrayConstruction.subcommunicatorSizeOutcome, h]
  · by_cases hnegative : subcommunicatorSize < 0 <;>
      simp [PencilSpec.Spec.Array.ArrayConstruction.subcommunicatorSizeOutcome, h, hnegative]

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
  rw [getElem_eq_getElem! _ _ h1, getElem_eq_getElem! _ _ h2]
  exact h i hi

private lemma merge_loop_spec (l r : Flags) :
    merge_nonfinite_flags_loop l r 0#usize ⦃ m =>
      ∀ i < 6, m.val[i]!.val = max l.val[i]!.val r.val[i]!.val ⦄ := by
  wp_usize_loop merge_nonfinite_flags_loop body merge_nonfinite_flags_loop.body
    measure (fun st : Flags × Std.Usize => 6 - st.2.val)
    inv (fun st : Flags × Std.Usize => st.2.val ≤ 6 ∧
      (∀ i < st.2.val, st.1.val[i]!.val = max l.val[i]!.val r.val[i]!.val) ∧
      ∀ i, st.2.val ≤ i → st.1.val[i]! = l.val[i]!)
    as ⟨m, k⟩ ⟨hk, hdone, hrest⟩ if hlt' | hge
  · have : (6#usize : Std.Usize).val = 6 := rfl
    have hkm : k.val < m.val.length := by rw [flags_len]; omega
    have hkr : k.val < r.val.length := by rw [flags_len]; omega
    wp_bind (Array.index_usize_spec m k hkm) as x rfl
    wp_bind (Array.index_usize_spec r k hkr) as y rfl
    rw [getElem_eq_getElem! _ _ hkm, getElem_eq_getElem! _ _ hkr, hrest k.val le_rfl]
    wp_bind (show (if l.val[k.val]! ≥ r.val[k.val]! then ok l.val[k.val]! else ok r.val[k.val]!)
        ⦃ z => z.val = max l.val[k.val]!.val r.val[k.val]!.val ⦄ by
      by_cases hc : l.val[k.val]! ≥ r.val[k.val]!
      · have : r.val[k.val]!.val ≤ l.val[k.val]!.val := hc; simp only [hc, ↓reduceIte, WP.spec_ok]; omega
      · have : ¬ r.val[k.val]!.val ≤ l.val[k.val]!.val := hc; simp only [hc, ↓reduceIte, WP.spec_ok]; omega) => z hz
    wp_bind (Array.update_spec m k z (by rw [Std.Array.length, flags_len]; omega)) as m1 rfl
    have := usize_max_gt_i32_max
    wp_add_one k as k1 hk1'
    wp_ok
    have hset (i : ℕ) : (m.set k z).val[i]! = if k.val = i then z else m.val[i]! := by
      simpa only [Array.set_val_eq] using getElem!_set_eq _ _ _ _ hkm
    refine ⟨⟨by omega, fun i hi => ?_, fun i hi => ?_⟩, by omega⟩
    · rw [hset]
      rcases Nat.lt_succ_iff_lt_or_eq.1 (hk1' ▸ hi) with hi | rfl
      · simp only [show k.val ≠ i by omega, ↓reduceIte]; exact hdone i hi
      · simp only [↓reduceIte]; exact hz
    · rw [hset]; simp only [show k.val ≠ i by omega, ↓reduceIte]; exact hrest i (by omega)
  · have : (6#usize : Std.Usize).val = 6 := rfl
    wp_ok (fun i hi => hdone i (by omega))
  · exact ⟨by simp, fun i hi => by simp at hi, fun i _ => rfl⟩

theorem merge_nonfinite_flags_spec (l r : Flags) :
    ∃ m, merge_nonfinite_flags l r = ok m ∧
      ∀ i < 6, m.val[i]!.val = max l.val[i]!.val r.val[i]!.val :=
  wp_spec_to_exists (merge_loop_spec l r)

/-- `[0; 6]`. -/
def zeroFlags : Flags := Std.Array.repeat 6#usize 0#u32

/-- A Rust flag word read as `Algorithm.Array.ArrayOps.Norms.NonFiniteFlags`: set iff nonzero. -/
def toFlags (a : Flags) : PencilSpec.Algorithm.Array.ArrayOps.Norms.NonFiniteFlags :=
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
      toFlags m = PencilSpec.Algorithm.Array.ArrayOps.Norms.reduceFlags (Finset.univ : Finset (Fin 2))
        ![toFlags a, toFlags b] := by
  have hz (i : ℕ) (hi : i < 6) : zeroFlags.val[i]!.val = 0 := by
    simp only [zeroFlags, Std.Array.repeat_val]
    rw [List.getElem!_eq_getElem?_getD, List.getElem?_replicate]; simp [hi]
  have meq (x y z : Flags) (h : ∀ i < 6, max x.val[i]!.val y.val[i]!.val = z.val[i]!.val) :
      merge_nonfinite_flags x y = ok z := by
    obtain ⟨m, hm, hm'⟩ := merge_nonfinite_flags_spec x y
    exact hm.trans (congrArg ok (flags_ext _ _ fun i hi => (hm' i hi).trans (h i hi)))
  obtain ⟨ab, hab, hab'⟩ := merge_nonfinite_flags_spec a b
  obtain ⟨bc, hbc, hbc'⟩ := merge_nonfinite_flags_spec b c
  obtain ⟨abc, habc, habc'⟩ := merge_nonfinite_flags_spec ab c
  have hor : toFlags ab = fun i => toFlags a i || toFlags b i := by
    funext i; have := hab' i.val i.isLt; simp only [toFlags]; rw [Bool.eq_iff_iff]
    simp only [Bool.or_eq_true, decide_eq_true_eq, this]; omega
  refine ⟨hab.trans (meq b a ab fun i hi => (max_comm _ _).trans (hab' i hi).symm).symm,
    fun ab1 bc1 h1 h2 => ?_, meq a a a fun _ _ => max_self _,
    meq _ _ _ fun i hi => by rw [hz i hi]; simp, meq _ _ _ fun i hi => by rw [hz i hi]; simp,
    ab, hab, hor, ?_⟩
  · obtain rfl := Result.ok_injective (hab.symm.trans h1)
    obtain rfl := Result.ok_injective (hbc.symm.trans h2)
    exact habc.trans (meq a bc abc fun i hi => by
      rw [habc' i hi, hab' i hi, hbc' i hi, max_assoc]).symm
  · rw [hor]; funext i; rw [Bool.eq_iff_iff]
    simp [PencilSpec.Algorithm.Array.ArrayOps.Norms.reduceFlags, Fin.exists_fin_two]

/-! ## `resolve_sum_nonfinite` -/

open PencilSpec.Algorithm.Array.FloatCollectives in
/-- What `sum_component_f32`/`_f64` return for each outcome. -/
def applyOutcome : SumNonFiniteOutcome → FloatSumVal → FloatSumVal
  | .UseReduced, reduced => reduced
  | .PosInf, _ => .posInf
  | .NegInf, _ => .negInf
  | .Nan, _ => .nan

open PencilSpec.Algorithm.Array.FloatCollectives in
/-- `resolve_sum_nonfinite` followed by the IEEE value construction is
`sumComponentResolve` on the nonzero reading of the three flags, for every reduced value. -/
theorem resolve_sum_nonfinite_refines_floatCollectives (nan positive negative : Std.U32) :
    ∃ o, resolve_sum_nonfinite nan positive negative = ok o ∧ ∀ reduced,
      applyOutcome o reduced = sumComponentResolve reduced (decide (nan.val ≠ 0))
        (decide (positive.val ≠ 0)) (decide (negative.val ≠ 0)) := by
  unfold resolve_sum_nonfinite
  have e (x : Std.U32) : (x != 0#u32) = decide (x.val ≠ 0) := by
    by_cases h : x.val = 0
    · simp [UScalar.eq_of_val_eq (j := 0#u32) (by simpa using h)]
    · simp [show x ≠ 0#u32 from fun e => h (by simp [e]), h]
  simp only [e]
  cases decide (nan.val ≠ 0) <;> cases decide (positive.val ≠ 0) <;>
    cases decide (negative.val ≠ 0) <;> simp [applyOutcome, sumComponentResolve]

/-! ## Coverage finals (#445): one theorem per kernel over every input -/

/-- `validate_grid_nonzero` on every input: `Ok` exactly when `zeroFrom` finds no zero extent,
else `ZeroExtent` at the axis it finds. -/
theorem validate_grid_nonzero_final (g : Slice Std.Usize) :
    ∃ r, validate_grid_nonzero g = ok r ∧
      match r with
      | .Ok _ => PencilSpec.Algorithm.Array.Construction.zeroFrom 0 (vals g) = none
      | .Err e => ∃ a : Std.Usize, e = .ZeroExtent a ∧
          PencilSpec.Algorithm.Array.Construction.zeroFrom 0 (vals g) = some a.val := by
  obtain ⟨r, hr, hpost⟩ := validate_grid_nonzero_spec g
  refine ⟨r, hr, ?_⟩
  cases r with
  | Ok u =>
    rw [PencilSpec.Algorithm.Array.Construction.zeroFrom_eq, firstZeroAxis_none_of_no_zero _
      fun hmem => let ⟨j, hj, hv⟩ := mem_vals g 0 hmem; hpost j hj hv]
    rfl
  | Err e =>
    obtain ⟨a, rfl, ha, h0, hpre⟩ := hpost
    refine ⟨a, rfl, ?_⟩
    rw [PencilSpec.Algorithm.Array.Construction.zeroFrom_eq,
      firstZeroAxis_eq_some_of_first_zero (vals g) a.val (by simpa [vals_length] using ha)
        (by rwa [vals_get! g _ ha]) (fun j hj => by rw [vals_get! g j (by omega)]; exact hpre j hj)]
    simp

/-- `MpiTopology::validate_grid`'s three kernel calls on every input, in the wrapper's order:
`validate_grid_nonzero`, `checked_product`, then `validate_grid_dims_against_comm`; each
outcome is the one `gridError` specifies. `out` has the grid's length (`[i32; M]`). -/
theorem validate_grid_final (g : Slice Std.Usize) (c : Std.I32) (out : Slice Std.I32)
    (hlen : g.length = out.length) :
    ∃ r, validate_grid_nonzero g = ok r ∧
      match r with
      | .Err e => ∃ a : Std.Usize, e = .ZeroExtent a ∧
          PencilSpec.Algorithm.Array.Construction.gridError Usize.max 2147483647 (vals g) c.val =
            some (.zeroExtent a.val)
      | .Ok _ => ∃ p, LayoutKernel.checked_product g = ok p ∧
        match p with
        | .Err e => e = .SizeOverflow ∧
            PencilSpec.Algorithm.Array.Construction.gridError Usize.max 2147483647 (vals g)
              c.val = some .sizeOverflow
        | .Ok gs => ∃ res, validate_grid_dims_against_comm g gs c out = ok res ∧
            PencilSpec.Algorithm.Array.Construction.gridError Usize.max 2147483647 (vals g)
              c.val = match res.1 with
                | .Ok _ => none
                | .Err e => gridErrorToTopologyLocal (.inl e) := by
  have key : ∀ res, validateGrid g c out = ok res →
      PencilSpec.Algorithm.Array.Construction.gridError Usize.max 2147483647 (vals g) c.val =
        match res.1 with
        | .Ok _ => none
        | .Err error => gridErrorToTopologyLocal error := fun res h => by
    obtain ⟨res', h', hp⟩ := validate_grid_refines_spec g c out hlen
    obtain rfl := Result.ok_injective (h'.symm.trans h)
    rw [PencilSpec.Algorithm.Array.Construction.gridError_eq _ _ usize_max_pos]
    exact validate_grid_refines_array_construction g c out res' hp
  obtain ⟨r, hr, hpost⟩ := validate_grid_nonzero_spec g
  refine ⟨r, hr, ?_⟩
  cases r with
  | Err e =>
    obtain ⟨a, rfl, -⟩ := hpost
    refine ⟨a, rfl, ?_⟩
    have := key _ (by unfold validateGrid; rw [hr, bind_ok])
    simpa [gridErrorToTopologyLocal] using this
  | Ok u =>
    obtain ⟨p, hp, hpp⟩ := checked_product_refines_spec g
    refine ⟨p, hp, ?_⟩
    cases p with
    | Err e =>
      obtain ⟨-, rfl⟩ := hpp
      have := key _ (by unfold validateGrid; rw [hr, bind_ok]; dsimp only; rw [hp, bind_ok])
      exact ⟨rfl, by simpa [gridErrorToTopologyLocal] using this⟩
    | Ok gs =>
      obtain ⟨⟨r1, o1⟩, hres, -⟩ := validate_grid_dims_against_comm_spec g gs c out
      refine ⟨_, hres, ?_⟩
      cases r1 with
      | Ok u' =>
        simpa using key _ (by
          unfold validateGrid; rw [hr, bind_ok]; dsimp only; rw [hp, bind_ok]; dsimp only
          rw [hres, bind_ok])
      | Err e' =>
        simpa using key _ (by
          unfold validateGrid; rw [hr, bind_ok]; dsimp only; rw [hp, bind_ok]; dsimp only
          rw [hres, bind_ok])

/-- `validate_rank_coords` on every input: the length preflight (output buffer included), then
`coordsError` on the grid and the coordinates. -/
theorem validate_rank_coords_final (g coords : Slice Std.Usize) (out : Slice Std.I32) :
    ∃ res, validate_rank_coords g coords out = ok res ∧
      (if g.length = coords.length ∧ out.length = coords.length then
        PencilSpec.Algorithm.Array.Construction.coordsError 2147483647 0 (vals g) (vals coords)
      else some .lengthMismatch) =
        match res.1 with
        | .Ok _ => none
        | .Err error => rankCoordsErrorToTopologyQuery error := by
  obtain ⟨res, hres, -⟩ := validate_rank_coords_spec g coords out
  refine ⟨res, hres, ?_⟩
  rw [← validate_rank_coords_refines_array_construction g coords out res hres]
  unfold PencilSpec.Spec.Array.ArrayConstruction.validateRankCoordsWithOutputLength
  by_cases h : g.length = coords.length ∧ out.length = coords.length
  · have hl : (vals g).length = (vals coords).length := by simpa [vals_length] using h.1
    rw [ite_eq_left h, ite_eq_left ⟨hl, by simpa [vals_length] using h.2⟩,
      PencilSpec.Algorithm.Array.Construction.coordsError_eq _ _ _ _ hl.symm]
  · rw [ite_eq_right h, ite_eq_right (by simpa [vals_length] using h)]

end PencilSpec.Impl.Array.ArrayControlKernelRefinement
