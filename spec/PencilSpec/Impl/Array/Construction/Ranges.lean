import Aeneas
import PencilSpec.Algorithm.Array.Construction
import PencilSpec.Algorithm.Array.TransposeDistributed
import PencilSpec.Impl.ScalarKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Array.ScalarKernelRefinement

/-!
# The local box of a pencil: `local_ranges` and `default_axes`

- `local_ranges_spec`: `scalar_kernel::local_ranges` gives `Construction.rangesFor` on every input
  whose axes lie below the global rank, with each written length `end - start`.
- `rangesFor_box`: on a valid coordinate, `rangesFor` is the floor-rule box `Pencil.box`.
- `default_axes_spec`: `scalar_kernel::default_axes` writes `Pencil::new_default`'s axes.
-/
namespace PencilSpec.Impl.Array.Construction.Ranges

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Impl.ScalarKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Algorithm.Array.ArrayLayout (partStart partEnd partStart_le_partEnd)
open PencilSpec.Spec.Array.ArrayConstruction (PencilValidationError)
open PencilSpec.Algorithm.Array.TransposeDistributed (Pencil)

/-- The `(start, end)` pairs of a range slice. -/
def rpairs (s : Slice (core.ops.range.Range Std.Usize)) : List (ℕ × ℕ) :=
  s.val.map fun r => (r.start.val, r.«end».val)

@[simp] lemma rpairs_length (s : Slice (core.ops.range.Range Std.Usize)) :
    (rpairs s).length = s.length := by simp [rpairs, Slice.length]

lemma rpairs_set (s : Slice (core.ops.range.Range Std.Usize)) (j : Std.Usize)
    (x : core.ops.range.Range Std.Usize) :
    rpairs (s.set j x) = (rpairs s).set j.val (x.start.val, x.«end».val) :=
  slice_map_set s (fun r => (r.start.val, r.«end».val)) j x

/-- `omega` after unfolding slice and list lengths. -/
local macro "lomega" : tactic =>
  `(tactic| first | omega | (simp only [Slice.length, vals_length, rpairs_length, List.length_ofFn,
    List.length_set, List.length_map, Slice.set_val_eq] at *; omega))

lemma ofFn_set {N : ℕ} {β : Type} (f : Fin N → β) (a : Fin N) (x : β) :
    (List.ofFn f).set a.val x = List.ofFn (Function.update f a x) := by
  refine List.ext_getElem (by simp) fun k h1 h2 => ?_
  simp only [List.getElem_set, List.getElem_ofFn, Function.update_apply]
  by_cases h : a.val = k
  · subst h; simp
  · rw [ite_eq_right h, ite_eq_right fun e => h (by rw [← e])]

lemma foldlM_snoc {α β ε : Type} (step : α → β → Except ε α) (init acc : α) (l : List β) (x : β)
    (h : l.foldlM step init = .ok acc) : (l ++ [x]).foldlM step init = step acc x := by
  rw [List.foldlM_append, h]
  show (step acc x >>= fun y => (pure y : Except ε α)) = step acc x
  cases step acc x <;> rfl

/-! ## `default_axes` -/

theorem default_axes_spec (n : Std.Usize) (axes : Slice Std.Usize) :
    ∃ out, default_axes n axes = ok out ∧
      vals out = List.ofFn fun t : Fin axes.length => n.val - axes.length + t.val := by
  apply wp_spec_to_exists
  unfold default_axes
  have hmax := slice_len_le_max axes
  -- `first` is `n - len` when the axes are fewer, else `0`: the truncated difference.
  have hfirst : ∀ first : Std.Usize, first.val = n.val - axes.length →
      default_axes_loop axes first 0#usize ⦃ out =>
        vals out = List.ofFn fun t : Fin axes.length => n.val - axes.length + t.val ⦄ := by
    intro first hf
    wp_slice_loop' default_axes_loop body default_axes_loop.body
      measure (fun st : Slice Std.Usize × Std.Usize => axes.length - st.2.val)
      inv (fun st : Slice Std.Usize × Std.Usize => st.2.val ≤ axes.length ∧
        st.1.length = axes.length ∧ ∀ k < st.2.val, (vals st.1)[k]! = first.val + k)
      as ⟨o, j⟩ ⟨hj, hol, hpre⟩ if hlt' | hge
    · have hsum : first.val + j.val ≤ Usize.max := by
        by_cases h : axes.length < n.val
        · have := usize_val_le_max n; omega
        · omega
      wp_bind (Usize.add_spec hsum) => x hx
      wp_upd o j x as o1 rfl
      wp_add_one j as j1 hj1'
      wp_ok
      refine ⟨⟨by omega, by lomega, fun k hk => ?_⟩, by omega⟩
      rw [vals_set, getElem!_set_eq (vals o) j.val k _ (by lomega)]
      rcases Nat.lt_succ_iff_lt_or_eq.1 (hj1' ▸ hk) with hk | rfl
      · simp only [show j.val ≠ k by omega, ↓reduceIte]; exact hpre k hk
      · simp [hx]
    · wp_ok
      refine List.ext_getElem (by lomega) fun k h1 h2 => ?_
      rw [List.getElem_ofFn, ← getElem!_pos (vals o) k h1, hpre k (by lomega), hf]
    · exact ⟨by simp, rfl, fun k hk => by simp at hk⟩
  by_cases h : Slice.len axes < n
  · simp only [h, ↓reduceIte]
    have hv : axes.length < n.val := by simpa using h
    wp_bind (Usize.sub_spec (x := n) (y := Slice.len axes) (by simp only [Slice.len_val]; omega))
      => first hf
    exact hfirst first (by simp only [Slice.len_val] at hf; omega)
  · simp only [h, ↓reduceIte, bind_ok]
    have hv : n.val ≤ axes.length := by simpa using h
    exact hfirst 0#usize (by rw [show (0#usize : Std.Usize).val = 0 from rfl]; omega)

/-! ## `local_ranges` -/

section LocalRanges
variable {N M : ℕ}

/-- One step of `rangesFor`. -/
def rangesStep (shape : Fin N → ℕ) (grid coords : Fin M → ℕ) (axes : Fin M → Fin N)
    (ranges : Fin N → ℕ × ℕ) (t : Fin M) : Except PencilValidationError (Fin N → ℕ × ℕ) :=
  if grid t = 0 ∨ coords t ≥ grid t then .error .sizeOverflow
  else .ok (Function.update ranges (axes t)
    (partStart (shape (axes t)) (grid t) (coords t), partEnd (shape (axes t)) (grid t) (coords t)))

lemma rangesFor_eq_foldlM (shape : Fin N → ℕ) (grid coords : Fin M → ℕ) (axes : Fin M → Fin N) :
    PencilSpec.Algorithm.Array.Construction.rangesFor shape grid coords axes =
      (List.finRange M).foldlM (rangesStep shape grid coords axes) fun a => (0, shape a) := rfl

lemma finRange_take_succ (j : ℕ) (hj : j < M) :
    (List.finRange M).take (j + 1) = (List.finRange M).take j ++ [⟨j, hj⟩] := by
  rw [List.take_add_one, List.getElem?_eq_getElem (by simpa using hj)]
  simp

lemma foldlM_error_of_prefix {α β ε : Type} (f : α → β → Except ε α) (init : α) (l : List β)
    (j : ℕ) (e : ε) (h : (l.take j).foldlM f init = .error e) : l.foldlM f init = .error e := by
  rw [← List.take_append_drop j l, List.foldlM_append, h]; rfl

/-- What `local_ranges` returns, compared with `rangesFor` on the same inputs. -/
def LocalRangesPost (gs : Slice Std.Usize) (shape : Fin gs.length → ℕ) (grid coords : Fin M → ℕ)
    (axes : Fin M → Fin gs.length)
    (res : core.result.Result Unit PartitionKernelError ×
      Slice (core.ops.range.Range Std.Usize) × Slice Std.Usize) : Prop :=
  match res.1, PencilSpec.Algorithm.Array.Construction.rangesFor shape grid coords axes with
  | .Ok _, .ok f => rpairs res.2.1 = List.ofFn f ∧
      vals res.2.2 = List.ofFn fun a => (f a).2 - (f a).1
  | .Err _, .error e => e = .sizeOverflow
  | _, _ => False

/-- `local_ranges` on slices of the global rank `gs.length` and the topology rank `axes.length`,
with every axis below the global rank: `rangesFor`'s result, and the range lengths. -/
theorem local_ranges_spec (gs grid coords axes : Slice Std.Usize)
    (ranges : Slice (core.ops.range.Range Std.Usize)) (shape : Slice Std.Usize)
    (hr : ranges.length = gs.length) (hs : shape.length = gs.length)
    (hg : grid.length = axes.length) (hc : coords.length = axes.length)
    (hax : ∀ t : Fin axes.length, (vals axes)[t.val]! < gs.length) :
    ∃ res, local_ranges gs grid coords axes ranges shape = ok res ∧
      LocalRangesPost gs (fun a => (vals gs)[a.val]!) (fun t : Fin axes.length => (vals grid)[t.val]!)
        (fun t => (vals coords)[t.val]!) (fun t => ⟨(vals axes)[t.val]!, hax t⟩) res := by
  set F := fun a : Fin gs.length => (vals gs)[a.val]!
  set G := fun t : Fin axes.length => (vals grid)[t.val]!
  set C := fun t : Fin axes.length => (vals coords)[t.val]!
  set A := fun t : Fin axes.length => (⟨(vals axes)[t.val]!, hax t⟩ : Fin gs.length)
  suffices h : local_ranges gs grid coords axes ranges shape ⦃ res =>
      LocalRangesPost gs F G C A res ⦄ from wp_spec_to_exists h
  unfold local_ranges
  have hmax := slice_len_le_max gs
  -- The first loop: every axis whole.
  have first : local_ranges_loop0 gs ranges shape 0#usize ⦃ st =>
      st.1.length = gs.length ∧ st.2.length = gs.length ∧
      rpairs st.1 = List.ofFn (fun a : Fin gs.length => ((0 : ℕ), F a)) ∧
      vals st.2 = List.ofFn (fun a : Fin gs.length => F a - 0) ⦄ := by
    wp_slice_loop' local_ranges_loop0 body local_ranges_loop0.body
      measure (fun st : Slice (core.ops.range.Range Std.Usize) × Slice Std.Usize × Std.Usize =>
        gs.length - st.2.2.val)
      inv (fun st : Slice (core.ops.range.Range Std.Usize) × Slice Std.Usize × Std.Usize =>
        st.2.2.val ≤ gs.length ∧ st.1.length = gs.length ∧ st.2.1.length = gs.length ∧
        (∀ k < st.2.2.val, (rpairs st.1)[k]! = (0, (vals gs)[k]!)) ∧
        ∀ k < st.2.2.val, (vals st.2.1)[k]! = (vals gs)[k]!)
      as ⟨o, s, j⟩ ⟨hj, hol, hsl, hpre, hpre'⟩ if hlt' | hge
    · wp_idx gs j as x rfl
      wp_upd o j _ as o1 rfl
      wp_upd s j _ as s1 rfl
      wp_add_one j as j1 hj1'
      wp_ok
      have hx : (gs.val[j.val]'(by simpa using hlt')).val = (vals gs)[j.val]! := by
        rw [vals_get gs j.val hlt']
      refine ⟨⟨by omega, by lomega,
        by lomega, fun k hk => ?_, fun k hk => ?_⟩, by omega⟩
      · rw [rpairs_set, getElem!_set_eq (rpairs o) j.val k _ (by rw [rpairs_length, hol]; exact hlt')]
        rcases Nat.lt_succ_iff_lt_or_eq.1 (hj1' ▸ hk) with hk | rfl
        · simp only [show j.val ≠ k by omega, ↓reduceIte]; exact hpre k hk
        · simp [hx]
      · rw [vals_set, getElem!_set_eq (vals s) j.val k _ (by rw [vals_length, hsl]; exact hlt')]
        rcases Nat.lt_succ_iff_lt_or_eq.1 (hj1' ▸ hk) with hk | rfl
        · simp only [show j.val ≠ k by omega, ↓reduceIte]; exact hpre' k hk
        · simp [hx]
    · wp_ok
      refine ⟨hol, hsl, List.ext_getElem (by lomega) fun k h1 h2 => ?_,
        List.ext_getElem (by lomega) fun k h1 h2 => ?_⟩
      · rw [List.getElem_ofFn, ← getElem!_pos (rpairs o) k h1, hpre k (by lomega)]
      · rw [List.getElem_ofFn, ← getElem!_pos (vals s) k h1, hpre' k (by lomega)]
        rfl
    · exact ⟨by simp, hr, hs, fun k hk => by simp at hk, fun k hk => by simp at hk⟩
  apply WP.spec_bind first
  rintro ⟨o0, s0⟩ ⟨ho0, hs0, hro0, hvs0⟩
  -- The second loop: topology axis `t` cuts its spatial axis.
  have hmaxa := slice_len_le_max axes
  wp_slice_loop' local_ranges_loop1 body local_ranges_loop1.body
    measure (fun st : Slice (core.ops.range.Range Std.Usize) × Slice Std.Usize × Std.Usize =>
      axes.length - st.2.2.val)
    inv (fun st : Slice (core.ops.range.Range Std.Usize) × Slice Std.Usize × Std.Usize =>
      st.2.2.val ≤ axes.length ∧ st.1.length = gs.length ∧ st.2.1.length = gs.length ∧
      ∃ f, ((List.finRange axes.length).take st.2.2.val).foldlM (rangesStep F G C A)
          (fun a => (0, F a)) = .ok f ∧
        rpairs st.1 = List.ofFn f ∧ vals st.2.1 = List.ofFn fun a => (f a).2 - (f a).1)
    as ⟨o, s, j⟩ ⟨hj, hol, hsl, f, hf, hro, hvs⟩ if hlt' | hge
  · have hjM : j.val < axes.length := hlt'
    have hjg : j.val < grid.length := by rw [hg]; exact hlt'
    have hjc : j.val < coords.length := by rw [hc]; exact hlt'
    have hspat := hax ⟨j.val, hjM⟩
    wp_idx axes j as sp rfl
    have hsp : (axes.val[j.val]'(by simpa using hlt')).val = (vals axes)[j.val]! := by
      rw [vals_get axes j.val hlt']
    have hspl : (axes.val[j.val]'(by simpa using hlt')).val < gs.length := by rw [hsp]; exact hspat
    wp_idx gs (axes.val[j.val]'(by simpa using hlt')) as len rfl
    wp_idx grid j as pg rfl
    wp_idx coords j as pc rfl
    obtain ⟨pr, hpr, hpost⟩ := PencilSpec.Impl.Array.ScalarKernelRefinement.partition_range_bounds_final
      (gs.val[(axes.val[j.val]'(by simpa using hlt')).val]'(by simpa using hspl))
      (grid.val[j.val]'hjg)
      (coords.val[j.val]'hjc)
    rw [hpr, bind_ok]
    have hG : (grid.val[j.val]'hjg).val = G ⟨j.val, hjM⟩ := by
      simp only [G]; rw [vals_get grid j.val (by omega)]
    have hC : (coords.val[j.val]'hjc).val = C ⟨j.val, hjM⟩ := by
      simp only [C]; rw [vals_get coords j.val (by omega)]
    have hA : A ⟨j.val, hjM⟩ = ⟨(axes.val[j.val]'(by simpa using hlt')).val, hspl⟩ := by
      simp only [A]; exact Fin.ext hsp.symm
    have hF : (gs.val[(axes.val[j.val]'(by simpa using hlt')).val]'(by simpa using hspl)).val =
        F (A ⟨j.val, hjM⟩) := by
      rw [hA]; simp only [F]; rw [vals_get gs _ hspl]
    have htake := finRange_take_succ (M := axes.length) j.val hjM
    split_ifs at hpost with h0 hoob
    · -- zero parts
      subst hpost
      simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
        core.convert.FromSame.from]
      simp only [bind_tc_ok]
      apply WP.spec_bind (Pₘ := fun r => r = core.result.Result.Err PartitionKernelError.ZeroPartitions)
        ((WP.spec_ok _).2 rfl)
      rintro r1 rfl
      wp_ok
      have hstep : rangesStep F G C A f ⟨j.val, hjM⟩ = .error .sizeOverflow := by
        unfold rangesStep; rw [ite_eq_left (Or.inl (by rw [← hG]; exact h0))]
      have herr := foldlM_error_of_prefix (rangesStep F G C A) (fun a => (0, F a))
        (List.finRange axes.length) (j.val + 1) .sizeOverflow
        (by rw [htake, foldlM_snoc _ _ _ _ _ hf]; exact hstep)
      unfold LocalRangesPost
      rw [rangesFor_eq_foldlM, herr]
    · subst hpost
      simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
        core.convert.FromSame.from]
      simp only [bind_tc_ok]
      apply WP.spec_bind (Pₘ := fun r => r = core.result.Result.Err PartitionKernelError.CoordinateOutOfBounds)
        ((WP.spec_ok _).2 rfl)
      rintro r1 rfl
      wp_ok
      have hstep : rangesStep F G C A f ⟨j.val, hjM⟩ = .error .sizeOverflow := by
        unfold rangesStep; rw [ite_eq_left (Or.inr (by rw [← hG, ← hC]; exact hoob))]
      have herr := foldlM_error_of_prefix (rangesStep F G C A) (fun a => (0, F a))
        (List.finRange axes.length) (j.val + 1) .sizeOverflow
        (by rw [htake, foldlM_snoc _ _ _ _ _ hf]; exact hstep)
      unfold LocalRangesPost
      rw [rangesFor_eq_foldlM, herr]
    · obtain ⟨start, «end», rfl, hst, hen⟩ := hpost
      simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
      have hle : start.val ≤ «end».val := by rw [hst, hen]; exact partStart_le_partEnd _ _ _
      wp_upd o (axes.val[j.val]'(by simpa using hlt')) _ as o1 rfl
      wp_bind (Usize.sub_spec (x := «end») (y := start) hle) => d hd
      wp_upd s (axes.val[j.val]'(by simpa using hlt')) d as s1 rfl
      wp_add_one j as j1 hj1'
      wp_ok
      have hstep : rangesStep F G C A f ⟨j.val, hjM⟩ = .ok (Function.update f (A ⟨j.val, hjM⟩)
          (start.val, «end».val)) := by
        unfold rangesStep
        rw [ite_eq_right (by rw [← hG, ← hC]; omega), hst, hen, hF, hG, hC]
      refine ⟨⟨by omega, by lomega, by lomega,
        Function.update f (A ⟨j.val, hjM⟩) (start.val, «end».val), ?_, ?_, ?_⟩, by omega⟩
      · rw [hj1', htake, foldlM_snoc _ _ _ _ _ hf]; exact hstep
      · rw [rpairs_set, hro]
        exact ofFn_set f ⟨_, hspl⟩ _ |>.trans (by rw [← hA])
      · rw [vals_set, hvs, hd.1]
        refine (ofFn_set (fun a => (f a).2 - (f a).1) ⟨_, hspl⟩ _).trans ?_
        rw [← hA]
        congr 1; funext a
        by_cases h : a = A ⟨j.val, hjM⟩
        · subst h; simp
        · simp [Function.update_of_ne h]
  · wp_ok
    have hall : (List.finRange axes.length).take j.val = List.finRange axes.length :=
      List.take_of_length_le (by rw [List.length_finRange]; exact hge)
    rw [hall] at hf
    unfold LocalRangesPost
    rw [rangesFor_eq_foldlM, hf]
    exact ⟨hro, hvs⟩
  · refine ⟨by simp, ho0, hs0, fun a => (0, F a), rfl, hro0, ?_⟩
    rw [hvs0]

/-- **`rangesFor`** (`local_ranges_for`, now `scalar_kernel::local_ranges`): for slices that
hold the extents, grid, coordinates and axes of the model, the kernel returns `rangesFor`'s
ranges and their lengths, or an error exactly where `rangesFor` does (zero parts or a coordinate
outside its part count; `Pencil::new_permuted` and `Pencil::ranges_at` call it only after
`rank_at` accepted the coordinates, and map an error to `unreachable!`, F18). -/
theorem rangesFor_final (shapeF : Fin N → ℕ) (gridF coordsF : Fin M → ℕ) (axesF : Fin M → Fin N)
    (gs grid coords axes : Slice Std.Usize) (ranges : Slice (core.ops.range.Range Std.Usize))
    (shape : Slice Std.Usize) (hN : gs.length = N) (hM : axes.length = M)
    (hr : ranges.length = N) (hs : shape.length = N) (hg : grid.length = M)
    (hc : coords.length = M) (hgs : ∀ a : Fin N, (vals gs)[a.val]! = shapeF a)
    (hgrid : ∀ t : Fin M, (vals grid)[t.val]! = gridF t)
    (hcoords : ∀ t : Fin M, (vals coords)[t.val]! = coordsF t)
    (haxes : ∀ t : Fin M, (vals axes)[t.val]! = (axesF t).val) :
    ∃ res, local_ranges gs grid coords axes ranges shape = ok res ∧
      match res.1, PencilSpec.Algorithm.Array.Construction.rangesFor shapeF gridF coordsF axesF with
      | .Ok _, .ok f => rpairs res.2.1 = List.ofFn f ∧
          vals res.2.2 = List.ofFn fun a => (f a).2 - (f a).1
      | .Err _, .error e => e = .sizeOverflow
      | _, _ => False := by
  subst hN hM
  obtain ⟨res, hrun, hpost⟩ := local_ranges_spec gs grid coords axes ranges shape hr hs hg hc
    (fun t => by rw [haxes t]; exact (axesF t).isLt)
  refine ⟨res, hrun, ?_⟩
  have e1 : (fun a : Fin gs.length => (vals gs)[a.val]!) = shapeF := funext hgs
  have e2 : (fun t : Fin axes.length => (vals grid)[t.val]!) = gridF := funext hgrid
  have e3 : (fun t : Fin axes.length => (vals coords)[t.val]!) = coordsF := funext hcoords
  have e4 : (fun t : Fin axes.length => (⟨(vals axes)[t.val]!, by rw [haxes t]; exact (axesF t).isLt⟩ :
      Fin gs.length)) = axesF := funext fun t => Fin.ext (haxes t)
  unfold LocalRangesPost at hpost
  rw [e1, e2, e3, e4] at hpost
  generalize PencilSpec.Algorithm.Array.Construction.rangesFor shapeF gridF coordsF axesF = x at hpost ⊢
  rcases res with ⟨_ | _, rs, ss⟩ <;> cases x <;> exact hpost

end LocalRanges

/-! ## The box of a pencil -/

/-- On a valid coordinate, `rangesFor` with the pencil's extents, grid and decomposition is the
floor-rule box `Pencil.box`. -/
theorem rangesFor_box {N M : ℕ} (P : Pencil N M) (c : Fin M → ℕ) (hc : P.Valid c) :
    PencilSpec.Algorithm.Array.Construction.rangesFor P.globalShape P.parts c P.dec =
      .ok fun a => ((P.box c).lo a, (P.box c).hi a) := by
  rw [PencilSpec.Algorithm.Array.Construction.rangesFor_ok _ _ _ _ hc]
  congr 1
  funext a
  by_cases cut : ∃ t, P.dec t = a
  · obtain ⟨t, rfl⟩ := cut
    rw [PencilSpec.Algorithm.Array.Construction.scatter_at P.dec P.dec_inj,
      Pencil.box_lo_dec, Pencil.box_hi_dec]
  · rw [PencilSpec.Algorithm.Array.Construction.scatter_off P.dec P.dec_inj _ _ a
      (not_exists.mp cut), Pencil.box_lo_of_notMem P c a (not_exists.mp cut),
      Pencil.box_hi_of_notMem P c a (not_exists.mp cut)]

end PencilSpec.Impl.Array.Construction.Ranges
