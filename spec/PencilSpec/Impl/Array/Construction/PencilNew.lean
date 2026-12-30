import Aeneas
import PencilSpec.Algorithm.Array.Construction
import PencilSpec.Impl.Array.Construction.Ranges
import PencilSpec.Impl.Array.Layout.ViewAccess
import PencilSpec.Impl.Array.ArrayControlKernelRefinement
import PencilSpec.Impl.Array.Transpose.Axes
import PencilSpec.Impl.Array.Layout.Arithmetic

/-!
# Axes, decompositions, rank lookup and pencils

- `spatialAxisNew_final` (`SpatialAxis::new`), `decompositionNew_final` (`Decomposition::new`),
  `rankAt_final` (`MpiTopology::rank_at`, the native rank map is an input),
  `controlErrorGlue_controlError_final` (`control_error`, `glue:error-mapping`).
- `rangesAt_final` and `box_final` (`Pencil::ranges_at`): `validate_rank_coords`, then
  `local_ranges`; on a valid coordinate the ranges are `Pencil.box`.
- `pencilNew_final` (`Pencil::new_permuted`) and `pencilNewDefault_final` (`Pencil::new_default`):
  every check in the constructor's order gives `pencilNew`'s first error, and on success the stored
  local ranges, logical and memory shapes and local length are the box and layout of the pencil
  model.
-/
namespace PencilSpec.Impl.Array.Construction.PencilNew

open Aeneas Aeneas.Std Result
open PencilSpec.Impl
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.Array.Construction.Ranges
open PencilSpec.Impl.Array.ArrayControlKernelRefinement (rankCoordsErrorToTopologyQuery
  gridErrorToTopologyLocal validate_rank_coords_final validate_rank_coords_spec RankCoordsPost
  validate_grid_nonzero_final validate_subcomm_axis_spec coordError)
open PencilSpec.Impl.Array.Transpose.Shared (validateAxesErrorToSpec validateAxesResultToSpec)
open PencilSpec.Algorithm.Array.Construction
open PencilSpec.Spec.Array.ArrayConstruction (PublicTopologyError TopologyQueryError
  PencilValidationError AxisValidationError TopologyLocalError)
open PencilSpec.Algorithm.Array.TransposeDistributed (Pencil)

/-! ## Axes and decompositions -/

/-- **`spatialAxisNew`** (`SpatialAxis::new::<N>`): the axis bound check
`validate_subcomm_axis(index, N)`. -/
theorem spatialAxisNew_final (index n : Std.Usize) :
    ∃ r, ArrayControlKernel.validate_subcomm_axis index n = ok r ∧
      match r with
      | .Ok _ => spatialAxisNew n.val index.val = .ok index.val
      | .Err e => e = .AxisOutOfBounds index n ∧
          spatialAxisNew n.val index.val = .error (.outOfBounds index.val n.val) := by
  rw [validate_subcomm_axis_spec]
  refine ⟨_, rfl, ?_⟩
  unfold spatialAxisNew
  by_cases h : n.val ≤ index.val
  · simp [h, not_lt.mpr h]
  · simp [h, not_le.mp h]

/-- **`decompositionNew`** (`Decomposition::new::<N, M>`): the rank check, then `validate_axes`
with `N` clear flags. -/
theorem decompositionNew_final (n m : Std.Usize) (axes : Slice Std.Usize) (seen : Slice Bool)
    (hseen : seen.length = n.val) :
    ∃ r, TransposeKernel.validate_decomposition_rank n m = ok r ∧
      match r with
      | .Err e => e = .InvalidDecompositionRank ∧
          decompositionNew n.val m.val (vals axes) = .error (.invalidDecompositionRank n.val m.val)
      | .Ok _ => ∃ r2 seen', TransposeKernel.validate_axes n axes seen = ok (r2, seen') ∧
          match r2 with
          | .Ok _ => decompositionNew n.val m.val (vals axes) = .ok (vals axes)
          | .Err e => ∃ ae, validateAxesErrorToSpec n.val e = some ae ∧
              decompositionNew n.val m.val (vals axes) = .error ae := by
  rw [PencilSpec.Impl.Array.Transpose.Axes.validate_decomposition_rank_spec]
  refine ⟨_, rfl, ?_⟩
  unfold decompositionNew
  by_cases rank : m.val = 0 ∨ n.val < m.val
  · rw [ite_eq_left rank, ite_eq_left (by simpa using rank)]
    exact ⟨rfl, rfl⟩
  · rw [ite_eq_right rank]
    dsimp only
    obtain ⟨r2, seen', hrun, hspec⟩ :=
      PencilSpec.Impl.Array.Transpose.Axes.validate_axes_final n axes seen
    rw [ite_eq_left hseen] at hspec
    obtain ⟨hiff, heq⟩ := hspec
    refine ⟨r2, seen', hrun, ?_⟩
    rw [ite_eq_right (by simpa using rank), heq]
    rcases r2 with u | e
    · rfl
    · have hne : markAxes n.val (fun _ => false) (vals axes) ≠ none :=
        fun h => by obtain ⟨u, hu⟩ := hiff.mpr h; cases hu
      rw [heq] at hne
      obtain ⟨ae, hae⟩ := Option.ne_none_iff_exists'.mp hne
      have hae' : validateAxesErrorToSpec n.val e = some ae := hae
      exact ⟨ae, hae', by rw [hae]⟩

/-! ## Rank lookup -/

/-- **`rankAt`** (`MpiTopology::rank_at`): `validate_rank_coords` checks the coordinates and writes
their MPI form; on success the rank is the native map `rankOf` of those coordinates. -/
theorem rankAt_final (g coords : Slice Std.Usize) (out : Slice Std.I32) (rankOf : List ℕ → ℤ)
    (hlen : coords.length = g.length) (hout : out.length = coords.length) :
    ∃ res, ArrayControlKernel.validate_rank_coords g coords out = ok res ∧
      match res.1 with
      | .Ok _ => res.2.val.map (·.val) = coords.val.map (fun x => (x.val : ℤ)) ∧
          rankAt 2147483647 (vals g) (vals coords) rankOf = .ok (rankOf (vals coords))
      | .Err e => ∃ q, rankCoordsErrorToTopologyQuery e = some q ∧
          rankAt 2147483647 (vals g) (vals coords) rankOf = .error q := by
  obtain ⟨res, hres, hpost⟩ := validate_rank_coords_spec g coords out
  obtain ⟨res', hres', hfin⟩ := validate_rank_coords_final g coords out
  obtain rfl : res = res' := Result.ok_injective (hres.symm.trans hres')
  refine ⟨res, hres, ?_⟩
  rw [ite_eq_left ⟨hlen.symm, hout⟩] at hfin
  have hl : (vals coords).length = (vals g).length := by simpa using hlen
  unfold rankAt
  rw [ite_eq_right (not_not.mpr hl)]
  rcases hr : res.1 with u | e <;> rw [hr] at hfin <;> dsimp only at hfin ⊢
  · 
    refine ⟨?_, by rw [hfin]⟩
    unfold RankCoordsPost at hpost
    rw [ite_eq_right (by omega)] at hpost
    split_ifs at hpost with hall
    · exact hpost.2
    · obtain ⟨a, -, -, -, rfl⟩ := hpost; cases hr
  · unfold RankCoordsPost at hpost
    rw [ite_eq_right (by omega)] at hpost
    split_ifs at hpost with hall
    · rw [hpost.1] at hr; cases hr
    · obtain ⟨a, -, -, -, hres⟩ := hpost
      rw [hres] at hr
      obtain rfl : coordError g coords a = e := by simpa using hr
      obtain ⟨q, hq⟩ : ∃ q, rankCoordsErrorToTopologyQuery (coordError g coords a) = some q := by
        unfold coordError; split_ifs <;> exact ⟨_, rfl⟩
      exact ⟨q, hq, by rw [hfin, hq]⟩

lemma coordsError_of_rankAt_ok (cm : ℕ) (grid coords : List ℕ) (rankOf : List ℕ → ℤ) (x : ℤ)
    (h : rankAt cm grid coords rankOf = .ok x) : coordsError cm 0 grid coords = none := by
  unfold rankAt at h
  split_ifs at h
  cases hq : coordsError cm 0 grid coords with
  | none => rfl
  | some e => rw [hq] at h; cases h

lemma coordsError_none_of_lt (cm axis : ℕ) (grid coords : List ℕ)
    (h : ∀ t < grid.length, t < coords.length → coords[t]! < grid[t]! ∧ coords[t]! ≤ cm) :
    coordsError cm axis grid coords = none := by
  induction grid generalizing coords axis with
  | nil => cases coords <;> rfl
  | cons e es ih => cases coords with
    | nil => rfl
    | cons x xs =>
      have h0 := h 0 (by simp) (by simp)
      simp only [List.getElem!_cons_zero] at h0
      unfold coordsError
      rw [ite_eq_right (by omega), ite_eq_right (by omega)]
      exact ih _ _ fun t ht hc => by
        have := h (t + 1) (by simp; omega) (by simp; omega)
        simpa using this

/-! ## `control_error` -/

/-- Transcription of `control_error` (`topology.rs`) on the errors `validate_grid` returns, with the
`From<GeometryError>` conversion of `checked_product`'s `SizeOverflow` (`?` in `validate_grid`):
`ZeroExtent`, `CountOverflow` (`GeometryError::CountOverflow`) and `CommunicatorSizeMismatch` keep
their fields. `CoordinateOutOfBounds` and `AxisOutOfBounds` become query errors (`rank_at`,
`subcommunicator_size`) outside `PublicTopologyError`, and `LengthMismatch` is `unreachable!`:
`none`. -/
def controlErrorGlue :
    ArrayControlKernel.ArrayControlKernelError ⊕ LayoutKernel.LayoutKernelError →
      Option PublicTopologyError
  | .inl (.ZeroExtent axis) => some (.zeroExtent axis.val)
  | .inl .CountOverflow => some .countOverflow
  | .inl (.CommunicatorSizeMismatch gridSize communicatorSize) =>
      some (.communicatorSizeMismatch gridSize.val communicatorSize.val)
  | .inr .SizeOverflow => some .sizeOverflow
  | _ => none

/-- **`controlError`**: the transcription is `controlError` after the kernel-error reading of
`validate_grid_final`, on every error. -/
theorem controlErrorGlue_controlError_final
    (error : ArrayControlKernel.ArrayControlKernelError ⊕ LayoutKernel.LayoutKernelError) :
    controlErrorGlue error = (gridErrorToTopologyLocal error).map controlError := by
  rcases error with (_ | _ | _ | _ | _ | _) | (_ | _ | _ | _ | _ | _ | _) <;> rfl

/-! ## Ranges at a coordinate -/

lemma getD_eq_getElem! (l : List ℕ) (i : ℕ) : l.getD i 0 = l[i]! := by
  simp [List.getD_eq_getElem?_getD, List.getElem!_eq_getElem?_getD]

/-- **`rangesAt`** (`Pencil::ranges_at` through `ranges_at_stored`): `rank_at`'s
`validate_rank_coords`, then `local_ranges` with the stored extents, the topology's grid and the
stored decomposition axes. -/
theorem rangesAt_final {N M : ℕ} (shapeF : Fin N → ℕ) (axesF : Fin M → Fin N)
    (gs grid coords axes : Slice Std.Usize) (out : Slice Std.I32)
    (ranges : Slice (core.ops.range.Range Std.Usize)) (shape : Slice Std.Usize)
    (hN : gs.length = N) (hM : axes.length = M) (hr : ranges.length = N) (hs : shape.length = N)
    (hg : grid.length = M) (hc : coords.length = M) (hout : out.length = M)
    (hgs : ∀ a : Fin N, (vals gs)[a.val]! = shapeF a)
    (haxes : ∀ t : Fin M, (vals axes)[t.val]! = (axesF t).val) :
    ∃ res, ArrayControlKernel.validate_rank_coords grid coords out = ok res ∧
      match res.1 with
      | .Err e => ∃ q, rankCoordsErrorToTopologyQuery e = some q ∧
          rangesAt 2147483647 shapeF (vals grid) (vals coords) axesF = .error (.topology q)
      | .Ok _ => ∃ lr, ScalarKernel.local_ranges gs grid coords axes ranges shape = ok lr ∧
          lr.1 = .Ok () ∧ ∃ f, rangesAt 2147483647 shapeF (vals grid) (vals coords) axesF = .ok f ∧
            rpairs lr.2.1 = List.ofFn f ∧ vals lr.2.2 = List.ofFn fun a => (f a).2 - (f a).1 := by
  obtain ⟨res, hres, hpost⟩ := rankAt_final grid coords out (fun _ => 0) (by omega) (by omega)
  refine ⟨res, hres, ?_⟩
  unfold rangesAt
  rcases hr1 : res.1 with u | e <;> rw [hr1] at hpost <;> dsimp only at hpost ⊢
  · obtain ⟨-, hok⟩ := hpost
    rw [hok]
    dsimp only
    have hnone := coordsError_of_rankAt_ok _ _ _ _ _ hok
    have hvalid : ∀ t : Fin M, (vals coords).getD t.val 0 < (vals grid).getD t.val 0 := by
      intro t
      have hgt : t.val < (vals grid).length := by have := t.isLt; rw [vals_length]; omega
      have hct : t.val < (vals coords).length := by have := t.isLt; rw [vals_length]; omega
      have := coordsError_none 2147483647 0 (vals grid) (vals coords) hnone t.val hgt hct
      simpa [List.getD, List.getElem?_eq_getElem hgt, List.getElem?_eq_getElem hct] using this
    obtain ⟨lr, hlr, hpost'⟩ := rangesFor_final shapeF (fun t => (vals grid).getD t.val 0)
      (fun t => (vals coords).getD t.val 0) axesF gs grid coords axes ranges shape hN hM hr hs hg hc
      hgs (fun t => (getD_eq_getElem! _ _).symm) (fun t => (getD_eq_getElem! _ _).symm) haxes
    rw [rangesFor_ok _ _ _ _ hvalid] at hpost' ⊢
    refine ⟨lr, hlr, ?_⟩
    rcases hlr1 : lr.1 with u' | e' <;> rw [hlr1] at hpost' <;> dsimp only at hpost'
    exact ⟨rfl, _, rfl, hpost'⟩
  · obtain ⟨q, hq, herr⟩ := hpost
    exact ⟨q, hq, by rw [herr]⟩

/-- **`Pencil.box`** (`Pencil::ranges_at`): for the slices of a pencil model `P` (extents, process
grid and decomposition) and coordinates `c`, `validate_rank_coords` accepts exactly a valid
coordinate (grid extents fit `i32`, as the topology's MPI extents do), and then `local_ranges`
writes the floor-rule box `P.box c` and its extents. -/
theorem box_final {N M : ℕ} (P : Pencil N M) (c : Fin M → ℕ)
    (gs grid coords axes : Slice Std.Usize) (out : Slice Std.I32)
    (ranges : Slice (core.ops.range.Range Std.Usize)) (shape : Slice Std.Usize)
    (hN : gs.length = N) (hM : axes.length = M) (hr : ranges.length = N) (hs : shape.length = N)
    (hg : grid.length = M) (hc : coords.length = M) (hout : out.length = M)
    (hgs : ∀ a : Fin N, (vals gs)[a.val]! = P.globalShape a)
    (hgrid : ∀ t : Fin M, (vals grid)[t.val]! = P.parts t)
    (hcoords : ∀ t : Fin M, (vals coords)[t.val]! = c t)
    (haxes : ∀ t : Fin M, (vals axes)[t.val]! = (P.dec t).val)
    (hparts : ∀ t, P.parts t ≤ 2147483647) :
    ∃ res, ArrayControlKernel.validate_rank_coords grid coords out = ok res ∧
      match res.1 with
      | .Err _ => ¬ P.Valid c
      | .Ok _ => P.Valid c ∧ ∃ lr, ScalarKernel.local_ranges gs grid coords axes ranges shape = ok lr ∧
          lr.1 = .Ok () ∧
          rpairs lr.2.1 = List.ofFn (fun a => ((P.box c).lo a, (P.box c).hi a)) ∧
          vals lr.2.2 = List.ofFn (P.box c).ext := by
  obtain ⟨res, hres, hpost⟩ := rangesAt_final P.globalShape P.dec gs grid coords axes out ranges
    shape hN hM hr hs hg hc hout hgs haxes
  refine ⟨res, hres, ?_⟩
  have hgridF : (fun t : Fin M => (vals grid).getD t.val 0) = P.parts :=
    funext fun t => by rw [getD_eq_getElem!, hgrid]
  have hcoordsF : (fun t : Fin M => (vals coords).getD t.val 0) = c :=
    funext fun t => by rw [getD_eq_getElem!, hcoords]
  rcases hr1 : res.1 with u | e <;> rw [hr1] at hpost <;> dsimp only at hpost ⊢
  · obtain ⟨lr, hlr, hok, f, hf, hro, hvs⟩ := hpost
    unfold rangesAt at hf
    cases hk : rankAt 2147483647 (vals grid) (vals coords) fun _ => 0 with
    | error q => rw [hk] at hf; cases hf
    | ok x =>
      rw [hk] at hf
      simp only [hgridF, hcoordsF] at hf
      have hnone := coordsError_of_rankAt_ok _ _ _ _ _ hk
      have hvalid : P.Valid c := fun t => by
        have hgt : t.val < (vals grid).length := by have := t.isLt; rw [vals_length]; omega
        have hct : t.val < (vals coords).length := by have := t.isLt; rw [vals_length]; omega
        have := coordsError_none 2147483647 0 (vals grid) (vals coords) hnone t.val hgt hct
        rw [← getElem!_pos (vals grid) t.val hgt, ← getElem!_pos (vals coords) t.val hct, hgrid t,
          hcoords t] at this
        exact this
      rw [rangesFor_box P c hvalid] at hf
      obtain rfl := (Except.ok.inj hf).symm
      exact ⟨hvalid, lr, hlr, hok, hro, by rw [hvs]; rfl⟩
  · obtain ⟨q, -, herr⟩ := hpost
    intro hvalid
    unfold rangesAt at herr
    have hnone : coordsError 2147483647 0 (vals grid) (vals coords) = none := by
      refine coordsError_none_of_lt _ _ _ _ fun t ht hct => ?_
      have htM : t < M := by simpa [hg] using ht
      rw [hgrid ⟨t, htM⟩, hcoords ⟨t, htM⟩]
      exact ⟨hvalid ⟨t, htM⟩, by have := hvalid ⟨t, htM⟩; have := hparts ⟨t, htM⟩; omega⟩
    have hk : rankAt 2147483647 (vals grid) (vals coords) (fun _ => 0) = .ok 0 := by
      unfold rankAt
      rw [ite_eq_right (by rw [vals_length, vals_length]; omega), hnone]
    rw [hk] at herr
    simp only at herr
    rw [rangesFor_ok _ _ _ _ (fun t => by
      rw [getD_eq_getElem!, getD_eq_getElem!, hgrid, hcoords]; exact hvalid t)] at herr
    cases herr

/-! ## `Pencil::new_permuted` -/

lemma getD_lt (l : List ℕ) (i d : ℕ) (h : i < l.length) : l.getD i d = l[i]! := by
  simp [List.getD, List.getElem?_eq_getElem h, getElem!_pos l i h]

lemma axes_lt_of_decompositionNew_ok (N M : ℕ) (axes stored : List ℕ)
    (h : decompositionNew N M axes = .ok stored) : stored = axes ∧ ∀ a ∈ axes, a < N := by
  unfold decompositionNew at h
  split_ifs at h
  cases hm : markAxes N (fun _ => false) axes with
  | some e => rw [hm] at h; cases h
  | none =>
    rw [hm] at h
    obtain rfl := (Except.ok.inj h).symm
    rw [markAxes_eq, PencilSpec.Spec.Array.ArrayConstruction.firstAxisError_none_iff] at hm
    exact ⟨rfl, hm.1⟩

/-- What `Pencil::new_permuted` runs, in its order, against `pencilNew`: the rank check, the
zero-extent check, the global product, `Decomposition::new` (rank check and `validate_axes`),
`rank_at`'s `validate_rank_coords`, `local_ranges`, `permute` and the local product. On success
the stored ranges, logical and memory shapes and local length are the box and layout of every
pencil model with these extents, grid, decomposition and permutation, at the rank's coordinates. -/
local macro "new_permuted_run%" n:term:max m:term:max gs:term:max axes:term:max grid:term:max
    coords:term:max seen:term:max out:term:max ranges:term:max shape:term:max
    permAxes:term:max : term =>
  `(∃ r1, TransposeKernel.validate_decomposition_rank $n $m = ok r1 ∧
    match r1 with
    | .Err _ => pencilNew Usize.max 2147483647 ($n).val ($m).val (vals $gs) (vals $axes)
        (vals $grid) (vals $coords) = some (.invalidDimensionRelation ($n).val ($m).val)
    | .Ok _ => ∃ r2, ArrayControlKernel.validate_grid_nonzero $gs = ok r2 ∧
      match r2 with
      | .Err e => ∃ a : Std.Usize, e = .ZeroExtent a ∧
          pencilNew Usize.max 2147483647 ($n).val ($m).val (vals $gs) (vals $axes) (vals $grid)
            (vals $coords) = some (.zeroGlobalExtent a.val)
      | .Ok _ => ∃ r3, LayoutKernel.checked_product $gs = ok r3 ∧
        match r3 with
        | .Err _ => pencilNew Usize.max 2147483647 ($n).val ($m).val (vals $gs) (vals $axes)
            (vals $grid) (vals $coords) = some .sizeOverflow
        | .Ok globalLen => globalLen.val = (vals $gs).prod ∧
          TransposeKernel.validate_decomposition_rank $n $m = ok (.Ok ()) ∧
          ∃ r5 seen', TransposeKernel.validate_axes $n $axes $seen = ok (r5, seen') ∧
          match r5 with
          | .Err e => ∃ ae, validateAxesErrorToSpec ($n).val e = some ae ∧
              pencilNew Usize.max 2147483647 ($n).val ($m).val (vals $gs) (vals $axes)
                (vals $grid) (vals $coords) = some (.invalidDecomposition ae)
          | .Ok _ => ∃ r6, ArrayControlKernel.validate_rank_coords $grid $coords $out = ok r6 ∧
            match r6.1 with
            | .Err e => ∃ q, rankCoordsErrorToTopologyQuery e = some q ∧
                pencilNew Usize.max 2147483647 ($n).val ($m).val (vals $gs) (vals $axes)
                  (vals $grid) (vals $coords) = some (.topology q)
            | .Ok _ => ∃ lr, ScalarKernel.local_ranges $gs $grid $coords $axes $ranges $shape =
                ok lr ∧ lr.1 = .Ok () ∧
              ∃ mem, LayoutKernel.permute_values core.marker.CopyUsize $permAxes lr.2.2 lr.2.2 =
                ok mem ∧
              ∃ r7, LayoutKernel.checked_product lr.2.2 = ok r7 ∧
              match r7 with
              | .Err _ => pencilNew Usize.max 2147483647 ($n).val ($m).val (vals $gs) (vals $axes)
                  (vals $grid) (vals $coords) = some .sizeOverflow
              | .Ok localLen => pencilNew Usize.max 2147483647 ($n).val ($m).val (vals $gs)
                  (vals $axes) (vals $grid) (vals $coords) = none ∧
                ∀ P : Pencil ($n).val ($m).val, (∀ a, P.globalShape a = (vals $gs)[a.val]!) →
                  (∀ t, P.parts t = (vals $grid)[t.val]!) →
                  (∀ t, (P.dec t).val = (vals $axes)[t.val]!) →
                  (∀ p, (P.perm p).val = (vals $permAxes)[p.val]!) →
                  P.Valid (fun t => (vals $coords)[t.val]!) ∧
                  rpairs lr.2.1 = List.ofFn (fun a =>
                    ((P.box fun t => (vals $coords)[t.val]!).lo a,
                      (P.box fun t => (vals $coords)[t.val]!).hi a)) ∧
                  vals lr.2.2 = List.ofFn (P.layout fun t => (vals $coords)[t.val]!).ext ∧
                  vals mem = List.ofFn (P.layout fun t => (vals $coords)[t.val]!).memExt ∧
                  localLen.val = (P.layout fun t => (vals $coords)[t.val]!).localLen)

/-- **`pencilNew`** (`Pencil::new_permuted::<N, M>`): see `new_permuted_run%`. The slices are the
constructor's `[_; N]` and `[_; M]` arrays (`seen = [false; N]`, MPI coordinates `[0; M]`, ranges and
shape `[_; N]`); `permAxes` holds the validated permutation's axes in memory order. -/
theorem pencilNew_final (n m : Std.Usize) (gs axes grid coords permAxes : Slice Std.Usize)
    (seen : Slice Bool) (out : Slice Std.I32) (ranges : Slice (core.ops.range.Range Std.Usize))
    (shape : Slice Std.Usize) (hn : gs.length = n.val) (hm : axes.length = m.val)
    (hg : grid.length = m.val) (hc : coords.length = m.val) (hseen : seen.length = n.val)
    (hout : out.length = m.val) (hr : ranges.length = n.val) (hs : shape.length = n.val)
    (hpl : permAxes.length = n.val) (hpv : ∀ p < n.val, (vals permAxes)[p]! < n.val) :
    new_permuted_run% n m gs axes grid coords seen out ranges shape permAxes := by
  set N := n.val
  set M := m.val
  rw [PencilSpec.Impl.Array.Transpose.Axes.validate_decomposition_rank_spec]
  refine ⟨_, rfl, ?_⟩
  by_cases rank : M = 0 ∨ N < M
  · rw [ite_eq_left rank]
    unfold pencilNew
    rw [ite_eq_left (by simpa using rank)]
  rw [ite_eq_right rank]
  dsimp only
  have hrank : ¬ (M = 0 ∨ M > N) := by simpa using rank
  obtain ⟨r2, h2, p2⟩ := validate_grid_nonzero_final gs
  refine ⟨r2, h2, ?_⟩
  rcases r2 with u2 | e2
  swap
  · obtain ⟨a, rfl, hz⟩ := p2
    refine ⟨a, rfl, ?_⟩
    unfold pencilNew
    rw [ite_eq_right hrank, hz]
  dsimp only at p2 ⊢
  obtain ⟨r3, h3, p3⟩ := PencilSpec.Impl.Array.Layout.Arithmetic.checked_product_final gs
  refine ⟨r3, h3, ?_⟩
  rcases r3 with gl | e3
  swap
  · obtain ⟨-, hnone⟩ := p3
    unfold pencilNew
    rw [ite_eq_right hrank, p2]
    dsimp only
    rw [hnone]
  dsimp only at p3 ⊢
  have hgl : gl.val = (vals gs).prod := by
    rw [checkedProduct_eq _ usize_max_pos] at p3
    split_ifs at p3
    exact (Option.some.inj p3).symm
  refine ⟨hgl, rfl, ?_⟩
  obtain ⟨r4, h4, p4⟩ := decompositionNew_final n m axes seen hseen
  rw [PencilSpec.Impl.Array.Transpose.Axes.validate_decomposition_rank_spec, ite_eq_right rank] at h4
  obtain rfl := (Result.ok_injective h4).symm
  dsimp only at p4
  obtain ⟨r5, seen', h5, p5⟩ := p4
  refine ⟨r5, seen', h5, ?_⟩
  rcases r5 with u5 | e5
  swap
  · obtain ⟨ae, hae, hdec⟩ := p5
    refine ⟨ae, hae, ?_⟩
    unfold pencilNew
    rw [ite_eq_right hrank, p2]
    dsimp only
    rw [p3]
    dsimp only
    rw [hdec]
  dsimp only at p5 ⊢
  obtain ⟨-, hbound⟩ := axes_lt_of_decompositionNew_ok N M (vals axes) (vals axes) p5
  have hb : ∀ t : Fin M, (vals axes).getD t.val N < N := fun t => by
    have ht : t.val < (vals axes).length := by have := t.isLt; rw [vals_length]; omega
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem ht]
    exact hbound _ (List.getElem_mem ht)
  set axesF : Fin M → Fin N := fun t => ⟨(vals axes).getD t.val N, hb t⟩
  set shapeF : Fin N → ℕ := fun a => (vals gs).getD a.val 0
  have hmodel : pencilNew Usize.max 2147483647 N M (vals gs) (vals axes) (vals grid) (vals coords) =
      match rangesAt 2147483647 shapeF (vals grid) (vals coords) axesF with
      | .error e => some e
      | .ok ranges => match checkedProduct Usize.max
          (List.ofFn fun a => (ranges a).2 - (ranges a).1) with
        | none => some .sizeOverflow
        | some _ => none := by
    unfold pencilNew
    rw [ite_eq_right hrank, p2]
    dsimp only
    rw [p3]
    dsimp only
    rw [p5]
    dsimp only
    rw [dite_eq_left hb]
    rfl
  obtain ⟨r6, h6, p6⟩ := rangesAt_final shapeF axesF gs grid coords axes out ranges shape hn hm hr
    hs hg hc hout (fun a => (getD_eq_getElem! _ _).symm)
    (fun t => by
      have ht : t.val < (vals axes).length := by have := t.isLt; rw [vals_length]; omega
      exact (getD_lt _ _ _ ht).symm)
  refine ⟨r6, h6, ?_⟩
  rw [hmodel]
  rcases hr6 : r6.1 with u6 | e6 <;> rw [hr6] at p6 <;> dsimp only at p6 ⊢
  swap
  · obtain ⟨q, hq, herr⟩ := p6
    exact ⟨q, hq, by rw [herr]⟩
  obtain ⟨lr, hlr, hlr1, f, hf, hro, hvs⟩ := p6
  refine ⟨lr, hlr, hlr1, ?_⟩
  have hsl : lr.2.2.length = N := by rw [← vals_length, hvs, List.length_ofFn]
  obtain ⟨mem, hmem, hmeml, hmemv⟩ := PencilSpec.Impl.Array.Layout.ViewAccess.permute_values_spec
    core.marker.CopyUsize permAxes lr.2.2 lr.2.2 (by omega)
    (fun p hp => by rw [hsl]; exact hpv p (by omega))
  refine ⟨mem, hmem, ?_⟩
  obtain ⟨r7, h7, p7⟩ := PencilSpec.Impl.Array.Layout.Arithmetic.checked_product_final lr.2.2
  refine ⟨r7, h7, ?_⟩
  rw [hf]
  dsimp only
  rw [← hvs]
  rcases r7 with ll | e7
  swap
  · obtain ⟨-, hnone⟩ := p7
    rw [hnone]
  dsimp only at p7 ⊢
  rw [p7]
  refine ⟨rfl, fun P hP1 hP2 hP3 hP4 => ?_⟩
  set c : Fin M → ℕ := fun t => (vals coords)[t.val]!
  -- The ranges are the box of `P` at `c`.
  have hshapeF : shapeF = P.globalShape := funext fun a => by
    simp only [shapeF]; rw [getD_eq_getElem!, hP1]
  have haxesF : axesF = P.dec := funext fun t => Fin.ext (by
    have ht : t.val < (vals axes).length := by have := t.isLt; rw [vals_length]; omega
    simp only [axesF]; rw [getD_lt _ _ _ ht, hP3])
  have hgridF : (fun t : Fin M => (vals grid).getD t.val 0) = P.parts :=
    funext fun t => by rw [getD_eq_getElem!, hP2]
  have hcoordsF : (fun t : Fin M => (vals coords).getD t.val 0) = c :=
    funext fun t => by rw [getD_eq_getElem!]
  unfold rangesAt at hf
  cases hk : rankAt 2147483647 (vals grid) (vals coords) fun _ => 0 with
  | error q => rw [hk] at hf; cases hf
  | ok x =>
  rw [hk] at hf
  simp only [hgridF, hcoordsF, hshapeF, haxesF] at hf
  have hnone := coordsError_of_rankAt_ok _ _ _ _ _ hk
  have hvalid : P.Valid c := fun t => by
    have hgt : t.val < (vals grid).length := by have := t.isLt; rw [vals_length]; omega
    have hct : t.val < (vals coords).length := by have := t.isLt; rw [vals_length]; omega
    have := coordsError_none 2147483647 0 (vals grid) (vals coords) hnone t.val hgt hct
    rw [← getElem!_pos (vals grid) t.val hgt, ← getElem!_pos (vals coords) t.val hct,
      ← hP2 t] at this
    exact this
  rw [rangesFor_box P c hvalid] at hf
  obtain rfl := (Except.ok.inj hf).symm
  have hext : vals lr.2.2 = List.ofFn (P.layout c).ext := by rw [hvs]; rfl
  refine ⟨hvalid, hro, hext, ?_, ?_⟩
  · refine List.ext_getElem? fun p => ?_
    by_cases hp : p < N
    · have hq := (P.perm ⟨p, hp⟩).isLt
      have hpa : (vals permAxes)[p]! = (P.perm ⟨p, hp⟩).val := (hP4 ⟨p, hp⟩).symm
      rw [vals, List.getElem?_map, hmemv p (by omega), hpa,
        List.getElem?_eq_getElem (show (P.perm ⟨p, hp⟩).val < lr.2.2.val.length by
          simp only [Slice.length] at hsl; omega), List.getElem?_ofFn]
      simp only [Option.map_some, hp, ↓reduceDIte]
      congr 1
      have := congrArg (fun l => l[(P.perm ⟨p, hp⟩).val]?) hext
      simp only [vals, List.getElem?_map, List.getElem?_ofFn, hq, ↓reduceDIte] at this
      rw [List.getElem?_eq_getElem (show (P.perm ⟨p, hp⟩).val < lr.2.2.val.length by
          simp only [Slice.length] at hsl; omega)] at this
      exact Option.some.inj this
    · rw [List.getElem?_eq_none (by rw [vals_length, hmeml, hsl]; omega),
        List.getElem?_eq_none (by simp; omega)]
  · rw [checkedProduct_eq _ usize_max_pos] at p7
    split_ifs at p7
    rw [← (Option.some.inj p7), hext, List.prod_ofFn]
    rfl

/-- **`pencilNewDefault`** (`Pencil::new_default`): `default_axes(N, [0; M])` writes the trailing
axes `N.saturating_sub(M) + t`, then `new` runs `new_permuted` with them and the identity
permutation (`permAxes`), as in `pencilNew_final`. -/
theorem pencilNewDefault_final (n m : Std.Usize) (axes0 gs grid coords permAxes : Slice Std.Usize)
    (seen : Slice Bool) (out : Slice Std.I32) (ranges : Slice (core.ops.range.Range Std.Usize))
    (shape : Slice Std.Usize) (hn : gs.length = n.val) (hm : axes0.length = m.val)
    (hg : grid.length = m.val) (hc : coords.length = m.val) (hseen : seen.length = n.val)
    (hout : out.length = m.val) (hr : ranges.length = n.val) (hs : shape.length = n.val)
    (hpl : permAxes.length = n.val) (hpv : ∀ p < n.val, (vals permAxes)[p]! < n.val) :
    ∃ axes, ScalarKernel.default_axes n axes0 = ok axes ∧
      vals axes = List.ofFn (fun t : Fin m.val => n.val - m.val + t.val) ∧
      pencilNewDefault Usize.max 2147483647 n.val m.val (vals gs) (vals grid) (vals coords) =
        pencilNew Usize.max 2147483647 n.val m.val (vals gs) (vals axes) (vals grid) (vals coords) ∧
      new_permuted_run% n m gs axes grid coords seen out ranges shape permAxes := by
  obtain ⟨axes, hrun, hval⟩ := default_axes_spec n axes0
  have hval' : vals axes = List.ofFn (fun t : Fin m.val => n.val - m.val + t.val) := by
    rw [hval]
    refine List.ext_getElem (by simp [hm]) fun k h1 h2 => ?_
    simp [hm]
  have hlen : axes.length = m.val := by rw [← vals_length, hval', List.length_ofFn]
  refine ⟨axes, hrun, hval', by rw [pencilNewDefault, hval'], ?_⟩
  exact pencilNew_final n m gs axes grid coords permAxes seen out ranges shape hn hlen hg hc hseen
    hout hr hs hpl hpv

end PencilSpec.Impl.Array.Construction.PencilNew
