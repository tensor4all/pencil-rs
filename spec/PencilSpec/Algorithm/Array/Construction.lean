import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Ring.List
import PencilSpec.Algorithm.Array.LayoutPreflight
import PencilSpec.Algorithm.Array.ArrayLayout
import PencilSpec.Spec.Array.ArrayConstruction

/-! The constructors of `axis.rs`, `decomposition.rs`, `topology.rs` and `pencil.rs`, loop by
loop. -/
namespace PencilSpec.Algorithm.Array.Construction

open Finset
open PencilSpec.Spec.Array.ArrayConstruction PencilSpec.Spec.Array.Collectives
open PencilSpec.Algorithm.Array.LayoutPreflight (headersEqual reductionsEqual reductionsEqual_iff)
open PencilSpec.Algorithm.Array.Preflight ArrayLayout

variable {N M k : ℕ}

/-! ## Axes -/

/-- `mark_axes`: `seen` holds one flag per dimension. -/
def markAxes (dimensions : ℕ) (seen : ℕ → Bool) : List ℕ → Option AxisValidationError
  | [] => none
  | axis :: rest =>
    if axis ≥ dimensions then some (.outOfBounds axis dimensions)
    else if seen axis then some (.duplicate axis)
    else markAxes dimensions (Function.update seen axis true) rest

lemma markAxes_append (dimensions : ℕ) (done rest : List ℕ) (seen : ℕ → Bool)
    (flags : ∀ a, seen a = true ↔ a ∈ done) (bound : ∀ a ∈ done, a < dimensions)
    (nodup : done.Nodup) :
    markAxes dimensions seen rest = firstAxisError dimensions (done ++ rest) := by
  induction rest generalizing done seen with
  | nil =>
    rw [List.append_nil]
    exact ((firstAxisError_none_iff dimensions done).mpr ⟨bound, nodup⟩).symm
  | cons axis rest ih =>
    have here : (done ++ axis :: rest)[done.length]! = axis := by simp
    have at_bad := firstAxisError_eq_at_bad_index dimensions (done ++ axis :: rest) done.length
      (by simp) (by simpa using bound) (by simpa using nodup)
    rw [here, List.take_left'] at at_bad
    swap
    · rfl
    unfold markAxes
    split_ifs with h1 h2
    · rw [at_bad (.inl h1), ite_eq_left h1]
    · rw [at_bad (.inr ((flags axis).mp h2)), ite_eq_right (not_le.mpr (not_le.mp h1))]
    · have fresh : axis ∉ done := fun h => h2 ((flags axis).mpr h)
      rw [ih (done ++ [axis]) (Function.update seen axis true) (fun a => ?_) (fun a ha => ?_)
        (List.nodup_append.mpr ⟨nodup, by simp, by simp; exact fun a ha h => fresh (h ▸ ha)⟩)]
      · simp
      · by_cases h : a = axis
        · subst h; simp
        · rw [Function.update_of_ne h, flags]; simp [h]
      · rcases List.mem_append.mp ha with h | h
        · exact bound a h
        · rw [List.mem_singleton.mp h]; exact not_le.mp h1

/-- `validate_axes`: all flags start clear. -/
theorem markAxes_eq (dimensions : ℕ) (axes : List ℕ) :
    markAxes dimensions (fun _ => false) axes = firstAxisError dimensions axes :=
  markAxes_append dimensions [] axes _ (by simp) (by simp) List.nodup_nil

/-- `scatter` and `write_inverse`: `out[axes[i]] = values[i]` for `i` in order. -/
def scatter {γ : Type} (axes : Fin M → Fin N) (values : Fin M → γ) (out : Fin N → γ) : Fin N → γ :=
  (List.finRange M).foldl (fun out i => Function.update out (axes i) (values i)) out

lemma scatter_foldl {γ : Type} (axes : Fin M → Fin N) (injective : Function.Injective axes)
    (values : Fin M → γ) (out : Fin N → γ) (l : List (Fin M)) (a : Fin N) :
    (∀ i ∈ l, axes i = a → l.foldl (fun out i => Function.update out (axes i) (values i)) out a =
      values i) ∧
    ((∀ i ∈ l, axes i ≠ a) →
      l.foldl (fun out i => Function.update out (axes i) (values i)) out a = out a) := by
  induction l using List.reverseRecOn with
  | nil => simp
  | append_singleton l j ih =>
    simp only [List.foldl_append, List.foldl_cons, List.foldl_nil]
    constructor
    · intro i hi eq
      by_cases h : axes j = a
      · obtain rfl : i = j := injective (eq.trans h.symm)
        rw [← h, Function.update_self]
      · rw [Function.update_of_ne (Ne.symm h)]
        refine ih.1 i ?_ eq
        rcases List.mem_append.mp hi with hi | hi
        · exact hi
        · exact absurd (List.mem_singleton.mp hi ▸ eq) h
    · intro none
      rw [Function.update_of_ne (Ne.symm (none j (by simp)))]
      exact ih.2 fun i hi => none i (by simp [hi])

lemma scatter_at {γ : Type} (axes : Fin M → Fin N) (injective : Function.Injective axes)
    (values : Fin M → γ) (out : Fin N → γ) (i : Fin M) :
    scatter axes values out (axes i) = values i :=
  (scatter_foldl axes injective values out _ (axes i)).1 i (List.mem_finRange i) rfl

lemma scatter_off {γ : Type} (axes : Fin M → Fin N) (injective : Function.Injective axes)
    (values : Fin M → γ) (out : Fin N → γ) (a : Fin N) (h : ∀ i, axes i ≠ a) :
    scatter axes values out a = out a :=
  (scatter_foldl axes injective values out _ a).2 fun i _ => h i

/-- A search for the topology axis of a spatial axis finds what the scatter loop wrote. -/
lemma scatter_find {γ : Type} (axes : Fin M → Fin N) (injective : Function.Injective axes)
    (values : Fin M → γ) (out : Fin N → γ) (a : Fin N) : scatter axes values out a =
      match (List.finRange M).find? (fun i => decide (axes i = a)) with
      | some i => values i
      | none => out a := by
  cases h : (List.finRange M).find? (fun i => decide (axes i = a)) with
  | some i =>
    have eq : axes i = a := by simpa using List.find?_some h
    rw [← eq, scatter_at axes injective]
  | none =>
    refine scatter_off axes injective values out a fun i eq => ?_
    have := List.find?_eq_none.mp h i (List.mem_finRange i)
    simp [eq] at this

/-- `Decomposition::complete_process_grid`: ones, then the grid extents. -/
theorem completeProcessGrid_eq (axes : Fin M → Fin N) (injective : Function.Injective axes)
    (grid : Fin M → ℕ) : scatter axes grid (fun _ => 1) = completeProcessGrid axes grid := by
  funext a; rw [scatter_find axes injective]; rfl

/-- `Decomposition::complete_process_coords`: zeros, then the coordinates. -/
theorem completeProcessCoords_eq (axes : Fin M → Fin N) (injective : Function.Injective axes)
    (coords : Fin M → ℕ) :
    scatter axes coords (fun _ => 0) = completeProcessCoords axes coords := by
  funext a; rw [scatter_find axes injective]; rfl

/-- `SpatialAxis::new`. -/
def spatialAxisNew (dimensions index : ℕ) : Except AxisValidationError ℕ :=
  if index < dimensions then .ok index else .error (.outOfBounds index dimensions)

theorem spatialAxisNew_eq (dimensions index : ℕ) :
    spatialAxisNew dimensions index = validateSpatialAxis dimensions index := rfl

/-- `logical_to_memory` of a validated permutation, as `write_inverse` fills it. -/
def logicalToMemory (perm : Equiv.Perm (Fin N)) (out : Fin N → Fin N) : Fin N → Fin N :=
  scatter perm id out

/-- `inverse_position`, `permute` and `unpermute` of `AxisPermutation`. -/
theorem logicalToMemory_eq (perm : Equiv.Perm (Fin N)) (out : Fin N → Fin N) :
    logicalToMemory perm out = inversePosition perm := by
  funext a
  have := scatter_at perm perm.injective id out (perm.symm a)
  rwa [Equiv.apply_symm_apply] at this

theorem unpermute_eq {γ : Type} (perm : Equiv.Perm (Fin N)) (out : Fin N → Fin N)
    (memory : Fin N → γ) :
    (fun a => memory (logicalToMemory perm out a)) = unpermute perm memory := by
  rw [logicalToMemory_eq]; rfl

/-- `Decomposition::new`: the rank, then the axes. -/
def decompositionNew (N M : ℕ) (axes : List ℕ) : Except AxisValidationError (List ℕ) :=
  if M = 0 ∨ M > N then .error (.invalidDecompositionRank N M)
  else match markAxes N (fun _ => false) axes with
    | some e => .error e
    | none => .ok axes

theorem decompositionNew_eq (N M : ℕ) (axes : List ℕ) (len : axes.length = M) :
    decompositionNew N M axes = (validateDecomposition N M axes len).map
      fun d => List.ofFn fun t => (d.1 t).val := by
  unfold decompositionNew validateDecomposition validateDecompositionRank
  rw [markAxes_eq]
  by_cases rank : M = 0 ∨ N < M
  · rw [ite_eq_left rank, ite_eq_left rank]; rfl
  rw [ite_eq_right rank, ite_eq_right rank]
  dsimp only
  split
  · rename_i e h
    split
    · rename_i e' h'; rw [h] at h'; cases h'; rfl
    · rename_i h'; rw [h] at h'; cases h'
  · rename_i h
    split
    · rename_i e' h'; rw [h] at h'; cases h'
    · simp only [Except.map]
      congr 1
      apply List.ext_getElem
      · simp [len]
      · intro i h1 h2; simp

/-! ## Checked products -/

/-- `checked_product`: a zero gives zero, even when a prefix would overflow. -/
def checkedProduct (usizeMax : ℕ) (values : List ℕ) : Option ℕ :=
  if values.any (· == 0) then some 0
  else values.foldlM (fun product value =>
    if product * value ≤ usizeMax then some (product * value) else none) 1

lemma checkedProduct_eq (usizeMax : ℕ) (pos : 0 < usizeMax) (values : List ℕ) :
    checkedProduct usizeMax values =
      if usizeMax < values.prod then none else some values.prod := by
  unfold checkedProduct
  by_cases zero : 0 ∈ values
  · have product : values.prod = 0 := List.prod_eq_zero_iff.mpr zero
    rw [ite_eq_left (by simpa using zero), product]; simp
  rw [ite_eq_right (by simpa using fun h => zero h)]
  suffices h : ∀ acc, 0 < acc → acc ≤ usizeMax → values.foldlM (fun product value =>
      if product * value ≤ usizeMax then some (product * value) else none) acc =
        if usizeMax < acc * values.prod then none else some (acc * values.prod) by
    simpa using h 1 Nat.one_pos pos
  induction values with
  | nil => intro acc _ h; simp [not_lt.mpr h]
  | cons v vs ih =>
    intro acc hacc _
    have hv : 0 < v := Nat.pos_of_ne_zero fun h => zero (by simp [h])
    have hvs : 0 < vs.prod := Nat.pos_of_ne_zero fun h =>
      zero (List.mem_cons_of_mem _ (List.prod_eq_zero_iff.mp h))
    rw [List.foldlM_cons, List.prod_cons]
    by_cases fits : acc * v ≤ usizeMax
    · rw [ite_eq_left fits]
      simp only [Option.bind_eq_bind, Option.bind_some]
      rw [ih (fun h => zero (by simp [h])) _ (Nat.mul_pos hacc hv) fits, Nat.mul_assoc]
    · rw [ite_eq_right fits]
      have : usizeMax < acc * (v * vs.prod) := by
        rw [← Nat.mul_assoc]
        exact lt_of_lt_of_le (not_le.mp fits) (Nat.le_mul_of_pos_right _ hvs)
      rw [ite_eq_left this]; rfl

/-- The loop for the first zero extent. -/
def zeroFrom (axis : ℕ) : List ℕ → Option ℕ
  | [] => none
  | extent :: rest => if extent = 0 then some axis else zeroFrom (axis + 1) rest

lemma zeroFrom_eq (axis : ℕ) (extents : List ℕ) :
    zeroFrom axis extents = (firstZeroAxis extents).map (axis + ·) := by
  induction extents generalizing axis with
  | nil => rfl
  | cons e es ih =>
    cases e with
    | zero => rfl
    | succ n =>
      simp only [zeroFrom, firstZeroAxis, Nat.succ_ne_zero, ite_false, ih, Option.map_map]
      congr 1; funext i; simp only [Function.comp]; omega

/-! ## Topology -/

/-- `MpiTopology::validate_grid`: `validate_grid_nonzero`, `checked_product`, then
`validate_grid_dims_against_comm`. -/
def gridError (usizeMax countMax : ℕ) (grid : List ℕ) (communicatorSize : ℤ) :
    Option TopologyLocalError :=
  match zeroFrom 0 grid with
  | some axis => some (.zeroExtent axis)
  | none => match checkedProduct usizeMax grid with
    | none => some .sizeOverflow
    | some size =>
      if communicatorSize < 0 then some .countOverflow
      else if size ≠ communicatorSize.toNat then
        some (.communicatorSizeMismatch size communicatorSize.toNat)
      else if grid.any fun extent => decide (extent > countMax) then some .countOverflow
      else none

theorem gridError_eq (usizeMax countMax : ℕ) (pos : 0 < usizeMax) (grid : List ℕ)
    (communicatorSize : ℤ) : gridError usizeMax countMax grid communicatorSize =
      validateGridLocal usizeMax countMax grid communicatorSize := by
  unfold gridError validateGridLocal
  rw [zeroFrom_eq, checkedProduct_eq usizeMax pos]
  cases firstZeroAxis grid with
  | some axis => simp
  | none =>
    by_cases big : usizeMax < grid.prod <;> simp [big]

/-- `control_error` and the conversion of `GeometryError`, for the errors of `validate_grid`. -/
def controlError : TopologyLocalError → PublicTopologyError
  | .zeroExtent axis => .zeroExtent axis
  | .sizeOverflow => .sizeOverflow
  | .countOverflow => .countOverflow
  | .communicatorSizeMismatch gridSize communicatorSize =>
    .communicatorSizeMismatch gridSize communicatorSize

/-- `MpiTopology::new` up to the creation of the Cartesian communicator. `dimensions` is `M` on each
rank: different instantiations may meet in one call. -/
def topologyNew [NeZero k] (usizeMax countMax : ℕ) (interCommunicator : Bool)
    (dimensions : Fin k → ℕ) (communicatorSize : ℤ) (grids : Fin k → List ℕ) (r : Fin k) :
    Except PublicTopologyError (List ℕ) :=
  if interCommunicator then .error .interCommunicatorUnsupported
  else if univ.inf' univ_nonempty dimensions ≠ univ.sup' univ_nonempty dimensions then
    .error .inconsistentDimensions
  else if dimensions r = 0 then .error .zeroDimensions
  else if countMax < dimensions r then .error .countOverflow
  else
    let local_ := fun s => gridError usizeMax countMax (grids s) communicatorSize
    if ¬ collectiveValid (univ_nonempty (α := Fin k)) (fun s => (local_ s).isNone) then
      match local_ r with
      | some e => .error (controlError e)
      | none => .error .collectivePreconditionFailed
    else if ¬ reductionsEqual grids (dimensions r) then .error .inconsistentProcessGrid
    else .ok (grids r)

/-- **`topologyNewOutcome`** and **`TopologyNewError.toPublic`**: the constructor returns the
specified outcome with its public error. -/
theorem topologyNew_eq [NeZero k] (usizeMax countMax : ℕ) (pos : 0 < usizeMax)
    (interCommunicator : Bool) (dimensions : Fin k → ℕ) (communicatorSize : ℤ)
    (grids : Fin k → List ℕ) (len : ∀ r, (grids r).length = dimensions r) :
    topologyNew usizeMax countMax interCommunicator dimensions communicatorSize grids =
      fun r => match topologyNewOutcome usizeMax countMax interCommunicator dimensions
          communicatorSize grids len r with
        | .error e => .error e.toPublic
        | .ok grid => .ok grid := by
  funext r
  unfold topologyNew topologyNewOutcome
  cases interCommunicator with
  | true => rfl
  | false =>
    simp only [Bool.false_eq_true, ite_false]
    have agree : univ.inf' univ_nonempty dimensions = univ.sup' univ_nonempty dimensions ↔
        CollectiveAgree univ dimensions true := by
      rw [inf'_eq_sup'_iff univ_nonempty dimensions]; simp [CollectiveAgree]
    by_cases same : CollectiveAgree univ dimensions true
    swap
    · rw [ite_eq_left (mt agree.mp same), ite_eq_right same]; rfl
    rw [ite_eq_right (not_not.mpr (agree.mpr same)), ite_eq_left same]
    have all (s : Fin k) : dimensions s = dimensions r := same.mp rfl s (mem_univ s) r (mem_univ r)
    simp only [all, exists_const]
    by_cases zero : dimensions r = 0
    · rw [ite_eq_left zero, ite_eq_left zero]; rfl
    rw [ite_eq_right zero, ite_eq_right zero]
    by_cases large : countMax < dimensions r
    · rw [ite_eq_left large, ite_eq_left large]; rfl
    rw [ite_eq_right large, ite_eq_right large]
    simp only [gridError_eq usizeMax countMax pos]
    have valid : collectiveValid (univ_nonempty (α := Fin k)) (fun s =>
        (validateGridLocal usizeMax countMax (grids s) communicatorSize).isNone) = true ↔
        CollectiveAllValid univ (fun s => decide
          (validateGridLocal usizeMax countMax (grids s) communicatorSize = none)) true := by
      rw [collectiveValid_iff]
      simp [CollectiveAllValid, Option.isNone_iff_eq_none]
    by_cases good : CollectiveAllValid univ (fun s => decide
        (validateGridLocal usizeMax countMax (grids s) communicatorSize = none)) true
    · rw [ite_eq_right (not_not.mpr (valid.mpr good)), ite_eq_left good]
      have equal := reductionsEqual_iff grids (dimensions r) fun s => (len s).trans (all s)
      by_cases grid : CollectiveAgree univ grids true
      · rw [ite_eq_right (not_not.mpr (equal.mpr grid)), ite_eq_left grid]
      · rw [ite_eq_left (mt equal.mp grid), ite_eq_right grid]; rfl
    · rw [ite_eq_left (mt valid.mp good), ite_eq_right good]
      cases validateGridLocal usizeMax countMax (grids r) communicatorSize with
      | none => rfl
      | some e => cases e <;> rfl

/-- `check_rank_coords_valid`. -/
def coordsError (countMax axis : ℕ) : List ℕ → List ℕ → Option TopologyQueryError
  | extent :: grid, coordinate :: coords =>
    if coordinate ≥ extent then some (.coordinateOutOfBounds axis coordinate extent)
    else if coordinate > countMax then some .countOverflow
    else coordsError countMax (axis + 1) grid coords
  | _, _ => none

/-- `MpiTopology::rank_at`; `rankOf` is the native map from coordinates to a rank. -/
def rankAt (countMax : ℕ) (grid coords : List ℕ) (rankOf : List ℕ → ℤ) :
    Except TopologyQueryError ℤ :=
  if coords.length ≠ grid.length then .error .lengthMismatch
  else match coordsError countMax 0 grid coords with
    | some e => .error e
    | none => .ok (rankOf coords)

lemma coordsError_eq (countMax axis : ℕ) (grid coords : List ℕ)
    (len : coords.length = grid.length) :
    coordsError countMax axis grid coords = validateRankCoordsAux countMax axis grid coords := by
  induction grid generalizing coords axis with
  | nil => cases coords with
    | nil => rfl
    | cons => simp at len
  | cons e es ih => cases coords with
    | nil => simp at len
    | cons c cs =>
      simp only [coordsError, validateRankCoordsAux, ge_iff_le, gt_iff_lt]
      rw [ih _ _ (by simpa using len)]

/-- **`rankAtOutcome`.** -/
theorem rankAt_eq (countMax : ℕ) (grid coords : List ℕ) (rankOf : List ℕ → ℤ) :
    rankAt countMax grid coords rankOf = rankAtOutcome countMax grid coords rankOf := by
  unfold rankAt rankAtOutcome
  by_cases len : coords.length = grid.length
  · rw [ite_eq_right (not_not.mpr len), dite_eq_left len, coordsError_eq _ _ _ _ len]
    unfold validateRankCoords; rw [ite_eq_left len.symm]
    cases validateRankCoordsAux countMax 0 grid coords <;> rfl
  · rw [ite_eq_left len, dite_eq_right len]

/-! ## Pencils -/

/-- `local_ranges_for`: every axis starts whole, then each topology axis cuts its spatial axis. The
extent and coordinate checks of this loop repeat those of `rank_at`. -/
def rangesFor (shape : Fin N → ℕ) (grid coords : Fin M → ℕ) (axes : Fin M → Fin N) :
    Except PencilValidationError (Fin N → ℕ × ℕ) :=
  (List.finRange M).foldlM (fun ranges t =>
    if grid t = 0 ∨ coords t ≥ grid t then .error .sizeOverflow
    else .ok (Function.update ranges (axes t)
      (partStart (shape (axes t)) (grid t) (coords t),
        partEnd (shape (axes t)) (grid t) (coords t))))
    fun a => (0, shape a)

lemma rangesFor_ok (shape : Fin N → ℕ) (grid coords : Fin M → ℕ) (axes : Fin M → Fin N)
    (valid : ∀ t, coords t < grid t) : rangesFor shape grid coords axes =
      .ok (scatter axes (fun t => (partStart (shape (axes t)) (grid t) (coords t),
        partEnd (shape (axes t)) (grid t) (coords t))) fun a => (0, shape a)) := by
  unfold rangesFor scatter
  generalize (fun a => ((0, shape a) : ℕ × ℕ)) = out
  induction List.finRange M generalizing out with
  | nil => rfl
  | cons t ts ih =>
    rw [List.foldlM_cons, List.foldl_cons,
      ite_eq_right (by have := valid t; omega)]
    exact ih _

/-- `Pencil::ranges_at`: the coordinates are checked by `rank_at`. -/
def rangesAt (countMax : ℕ) (shape : Fin N → ℕ) (grid coords : List ℕ) (axes : Fin M → Fin N) :
    Except PencilValidationError (Fin N → ℕ × ℕ) :=
  match rankAt countMax grid coords fun _ => 0 with
  | .error e => .error (.topology e)
  | .ok _ => rangesFor shape (fun t => grid.getD t.val 0) (fun t => coords.getD t.val 0) axes

lemma coordsError_none (countMax axis : ℕ) (grid coords : List ℕ)
    (ok : coordsError countMax axis grid coords = none) (t : ℕ) (hg : t < grid.length)
    (hc : t < coords.length) : coords[t] < grid[t] := by
  induction grid generalizing coords axis t with
  | nil => simp at hg
  | cons e es ih => cases coords with
    | nil => simp at hc
    | cons c cs =>
      unfold coordsError at ok
      split_ifs at ok with h1 h2
      cases t with
      | zero => exact not_le.mp h1
      | succ t => exact ih _ _ ok t (by simpa using hg) (by simpa using hc)

/-- **`pencilRangesAtOutcome`.** -/
theorem rangesAt_eq (countMax : ℕ) (shape : Fin N → ℕ) (grid coords : List ℕ)
    (hGrid : grid.length = M) (hCoords : coords.length = M)
    (axes : {f : Fin M → Fin N // Function.Injective f}) :
    rangesAt countMax shape grid coords axes.1 =
      pencilRangesAtOutcome countMax N M shape grid hGrid axes coords hCoords := by
  have len : coords.length = grid.length := hCoords.trans hGrid.symm
  unfold rangesAt pencilRangesAtOutcome
  rw [rankAt]
  rw [ite_eq_right (not_not.mpr len)]
  unfold validateRankCoords
  rw [ite_eq_left len.symm, ← coordsError_eq _ _ _ _ len]
  cases h : coordsError countMax 0 grid coords with
  | some e => rfl
  | none =>
    dsimp only
    have valid (t : Fin M) : coords.getD t.val 0 < grid.getD t.val 0 := by
      have hg : t.val < grid.length := hGrid ▸ t.isLt
      have hc : t.val < coords.length := hCoords ▸ t.isLt
      simpa [List.getD, List.getElem?_eq_getElem hg, List.getElem?_eq_getElem hc] using
        coordsError_none countMax 0 grid coords h t.val hg hc
    rw [rangesFor_ok _ _ _ _ valid]
    congr 1
    funext a
    rw [scatter_find axes.1 axes.2]
    cases found : (List.finRange M).find? (fun t => decide (axes.1 t = a)) with
    | none => rfl
    | some t =>
      have eq : axes.1 t = a := by simpa using List.find?_some found
      have hg : t.val < grid.length := hGrid ▸ t.isLt
      have hc : t.val < coords.length := hCoords ▸ t.isLt
      simp [partStart, partEnd, eq, List.getD, List.getElem?_eq_getElem hg,
        List.getElem?_eq_getElem hc]

/-- A block is never longer than its axis. -/
lemma rangesAt_size (countMax : ℕ) (shape : Fin N → ℕ) (grid coords : List ℕ)
    (hGrid : grid.length = M) (hCoords : coords.length = M) (axes : Fin M → Fin N)
    (injective : Function.Injective axes) (ranges : Fin N → ℕ × ℕ)
    (ok : rangesAt countMax shape grid coords axes = .ok ranges) (a : Fin N) :
    (ranges a).2 - (ranges a).1 ≤ shape a := by
  unfold rangesAt rankAt at ok
  rw [ite_eq_right (not_not.mpr (hCoords.trans hGrid.symm))] at ok
  cases h : coordsError countMax 0 grid coords with
  | some e => rw [h] at ok; cases ok
  | none =>
    rw [h] at ok
    dsimp only at ok
    have valid (t : Fin M) : coords.getD t.val 0 < grid.getD t.val 0 := by
      have hg : t.val < grid.length := hGrid ▸ t.isLt
      have hc : t.val < coords.length := hCoords ▸ t.isLt
      simpa [List.getD, List.getElem?_eq_getElem hg, List.getElem?_eq_getElem hc] using
        coordsError_none countMax 0 grid coords h t.val hg hc
    rw [rangesFor_ok _ _ _ _ valid] at ok
    obtain rfl := Except.ok.inj ok
    by_cases cut : ∃ t, axes t = a
    · obtain ⟨t, rfl⟩ := cut
      rw [scatter_at axes injective]
      exact le_trans (Nat.sub_le _ _)
        (partEnd_le_length _ _ _ (Nat.zero_lt_of_lt (valid t)) (valid t))
    · rw [scatter_off axes injective _ _ a (not_exists.mp cut)]; simp

/-- `Pencil::new_permuted`. A permutation is validated before, by its own constructor. `coords` are
the coordinates of the calling rank. For `M` axes, which Rust's array type guarantees, the last
branch is unreachable: `Decomposition::new` returns `M` axes below `N`. -/
def pencilNew (usizeMax countMax N M : ℕ) (shape axes grid coords : List ℕ) :
    Option PencilValidationError :=
  if M = 0 ∨ M > N then some (.invalidDimensionRelation N M)
  else match zeroFrom 0 shape with
    | some axis => some (.zeroGlobalExtent axis)
    | none => match checkedProduct usizeMax shape with
      | none => some .sizeOverflow
      | some _ => match decompositionNew N M axes with
        | .error e => some (.invalidDecomposition e)
        | .ok stored =>
          if h : ∀ t : Fin M, stored.getD t.val N < N then
            match rangesAt countMax (fun a : Fin N => shape.getD a.val 0) grid coords
                (fun t : Fin M => ⟨stored.getD t.val N, h t⟩) with
            | .error e => some e
            | .ok ranges =>
              match checkedProduct usizeMax
                  (List.ofFn fun a => (ranges a).2 - (ranges a).1) with
              | none => some .sizeOverflow
              | some _ => none
          else some .sizeOverflow

/-- **`pencilNewPermutedOutcome`**, with `validatePencilNew`: the same first error, or none. -/
theorem pencilNew_eq (usizeMax countMax N M : ℕ) (pos : 0 < usizeMax)
    (shape axes grid coords : List ℕ) (hShape : shape.length = N) (hAxes : axes.length = M)
    (hGrid : grid.length = M) (hCoords : coords.length = M) :
    pencilNew usizeMax countMax N M shape axes grid coords =
      pencilNewPermutedOutcome usizeMax countMax N M shape axes hShape hAxes grid coords hGrid
        hCoords := by
  unfold pencilNew pencilNewPermutedOutcome validatePencilNew
  rw [zeroFrom_eq, checkedProduct_eq usizeMax pos, decompositionNew_eq N M axes hAxes]
  by_cases rank : M = 0 ∨ N < M
  · rw [ite_eq_left rank, ite_eq_left rank]
  rw [ite_eq_right rank, ite_eq_right rank]
  cases firstZeroAxis shape with
  | some axis => simp
  | none =>
    simp only [Option.map_none]
    by_cases big : usizeMax < shape.prod
    · rw [ite_eq_left big, ite_eq_left big]
    rw [ite_eq_right big, ite_eq_right big]
    cases validateDecomposition N M axes hAxes with
    | error e => rfl
    | ok d =>
      simp only [Except.map]
      have entry (t : Fin M) : (List.ofFn fun t => (d.1 t).val).getD t.val N = (d.1 t).val := by
        simp [List.getD]
      rw [dite_eq_left fun t => by rw [entry]; exact (d.1 t).isLt]
      have same : (fun t : Fin M => (⟨(List.ofFn fun t => (d.1 t).val).getD t.val N,
          by rw [entry]; exact (d.1 t).isLt⟩ : Fin N)) = d.1 := funext fun t => Fin.ext (entry t)
      have extents : (fun a : Fin N => shape.getD a.val 0) =
          fun a : Fin N => shape[a.val]'(by rw [hShape]; exact a.isLt) := by
        funext a
        simp [List.getD, List.getElem?_eq_getElem (show a.val < shape.length from hShape ▸ a.isLt)]
      rw [same, extents]
      have spec := rangesAt_eq countMax (fun a : Fin N =>
          shape[a.val]'(by rw [hShape]; exact a.isLt))
        grid coords hGrid hCoords d
      have rhs : ∀ x, x = pencilRangesAtOutcome countMax N M
          (fun a : Fin N => shape[a.val]'(by rw [hShape]; exact a.isLt)) grid hGrid d coords
              hCoords →
          (match x with
            | .error e => some e
            | .ok ranges => match checkedProduct usizeMax
                (List.ofFn fun a => (ranges a).2 - (ranges a).1) with
              | none => some PencilValidationError.sizeOverflow
              | some _ => none) = match x with
            | .error e => some e
            | .ok _ => none := by
        intro x hx
        cases x with
        | error e => rfl
        | ok ranges =>
          have fits : (List.ofFn fun a => (ranges a).2 - (ranges a).1).prod ≤ shape.prod := by
            have sizes := rangesAt_size countMax _ grid coords hGrid hCoords d.1 d.2 ranges
              (spec.trans hx.symm)
            have whole : shape = List.ofFn fun a : Fin N =>
                shape[a.val]'(by rw [hShape]; exact a.isLt) := by
              apply List.ext_getElem <;> simp [hShape]
            rw [List.prod_ofFn]
            conv_rhs => rw [whole, List.prod_ofFn]
            exact Finset.prod_le_prod fun a _ => sizes a
          dsimp only
          rw [checkedProduct_eq usizeMax pos, ite_eq_right (by omega)]
      rw [spec]
      exact rhs _ rfl

/-- **`pencilNewOutcome`** and **`pencilReconfiguredOutcome`**: `new` passes the identity
permutation, and `reconfigured` the topology of the old pencil, to the same constructor. -/
theorem pencilNew_eq_new (usizeMax countMax N M : ℕ) (pos : 0 < usizeMax)
    (shape axes grid coords : List ℕ) (hShape : shape.length = N) (hAxes : axes.length = M)
    (hGrid : grid.length = M) (hCoords : coords.length = M) :
    pencilNew usizeMax countMax N M shape axes grid coords =
      pencilNewOutcome usizeMax countMax N M shape axes hShape hAxes grid coords hGrid hCoords ∧
    pencilNew usizeMax countMax N M shape axes grid coords =
      pencilReconfiguredOutcome usizeMax countMax N M shape axes hShape hAxes grid coords hGrid
        hCoords :=
  ⟨pencilNew_eq usizeMax countMax N M pos shape axes grid coords hShape hAxes hGrid hCoords,
    pencilNew_eq usizeMax countMax N M pos shape axes grid coords hShape hAxes hGrid hCoords⟩

/-- `Pencil::new_default`: the trailing axes `N.saturating_sub(M) + t`. -/
def pencilNewDefault (usizeMax countMax N M : ℕ) (shape grid coords : List ℕ) :
    Option PencilValidationError :=
  pencilNew usizeMax countMax N M shape (List.ofFn fun t : Fin M => N - M + t.val) grid coords

/-- **`pencilNewDefaultOutcome`**, with `defaultDecomposition`. -/
theorem pencilNewDefault_eq (usizeMax countMax N M : ℕ) (pos : 0 < usizeMax)
    (shape grid coords : List ℕ) (hShape : shape.length = N) (hGrid : grid.length = M)
    (hCoords : coords.length = M) : pencilNewDefault usizeMax countMax N M shape grid coords =
      pencilNewDefaultOutcome usizeMax countMax N M shape hShape grid coords hGrid hCoords := by
  have axes : (List.ofFn fun t : Fin M => N - M + t.val) = defaultDecomposition N M := by
    apply List.ext_getElem <;> simp [defaultDecomposition]
  unfold pencilNewDefault pencilNewDefaultOutcome
  rw [axes]
  exact pencilNew_eq usizeMax countMax N M pos shape _ grid coords hShape _ hGrid hCoords

end PencilSpec.Algorithm.Array.Construction
