import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.BigOperators.GroupWithZero.List
import Mathlib.Data.Fin.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Data.Fintype.Basic
import Mathlib.Data.List.Basic
import Mathlib.Data.List.Forall2
import Mathlib.Data.List.Nodup
import Mathlib.Data.List.Find
import Mathlib.Data.List.OfFn
import Mathlib.Logic.Equiv.Basic
import PencilSpec.Spec.Distribution
import PencilSpec.Spec.Collectives

/-!
# Public array construction and topology contracts

The validators in this module follow the public constructor order in
`crates/pencil-array/src/axis.rs`, `decomposition.rs`, `topology.rs`, and
`pencil.rs`. The checked-product and topology-query behavior follows
`checked.rs`, `extra_shape.rs`, and `array_control_kernel.rs`. Native MPI calls
and post-FFI communicator checks remain outside this pure specification.
-/
namespace PencilSpec.Spec.ArrayConstruction

open PencilSpec.Spec.Distribution
open PencilSpec.Spec.Collectives

inductive AxisValidationError where
  | outOfBounds (axis dimensions : Nat)
  | duplicate (axis : Nat)
  | invalidDecompositionRank (spatial topology : Nat)
  deriving DecidableEq, Repr

def validateSpatialAxis (dimensions axis : Nat) : Except AxisValidationError Nat :=
  if axis < dimensions then .ok axis else .error (.outOfBounds axis dimensions)

private def firstAxisErrorAux (dimensions : Nat) (seen : List Nat) :
    List Nat → Option AxisValidationError
  | [] => none
  | axis :: rest =>
    if dimensions ≤ axis then some (.outOfBounds axis dimensions)
    else if axis ∈ seen then some (.duplicate axis)
    else firstAxisErrorAux dimensions (axis :: seen) rest

def firstAxisError (dimensions : Nat) (axes : List Nat) : Option AxisValidationError :=
  firstAxisErrorAux dimensions [] axes

theorem firstAxisErrorAux_none_iff (dimensions : Nat) (seen axes : List Nat) :
    firstAxisErrorAux dimensions seen axes = none ↔
      (∀ axis ∈ axes, axis < dimensions) ∧
      (∀ axis ∈ axes, axis ∉ seen) ∧ axes.Nodup := by
  induction axes generalizing seen with
  | nil => simp [firstAxisErrorAux]
  | cons axis rest ih =>
    simp only [firstAxisErrorAux]
    by_cases hbound : dimensions ≤ axis
    · simp [hbound]
    · by_cases hseen : axis ∈ seen
      · simp [hbound, hseen]
      · rw [ite_eq_right hbound, ite_eq_right hseen, ih]
        constructor
        · rintro ⟨hboundRest, hdisjoint, hnodup⟩
          refine ⟨?_, ?_, ?_⟩
          · intro x hx
            rcases List.mem_cons.mp hx with rfl | hx
            · exact Nat.lt_of_not_ge hbound
            · exact hboundRest x hx
          · intro x hx
            rcases List.mem_cons.mp hx with rfl | hx
            · exact hseen
            · intro hxSeen
              exact hdisjoint x hx (List.mem_cons.mpr (Or.inr hxSeen))
          · apply List.nodup_cons.mpr
            constructor
            · intro hmem
              exact (hdisjoint axis hmem) (by simp)
            · exact hnodup
        · rintro ⟨hboundAll, hdisjointAll, hnodup⟩
          refine ⟨?_, ?_, ?_⟩
          · intro x hx
            exact hboundAll x (List.mem_cons.mpr (Or.inr hx))
          · intro x hx hxSeen
            rcases List.mem_cons.mp hxSeen with heq | hxSeen
            · subst x
              exact (List.nodup_cons.mp hnodup).1 hx
            · have hxNotSeen := hdisjointAll x (List.mem_cons.mpr (Or.inr hx))
              exact hxNotSeen hxSeen
          · exact (List.nodup_cons.mp hnodup).2

theorem firstAxisError_none_iff (dimensions : Nat) (axes : List Nat) :
    firstAxisError dimensions axes = none ↔
      (∀ axis ∈ axes, axis < dimensions) ∧ axes.Nodup := by
  simp [firstAxisError, firstAxisErrorAux_none_iff]

private theorem firstAxisErrorAux_append_valid_preList (dimensions : Nat) (seen preList suffix : List Nat)
    (hbound : ∀ axis ∈ preList, axis < dimensions) (hnodup : preList.Nodup)
    (hdisjoint : ∀ axis ∈ preList, axis ∉ seen) :
    firstAxisErrorAux dimensions seen (preList ++ suffix) =
      firstAxisErrorAux dimensions (preList.reverse ++ seen) suffix := by
  induction preList generalizing seen with
  | nil => simp
  | cons axis rest ih =>
      have hAxisBound := hbound axis (by simp)
      have hAxisDisjoint := hdisjoint axis (by simp)
      have hRestBound : ∀ value ∈ rest, value < dimensions := by
        intro value hvalue
        exact hbound value (by simp [hvalue])
      have hRestNodup : rest.Nodup := (List.nodup_cons.1 hnodup).2
      have hRestDisjoint : ∀ value ∈ rest, value ∉ axis :: seen := by
        intro value hvalue hseen
        rcases List.mem_cons.1 hseen with heq | hseen
        · subst value
          exact (List.nodup_cons.1 hnodup).1 hvalue
        · exact hdisjoint value (by simp [hvalue]) hseen
      simp only [List.cons_append, firstAxisErrorAux,
        ite_eq_right (Nat.not_le_of_gt hAxisBound), ite_eq_right hAxisDisjoint]
      rw [ih (seen := axis :: seen) hRestBound hRestNodup hRestDisjoint]
      simp [List.reverse_cons, List.append_assoc]

theorem firstAxisError_eq_at_bad_index (dimensions : Nat) (axes : List Nat) (index : Nat)
    (hindex : index < axes.length)
    (hprefixBound : ∀ axis ∈ axes.take index, axis < dimensions)
    (hprefixNodup : (axes.take index).Nodup)
    (hbad : dimensions ≤ axes[index]! ∨ axes[index]! ∈ axes.take index) :
    firstAxisError dimensions axes =
      some (if dimensions ≤ axes[index]! then .outOfBounds axes[index]! dimensions
        else .duplicate axes[index]!) := by
  have hsplit : axes = axes.take index ++ axes[index]'hindex :: axes.drop (index + 1) := by
    calc
      axes = axes.take index ++ axes.drop index := (List.take_append_drop index axes).symm
      _ = axes.take index ++ axes[index]'hindex :: axes.drop (index + 1) := by
        congr 1
        exact List.drop_eq_getElem_cons hindex
  unfold firstAxisError
  have hleft : firstAxisErrorAux dimensions [] axes =
      firstAxisErrorAux dimensions [] (axes.take index ++
        axes[index]'hindex :: axes.drop (index + 1)) :=
    congrArg (firstAxisErrorAux dimensions []) hsplit
  have hindexVal : axes[index]! = axes[index]'hindex := getElem!_pos axes index hindex
  rw [hleft]
  rw [firstAxisErrorAux_append_valid_preList dimensions [] (axes.take index)
    (axes[index]'hindex :: axes.drop (index + 1)) hprefixBound hprefixNodup (by simp)]
  by_cases hout : dimensions ≤ axes[index]!
  · have hout' : dimensions ≤ axes[index]'hindex := by simpa [hindexVal] using hout
    simp [firstAxisErrorAux, hout', hindexVal]
  · have hout' : ¬ dimensions ≤ axes[index]'hindex := by simpa [hindexVal] using hout
    have hduplicate : axes[index]'hindex ∈ axes.take index := by
      simpa [hindexVal] using hbad.resolve_left hout
    simp [firstAxisErrorAux, hout', hindexVal, hduplicate]

theorem firstAxisError_disjoint_at_first :
    firstAxisError 3 [0, 0, 9] = some (.duplicate 0) ∧
    firstAxisError 3 [3, 0, 0] = some (.outOfBounds 3 3) := by
  decide

private def permutationForward {N : Nat} (axes : List Nat) (hLen : axes.length = N)
    (hBound : ∀ axis ∈ axes, axis < N) : Fin N → Fin N := fun p =>
  let hp : p.val < axes.length := by rw [hLen]; exact p.isLt
  ⟨axes[p.val]'hp, hBound _ (List.getElem_mem hp)⟩

theorem permutationForward_injective {N : Nat} (axes : List Nat) (hLen : axes.length = N)
    (hBound : ∀ axis ∈ axes, axis < N) (hNodup : axes.Nodup) :
    Function.Injective (permutationForward axes hLen hBound) := by
  intro i j h
  apply Fin.ext
  exact (List.Nodup.getElem_inj_iff hNodup).1 (congrArg Fin.val h)

private theorem permutationAxes_cover {N : Nat} (axes : List Nat) (hLen : axes.length = N)
    (hBound : ∀ axis ∈ axes, axis < N) (hNodup : axes.Nodup) :
    axes.toFinset = Finset.range N := by
  apply Finset.eq_of_subset_of_card_le
  · intro axis hmem
    exact Finset.mem_range.mpr (hBound axis (List.mem_toFinset.mp hmem))
  · rw [Finset.card_range, List.toFinset_card_of_nodup hNodup, hLen]

private theorem permutationForward_surjective {N : Nat} (axes : List Nat)
    (hLen : axes.length = N) (hBound : ∀ axis ∈ axes, axis < N) (hNodup : axes.Nodup) :
    Function.Surjective (permutationForward axes hLen hBound) := by
  intro axis
  have hmem : axis.val ∈ axes.toFinset := by
    rw [permutationAxes_cover axes hLen hBound hNodup]
    exact Finset.mem_range.mpr axis.isLt
  obtain ⟨i, hi, hval⟩ := List.mem_iff_getElem.mp (List.mem_toFinset.mp hmem)
  have hi' : i < N := by rw [← hLen]; exact hi
  refine ⟨⟨i, hi'⟩, ?_⟩
  apply Fin.ext
  simpa [permutationForward] using hval

private def inversePositionBySearch {N : Nat} (forward : Fin N → Fin N) (axis : Fin N) : Fin N :=
  match (List.finRange N).find? (fun position => decide (forward position = axis)) with
  | some position => position
  | none => axis

private theorem finRange_find_eq_some {N : Nat} (forward : Fin N → Fin N)
    (hinjective : Function.Injective forward) (axis : Fin N) (position : Fin N)
    (hposition : forward position = axis) :
    (List.finRange N).find? (fun candidate => decide (forward candidate = axis)) =
      some position := by
  change List.find? (fun candidate => decide (forward candidate = axis))
    (List.ofFn (fun candidate : Fin N => candidate)) = some position
  rw [List.find?_ofFn_eq_some_of_injective
    (f := fun candidate : Fin N => candidate)
    (p := fun candidate => decide (forward candidate = axis))
    (i := position) (by intro x y h; exact h)]
  constructor
  · simp [hposition]
  · intro earlier hearlier hmatch
    have heq : forward earlier = forward position :=
      (of_decide_eq_true hmatch).trans hposition.symm
    exact (Fin.ne_of_lt hearlier) (hinjective heq)

private theorem inversePositionBySearch_left {N : Nat} (forward : Fin N → Fin N)
    (hinjective : Function.Injective forward) (position : Fin N) :
    inversePositionBySearch forward (forward position) = position := by
  unfold inversePositionBySearch
  rw [finRange_find_eq_some forward hinjective (forward position) position rfl]

private theorem inversePositionBySearch_right {N : Nat} (forward : Fin N → Fin N)
    (hinjective : Function.Injective forward) (hsurjective : Function.Surjective forward)
    (axis : Fin N) : forward (inversePositionBySearch forward axis) = axis := by
  obtain ⟨position, hposition⟩ := hsurjective axis
  unfold inversePositionBySearch
  rw [finRange_find_eq_some forward hinjective axis position hposition]
  exact hposition

def validatePermutation (N : Nat) (axes : List Nat) (hLen : axes.length = N) :
    Except AxisValidationError (Equiv.Perm (Fin N)) :=
  match hfirst : firstAxisError N axes with
  | some error => .error error
  | none =>
    let hvalid := (firstAxisError_none_iff N axes).mp hfirst
    let forward := permutationForward axes hLen hvalid.1
    let hinjective := permutationForward_injective axes hLen hvalid.1 hvalid.2
    let hsurjective := permutationForward_surjective axes hLen hvalid.1 hvalid.2
    .ok {
      toFun := forward
      invFun := inversePositionBySearch forward
      left_inv := inversePositionBySearch_left forward hinjective
      right_inv := inversePositionBySearch_right forward hinjective hsurjective
    }

theorem validatePermutation_isOk_iff (N : Nat) (axes : List Nat) (hLen : axes.length = N) :
    (validatePermutation N axes hLen).isOk = true ↔ firstAxisError N axes = none := by
  unfold validatePermutation
  split <;> simp_all [Except.isOk, Except.toBool]

def permute {N : Nat} {alpha : Type} (permutation : Equiv.Perm (Fin N))
    (logical : Fin N → alpha) : Fin N → alpha := fun position => logical (permutation position)

def unpermute {N : Nat} {alpha : Type} (permutation : Equiv.Perm (Fin N))
    (memory : Fin N → alpha) : Fin N → alpha := fun axis => memory (permutation.symm axis)

def inversePosition {N : Nat} (permutation : Equiv.Perm (Fin N)) (axis : Fin N) : Fin N :=
  permutation.symm axis

theorem permutation_roundtrip {N : Nat} {alpha : Type} (permutation : Equiv.Perm (Fin N))
    (logical : Fin N → alpha) :
    unpermute permutation (permute permutation logical) = logical := by
  funext axis
  simp [unpermute, permute]

def validateDecompositionRank (N M : Nat) : Option AxisValidationError :=
  if M = 0 ∨ N < M then some (.invalidDecompositionRank N M) else none

def validateDecomposition (N M : Nat) (axes : List Nat) (hLen : axes.length = M) :
    Except AxisValidationError {decomp : Fin M → Fin N // Function.Injective decomp} :=
  match validateDecompositionRank N M with
  | some error => .error error
  | none => match hfirst : firstAxisError N axes with
    | some error => .error error
    | none =>
      let hvalid := (firstAxisError_none_iff N axes).mp hfirst
      let decomp : Fin M → Fin N := fun topologyAxis =>
        let hi : topologyAxis.val < axes.length := by rw [hLen]; exact topologyAxis.isLt
        ⟨axes[topologyAxis.val]'hi, hvalid.1 _ (List.getElem_mem hi)⟩
      .ok ⟨decomp, by
        intro i j hij
        apply Fin.ext
        exact (List.Nodup.getElem_inj_iff hvalid.2).1 (congrArg Fin.val hij)⟩

def completeProcessGrid {N M : Nat} (decomp : Fin M → Fin N)
    (processGrid : Fin M → Nat) : Fin N → Nat := fun axis =>
  match (List.finRange M).find? (fun topologyAxis => decide (decomp topologyAxis = axis)) with
  | some topologyAxis => processGrid topologyAxis
  | none => 1

def completeProcessCoords {N M : Nat} (decomp : Fin M → Fin N)
    (processCoords : Fin M → Nat) : Fin N → Nat := fun axis =>
  match (List.finRange M).find? (fun topologyAxis => decide (decomp topologyAxis = axis)) with
  | some topologyAxis => processCoords topologyAxis
  | none => 0

theorem completeProcessCoords_on_decomposed_axis {N M : Nat}
    (decomp : Fin M → Fin N) (hInjective : Function.Injective decomp)
    (processCoords : Fin M → Nat) (topologyAxis : Fin M) :
    completeProcessCoords decomp processCoords (decomp topologyAxis) = processCoords topologyAxis := by
  unfold completeProcessCoords
  have hfind : (List.finRange M).find?
      (fun candidate => decide (decomp candidate = decomp topologyAxis)) = some topologyAxis := by
    change List.find? (fun candidate => decide (decomp candidate = decomp topologyAxis))
      (List.ofFn (fun candidate : Fin M => candidate)) = some topologyAxis
    rw [List.find?_ofFn_eq_some_of_injective
      (f := fun candidate : Fin M => candidate)
      (p := fun candidate => decide (decomp candidate = decomp topologyAxis))
      (i := topologyAxis) (by intro a b h; exact h)]
    constructor
    · simp
    · intro earlier hearlier hmatch
      exact (Fin.ne_of_lt hearlier) (hInjective (of_decide_eq_true hmatch))
  rw [hfind]

def validateExtraShape (usizeMax : Nat) (dimensions : List Nat) : Option Nat :=
  if 0 ∈ dimensions then some 0
  else if dimensions.prod ≤ usizeMax then some dimensions.prod
  else none

def firstZeroAxis : List Nat → Option Nat
  | [] => none
  | 0 :: _ => some 0
  | _ :: rest => (firstZeroAxis rest).map Nat.succ

private theorem firstZeroAxis_eq_none_iff (dimensions : List Nat) :
    firstZeroAxis dimensions = none ↔ 0 ∉ dimensions := by
  induction dimensions with
  | nil => simp [firstZeroAxis]
  | cons extent rest ih =>
    cases extent with
    | zero => simp [firstZeroAxis]
    | succ n => simp [firstZeroAxis, ih]

inductive TopologyLocalError where
  | zeroExtent (axis : Nat)
  | sizeOverflow
  | countOverflow
  | communicatorSizeMismatch (gridSize communicatorSize : Nat)
  deriving DecidableEq, Repr

def validateGridLocal (usizeMax countMax : Nat) (processGrid : List Nat)
    (communicatorSize : Int) : Option TopologyLocalError :=
  match firstZeroAxis processGrid with
  | some axis => some (.zeroExtent axis)
  | none =>
    if usizeMax < processGrid.prod then some .sizeOverflow
    else if communicatorSize < 0 then some .countOverflow
    else if processGrid.prod ≠ communicatorSize.toNat then
      some (.communicatorSizeMismatch processGrid.prod communicatorSize.toNat)
    else if processGrid.any (fun extent => decide (countMax < extent)) then some .countOverflow
    else none

theorem validateGridLocal_priority :
    validateGridLocal 1 10 [0, 2] (-1) = some (.zeroExtent 0) ∧
    validateGridLocal 3 10 [2, 2] (-1) = some .sizeOverflow ∧
    validateGridLocal 100 10 [1] (-1) = some .countOverflow ∧
    validateGridLocal 100 2 [8] 1 = some (.communicatorSizeMismatch 8 1) := by
  decide

private theorem list_prod_pos (dimensions : List Nat)
    (hpositive : ∀ extent ∈ dimensions, 0 < extent) : 0 < dimensions.prod := by
  induction dimensions with
  | nil => simp
  | cons extent rest ih =>
    simp only [List.prod_cons]
    apply Nat.mul_pos
    · exact hpositive extent (by simp)
    · apply ih
      intro value hmem
      exact hpositive value (by simp [hmem])

private theorem extent_le_product_of_positive {processGrid : List Nat}
    (hpositive : ∀ extent ∈ processGrid, 0 < extent) {extent : Nat}
    (hmem : extent ∈ processGrid) : extent ≤ processGrid.prod := by
  exact Nat.le_of_dvd (list_prod_pos processGrid hpositive) (List.dvd_prod hmem)

theorem validateGridLocal_extent_overflow_unreachable (usizeMax countMax : Nat)
    (processGrid : List Nat) (communicatorSize : Int)
    (hpositive : ∀ axis (haxis : axis < processGrid.length),
      0 < processGrid[axis]'haxis)
    (hsize : processGrid.prod ≤ usizeMax) (hcommNonnegative : 0 ≤ communicatorSize)
    (hproduct : processGrid.prod = communicatorSize.toNat)
    (hcommFits : communicatorSize ≤ (countMax : Int)) :
    validateGridLocal usizeMax countMax processGrid communicatorSize = none := by
  have hpositive' : ∀ extent ∈ processGrid, 0 < extent := by
    intro extent hmem
    obtain ⟨axis, haxis, rfl⟩ := List.mem_iff_getElem.mp hmem
    exact hpositive axis haxis
  have hnoZero : 0 ∉ processGrid := by
    intro hzero
    have hpos := hpositive' 0 hzero
    omega
  have hcommNat : communicatorSize.toNat ≤ countMax := by omega
  have hnoExtentOverflow : ∀ extent ∈ processGrid, ¬ countMax < extent := by
    intro extent hmem hlarge
    have hle := extent_le_product_of_positive hpositive' hmem
    omega
  have hfirst : firstZeroAxis processGrid = none :=
    firstZeroAxis_eq_none_iff processGrid |>.2 hnoZero
  unfold validateGridLocal
  rw [hfirst]
  have hfits : ¬ usizeMax < processGrid.prod := Nat.not_lt.mpr hsize
  have hnegative : ¬ communicatorSize < 0 := by omega
  have hmatches : processGrid.prod = communicatorSize.toNat := hproduct
  have hnotMismatch : ¬ processGrid.prod ≠ communicatorSize.toNat := by
    intro hne
    exact hne hmatches
  have hnoBig : processGrid.any (fun extent => decide (countMax < extent)) = false := by
    apply List.any_eq_false.mpr
    intro extent hmem
    simp only [Bool.not_eq_true]
    exact decide_eq_false (not_lt.mpr (Nat.le_of_not_gt (hnoExtentOverflow extent hmem)))
  simp only [ite_eq_right hfits, ite_eq_right hnegative, ite_eq_right hnotMismatch]
  simp [hnoBig]

inductive TopologyNewError where
  | interCommunicatorUnsupported
  | inconsistentDimensions
  | zeroDimensions
  | dimCountOverflow
  | localGrid (error : TopologyLocalError)
  | collectivePreconditionFailed
  | inconsistentProcessGrid
  deriving DecidableEq, Repr

inductive PublicTopologyError where
  | interCommunicatorUnsupported
  | inconsistentDimensions
  | zeroDimensions
  | sizeOverflow
  | countOverflow
  | zeroExtent (axis : Nat)
  | communicatorSizeMismatch (gridSize communicatorSize : Nat)
  | collectivePreconditionFailed
  | inconsistentProcessGrid
  deriving DecidableEq, Repr

def TopologyNewError.toPublic : TopologyNewError → PublicTopologyError
  | .interCommunicatorUnsupported => .interCommunicatorUnsupported
  | .inconsistentDimensions => .inconsistentDimensions
  | .zeroDimensions => .zeroDimensions
  | .dimCountOverflow => .countOverflow
  | .localGrid (.zeroExtent axis) => .zeroExtent axis
  | .localGrid .sizeOverflow => .sizeOverflow
  | .localGrid .countOverflow => .countOverflow
  | .localGrid (.communicatorSizeMismatch gridSize communicatorSize) =>
      .communicatorSizeMismatch gridSize communicatorSize
  | .collectivePreconditionFailed => .collectivePreconditionFailed
  | .inconsistentProcessGrid => .inconsistentProcessGrid

noncomputable def topologyNewOutcome {ranks : Nat} [NeZero ranks]
    (usizeMax countMax : Nat) (interCommunicator : Bool)
    (dimensions : Fin ranks → Nat) (communicatorSize : Int)
    (processGrids : Fin ranks → List Nat)
    (_hGridLen : ∀ rank, (processGrids rank).length = dimensions rank) :
    Fin ranks → Except TopologyNewError (List Nat) := by
  classical
  exact fun rank =>
    if interCommunicator then .error .interCommunicatorUnsupported
    else if CollectiveAgree Finset.univ dimensions true then
      if ∃ peer, dimensions peer = 0 then .error .zeroDimensions
      else if ∃ peer, countMax < dimensions peer then .error .dimCountOverflow
      else if CollectiveAllValid Finset.univ
          (fun peer => decide (validateGridLocal usizeMax countMax
            (processGrids peer) communicatorSize = none)) true then
        if CollectiveAgree Finset.univ processGrids true then .ok (processGrids rank)
        else .error .inconsistentProcessGrid
      else match validateGridLocal usizeMax countMax (processGrids rank) communicatorSize with
        | some error => .error (.localGrid error)
        | none => .error .collectivePreconditionFailed
    else .error .inconsistentDimensions

inductive TopologyQueryError where
  | lengthMismatch
  | coordinateOutOfBounds (axis coordinate extent : Nat)
  | countOverflow
  | axisOutOfBounds (axis dimensions : Nat)
  deriving DecidableEq, Repr

def validateRankCoordsAux (countMax axis : Nat) :
    List Nat → List Nat → Option TopologyQueryError
  | gridExtent :: gridRest, coordinate :: coordinateRest =>
    if gridExtent ≤ coordinate then some (.coordinateOutOfBounds axis coordinate gridExtent)
    else if countMax < coordinate then some .countOverflow
    else validateRankCoordsAux countMax (axis + 1) gridRest coordinateRest
  | [], [] => none
  | _, _ => some .lengthMismatch

def validateRankCoords (countMax : Nat) (processGrid coordinates : List Nat)
    (_hLen : coordinates.length = processGrid.length) : Option TopologyQueryError :=
  if processGrid.length = coordinates.length then
    validateRankCoordsAux countMax 0 processGrid coordinates
  else some .lengthMismatch

/-- Exact slice-length preflight of `array_control_kernel::validate_rank_coords`, including the
length of the caller-provided output buffer. -/
def validateRankCoordsWithOutputLength (countMax : Nat) (processGrid coordinates : List Nat)
    (outputLength : Nat) : Option TopologyQueryError :=
  if processGrid.length = coordinates.length ∧ outputLength = coordinates.length then
    validateRankCoordsAux countMax 0 processGrid coordinates
  else some .lengthMismatch

theorem validateRankCoordsWithOutputLength_eq_validateRankCoords (countMax : Nat)
    (processGrid coordinates : List Nat) (outputLength : Nat)
    (hGridCoords : coordinates.length = processGrid.length)
    (hOutput : outputLength = coordinates.length) :
    validateRankCoordsWithOutputLength countMax processGrid coordinates outputLength =
      validateRankCoords countMax processGrid coordinates hGridCoords := by
  simp [validateRankCoordsWithOutputLength, validateRankCoords, hGridCoords, hOutput]

theorem validateRankCoords_output_length_counterexample :
    validateRankCoords 2147483647 [2] [2] (by decide) =
      some (.coordinateOutOfBounds 0 2 2) ∧
    validateRankCoordsWithOutputLength 2147483647 [2] [2] 0 = some .lengthMismatch := by
  decide

theorem validateRankCoords_priority :
    validateRankCoords 2 [2] [2] (by decide) = some (.coordinateOutOfBounds 0 2 2) ∧
    validateRankCoords 2 [4, 1] [3, 1] (by decide) = some .countOverflow := by
  decide

def rankAtOutcome (countMax : Nat) (processGrid coordinates : List Nat)
    (rankForCoordinates : List Nat → Int) : Except TopologyQueryError Int :=
  if hLen : coordinates.length = processGrid.length then
    match validateRankCoords countMax processGrid coordinates hLen with
    | some error => .error error
    | none => .ok (rankForCoordinates coordinates)
  else .error .lengthMismatch

def subcommunicatorSizeOutcome (dimensions : Nat) (subcommunicatorSize : Int) (axis : Nat) :
    Except TopologyQueryError Nat :=
  if dimensions ≤ axis then .error (.axisOutOfBounds axis dimensions)
  else if subcommunicatorSize < 0 then .error .countOverflow
  else .ok subcommunicatorSize.toNat

inductive PencilValidationError where
  | invalidDimensionRelation (spatial topology : Nat)
  | zeroGlobalExtent (axis : Nat)
  | sizeOverflow
  | invalidDecomposition (error : AxisValidationError)
  | topology (error : TopologyQueryError)
  deriving DecidableEq, Repr

def validatePencilNew (usizeMax N M : Nat) (globalShape decompAxes : List Nat)
    (_hGlobalShapeLen : globalShape.length = N) (hDecompLen : decompAxes.length = M) :
    Option PencilValidationError :=
  if M = 0 ∨ N < M then some (.invalidDimensionRelation N M)
  else match firstZeroAxis globalShape with
    | some axis => some (.zeroGlobalExtent axis)
    | none =>
      if usizeMax < globalShape.prod then some .sizeOverflow
      else match validateDecomposition N M decompAxes hDecompLen with
        | .error error => some (.invalidDecomposition error)
        | .ok _ => none

def defaultDecomposition (N M : Nat) : List Nat :=
  (List.range M).map (fun axis => N - M + axis)

private theorem defaultDecomposition_length (N M : Nat) :
    (defaultDecomposition N M).length = M := by
  simp [defaultDecomposition]

theorem newDefault_is_canonical (N M : Nat) :
    ∀ axis (hAxis : axis < M),
      (defaultDecomposition N M)[axis]'
        (by rw [defaultDecomposition_length]; exact hAxis) = N - M + axis := by
  intro axis hAxis
  simp [defaultDecomposition]

def pencilRangesAtOutcome (countMax N M : Nat) (globalShape : Fin N → Nat)
    (processGrid : List Nat) (hGrid : processGrid.length = M)
    (decomp : { f : Fin M → Fin N // Function.Injective f })
    (coordinates : List Nat) (hCoordinates : coordinates.length = M) :
    Except PencilValidationError (Fin N → Nat × Nat) :=
  match validateRankCoords countMax processGrid coordinates
      (hCoordinates.trans hGrid.symm) with
  | some error => .error (.topology error)
  | none => .ok fun axis =>
    match (List.finRange M).find? (fun topologyAxis => decide (decomp.1 topologyAxis = axis)) with
    | some topologyAxis =>
      let extent := globalShape axis
      let coordinate := coordinates[topologyAxis.val]'(by rw [hCoordinates]; exact topologyAxis.isLt)
      let parts := processGrid[topologyAxis.val]'(by rw [hGrid]; exact topologyAxis.isLt)
      (extent * coordinate / parts, extent * (coordinate + 1) / parts)
    | none => (0, globalShape axis)

private def listAsFinFunction {N : Nat} (values : List Nat) (hLen : values.length = N) :
    Fin N → Nat := fun index => values[index.val]'(by rw [hLen]; exact index.isLt)

def pencilNewPermutedOutcome (usizeMax countMax N M : Nat)
    (globalShape decompAxes : List Nat) (hGlobalShapeLen : globalShape.length = N)
    (hDecompLen : decompAxes.length = M) (processGrid coordinates : List Nat)
    (hGrid : processGrid.length = M) (hCoordinates : coordinates.length = M) :
    Option PencilValidationError :=
  match validatePencilNew usizeMax N M globalShape decompAxes hGlobalShapeLen hDecompLen with
  | some error => some error
  | none =>
    match validateDecomposition N M decompAxes hDecompLen with
    | .error error => some (.invalidDecomposition error)
    | .ok decomp =>
      match pencilRangesAtOutcome countMax N M
          (listAsFinFunction globalShape hGlobalShapeLen) processGrid hGrid decomp
          coordinates hCoordinates with
      | .error error => some error
      | .ok _ => none

def pencilNewOutcome := pencilNewPermutedOutcome

def pencilNewDefaultOutcome (usizeMax countMax N M : Nat)
    (globalShape : List Nat) (hGlobalShapeLen : globalShape.length = N)
    (processGrid coordinates : List Nat) (hGrid : processGrid.length = M)
    (hCoordinates : coordinates.length = M) : Option PencilValidationError :=
  pencilNewPermutedOutcome usizeMax countMax N M globalShape (defaultDecomposition N M)
    hGlobalShapeLen (by simp [defaultDecomposition]) processGrid coordinates hGrid hCoordinates

def pencilReconfiguredOutcome := pencilNewPermutedOutcome

private theorem list_prod_eq_finset_prod {N : Nat} (values : List Nat) (hLen : values.length = N) :
    (∏ i : Fin N, values[i.val]'(by rw [hLen]; exact i.isLt)) = values.prod := by
  induction values generalizing N with
  | nil => cases N <;> simp at hLen ⊢
  | cons value rest ih =>
    cases N with
    | zero => simp at hLen
    | succ n =>
      have hLenTail : rest.length = n := by
        simp only [List.length_cons] at hLen
        exact Nat.succ.inj hLen
      rw [Fin.univ_succ]
      simp only [Finset.prod_cons, Finset.prod_map]
      simp [List.getElem_cons_succ, ih hLenTail]

private theorem list_pairs_of_fin {M : Nat} (processGrid coordinates : List Nat)
    (hGrid : processGrid.length = M) (hCoordinates : coordinates.length = M)
    (countMax : Nat)
    (hValid : ∀ t : Fin M,
      coordinates[t.val]'(by rw [hCoordinates]; exact t.isLt) <
          processGrid[t.val]'(by rw [hGrid]; exact t.isLt) ∧
        coordinates[t.val]'(by rw [hCoordinates]; exact t.isLt) ≤ countMax) :
    List.Forall₂ (fun extent coordinate => coordinate < extent ∧ coordinate ≤ countMax)
      processGrid coordinates := by
  induction M generalizing processGrid coordinates with
  | zero =>
    cases processGrid with
    | nil =>
      cases coordinates with
      | nil => exact List.Forall₂.nil
      | cons coordinate rest => simp at hCoordinates
    | cons extent rest => simp at hGrid
  | succ M ih =>
    cases processGrid with
    | nil => simp at hGrid
    | cons extent gridRest =>
      cases coordinates with
      | nil => simp at hCoordinates
      | cons coordinate coordinateRest =>
        have hhead := hValid ⟨0, Nat.zero_lt_succ M⟩
        have hhead' : coordinate < extent ∧ coordinate ≤ countMax := by simpa using hhead
        have hGridTail : gridRest.length = M := by simpa using hGrid
        have hCoordinatesTail : coordinateRest.length = M := by simpa using hCoordinates
        apply List.Forall₂.cons
        · exact hhead'
        · apply ih gridRest coordinateRest hGridTail hCoordinatesTail
          intro t
          have htail := hValid t.succ
          simpa [List.getElem_cons_succ] using htail

private theorem validateRankCoordsAux_none_of_pairs (countMax axis : Nat)
    {processGrid coordinates : List Nat}
    (hPairs : List.Forall₂ (fun extent coordinate => coordinate < extent ∧
      coordinate ≤ countMax) processGrid coordinates) :
    validateRankCoordsAux countMax axis processGrid coordinates = none := by
  induction hPairs generalizing axis with
  | nil => rfl
  | cons hhead htail ih =>
    rcases hhead with ⟨hcoordinate, hcount⟩
    simp [validateRankCoordsAux, Nat.not_le_of_gt hcoordinate,
      Nat.not_lt_of_ge hcount, ih]

private theorem list_pairs_of_bounds (countMax : Nat) (processGrid coordinates : List Nat)
    (hLen : processGrid.length = coordinates.length)
    (hBounds : ∀ i (hi : i < processGrid.length),
      coordinates[i]'(by omega) < processGrid[i]'hi ∧
        coordinates[i]'(by omega) ≤ countMax) :
    List.Forall₂ (fun extent coordinate => coordinate < extent ∧ coordinate ≤ countMax)
      processGrid coordinates := by
  induction processGrid generalizing coordinates with
  | nil =>
    cases coordinates with
    | nil => exact List.Forall₂.nil
    | cons coordinate rest => simp at hLen
  | cons extent rest ih =>
    cases coordinates with
    | nil => simp at hLen
    | cons coordinate coordinateRest =>
      apply List.Forall₂.cons
      · have hhead := hBounds 0 (by simp)
        change coordinate < extent ∧ coordinate ≤ countMax at hhead
        exact hhead
      · have hLenTail : rest.length = coordinateRest.length := by
          simp only [List.length_cons] at hLen
          exact Nat.succ.inj hLen
        apply ih coordinateRest hLenTail
        intro i hi
        have hnext : i + 1 < (extent :: rest).length := by simp; omega
        have h := hBounds (i + 1) hnext
        simpa [List.getElem_cons_succ] using h

theorem validateRankCoords_none_of_bounds (countMax : Nat) (processGrid coordinates : List Nat)
    (hLen : coordinates.length = processGrid.length)
    (hBounds : ∀ i (hi : i < processGrid.length),
      coordinates[i]'(by omega) < processGrid[i]'hi ∧
        coordinates[i]'(by omega) ≤ countMax) :
    validateRankCoords countMax processGrid coordinates hLen = none := by
  have hPairs := list_pairs_of_bounds countMax processGrid coordinates hLen.symm hBounds
  unfold validateRankCoords
  rw [ite_eq_left hLen.symm]
  exact validateRankCoordsAux_none_of_pairs countMax 0 hPairs

theorem pencilNew_post_checks_infallible (usizeMax countMax N M : Nat)
    (globalShape decompAxes processGrid coordinates : List Nat)
    (hGlobalShapeLen : globalShape.length = N) (hDecompLen : decompAxes.length = M)
    (hGrid : processGrid.length = M) (hCoordinates : coordinates.length = M)
    (hPencilOk : validatePencilNew usizeMax N M globalShape decompAxes
      hGlobalShapeLen hDecompLen = none)
    (hTopology : ∀ t (ht : t < M),
      0 < processGrid[t]'(by omega) ∧
      coordinates[t]'(by omega) < processGrid[t]'(by omega) ∧
      processGrid[t]'(by omega) ≤ countMax) :
    let globalFn : Fin N → Nat := listAsFinFunction globalShape hGlobalShapeLen
    ∃ (decomposition : { f : Fin M → Fin N // Function.Injective f })
      (ranges : Fin N → Nat × Nat),
      validateDecomposition N M decompAxes hDecompLen = .ok decomposition ∧
      pencilRangesAtOutcome countMax N M globalFn processGrid hGrid decomposition
        coordinates hCoordinates = .ok ranges ∧
      Finset.univ.prod (fun axis : Fin N => (ranges axis).2 - (ranges axis).1) ≤
        Finset.univ.prod (fun axis : Fin N => globalFn axis) ∧
      Finset.univ.prod (fun axis : Fin N => globalFn axis) ≤ usizeMax := by
  classical
  have hRankBad : ¬ (M = 0 ∨ N < M) := by
    by_contra hbad
    simp [validatePencilNew, hbad] at hPencilOk
  have hFirstZero : firstZeroAxis globalShape = none := by
    cases hzero : firstZeroAxis globalShape with
    | none => rfl
    | some axis => simp [validatePencilNew, hRankBad, hzero] at hPencilOk
  have hGlobalFits : globalShape.prod ≤ usizeMax := by
    by_contra hlarge
    have hsize : usizeMax < globalShape.prod := Nat.lt_of_not_ge hlarge
    simp [validatePencilNew, hRankBad, hFirstZero, hsize] at hPencilOk
  have hSizeFalse : ¬ usizeMax < globalShape.prod := Nat.not_lt.mpr hGlobalFits
  have hDecomposition : ∃ decomposition,
      validateDecomposition N M decompAxes hDecompLen = .ok decomposition := by
    cases hdecomposition : validateDecomposition N M decompAxes hDecompLen with
    | error error => simp [validatePencilNew, hRankBad, hFirstZero, hSizeFalse,
        hdecomposition] at hPencilOk
    | ok decomposition => exact ⟨decomposition, rfl⟩
  obtain ⟨decomposition, hDecomposition⟩ := hDecomposition
  have hValidCoords : ∀ t : Fin M,
      coordinates[t.val]'(by rw [hCoordinates]; exact t.isLt) <
          processGrid[t.val]'(by rw [hGrid]; exact t.isLt) ∧
        coordinates[t.val]'(by rw [hCoordinates]; exact t.isLt) ≤ countMax := by
    intro t
    have h := hTopology t t.isLt
    have hcoordinate :
        coordinates[t.val]'(by rw [hCoordinates]; exact t.isLt) <
          processGrid[t.val]'(by rw [hGrid]; exact t.isLt) := by
      simpa using h.2.1
    have hgrid : processGrid[t.val]'(by rw [hGrid]; exact t.isLt) ≤ countMax := by
      simpa using h.2.2
    exact ⟨hcoordinate, Nat.le_of_lt (lt_of_lt_of_le hcoordinate hgrid)⟩
  have hPairs := list_pairs_of_fin processGrid coordinates hGrid hCoordinates countMax hValidCoords
  have hGridCoordsLen : processGrid.length = coordinates.length := hGrid.trans hCoordinates.symm
  have hCoordsValid : validateRankCoords countMax processGrid coordinates
      (hCoordinates.trans hGrid.symm) = none := by
    unfold validateRankCoords
    rw [ite_eq_left hGridCoordsLen]
    exact validateRankCoordsAux_none_of_pairs countMax 0 hPairs
  let globalFn : Fin N → Nat := listAsFinFunction globalShape hGlobalShapeLen
  let ranges : Fin N → Nat × Nat := fun axis =>
    match (List.finRange M).find? (fun topologyAxis => decide (decomposition.1 topologyAxis = axis)) with
    | some topologyAxis =>
      let extent := globalFn axis
      let coordinate := coordinates[topologyAxis.val]'
        (by rw [hCoordinates]; exact topologyAxis.isLt)
      let parts := processGrid[topologyAxis.val]'
        (by rw [hGrid]; exact topologyAxis.isLt)
      (extent * coordinate / parts, extent * (coordinate + 1) / parts)
    | none => (0, globalFn axis)
  have hRanges : pencilRangesAtOutcome countMax N M globalFn processGrid hGrid decomposition
      coordinates hCoordinates = .ok ranges := by
    simp [pencilRangesAtOutcome, hCoordsValid, ranges]
  have hGlobalProd : Finset.univ.prod (fun axis : Fin N => globalFn axis) = globalShape.prod := by
    simpa [globalFn, listAsFinFunction] using
      (list_prod_eq_finset_prod globalShape hGlobalShapeLen)
  have hGlobalProductBound :
      Finset.univ.prod (fun axis : Fin N => globalFn axis) ≤ usizeMax := by
    calc
      Finset.univ.prod (fun axis : Fin N => globalFn axis) = globalShape.prod := hGlobalProd
      _ ≤ usizeMax := hGlobalFits
  have hRangeSize : ∀ axis : Fin N, (ranges axis).2 - (ranges axis).1 ≤ globalFn axis := by
    intro axis
    unfold ranges
    cases hfind : (List.finRange M).find?
        (fun topologyAxis => decide (decomposition.1 topologyAxis = axis)) with
    | none => simp
    | some topologyAxis =>
      let extent := globalFn axis
      let coordinate := coordinates[topologyAxis.val]'
        (by rw [hCoordinates]; exact topologyAxis.isLt)
      let parts := processGrid[topologyAxis.val]'
        (by rw [hGrid]; exact topologyAxis.isLt)
      have htopology := hTopology topologyAxis topologyAxis.isLt
      have hpartsPositive : 0 < parts := by simpa [parts] using htopology.1
      have hcoordinateBound : coordinate < parts := by simpa [coordinate, parts] using htopology.2.1
      have hnextBound : coordinate + 1 ≤ parts := Nat.succ_le_of_lt hcoordinateBound
      have hupper : extent * (coordinate + 1) / parts ≤ extent := by
        apply (Nat.div_le_iff_le_mul hpartsPositive).2
        have hmul := Nat.mul_le_mul_left extent hnextBound
        omega
      calc
        extent * (coordinate + 1) / parts - extent * coordinate / parts ≤
            extent * (coordinate + 1) / parts := Nat.sub_le _ _
        _ ≤ extent := hupper
  have hLocalProductBound :
      Finset.univ.prod (fun axis : Fin N => (ranges axis).2 - (ranges axis).1) ≤
        Finset.univ.prod (fun axis : Fin N => globalFn axis) := by
    apply Finset.prod_le_prod
    intro axis _
    exact hRangeSize axis
  refine ⟨decomposition, ranges, hDecomposition, hRanges, ?_, ?_⟩
  · exact hLocalProductBound
  · simpa [globalFn] using hGlobalProductBound

end PencilSpec.Spec.ArrayConstruction
