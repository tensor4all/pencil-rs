import PencilSpec.Algorithm.Array.LocalAccess
import PencilSpec.Algorithm.Array.Construction
import PencilSpec.Algorithm.Array.ArrayOps.PointwiseFixed

/-! Named calls of the view, pointwise and constructor models: one that succeeds and one for each
way to be rejected. -/
namespace PencilSpec.Algorithm.Array.AccessWitness

open PencilSpec.Algorithm.Array.TransposeDistributed (Pencil)
open PencilSpec.Spec.Array.ArrayOps

/-! ## Views -/

section Views
open LocalAccess

/-- A `4 × 3` array on two ranks, cut along the last axis. Rank 1 holds columns 1 and 2. -/
def pencil : Pencil 2 1 where
  globalShape := ![4, 3]
  parts _ := 2
  parts_pos _ := by decide
  dec _ := 1
  dec_inj _ _ _ := Subsingleton.elim _ _
  perm := Equiv.refl _

def view : View 2 1 ℕ := ⟨pencil, fun _ => 1, [2], List.range 16⟩

theorem view_accepted : (fromSlice 100 pencil (fun _ => 1) [2] (List.range 16)).isSome ∧
    view.getGlobal 100 ![1, 2] [1] = some 13 ∧
    (view.setGlobal 100 ![1, 2] [1] 99).map (·[13]?) = some (some 99) := by
  decide

/-- A short slice, a size that overflows, a column of rank 0, and extra indices of a wrong value or
number. -/
theorem view_rejected :
    (fromSlice 100 pencil (fun _ => 1) [2] (List.range 15)).isSome = false ∧
    (fromSlice 15 pencil (fun _ => 1) [2] (List.range 15)).isSome = false ∧
    view.getGlobal 100 ![1, 0] [1] = none ∧ view.getGlobal 100 ![1, 2] [2] = none ∧
    view.getGlobal 100 ![1, 2] [] = none ∧ view.setGlobal 100 ![1, 0] [1] 99 = none ∧
    columnMajorOffset 100 [4, 2] [1] = .error .rankMismatch ∧
    columnMajorOffset 100 [4, 2] [4, 0] = .error .outOfBounds ∧
    columnMajorOffset 100 [60, 60] [1, 59] = .error .overflow := by
  decide

end Views

/-! ## Pointwise operations -/

section Pointwise
open ArrayOps.PointwiseFixed

/-- An operand in the layout of `pencil`. `topology` stands for its topology object. -/
def operand (topology : ℕ) (extra : List ℕ) : Operand 2 1 :=
  ⟨⟨topology, pencil.toPencilDist, Equiv.refl _⟩, extra⟩

lemma same (extra extra' : List ℕ) :
    SameLayout (operand 0 extra).layout (operand 0 extra').layout :=
  ⟨rfl, rfl, rfl, rfl, rfl⟩

lemma other (extra extra' : List ℕ) :
    ¬ SameLayout (operand 1 extra).layout (operand 0 extra').layout := fun h => by cases h.1

/-- Sum of two inputs, the second repeated along the extra axis, on 8 local points: slot 9 is point
1 of the second extra position. -/
theorem pointwise_accepted :
    let inputs : Fin 2 → Operand 2 1 := ![operand 0 [2], operand 0 [1]]
    let error := twoError (inputs 0) (inputs 1) (operand 0 [2])
    let run := runFixed (A := fun _ => ℕ) inputs (operand 0 [2]) 8
        (fun i slot => 100 * i.val + slot)
      (fun _ => 0) error false fun _ values => values 0 + values 1
    error = none ∧ run 9 = 9 + 101 ∧ run 16 = 0 := by
  intro inputs error run
  have ok : error = none := by
    unfold error twoError
    rw [ite_eq_right (by
      rw [not_or, not_not, not_not]; exact ⟨same [2] [1], same [2] [2]⟩)]
    decide
  refine ⟨ok, ?_, ?_⟩ <;> simp only [run, ok] <;> decide

/-- A different topology, a missing extra axis and an extent that does not broadcast. Three inputs
name the first bad one; in place the right inputs count from 1. -/
theorem pointwise_rejected :
    twoError (operand 1 [2]) (operand 0 [2]) (operand 0 [2]) = some (.layout none) ∧
    twoError (operand 0 [2]) (operand 0 []) (operand 0 [2]) = some (.rank none 1 0) ∧
    twoError (operand 0 [3]) (operand 0 [2]) (operand 0 [2]) = some (.extent none 0 3 2) ∧
    inputError 2 (operand 1 [2]) (operand 0 [2]) = some (.layout (some 2)) ∧
    inputError 0 (operand 0 []) (operand 0 [2]) = some (.rank (some 0) 1 0) ∧
    inputError 1 (operand 0 [3]) (operand 0 [2]) = some (.extent (some 1) 0 3 2) := by
  unfold twoError inputError
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact ite_eq_left (.inr (other _ _))
  · exact ite_eq_right (not_or.mpr ⟨not_not.mpr (same _ _), not_not.mpr (same _ _)⟩)
  · exact ite_eq_right (not_or.mpr ⟨not_not.mpr (same _ _), not_not.mpr (same _ _)⟩)
  · exact ite_eq_left (other _ _)
  · rw [ite_eq_right (not_not.mpr (same _ _))]; rfl
  · rw [ite_eq_right (not_not.mpr (same _ _))]; rfl

end Pointwise

/-! ## Constructors -/

section Constructors
open Construction PencilSpec.Spec.Array.ArrayConstruction

def usizeMax : ℕ := 2 ^ 64 - 1
def countMax : ℕ := 2 ^ 31 - 1

theorem topology_accepted (r : Fin 2) :
    topologyNew usizeMax countMax false (fun _ => 2) 6 (fun _ => [2, 3]) r = .ok [2, 3] := by
  revert r; decide

/-- One collective call for each error of `MpiTopology::new` before the native creation. Rank 1
reports its own zero extent, and rank 0 the shared failure. -/
theorem topology_rejected :
    (∀ r : Fin 2, topologyNew usizeMax countMax true (fun _ => 2) 6 (fun _ => [2, 3]) r =
      .error .interCommunicatorUnsupported) ∧
    (∀ r : Fin 2, topologyNew usizeMax countMax false ![1, 2] 6 ![[6], [2, 3]] r =
      .error .inconsistentDimensions) ∧
    (∀ r : Fin 2, topologyNew usizeMax countMax false (fun _ => 0) 6 (fun _ => []) r =
      .error .zeroDimensions) ∧
    (∀ r : Fin 2, topologyNew usizeMax 1 false (fun _ => 2) 6 (fun _ => [2, 3]) r =
      .error .countOverflow) ∧
    topologyNew usizeMax countMax false (fun _ : Fin 2 => 2) 6 ![[2, 3], [0, 3]] 1 =
      .error (.zeroExtent 0) ∧
    topologyNew usizeMax countMax false (fun _ : Fin 2 => 2) 6 ![[2, 3], [0, 3]] 0 =
      .error .collectivePreconditionFailed ∧
    (∀ r : Fin 2, topologyNew usizeMax countMax false (fun _ => 2) 6 (fun _ => [2, 2]) r =
      .error (.communicatorSizeMismatch 4 6)) ∧
    (∀ r : Fin 2, topologyNew 5 countMax false (fun _ => 2) 6 (fun _ => [2, 3]) r =
      .error .sizeOverflow) ∧
    (∀ r : Fin 2, topologyNew usizeMax countMax false (fun _ => 2) 6 ![[2, 3], [3, 2]] r =
      .error .inconsistentProcessGrid) := by
  decide

theorem rankAt_witness (rankOf : List ℕ → ℤ) :
    rankAt countMax [2, 3] [1, 2] rankOf = .ok (rankOf [1, 2]) ∧
    rankAt countMax [2, 3] [1, 3] rankOf = .error (.coordinateOutOfBounds 1 3 3) ∧
    rankAt 1 [2, 3] [1, 2] rankOf = .error .countOverflow ∧
    rankAt countMax [2, 3] [1] rankOf = .error .lengthMismatch := ⟨rfl, rfl, rfl, rfl⟩

/-- Rank 1 of 2 holds columns 1 and 2 of three. -/
theorem pencil_accepted : pencilNew usizeMax countMax 2 1 [4, 3] [1] [2] [1] = none ∧
    pencilNewDefault usizeMax countMax 2 1 [4, 3] [2] [1] = none ∧
    (match rangesAt countMax ![4, 3] [2] [1] (fun _ : Fin 1 => (1 : Fin 2)) with
      | .ok ranges => ranges 0 = (0, 4) ∧ ranges 1 = (1, 3)
      | .error _ => False) := by
  refine ⟨by decide, by decide, ?_⟩
  rw [rangesAt_eq (M := 1) countMax ![4, 3] [2] [1] rfl rfl
    ⟨fun _ : Fin 1 => (1 : Fin 2), fun _ _ _ => Subsingleton.elim _ _⟩]
  exact ⟨rfl, rfl⟩

/-- One call for each error of `Pencil::new_permuted`. -/
theorem pencil_rejected :
    pencilNew usizeMax countMax 1 2 [4] [0, 1] [2, 2] [0, 0] =
        some (.invalidDimensionRelation 1 2) ∧
    pencilNew usizeMax countMax 2 1 [4, 0] [1] [2] [1] = some (.zeroGlobalExtent 1) ∧
    pencilNew 11 countMax 2 1 [4, 3] [1] [2] [1] = some .sizeOverflow ∧
    pencilNew usizeMax countMax 2 1 [4, 3] [2] [2] [1] =
      some (.invalidDecomposition (.outOfBounds 2 2)) ∧
    pencilNew usizeMax countMax 3 2 [4, 3, 2] [1, 1] [2, 2] [0, 0] =
      some (.invalidDecomposition (.duplicate 1)) ∧
    pencilNew usizeMax countMax 2 1 [4, 3] [1] [2] [2] =
      some (.topology (.coordinateOutOfBounds 0 2 2)) ∧
    pencilNew usizeMax 1 2 1 [4, 3] [1] [3] [2] = some (.topology .countOverflow) := by
  decide

/-- Topology axes 0 and 1 cut the spatial axes 2 and 0. -/
theorem complete_witness :
    scatter (![2, 0] : Fin 2 → Fin 3) ![5, 7] (fun _ => 1) = ![7, 1, 5] ∧
    decompositionNew 3 2 [2, 0] = .ok [2, 0] ∧
    decompositionNew 2 3 [0, 1, 0] = .error (.invalidDecompositionRank 2 3) ∧
    decompositionNew 3 2 [2, 3] = .error (.outOfBounds 3 3) ∧
    decompositionNew 3 2 [2, 2] = .error (.duplicate 2) ∧
    spatialAxisNew 3 2 = .ok 2 ∧
    spatialAxisNew 3 3 = .error (.outOfBounds 3 3) := by
  decide

end Constructors

end PencilSpec.Algorithm.Array.AccessWitness
