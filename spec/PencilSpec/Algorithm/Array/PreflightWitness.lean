import PencilSpec.Algorithm.Array.Reductions
import PencilSpec.Algorithm.Array.MapReduce
import PencilSpec.Algorithm.Array.TransposeExecution
import PencilSpec.Algorithm.Array.SpatialRemap.Agreement

/-! Named calls on two ranks: one that succeeds and one for each way to be rejected. -/
namespace PencilSpec.Algorithm.Array.PreflightWitness

open PencilSpec.Spec.Array.Transpose

/-! ## Reductions -/

section Layout
open LayoutPreflight

/-- A view of a `4 × 3` array on two ranks. -/
def view : Call := ⟨[4, 3], [1], [0, 1], [], [2], 1, 0, fun _ => 8, fun _ => []⟩

def machine : Machine 2 := ⟨2 ^ 64 - 1, by decide, fun _ => true⟩

theorem layout_accepted (r : Fin 2) : prepareLayout (fun _ => view) machine r = .ok 12 := by
  revert r; decide

/-- Rank 1 calls another operation, has another shape, or cannot allocate. -/
theorem layout_rejected (r : Fin 2) :
    prepareLayout ![view, { view with operation := 2 }] machine r = .error .descriptorMismatch ∧
    prepareLayout ![view, { view with shape := [4, 5] }] machine r = .error .descriptorMismatch ∧
    prepareLayout (fun _ => view) { machine with allocates := ![true, false] } r =
      .error .preparationFailed := by
  revert r; decide

/-- The element count of rank 1 overflows only after the descriptors agree, so both overflow. -/
theorem layout_overflow (r : Fin 2) :
    prepareLayout (fun _ => { view with shape := [2 ^ 40, 2 ^ 40] }) machine r =
      .error .countOverflow := by
  revert r; decide

end Layout

section MapReduce
open LayoutPreflight (Error)
open MapReduce

def input (extra : List ℕ) (value : ℕ) : Input ℕ := ⟨{ view with extra := extra }, fun _ => value⟩

/-- Rank `r` owns `spatial r` points; the second input broadcasts over the extra dimension. -/
def rank (spatial : ℕ) (value : ℕ) : Rank ℕ ℕ :=
  ⟨7, (2, 1), [input [2] value, input [1] 1], spatial, 0, true⟩

def resources : Resources 2 :=
  ⟨2 ^ 64 - 1, by decide, fun _ => none, fun _ => none, fun _ => none, fun _ => none⟩

def bits (n : ℕ) : List ℕ := [n]

/-- Rank 0 has three points and rank 1 none, so the sum is `2 * 3 * (5 + 1)`. -/
theorem mapReduce_accepted (r : Fin 2) :
    mapReduce (prepareFixed bits ![rank 3 5, rank 0 9] resources false) ![rank 3 5, rank 0 9]
      List.sum (· + ·) r = .ok 36 ∧
    mapReduce (prepareMany bits ![rank 3 5, rank 0 9] resources) ![rank 3 5, rank 0 9]
      List.sum (· + ·) r = .ok 36 := by
  revert r; decide

/-- The ranks disagree about the neutral value. -/
theorem neutral_rejected (r : Fin 2) :
    prepareFixed bits ![rank 3 5, { rank 0 9 with neutral := 1 }] resources false r =
      .error .descriptorMismatch ∧
    prepareMany bits ![rank 3 5, { rank 0 9 with neutral := 1 }] resources r =
      .error .descriptorMismatch := by
  revert r; decide

/-- Extents 2 and 3 do not broadcast. -/
def clash : Rank ℕ ℕ := { rank 3 5 with inputs := [input [2] 5, input [3] 1] }

/-- Three inputs, for `map_reduce3`. -/
def three : Rank ℕ ℕ := { rank 3 5 with inputs := [input [2] 5, input [1] 1, input [2] 4] }

theorem shape_rejected (r : Fin 2) :
    prepareFixed bits (fun _ => clash) resources false r = .error .preconditionFailed ∧
    prepareMany bits (fun _ => clash) resources r = .error .preconditionFailed ∧
    prepareMany bits (fun _ => ({ clash with inputs := [] } : Rank ℕ ℕ)) resources r =
      .error .preconditionFailed := by
  revert r; decide

/-- Unrelated topologies, and counts that overflow. -/
theorem plan_rejected (r : Fin 2) :
    prepareFixed bits (fun _ => { rank 3 5 with related := false }) resources false r =
      .error .preconditionFailed ∧
    prepareFixed bits (fun _ => { rank 3 5 with spatial := 2 ^ 63 }) resources false r =
      .error .countOverflow ∧
    prepareMany bits (fun _ => { rank 3 5 with spatial := 2 ^ 63 }) resources r =
      .error .countOverflow := by
  revert r; decide

/-- Rank 1 runs out of memory: it says so, and rank 0 reports the shared failure. `map_reduce3`
reports the shared failure on both ranks. -/
theorem memory_rejected :
    prepareFixed bits (fun _ => rank 3 5)
        { resources with descriptor := ![none, some .allocationFailed] }
      false 0 = .error .preparationFailed ∧
    prepareFixed bits (fun _ => rank 3 5)
        { resources with shape := ![none, some .allocationFailed] }
      false 1 = .error .allocationFailed ∧
    prepareFixed bits (fun _ => rank 3 5)
        { resources with shape := ![none, some .allocationFailed] }
      false 0 = .error .preconditionFailed ∧
    prepareFixed bits (fun _ => three) { resources with shape := ![none, some .allocationFailed] }
      true 1 = .error .preconditionFailed ∧
    prepareFixed bits (fun _ => three) { resources with strides := ![none, some .allocationFailed] }
      true 1 = .error .preparationFailed ∧
    prepareMany bits (fun _ => rank 3 5)
        { resources with partials := ![none, some .allocationFailed] }
      1 = .error .allocationFailed := by
  decide +kernel

end MapReduce

/-! ## Transposes -/

section Transpose
open TransposePreflight TransposeExecution

def call : ExecCall := ⟨0, (2, 1), [3, 4], [2], [2], [8, 8]⟩

/-- A rank's own result. -/
def passed : Except TransposePreflightError ℕ := .ok 1

/-- The mismatch wins over the local error of rank 1; without it that error stays on rank 1. -/
theorem transpose_rejected :
    (∀ mode r, agreement mode ![call, { call with srcExtra := [3] }]
      ![passed, .error .countOverflow]
      (fun _ => true) r = .error .collectiveDescriptorMismatch) ∧
    (∀ mode r, agreement mode ![call, { call with plan := [3] }] ![passed, .error .countOverflow]
      (fun _ => true) r = .error .collectiveDescriptorMismatch) ∧
    (∀ mode, agreement mode (fun _ => call) ![passed, .error .countOverflow] (fun _ => true) 1 =
      .error .countOverflow) ∧
    (∀ mode, agreement mode (fun _ => call) ![passed, .error .countOverflow] (fun _ => true) 0 =
      .error .collectivePreconditionFailed) := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> intro mode <;> cases mode <;> decide

/-- A failed reservation rejects a point-to-point call only. -/
theorem reservation_rejected :
    agreement .pointToPoint (fun _ => call) (fun _ => passed) ![true, false] 1 =
      .error .preparationFailed ∧
    agreement .pointToPoint (fun _ => call) (fun _ => passed) ![true, false] 0 =
      .error .collectivePreconditionFailed ∧
    ∀ r, agreement .allToAllv (fun _ => call) (fun _ => passed) ![true, false] r = passed := by
  decide

/-- Rank 0 of two: it sends 4 of its 6 points to itself and 2 to rank 1. -/
def common : Common where
  usizeMax := 2 ^ 64 - 1
  countMax := 2 ^ 31 - 1
  mode := .allToAllv
  peers := [⟨0, 0, ⟨4, 4, 0, 0⟩, true⟩, ⟨1, 1, ⟨2, 4, 4, 4⟩, true⟩]
  extent := 2
  batch := 2
  sourceLen := 12
  destinationLen := 16
  cached := none
  workspace := ⟨12, 12, 20, 20⟩
  allocates := true

theorem common_wellFormed : common.WellFormed := by
  refine ⟨⟨6, 8, 0, ?_, rfl, rfl⟩, fun _ h => by cases h⟩
  refine ⟨rfl, by decide, ?_, by decide, by decide, by decide, by decide, rfl, rfl, by decide⟩
  intro i hi
  have : i < 2 := hi
  interval_cases i <;> exact ⟨rfl, rfl⟩

theorem local_accepted : prepareViews common 0 1 0 1 [2] [2] = .ok (12, 16) ∧
    prepareInPlace common 0 (some 0) true = .ok (12, 16) ∧
    prepareViews { common with cached := some (2, 12, 16), allocates := false } 0 1 0 1 [2] [2] =
      .ok (12, 16) := by
  decide

/-- One call for each local error. -/
theorem local_rejected :
    prepareViews common 0 1 5 1 [2] [2] = .error .sourceLayoutMismatch ∧
    prepareViews common 0 1 0 5 [2] [2] = .error .destinationLayoutMismatch ∧
    prepareViews common 0 1 0 1 [2] [1, 2] = .error .extraShapeMismatch ∧
    prepareInPlace common 0 none true = .error .poisoned ∧
    prepareInPlace common 0 (some 5) true = .error .sourceLayoutMismatch ∧
    prepareInPlace common 0 (some 0) false = .error .destinationLayoutMismatch ∧
    prepareCommon { common with workspace := ⟨11, 99, 20, 20⟩ } =
      .error (.workspaceTooSmall 12 11 16 20) ∧
    prepareCommon { common with batch := 2 ^ 30 } = .error .countOverflow ∧
    prepareCommon { common with allocates := false } = .error .preparationFailed := by
  decide

/-- Both ranks time the call, or only rank 0 does. -/
theorem timing_witness :
    let calls (second : Bool) : Fin 2 → TimedCall :=
      ![⟨true, call, fun _ => 3, 20⟩, ⟨second, call, fun _ => 4, 21⟩]
    let run (second : Bool) := observe .pointToPoint false (calls second) (fun _ => passed)
      (fun _ => true) (fun _ _ n => n + 1) (fun _ => 0) id
    (run true 1).timing = some ⟨4, 4, 4, 0, 4, 4, 21⟩ ∧ (run true 1).stateAfter = 1 ∧
      (run false 0).timing = none ∧ (run false 0).stateAfter = 0 ∧
      (run false 0).result = .error .collectiveDescriptorMismatch := by
  decide

end Transpose

/-! ## Values of a transpose -/

section Values
open TransposeDistributed TransposeExecution

/-- A `4 × 3` array on two ranks, distributed along the last axis and then along the first. -/
def pencil (axis : Fin 2) : Pencil 2 1 where
  globalShape := ![4, 3]
  parts _ := 2
  parts_pos _ := by decide
  dec _ := axis
  dec_inj _ _ _ := Subsingleton.elim _ _
  perm := Equiv.refl _

theorem change : DecompChange (pencil 1) (pencil 0) 0 := by
  constructor <;> first | rfl | decide

/-- The in-place call has a specified result, and slot 99 behind the active ones keeps its value. -/
theorem tail_witness (src : (Fin 1 → ℕ) → ℕ → ℕ) (before : ℕ → ℕ) :
    ∃ expected after : ℕ → ℕ, Expected (pencil 1) (pencil 0) 2 src (fun _ => 1) expected ∧
      (∀ slot < 12, after slot = expected slot) ∧ after 99 = before 99 := by
  have hc : (pencil 0).Valid fun _ => 1 := fun _ => Nat.one_lt_two
  obtain ⟨expected, spec⟩ := expected_exists (pencil 1) (pencil 0) 0 change 2 src (fun _ => 1) 0
  obtain ⟨active, tail⟩ := inPlace_preservesTail (pencil 1) (pencil 0) 0 change 2 src
    (fun _ => 1) hc spec (fun _ => 0) before 100
  have len : ((pencil 0).layout fun _ => 1).localLen * 2 = 12 := by decide
  rw [len] at active tail
  exact ⟨expected, _, spec, active, tail 99 (by decide) (by decide)⟩

end Values

/-! ## Raw offsets -/

section Remap
open SpatialRemap.Agreement LayoutPreflight PencilSpec.Spec.Array.Remap

def remap (offset : ℤ) : RemapCall 1 1 :=
  ⟨2, fun _ => 2, ⟨fun _ => 4, fun _ => 0, fun _ => 0⟩, ⟨fun _ => 4, fun _ => 0, fun _ => 0⟩, [],
    fun _ => 1, fun _ => offset, [8, 8]⟩

/-- Offsets 0 and 4 give the same map of a period of 4, but the ranks must pass the same number. -/
theorem offsets_witness (r : Fin 2) :
    agreePlan (fun _ => remap (-3)) (fun _ => true) r = .ok () ∧
    agreePlan ![remap 0, remap 4] (fun _ => true) r = .error .descriptorMismatch ∧
    agreePlan ![remap 0, { remap 0 with extra := [1] }] (fun _ => true) r =
      .error .descriptorMismatch ∧
    agreePlan (fun _ => remap 0) ![true, false] r =
      .error (if r = 1 then .allocationFailed else .preconditionFailed) ∧
    SameAffineMap (fun _ => 4) (remap 0).signs (remap 0).offsets (remap 4).signs
      (remap 4).offsets := by
  refine ⟨?_, ?_, ?_, ?_, fun a d _ => by simp [affineAxis, remap]⟩ <;> revert r <;> decide

end Remap

end PencilSpec.Algorithm.Array.PreflightWitness
