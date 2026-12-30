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

section Norms
open LayoutPreflight Reductions Spec.Array.ArrayOps
open PencilSpec.Algorithm.Array.ArrayOps.Norms (NormScalar NormMag infFlag nanFlag edgeInput
  normValuesReduce normStateFinish)
open scoped NNReal

/-- The finite real `a`. -/
def scalar (a : ℝ≥0) : NormScalar := ⟨fun _ => false, .finite a⟩

/-- Rank 0 holds 3 and rank 1 holds 4. -/
abbrev shards : List (List NormScalar) := [[scalar 3], [scalar 4]]

instance : NeZero shards.length := ⟨by decide⟩

def pair : Call := { view with shape := [2, 1] }

/-- Both norms are 5 on both ranks. -/
theorem norm_accepted (r : Fin shards.length) :
    l2Norm shards (fun _ => pair) machine r = .ok (.finitePos, some 5) ∧
    normBy shards (fun _ => pair) machine r = .ok (.finitePos, some 5) := by
  have ok : prepareLayout (fun _ : Fin shards.length => pair) machine r = .ok 2 := by
    have : ∀ r : Fin 2, prepareLayout (fun _ => pair) machine r = .ok 2 := by decide
    exact this r
  have valid : ∀ xs ∈ shards, ∀ x ∈ xs, x.Valid := by
    simp [shards, NormScalar.Valid, scalar, infFlag, nanFlag]
  have edge : normEdge (edgeInput Finset.univ shards.get) = .finitePos := by
    have flags : edgeInput Finset.univ shards.get = ⟨false, false, false⟩ := by
      have some : ¬ ∀ r ∈ (Finset.univ : Finset (Fin shards.length)), ∀ x ∈ shards.get r,
          x.mag.value = 0 := fun h => by
        have := h (0 : Fin 2) (Finset.mem_univ _) (scalar 3) (by simp)
        simp [scalar, NormMag.value] at this
      unfold edgeInput
      simp only [some, decide_false]
      simp [scalar, nanFlag]
    rw [flags]; rfl
  have five : finiteNorm (fun x : NormScalar => x.mag.value ^ 2) shards = 5 := by
    have : normSq (fun x : NormScalar => x.mag.value ^ 2) shards = 25 := by
      simp [normSq, shards, scalar, NormMag.value, Spec.Array.Collectives.foldShards,
        Spec.Array.Collectives.foldMonoid]
      norm_num
    rw [finiteNorm, this]
    rw [show ((25 : ℝ≥0) : ℝ) = 5 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  have answers := norm_answer shards valid 2 rfl
  rw [edge, five] at answers
  constructor
  · obtain ⟨h1, h2⟩ := answers (normValuesReduce Finset.univ shards.get 2) (by simp)
    simp only [l2Norm, ok]
    exact congrArg Except.ok (Prod.ext h1 h2)
  · obtain ⟨h1, h2⟩ := answers (normStateFinish Finset.univ shards.get 2) (by simp)
    simp only [normBy, ok]
    exact congrArg Except.ok (Prod.ext h1 h2)

/-- The norms return the errors of the preflight. -/
theorem norm_rejected (r : Fin shards.length) :
    l2Norm shards ![pair, { pair with operation := 2 }] machine r = .error .descriptorMismatch ∧
    normBy shards (fun _ => pair) { machine with allocates := ![true, false] } r =
      .error .preparationFailed ∧
    l2Norm shards (fun _ => { view with shape := [2 ^ 40, 2 ^ 40] }) machine r =
      .error .countOverflow := by
  have h1 : ∀ r : Fin 2, prepareLayout ![pair, { pair with operation := 2 }] machine r =
      .error .descriptorMismatch := by decide
  have h2 : ∀ r : Fin 2, prepareLayout (fun _ => pair) { machine with allocates := ![true, false] }
      r = .error .preparationFailed := by decide
  unfold l2Norm normBy
  exact ⟨congrArg (Except.map _) (h1 r), congrArg (Except.map _) (h2 r),
    congrArg (Except.map _) (layout_overflow r)⟩

end Norms

section MapReduce
open LayoutPreflight (Error)
open MapReduce

def input (extra : List ℕ) (value : ℕ) : Input ℕ := ⟨{ view with extra := extra }, fun _ => value⟩

/-- Rank `r` owns `spatial r` points; the second input broadcasts over the extra dimension. -/
def rank (spatial : ℕ) (value : ℕ) : Rank ℕ ℕ :=
  ⟨7, (2, 1), [input [2] value, input [1] 1], spatial, 0, true⟩

def resources : Resources 2 :=
  ⟨2 ^ 64 - 1, by decide, fun _ => none, fun _ => none, fun _ => true, fun _ => none,
    fun _ _ => none, fun _ => none⟩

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
    prepareFixed bits (fun _ => three)
        { resources with strides := ![fun _ => none, fun _ => some .allocationFailed] }
      true 1 = .error .preparationFailed ∧
    prepareMany bits (fun _ => rank 3 5)
        { resources with partials := ![none, some .allocationFailed] }
      1 = .error .allocationFailed ∧
    prepareMany bits (fun _ => rank 3 5) { resources with buffers := ![true, false] } 0 =
      .error .preparationFailed := by
  decide +kernel

/-- The `lengths` reservation of `prepare_map_reduce_many` precedes the descriptor-length overflow
check: when both fail, the allocation error wins. -/
theorem lengths_before_overflow (r : Fin 2) :
    prepareMany bits (fun _ => rank 3 5)
        { resources with usizeMax := 1, usize_lt := (by decide) } r = .error .countOverflow ∧
    prepareMany bits (fun _ => rank 3 5) { resources with
        usizeMax := 1, usize_lt := (by decide), lengths := fun _ => some .allocationFailed } r =
      .error .allocationFailed := by
  revert r; decide +kernel

/-- The combined descriptors have different lengths, which `map_reduce_many` agrees on its own. -/
theorem length_rejected (r : Fin 2) :
    prepareMany bits ![rank 3 5, { rank 3 5 with inputs := [input [2, 1] 5, input [1, 1] 1] }]
      resources r = .error .descriptorMismatch := by
  revert r; decide +kernel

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

end Transpose

/-! ## Values of a transpose -/

section Values
open TransposeDistributed TransposeExecution TransposeBuffer TransposeExchange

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

/-- One call on two ranks, with 20 send and 20 receive slots, enough for every rank. -/
def setting (mode : TransportMode) (inPlace : Bool) (reserved : Fin 2 → Bool) : Setting 2 1 2 where
  source := pencil 1
  destination := pencil 0
  axis := 0
  change := change
  extra := 2
  coords r _ := r
  valid r _ := r.isLt
  rankAt c := if c 0 = 1 then 1 else 0
  own r := by revert r; decide
  lookup j := j
  mode := mode
  inPlace := inPlace
  locals r := ⟨2 ^ 64 - 1, 2 ^ 31 - 1, ⟨20, 20, 20, 20⟩, true, 7, 8, (7, 8), ([2], [2]), true,
      reserved r⟩

def timedCall (r : Fin 2) : TimedCall :=
  ⟨true, ⟨0, (2, 1), [3, 4], [2], [2], [8, 8]⟩, fun _ => 3, 20 + r⟩

/-- Rank `r` holds the slot numbers from `100 * r` on; the array is in the source layout. -/
def before (r : Fin 2) : RankState ℕ :=
  ⟨⟨fun i => 100 * r + i, fun i => 100 * r + i, some 7, fun _ => 0, fun _ => 0⟩, none⟩

/-- Every transport and both kinds of call succeed. The values are the specified ones, slot 99
behind the active ones is kept, and each call reports its own total. -/
theorem call_accepted (mode : TransportMode) (inPlace : Bool) (r : Fin 2) :
    let T := setting mode inPlace fun _ => true
    let after := (T.run (fun s => (timedCall s).exec mode inPlace) before r).2.data
    (∃ expected, Expected (pencil 1) (pencil 0) 2 (T.sources before) (fun _ => r) expected ∧
      ∀ slot < 12, after.storage slot = expected slot) ∧
    after.storage 99 = 100 * r + 99 ∧ after.active = some (if inPlace then 8 else 7) ∧
    ((observe T timedCall before (fun d => d.storage 99) r).timing.map (·.total)) =
      some (20 + r.val) := by
  intro T after
  have agree : ∃ v, T.agreed (fun s => (timedCall s).exec mode inPlace) before r = .ok v := by
    have all : ∀ (mode : TransportMode) (inPlace : Bool) (r : Fin 2),
        (match (setting mode inPlace fun _ => true).agreed
            (fun s => (timedCall s).exec mode inPlace)
          before r with | .ok _ => true | .error _ => false) = true := by
      intro mode inPlace; cases mode <;> cases inPlace <;> decide +kernel
    have := all mode inPlace r
    cases h : T.agreed (fun s => (timedCall s).exec mode inPlace) before r with
    | ok v => exact ⟨v, rfl⟩
    | error e => rw [h] at this; cases this
  obtain ⟨v, agree⟩ := agree
  have ok : (T.run (fun s => (timedCall s).exec mode inPlace) before r).1 = .ok () := by
    rw [T.run_ok _ before r agree]
  obtain ⟨expected, spec⟩ := expected_exists (pencil 1) (pencil 0) 0 change 2 (T.sources before)
    (fun _ => r.val) 0
  obtain ⟨⟨values, tail⟩, -, active⟩ := T.run_values _ before r ok spec 100
  have lengths : ∀ r : Fin 2, ((pencil 0).layout fun _ => r.val).localLen * 2 = 12 := by decide
  have len := lengths r
  refine ⟨⟨expected, spec, fun slot h => values slot (len.symm ▸ h)⟩,
    tail 99 (le_trans (le_of_eq len) (by decide)) (by decide), active.trans ?_, ?_⟩
  · cases inPlace <;> rfl
  · rw [observe_timing T timedCall before (fun d => d.storage 99) r agree]; rfl

/-- Rank 1 cannot reserve its requests, or holds a poisoned array. No storage changes and nothing is
timed. Rank 0 passes its own preflight and stores its key, for extra count 2 and the lengths 8 and
12, although the call is rejected. -/
theorem call_rejected :
    let T := setting .pointToPoint true ![true, false]
    let run := T.run (fun s => (timedCall s).exec .pointToPoint true) before
    let poisoned : Fin 2 → RankState ℕ :=
      ![before 0, { before 1 with data := { (before 1).data with active := none } }]
    let bad := (setting .allToAllv true fun _ => true).run
      (fun s => (timedCall s).exec .allToAllv true) poisoned
    (run 0).1 = .error .collectivePreconditionFailed ∧ (run 1).1 = .error .preparationFailed ∧
    (run 0).2.data = (before 0).data ∧ (run 0).2.cache = some (2, 8, 12) ∧
    (observe T timedCall before (fun d => d.storage 0) 0).timing = none ∧
    (bad 1).1 = .error .poisoned ∧ (bad 0).1 = .error .collectivePreconditionFailed ∧
    (bad 1).2.data.active = none := by
  intro T run poisoned bad
  have h0 : T.agreed (fun s => (timedCall s).exec .pointToPoint true) before 0 =
      .error .collectivePreconditionFailed := by decide +kernel
  have h1 : T.agreed (fun s => (timedCall s).exec .pointToPoint true) before 1 =
      .error .preparationFailed := by decide +kernel
  have p0 : (setting .allToAllv true fun _ => true).agreed
      (fun s => (timedCall s).exec .allToAllv true) poisoned 0 =
        .error .collectivePreconditionFailed := by decide +kernel
  have p1 : (setting .allToAllv true fun _ => true).agreed
      (fun s => (timedCall s).exec .allToAllv true) poisoned 1 = .error .poisoned := by
    decide +kernel
  have key : T.cached (fun s => (timedCall s).exec .pointToPoint true) before 0 =
      some (2, 8, 12) := by decide +kernel
  have r0 : run 0 = _ := T.run_error _ before 0 h0
  have r1 : run 1 = _ := T.run_error _ before 1 h1
  have b0 : bad 0 = _ := (setting .allToAllv true fun _ => true).run_error _ poisoned 0 p0
  have b1 : bad 1 = _ := (setting .allToAllv true fun _ => true).run_error _ poisoned 1 p1
  rw [r0, r1, b0, b1, observe_timing_error T timedCall before _ 0 h0]
  exact ⟨rfl, rfl, rfl, key, rfl, rfl, rfl, rfl⟩

/-- Only rank 0 times the call: the operation words differ, so the headers do. Both ranks report the
mismatch, nothing is timed, and no preflight has touched a cached key. An untimed call succeeds
without fields. -/
theorem timing_rejected (r : Fin 2) :
    let T := setting .allToAllv false fun _ => true
    let mixed : Fin 2 → TimedCall := ![timedCall 0, { timedCall 1 with timed := false }]
    let untimed : Fin 2 → TimedCall := fun s => { timedCall s with timed := false }
    let run := T.run (fun s => (mixed s).exec .allToAllv false) before r
    run.1 = .error .collectiveDescriptorMismatch ∧ run.2.cache = none ∧
      (observe T mixed before (fun d => d.storage 0) r).timing = none ∧
      (T.run (fun s => (untimed s).exec .allToAllv false) before r).1 = .ok () ∧
      (observe T untimed before (fun d => d.storage 0) r).timing = none := by
  intro T mixed untimed run
  have bad : ∀ r, T.agreed (fun s => (mixed s).exec .allToAllv false) before r =
      .error .collectiveDescriptorMismatch := by decide +kernel
  have key : ∀ r, T.cached (fun s => (mixed s).exec .allToAllv false) before r = none := by
    decide +kernel
  have good : ∀ r, T.agreed (fun s => (untimed s).exec .allToAllv false) before r =
      T.check r (before r) := by decide +kernel
  have passes : ∀ r, (T.check r (before r)).isOk = true := by decide +kernel
  have h : run = _ := T.run_error _ before r (bad r)
  cases ok : T.check r (before r) with
  | error e => have := passes r; rw [ok] at this; cases this
  | ok v =>
    rw [h, observe_timing_error T mixed before _ r (bad r),
      T.run_ok _ before r ((good r).trans ok), observe_timing T untimed before _ r
          ((good r).trans ok)]
    exact ⟨rfl, key r, rfl, rfl, rfl⟩

/-- Rank 1 of a single sub-communicator of two ranks is about to run its callback: its unpacked
values are the specified ones. -/
theorem callback_witness (src : (Fin 1 → ℕ) → ℕ → ℕ) :
    ∃ expected, Expected (pencil 1) (pencil 0) 2 src (fun _ => 1) expected ∧
      ∀ slot < 12, unpackFrom (pencil 1) (pencil 0) 0 change 2 (fun _ => 1)
        (fun _ => Nat.one_lt_two) (selfCopy (pencil 1) src fun _ => 1)
        (received (pencil 1) (pencil 0) 0 2 src (fun _ => 1) Nat.one_lt_two
          (P2pOverlap.Model.requests (plan (pencil 1) (pencil 0) 0 2
            (P2pOverlap.Model.Fibres.single 2) (fun r _ => r) (fun j => j) (fun _ => true)
            fun _ => true) (1 : Fin 2) .run).completedRecv fun _ => 0) (fun _ => 0) slot =
          expected slot := by
  obtain ⟨expected, spec⟩ := expected_exists (pencil 1) (pencil 0) 0 change 2 src (fun _ => 1) 0
  have values := callback_boundary (pencil 1) (pencil 0) 0 change 2 src
    (P2pOverlap.Model.Fibres.single 2) (fun r _ => r) (fun j => j) (fun _ => rfl) 1
    (fun _ => Nat.one_lt_two) (fun _ => funext fun a => by rw [Subsingleton.elim a 0]; rfl) spec
    (fun _ => true) (fun _ => true) (fun _ => .run) false rfl (fun _ => 0) fun _ => 0
  have len : ((pencil 0).layout fun _ => 1).localLen * 2 = 12 := by decide
  simp only [Fin.val_one] at values
  rw [len] at values
  exact ⟨expected, spec, values⟩

/-- Rank 0's self segments are nonempty. With distinct workspace sentinels (send `777`, receive
`888`), out of place the self send segment keeps its sentinel and in place it holds the packed
value; the peer send segment holds the packed value and the self receive segment keeps its sentinel
in both modes. -/
theorem workspace_sentinels (mode : TransportMode) (inPlace : Bool) :
    let T := setting mode inPlace fun _ => true
    let d : Buffers ℕ := ⟨fun _ => 0, fun _ => 0, some 7, fun _ => 777, fun _ => 888⟩
    let wS : PeerSlot 2 2 (sendSize (pencil 1) (pencil 0) 0 fun _ => 0) :=
      ⟨⟨0, by decide⟩, ⟨0, by decide⟩, ⟨0, by decide⟩⟩
    let wP : PeerSlot 2 2 (sendSize (pencil 1) (pencil 0) 0 fun _ => 0) :=
      ⟨⟨1, by decide⟩, ⟨0, by decide⟩, ⟨0, by decide⟩⟩
    let wR : PeerSlot 2 2 (recvSize (pencil 1) (pencil 0) 0 fun _ => 0) :=
      ⟨⟨0, by decide⟩, ⟨0, by decide⟩, ⟨0, by decide⟩⟩
    (T.pack before 0 d).send wS.index = (if inPlace then sendBuffer (pencil 1) (pencil 0) 0
      (fun _ => 0) 2 (T.sources before) (PeerSlot.peerEquiv _ _ _ wS) else 777) ∧
    (T.pack before 0 d).send wP.index = sendBuffer (pencil 1) (pencil 0) 0 (fun _ => 0) 2
      (T.sources before) (PeerSlot.peerEquiv _ _ _ wP) ∧
    (T.exchange before 0 (T.pack before 0 d)).receive wR.index = 888 := by
  intro T d wS wP wR
  refine ⟨?_, T.pack_peer before 0 d wP fun h => Nat.one_ne_zero h,
    T.exchange_receive_self before 0 _ _ (PeerSlot.index_lt_len wR) ?_⟩
  · cases inPlace
    · exact T.pack_self_out_of_place before 0 d rfl wS rfl
    · exact T.pack_in_place before 0 d rfl wS
  · exact congrArg (fun w => w.1.val) (PeerSlot.peerEquiv_symm_index wR)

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
