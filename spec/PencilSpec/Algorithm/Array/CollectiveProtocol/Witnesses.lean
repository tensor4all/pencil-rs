import PencilSpec.Algorithm.Array.CollectiveProtocol.Safety
import Mathlib.Data.List.Sublists
import PencilSpec.Algorithm.Array.LayoutPreflight

namespace PencilSpec.Algorithm.Array.CollectiveProtocol.Witnesses

open PencilSpec.Algorithm.Array.CollectiveProtocol.Plan PencilSpec.Algorithm.Array.CollectiveProtocol.Model
open PencilSpec.Algorithm.Array.CollectiveProtocol.Observation

variable {n : ℕ} [NeZero n]

def subsets (n : ℕ) := (List.finRange n).sublists.map List.toFinset

def uniform (a : Api) (root : Fin n) (nonempty : Finset (Fin n)) (batches : ℕ) : List (Inputs n) := do
  let fault ← "none" :: faultNames {} a
  let bad ← if fault == "none" then [∅] else subsets n
  let p : Inputs n := ⟨fun _ => a, fault, bad, root, nonempty, batches, {}, none⟩
  guard (scenario p)
  return p

def gatherCases (n : ℕ) [NeZero n] : List (Inputs n) := do
  let root ← List.finRange n
  let nonempty ← subsets n
  uniform .gather root nonempty 1

def remapCases : List (Inputs 3) := do
  let a ← [Api.prepare, .apply]
  let batches ← [0,2]
  uniform a 0 ∅ batches

def crossCases : List (Inputs 3) := do
  let apis := [Api.prepare, .apply, .sum, .gather]
  let a ← apis
  let b ← apis
  let c ← apis
  let p : Inputs 3 := ⟨fun r => if r = 0 then a else if r = 1 then b else c, "none", ∅, 0, ∅, 1, {}, none⟩
  guard (mixed p && scenario p)
  return p

def gatherInput : Inputs 3 := ⟨fun _ => .gather, "none", ∅, 0, {1}, 1, {}, none⟩

def crossInput : Inputs 3 :=
  ⟨fun r => if r = 0 then .apply else .gather, "none", ∅, 0, ∅, 1, {}, none⟩

def remapInput : Inputs 3 := ⟨fun _ => .apply, "none", ∅, 0, ∅, 2, {}, none⟩

def localInput : Inputs 1 := ⟨fun _ => .gather, "none", ∅, 0, {0}, 1, {}, none⟩

theorem four_initial : (protocol gatherInput).init (.check 0) ∧
    (protocol localInput).init (.check 0) ∧ (protocol crossInput).init (.check 0) ∧
    (protocol remapInput).init (.check 0) := by
  simp only [protocol, and_true]
  decide +kernel

theorem reach_checks (p : Inputs n) (v : scenario p = true) (i : ℕ) (bound : i < checks p) :
    (protocol p).Reachable (.check i) := by
  induction i with
  | zero => exact (protocol p).initial ⟨v, rfl⟩
  | succ i ih => exact (protocol p).advance (ih (by omega)) ⟨.join, by simp [successors, bound]⟩

theorem reach_after (p : Inputs n) (v : scenario p = true) :
    (protocol p).Reachable (afterChecks p) := by
  have pos := checks_positive p
  have h := reach_checks p v (checks p - 1) (by omega)
  exact (protocol p).advance h ⟨.join, by simp [successors, Nat.sub_add_cancel pos]⟩

theorem seed_reachable : (protocol gatherInput).Reachable .seed := by
  have h := reach_after gatherInput four_initial.1.1
  rw [show afterChecks gatherInput = .seed by decide +kernel] at h
  exact h

theorem blocks_reachable (k : ℕ) (le : k ≤ 3) : (protocol gatherInput).Reachable (.blocks k) := by
  induction k with
  | zero => exact (protocol gatherInput).advance seed_reachable ⟨.seed, by simp [successors]⟩
  | succ k ih =>
    exact (protocol gatherInput).advance (ih (by omega)) ⟨.block, by simp [successors, show k < 3 by omega]⟩

theorem gather_ok : ∃ s, (protocol gatherInput).Reachable s ∧ finished gatherInput s = true ∧
    ∀ i, (snapshot gatherInput s).outcome i = .ok :=
  ⟨.blocks 3, blocks_reachable _ le_rfl, by decide, by decide⟩

theorem cross_rejected : (protocol crossInput).Reachable .rejected := by
  have h := reach_after crossInput four_initial.2.2.1.1
  rw [show afterChecks crossInput = .rejected by decide] at h
  exact h

theorem retry_success : (protocol crossInput).Reachable .rejected ∧
    Relation.ReflTransGen (protocol crossInput).next .rejected .summed ∧
    (snapshot crossInput .summed).round = 2 ∧ finished crossInput .summed = true ∧
    ∀ i, (snapshot crossInput .summed).outcome i = .ok := by
  have retries : ∀ i < sumLength crossInput, Relation.ReflTransGen (protocol crossInput).next .rejected (.retry i) := by
    intro i hi
    induction i with
    | zero => exact .single ⟨.retry, by simp [successors, show mixed crossInput = true by decide]⟩
    | succ i ih => exact (ih (by omega)).tail ⟨.join, by simp [successors, hi]⟩
  have pos : 0 < sumLength crossInput := by decide
  exact ⟨cross_rejected, (retries (sumLength crossInput-1) (by omega)).tail
    ⟨.join, by simp [successors, Nat.sub_add_cancel pos]⟩, rfl, rfl, fun _ => rfl⟩

/-! ## Real sum runs: integer, float/complex and the integer failure path -/

/-- A successful integer sum with `i64` partials. -/
def sumIntInput : Inputs 2 :=
  ⟨fun _ => .sum, "none", ∅, 0, ∅, 1, { scalar := .int "i64" }, none⟩

/-- A successful `f64` sum: typed `SUM` then the six-word flag `MAX`. -/
def sumFloatInput : Inputs 2 :=
  ⟨fun _ => .sum, "none", ∅, 0, ∅, 1, { scalar := .float "f64" }, none⟩

/-- A successful complex sum on the same typed path. -/
def sumComplexInput : Inputs 2 :=
  ⟨fun _ => .sum, "none", ∅, 0, ∅, 1, { scalar := .complex "Complex64" }, none⟩

/-- The integer failure path: the local-sum gate fails, then `agree_sum_result` runs its overflow
`MAX` instead of gathering partials or issuing a typed sum. -/
def sumOverflowInput : Inputs 2 :=
  ⟨fun _ => .sum, "localSum", {0}, 0, ∅, 1, { scalar := .int "i32" }, none⟩

theorem sum_scenarios :
    scenario sumIntInput = true ∧ scenario sumFloatInput = true ∧
    scenario sumComplexInput = true ∧ scenario sumOverflowInput = true := by
  decide +kernel

theorem sum_int_success :
    (protocol sumIntInput).Reachable .summed ∧
    finished sumIntInput .summed = true ∧
    (∀ i, (snapshot sumIntInput .summed).outcome i = .ok) ∧
    (trace sumIntInput.shape .sum "none").drop 5 =
      [gate "localSum", gate "partials",
       ⟨"partialsExchange", ⟨"Allgather", "-", "i64", some 1, "cart"⟩⟩] := by
  have v : scenario sumIntInput = true := sum_scenarios.1
  refine ⟨?_, by decide, fun i => by simp [snapshot], by decide +kernel⟩
  have h := reach_after sumIntInput v
  rwa [show afterChecks sumIntInput = .summed by decide +kernel] at h

theorem sum_float_success :
    (protocol sumFloatInput).Reachable .summed ∧
    finished sumFloatInput .summed = true ∧
    (∀ i, (snapshot sumFloatInput .summed).outcome i = .ok) ∧
    (trace sumFloatInput.shape .sum "none").drop 5 =
      [gate "localSum", reduce "sumValues" "SUM" "f64" 1,
       reduce "sumFlags" "MAX" "u32" 6] := by
  have v : scenario sumFloatInput = true := sum_scenarios.2.1
  refine ⟨?_, by decide, fun i => by simp [snapshot], by decide +kernel⟩
  have h := reach_after sumFloatInput v
  rwa [show afterChecks sumFloatInput = .summed by decide +kernel] at h

theorem sum_complex_success :
    (protocol sumComplexInput).Reachable .summed ∧
    finished sumComplexInput .summed = true ∧
    (∀ i, (snapshot sumComplexInput .summed).outcome i = .ok) ∧
    (trace sumComplexInput.shape .sum "none").drop 5 =
      [gate "localSum", reduce "sumValues" "SUM" "Complex64" 1,
       reduce "sumFlags" "MAX" "u32" 6] := by
  have v : scenario sumComplexInput = true := sum_scenarios.2.2.1
  refine ⟨?_, by decide, fun i => by simp [snapshot], by decide +kernel⟩
  have h := reach_after sumComplexInput v
  rwa [show afterChecks sumComplexInput = .summed by decide +kernel] at h

theorem sum_overflow_witness :
    (protocol sumOverflowInput).Reachable (.check 6) ∧
    observe sumOverflowInput (.check 6) 0 =
      some (reduce "sumOverflow" "MAX" "i32" 1) ∧
    (protocol sumOverflowInput).Reachable .rejected ∧
    finished sumOverflowInput .rejected = true ∧
    (∀ i, (snapshot sumOverflowInput .rejected).outcome i = .err) ∧
    (trace sumOverflowInput.shape .sum "localSum").drop 5 =
      [gate "localSum", reduce "sumOverflow" "MAX" "i32" 1] := by
  have v : scenario sumOverflowInput = true := sum_scenarios.2.2.2
  refine ⟨?_, by decide +kernel, ?_, by decide,
    fun i => by simp [snapshot, allocation, sumOverflowInput], by decide +kernel⟩
  · exact reach_checks sumOverflowInput v 6 (by decide +kernel)
  · have h := reach_after sumOverflowInput v
    rwa [show afterChecks sumOverflowInput = .rejected by decide +kernel] at h

/-- A real uniform sum ends in round 1, distinct from the mixed-call retry's round 2. -/
theorem sum_distinct_from_retry :
    (snapshot sumIntInput .summed).round = 1 ∧
    (snapshot crossInput .summed).round = 2 ∧
    mixed sumIntInput = false ∧ mixed crossInput = true := by
  decide +kernel

/-! ## Actual descriptor word counts and chunk sizes -/

/-- A descriptor of exactly one chunk is one full chunk, with no shorter tail. -/
theorem chunked_exactly_full :
    descriptor 64 64 = compareWords "tail" "u64" 64 := by decide

/-- Two full chunks have no short tail: the last chunk is exactly `chunk` words. -/
theorem chunked_multi_full :
    descriptor 64 128 = compareWords "chunk" "u64" 64 ++ compareWords "tail" "u64" 64 := by
  decide

/-- A multi-chunk descriptor of 130 words ends in a two-word tail. -/
theorem chunked_multi_tail :
    descriptor 64 130 =
      compareWords "chunk" "u64" 64 ++ compareWords "chunk" "u64" 64 ++
        compareWords "tail" "u64" 2 := by
  decide

/-- The whole apply wire trace for a 130-word descriptor carries those chunk counts. -/
theorem chunked_apply_trace :
    trace { descriptorWords := 130 } .apply "none" =
      header :: (compareWords "chunk" "u64" 64 ++ compareWords "chunk" "u64" 64 ++
        compareWords "tail" "u64" 2 ++ [gate "views", values]) := by
  decide

/-- The `u32` count of the layout reductions is the length of the halves that
`LayoutPreflight.collectiveDescriptor` compares, for the words of `LayoutPreflight.Call.words`
(`prepare_layout`) or `MapReduce.Rank.words` (`map_reduce_many`). -/
theorem layout_halves (words : List ℕ) :
    layout (2 * words.length) = layout (LayoutPreflight.halves words).length := by
  rw [LayoutPreflight.halves_length]

end PencilSpec.Algorithm.Array.CollectiveProtocol.Witnesses
