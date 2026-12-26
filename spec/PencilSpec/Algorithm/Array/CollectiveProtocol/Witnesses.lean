import PencilSpec.Algorithm.Array.CollectiveProtocol.Safety
import Mathlib.Data.List.Sublists

namespace PencilSpec.Algorithm.Array.CollectiveProtocol.Witnesses

open PencilSpec.Algorithm.Array.CollectiveProtocol.Plan PencilSpec.Algorithm.Array.CollectiveProtocol.Model
open PencilSpec.Algorithm.Array.CollectiveProtocol.Observation

variable {n : ℕ} [NeZero n]

def subsets (n : ℕ) := (List.finRange n).sublists.map List.toFinset

def uniform (a : Api) (root : Fin n) (nonempty : Finset (Fin n)) (batches : ℕ) : List (Inputs n) := do
  let fault ← "none" :: faultNames a
  let bad ← if fault == "none" then [∅] else subsets n
  let p : Inputs n := ⟨fun _ => a, fault, bad, root, nonempty, batches⟩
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
  let p : Inputs 3 := ⟨fun r => if r = 0 then a else if r = 1 then b else c, "none", ∅, 0, ∅, 1⟩
  guard (mixed p && scenario p)
  return p

def gatherInput : Inputs 3 := ⟨fun _ => .gather, "none", ∅, 0, {1}, 1⟩

def crossInput : Inputs 3 :=
  ⟨fun r => if r = 0 then .apply else .gather, "none", ∅, 0, ∅, 1⟩

def remapInput : Inputs 3 := ⟨fun _ => .apply, "none", ∅, 0, ∅, 2⟩

def localInput : Inputs 1 := ⟨fun _ => .gather, "none", ∅, 0, {0}, 1⟩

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
  have retries : ∀ i < sumLength, Relation.ReflTransGen (protocol crossInput).next .rejected (.retry i) := by
    intro i hi
    induction i with
    | zero => exact .single ⟨.retry, by simp [successors, show mixed crossInput = true by decide]⟩
    | succ i ih => exact (ih (by omega)).tail ⟨.join, by simp [successors, hi]⟩
  have pos : 0 < sumLength := by decide
  exact ⟨cross_rejected, (retries (sumLength-1) (by omega)).tail
    ⟨.join, by simp [successors, Nat.sub_add_cancel pos]⟩, rfl, rfl, fun _ => rfl⟩

end PencilSpec.Algorithm.Array.CollectiveProtocol.Witnesses
