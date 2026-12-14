import PencilSpec.Algorithm.CollectiveProtocol.Plan
import PencilSpec.Spec.CollectiveOperationContract

/-! Each blocking call advances every rank together. `check i` records the number
of completed calls, not a per-rank arrival time. The only independent steps are
packing and the seed/block rendezvous. -/
namespace PencilSpec.Algorithm.CollectiveProtocol.Model

open PencilSpec.Algorithm.CollectiveProtocol.Plan PencilSpec.Spec.Protocol

inductive Stage (n : ℕ) where
  | check (i : ℕ)
  | rejected
  | retry (i : ℕ)
  | summed
  | prepared
  | packing (left : Finset (Fin n))
  | applied
  | seed
  | blocks (cursor : ℕ)
  deriving DecidableEq

inductive Action (n : ℕ) where
  | join | pack (r : Fin n) | seed | block | retry | terminated
  deriving DecidableEq

variable {n : ℕ} [NeZero n] (p : Inputs n)

def sumLength := (trace .sum "none").length

def needSeed : Bool :=
  if h : p.nonempty.Nonempty then p.nonempty.min' h != p.root else false

/-- Apply checks end before packing. All other successful plans include their
last blocking collective. A mixed header or a failed gate ends the run early. -/
def checks : ℕ :=
  if mismatch p then 1
  else if failed p then firstFailure (p.api 0) p.fault + 1
  else (trace (p.api 0) p.fault).length - (if p.api 0 = .apply then 1 else 0)

def afterChecks : Stage n :=
  if mismatch p || failed p then .rejected
  else match p.api 0 with
    | .gather => if needSeed p then .seed else .blocks 0
    | .apply => .packing Finset.univ
    | .prepare => .prepared
    | .sum => .summed

def finished : Stage n → Bool
  | .check _ | .retry _ | .packing _ | .seed => false
  | .rejected => !mixed p
  | .blocks k => decide (n ≤ k)
  | _ => true

def successors : Stage n → List (Action n × Stage n)
  | .check i => [(.join, if i + 1 < checks p then .check (i+1) else afterChecks p)]
  | .rejected => if mixed p then [(.retry, .retry 0)] else [(.terminated, .rejected)]
  | .retry i => [(.join, if i + 1 < sumLength then .retry (i+1) else .summed)]
  | .packing left => if left = ∅ then [(.join, .applied)] else
      ((List.finRange n).filter (· ∈ left)).map fun r => (.pack r, .packing (left.erase r))
  | .seed => [(.seed, .blocks 0)]
  | .blocks k => if k < n then [(.block, .blocks (k+1))] else [(.terminated, .blocks k)]
  | .summed => [(.terminated, .summed)]
  | .prepared => [(.terminated, .prepared)]
  | .applied => [(.terminated, .applied)]

def protocol : System (Stage n) where
  init s := scenario p = true ∧ s = .check 0
  next s t := ∃ e, (e,t) ∈ successors p s

def Success (a : Api) : Prop := mixed p = false ∧ failed p = false ∧ p.api 0 = a

def Safe : Stage n → Prop
  | .check i => i < checks p
  | .rejected => mixed p = true ∨ failed p = true
  | .retry i => mixed p = true ∧ i < sumLength
  | .summed => mixed p = true
  | .prepared => Success p .prepare
  | .packing _ | .applied => Success p .apply
  | .seed => Success p .gather ∧ needSeed p = true
  | .blocks k => Success p .gather ∧ k ≤ n

theorem checks_positive : 0 < checks p := by
  unfold checks
  split
  · decide
  split
  · omega
  cases h : p.api 0 <;> simp [trace]

theorem after_safe (v : scenario p = true) : Safe p (afterChecks p) := by
  unfold afterChecks
  rw [mismatch_eq]
  split
  · rename_i h; exact Bool.or_eq_true_iff.mp h
  · rename_i h
    have hm : mixed p = false := by simp_all
    have hf : failed p = false := by simp_all
    cases a : p.api 0 with
    | sum => simp [scenario, hm, a] at v
    | gather => cases seed : needSeed p <;> simp [Safe, Success, seed, hm, hf, a]
    | _ => exact ⟨hm, hf, a⟩

theorem reachable_safe {s : Stage n} (h : (protocol p).Reachable s) :
    scenario p = true ∧ Safe p s := by
  refine (protocol p).invariant (I := fun t => scenario p = true ∧ Safe p t) ?_ ?_ h
  · rintro _ ⟨v, rfl⟩
    exact ⟨v, checks_positive p⟩
  rintro s t ⟨v, safe⟩ ⟨e, step⟩
  refine ⟨v, ?_⟩
  cases s with
  | check i =>
    simp [successors] at step
    rw [step.2]
    split
    · assumption
    · exact after_safe p v
  | rejected =>
    simp only [successors] at step
    split at step <;> simp at step <;> rw [step.2]
    · exact ⟨by assumption, by decide⟩
    · exact safe
  | retry i =>
    simp [successors] at step
    rw [step.2]
    split
    · exact ⟨safe.1, by assumption⟩
    · exact safe.1
  | packing left =>
    simp only [successors] at step
    split at step
    · simp at step; rw [step.2]; exact safe
    · simp only [List.mem_map, Prod.mk.injEq] at step
      obtain ⟨_, _, _, rfl⟩ := step
      exact safe
  | seed => simp [successors] at step; rw [step.2]; exact ⟨safe.1, Nat.zero_le _⟩
  | blocks k =>
    simp only [successors] at step
    split at step <;> simp at step <;> rw [step.2]
    · exact ⟨safe.1, by omega⟩
    · exact safe
  | _ => simp [successors] at step; rw [step.2]; exact safe

end PencilSpec.Algorithm.CollectiveProtocol.Model
