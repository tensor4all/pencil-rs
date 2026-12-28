import PencilSpec.Algorithm.Array.CollectiveProtocol.Model

namespace PencilSpec.Algorithm.Array.CollectiveProtocol.Refinement

open PencilSpec.Spec.Array.CollectiveOperationContract PencilSpec.Algorithm.Array.CollectiveProtocol.Plan
open PencilSpec.Algorithm.Array.CollectiveProtocol.Model

variable {n : ℕ} [NeZero n] (p : Inputs n)

def writesBefore (nonempty : Finset (Fin n)) : ℕ → ℕ
  | 0 => 0
  | k + 1 => writesBefore nonempty k + if ∃ i ∈ nonempty, i.val = k then 1 else 0

def served (root : Fin n) (k : ℕ) (i : Fin n) : Bool :=
  if i = root then decide (k = n) else decide (i.val < k)

def gather (k : ℕ) : State n :=
  ⟨1, true, false, true, served p.root k, writesBefore p.nonempty k,
   fun i => if served p.root k i then .ok else .pending⟩

def pack (left : Finset (Fin n)) : State n :=
  { fresh n 1 with preflightDone := true, payloadActive := decide (left ≠ Finset.univ) }

def applied : State n :=
  { commit n 1 with payloadActive := true, writes := if p.batches = 0 then 0 else 1 }

def view : Stage n → State n
  | .check _ => fresh n 1
  | .rejected => reject n 1
  | .retry _ => fresh n 2
  | .summed => commit n (if mixed p then 2 else 1)
  | .prepared => commit n 1
  | .packing left => pack left
  | .applied => applied p
  | .seed => gather p 0
  | .blocks k => gather p k

theorem begin_gather : Step (fresh n 1) (gather p 0) := by
  have eq : gather p 0 = { fresh n 1 with preflightDone := true, payloadActive := true } := by
    have empty (i : Fin n) : served p.root 0 i = false := by simp [served, NeZero.ne' n]
    simp [gather, empty, fresh, writesBefore, show served p.root 0 = fun _ => false from funext empty]
  rw [eq]
  exact .admitCall _ _

theorem after_step : Step (fresh n 1) (view p (afterChecks p)) := by
  unfold afterChecks
  rw [mismatch_eq]
  split
  · exact .rejectCall _
  · rename_i h
    cases ha : p.api 0 with
    | prepare => exact .admitAndCommitAll _
    | apply => exact .admitCall _ _
    | gather => cases hn : needSeed p <;> exact begin_gather p
    | sum =>
      simp only [view, show mixed p = false by simp_all]
      exact .admitAndCommitAll 1

omit [NeZero n] in
theorem block_step (k : ℕ) (lt : k < n) : Step (gather p k) (gather p (k+1)) := by
  apply Step.work
  have root : served p.root k p.root = false := by simp [served, lt.ne]
  have mono (i) : served p.root k i = true → served p.root (k+1) i = true := by
    unfold served; split <;> simp <;> omega
  refine ⟨⟨rfl, rfl, p.root, by simp [gather, root]⟩, rfl, rfl, rfl, fun _ => rfl, mono, ?_, ?_, ?_, ?_⟩
  · intro i; simp [gather]; split <;> decide
  · simpa [gather] using mono
  · simp [gather]
  · simp only [gather, writesBefore]; split <;> simp

omit [NeZero n] in
theorem pack_step (left : Finset (Fin n)) (r : Fin n) : Step (pack left) (pack (left.erase r)) := by
  apply Step.work
  have active : left.erase r ≠ Finset.univ := fun h => Finset.notMem_erase _ _ (h.symm ▸ Finset.mem_univ r)
  refine ⟨⟨rfl, rfl, r, rfl⟩, rfl, rfl, rfl, fun _ => decide_eq_true active, ?_, ?_, ?_, ?_, Or.inl rfl⟩ <;>
    simp [pack, fresh]

theorem values_step : Step (pack ∅) (applied p) := by
  apply Step.work
  refine ⟨⟨rfl, rfl, 0, rfl⟩, rfl, rfl, rfl, fun _ => rfl, fun _ _ => rfl,
    fun _ => by change Outcome.ok ≠ .err; decide, fun _ _ => rfl, fun _ _ => rfl, ?_⟩
  by_cases h : p.batches = 0 <;> simp [applied, pack, fresh, h]

theorem refinement : (protocol p).Refines (contract n) (view p) where
  initial := by rintro _ ⟨_, rfl⟩; rfl
  simulate := by
    rintro s t hr ⟨e, step⟩
    have v := (reachable_safe p hr).1
    cases s with
    | check i =>
      simp [successors] at step
      rw [step.2]
      split
      · exact Or.inr rfl
      · exact Or.inl (after_step p)
    | retry i =>
      simp [successors] at step
      rw [step.2]
      split
      · exact Or.inr rfl
      · have hm : mixed p = true := (reachable_safe p hr).2.1
        simp only [view, hm]
        exact Or.inl (.admitAndCommitAll 2)
    | rejected =>
      simp only [successors] at step
      split at step <;> simp at step <;> rw [step.2]
      · exact Or.inl (.retryAfterRejection 1)
      · exact Or.inr rfl
    | packing left =>
      simp only [successors] at step
      split at step
      · rename_i h; subst left; simp at step; rw [step.2]; exact Or.inl (values_step p)
      · simp only [List.mem_map, Prod.mk.injEq] at step
        obtain ⟨r, _, _, rfl⟩ := step
        exact Or.inl (pack_step left r)
    | blocks k =>
      simp only [successors] at step
      split at step <;> simp at step <;> rw [step.2]
      · exact Or.inl (block_step p k (by assumption))
      · exact Or.inr rfl
    | _ => simp [successors] at step; rw [step.2]; exact Or.inr rfl

theorem trace_refines {x : ℕ → Stage n} (h : (protocol p).Trace x) :
    (contract n).Trace (view p ∘ x) := (protocol p).map_trace (refinement p) h

end PencilSpec.Algorithm.Array.CollectiveProtocol.Refinement
