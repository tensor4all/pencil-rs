import PencilSpec.Algorithm.Array.CollectiveProtocol.Model

namespace PencilSpec.Algorithm.Array.CollectiveProtocol.Progress

open PencilSpec.Algorithm.Array.CollectiveProtocol.Model PencilSpec.Algorithm.Array.CollectiveProtocol.Plan

variable {n : ℕ} [NeZero n] (p : Inputs n)

/-- Reserve enough work in round one for either a gather, a packing pass or one complete retry. A
failed mixed header resets `pc`, but not this budget. -/
def measure : Stage n → ℕ
  | .retry i => sumLength p - i
  | .rejected => sumLength p + 1
  | .blocks k => n - k
  | .seed => n + 1
  | .packing left => left.card + 1
  | .check i => n + sumLength p + 3 + (checks p - i)
  | _ => 0

private theorem after_bound : measure p (afterChecks p) < n + sumLength p + 3 := by
  unfold afterChecks
  split
  · simp [measure]; omega
  cases a : p.api 0 with
  | gather => cases h : needSeed p <;> simp [measure] <;> omega
  | apply => simp [measure]; omega
  | _ => simp [measure]

private theorem next_exists (s : Stage n) : ∃ t, (protocol p).next s t := by
  change ∃ t e, (e,t) ∈ successors p s
  cases s with
  | packing left =>
    by_cases h : left = ∅
    · exact ⟨.applied, .join, by simp [successors, h]⟩
    obtain ⟨r, hr⟩ := Finset.nonempty_iff_ne_empty.mpr h
    exact ⟨.packing (left.erase r), .pack r, by simp [successors, h, hr]⟩
  | rejected | blocks => simp only [successors]; split <;> simp
  | _ => simp [successors]

private theorem decreases {s t : Stage n} (hr : (protocol p).Reachable s)
    (move : (protocol p).next s t) :
    (finished p s = true ∧ s = t) ∨ measure p t < measure p s := by
  have safe := (reachable_safe p hr).2
  obtain ⟨e, step⟩ := move
  cases s with
  | check i =>
    simp [successors] at step
    rw [step.2]
    right
    split
    · simp only [measure]; omega
    · exact Nat.lt_of_lt_of_le (after_bound p) (Nat.le_add_right _ _)
  | retry i =>
    have h : i < sumLength p := safe.2
    simp [successors] at step
    rw [step.2]
    right
    split <;> simp only [measure] <;> omega
  | packing left =>
    right
    simp only [successors] at step
    split at step
    · simp at step; rw [step.2]; simp [measure]
    · simp only [List.mem_map, List.mem_filter, decide_eq_true_eq, Prod.mk.injEq] at step
      obtain ⟨r, ⟨_, hr⟩, _, rfl⟩ := step
      exact Nat.succ_lt_succ (Finset.card_erase_lt_of_mem hr)
  | rejected =>
    cases h : mixed p <;> simp [successors, h] at step <;> rw [step.2] <;> simp [finished, h, measure]
  | blocks k =>
    by_cases h : k < n
    · simp [successors, h] at step; rw [step.2]; right; simp only [measure]; omega
    · simp [successors, h] at step; rw [step.2]; simp [finished, Nat.le_of_not_gt h]
  | _ => simp [successors] at step; rw [step.2]; simp [finished, measure]

theorem deadlock_free {s : Stage n} (hr : (protocol p).Reachable s)
    (unfinished : finished p s ≠ true) : (protocol p).Enabled s := by
  obtain ⟨t, h⟩ := next_exists p s
  refine ⟨t, h, ?_⟩
  rintro rfl
  exact (decreases p hr h).elim (fun done => unfinished done.1) (Nat.lt_irrefl _)

theorem terminates : (protocol p).Terminates (fun s => finished p s = true) (measure p) Nat.lt := by
  refine ⟨Nat.lt_wfRel.wf, fun _ => deadlock_free p, ?_, ?_⟩
  · rintro s t hr ⟨step, ne⟩
    exact (decreases p hr step).resolve_left (fun h => ne h.2)
  · rintro s t _ done ⟨e, step⟩
    cases s with
    | rejected => simp [finished] at done; simp [successors, done] at step; rw [step.2]; simp [finished, done]
    | blocks k =>
      simp [finished] at done
      simp [successors, Nat.not_lt.mpr done] at step
      rw [step.2]; simp [finished, done]
    | summed | prepared | applied => simp [successors] at step; rw [step.2]; rfl
    | _ => contradiction

theorem eventually_finished {x : ℕ → Stage n} (h : (protocol p).Trace x)
    (fair : (protocol p).Fair x) : ∃ i, ∀ j ≥ i, finished p (x j) = true :=
  (protocol p).eventually_done (terminates p) h fair

end PencilSpec.Algorithm.Array.CollectiveProtocol.Progress
