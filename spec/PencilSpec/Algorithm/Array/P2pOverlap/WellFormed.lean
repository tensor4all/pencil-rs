import PencilSpec.Algorithm.Array.P2pOverlap.Model

namespace PencilSpec.Algorithm.Array.P2pOverlap.WellFormed

open PencilSpec.Algorithm.Array.P2pOverlap.Model

variable {n : ℕ} (p : Plan n)

def Valid (r : Fin n) : Phase n → Prop
  | .postRecv a | .waitRecv a => a ⊆ incoming p r
  | .postSend a | .waitSend _ a => a ⊆ outgoing p r
  | _ => True

theorem choice_valid {a : Ranks n} {r : Fin n} {q t : Phase n} {event : Action n}
    (hv : Valid p r q) (h : (event, t) ∈ choices p a r q) : Valid p r t := by
  cases q with
  | run =>
    simp only [choices, List.mem_map, Prod.mk.injEq] at h
    obtain ⟨o, _, rfl, rfl⟩ := h
    exact Finset.Subset.refl _
  | barrier => simp [choices] at h
  | _ =>
    simp only [choices, visit] at h
    split at h
    · split at h
      · simp only [List.mem_singleton, Prod.mk.injEq] at h
        rw [h.2]
        exact Finset.Subset.trans (Finset.erase_subset _ _) hv
      · contradiction
    · simp only [List.mem_singleton, Prod.mk.injEq] at h
      rw [h.2]
      simp [Valid]

def Safe : Machine n → Prop
  | .enter => True
  | .rejected => passed p = false
  | .active a => passed p = true ∧ ∀ r, Valid p r (a r)
  | .done _ => passed p = true

theorem reachable_safe {s : Machine n} (h : (protocol p).Reachable s) : Safe p s := by
  refine (protocol p).invariant (I := Safe p) ?_ ?_ h
  · intro s hs
    change s = .enter at hs
    subst s
    trivial
  rintro s t hs ⟨event, step⟩
  cases s with
  | enter =>
    simp [successors, afterCheck] at step
    rw [step.2]
    split <;> simp_all [Safe, first, Valid]
  | active a =>
    obtain ⟨ok, valid⟩ := hs
    simp only [successors] at step
    split at step
    · simp at step
      rw [step.2]
      exact ok
    · simp only [List.mem_flatMap, List.mem_map, Prod.exists, Prod.mk.injEq] at step
      obtain ⟨r, _, e, q, hq, _, rfl⟩ := step
      refine ⟨ok, fun i => ?_⟩
      by_cases hi : i = r
      · subst i
        rw [Function.update_self]
        exact choice_valid p (valid r) hq
      · rw [Function.update_of_ne hi]
        exact valid i
  | rejected | done =>
    simp [successors] at step
    rw [step.2]
    exact hs

theorem reachable_valid (a : Ranks n) (h : (protocol p).Reachable (.active a)) :
    ∀ r, Valid p r (a r) := (reachable_safe p h).2

end PencilSpec.Algorithm.Array.P2pOverlap.WellFormed
