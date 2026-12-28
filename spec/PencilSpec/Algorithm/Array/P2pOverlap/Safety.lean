import PencilSpec.Algorithm.Array.P2pOverlap.WellFormed
import PencilSpec.Algorithm.Array.Preflight

namespace PencilSpec.Algorithm.Array.P2pOverlap.Safety

open PencilSpec.Algorithm.Array.P2pOverlap.Model PencilSpec.Algorithm.Array.P2pOverlap.WellFormed
open PencilSpec.Spec.Array.P2pTransposeContract

variable {k m : ℕ} (p : Plan k m)

theorem passed_iff : passed p = true ↔ Admitted (input p) := by
  simp [passed, Admitted, input]

/-- Preflight failures take precedence over reservation failures. -/
def abortOutcome (i : Fin k) : Outcome :=
  if (List.finRange k).all p.preflight then
    if p.reserved i then .peerReserveErr else .localReserveErr
  else if p.preflight i then .peerPreflightErr else .localPreflightErr

theorem preflight_precedence (i : Fin k) : abortOutcome p i = failure (input p) i := by
  simp only [abortOutcome, PencilSpec.Spec.Array.P2pTransposeContract.failure, input, List.all_eq_true, List.mem_finRange, true_implies]
  by_cases h : ∀ x, p.preflight x = true <;> simp [h]
  rfl

section Fused

open PencilSpec.Algorithm.Array.Preflight
variable [NeZero k]

/-- Agreement on the descriptor is independent of the two failure lanes. On agreement, the flags
select the original post-check state. -/
theorem fused_preflight {w : ℕ} (words : Fin k → Fin w → ℕ)
    (bound : ∀ r i, words r i < 2 ^ 64) :
    let ranks := (Finset.univ : Finset (Fin k))
    let H : ranks.Nonempty := Finset.univ_nonempty
    let valid := flagPass H p.preflight
    let reserved := flagPass H (input p).reserve
    (valid = true ↔ ∀ r, p.preflight r = true) ∧
    (reserved = true ↔ Admitted (input p)) ∧
    (pairedChunks H words ↔ ∀ r t, words r = words t) ∧
    (if valid && reserved then Machine.active (first p) else .rejected) = afterCheck p := by
  intro ranks H valid reserved
  have hv : valid = true ↔ ∀ r, p.preflight r = true := by
    simp [valid, flagPass_eq, collectiveValid_iff, ranks]
  have hr : reserved = true ↔ Admitted (input p) := by
    simp [reserved, flagPass_eq, collectiveValid_iff, ranks, Admitted, input]
  refine ⟨hv, hr, ?_, ?_⟩
  · simpa [ranks] using pairedChunks_eq H words (fun r _ => bound r)
  · have eq : (valid && reserved) = passed p := by
      apply Bool.eq_iff_iff.mpr
      rw [Bool.and_eq_true_iff, hv, hr, passed_iff]
      exact ⟨And.right, fun h => ⟨fun r => (h r).1, h⟩⟩
    rw [eq, afterCheck]

/-- A mismatch takes precedence even if validation or reservation also failed. -/
theorem fused_outcome {w : ℕ} (words : Fin k → Fin w → ℕ)
    (bound : ∀ r i, words r i < 2 ^ 64)
    [Decidable (pairedChunks (R := Finset.univ) Finset.univ_nonempty words)] :
    let H : (Finset.univ : Finset (Fin k)).Nonempty := Finset.univ_nonempty
    (if pairedChunks H words then
       some (if flagPass H p.preflight && flagPass H (input p).reserve then
         Machine.active (first p) else .rejected)
     else none) = if ∀ r t, words r = words t then some (afterCheck p) else none := by
  obtain ⟨_, _, agree, flags⟩ := fused_preflight p words bound
  intro H
  simp only [flags, agree]

end Fused

/-- The status reduction chooses 2 for panic, 1 for error, 0 for success. -/
def status : Callback → ℕ
  | .ok => 0
  | .err => 1
  | .panic => 2

def highest (f : Fin k → Callback) : ℕ := Finset.univ.sup (fun r => status (f r))

def statusOutcome (f : Fin k → Callback) (r : Fin k) : Outcome :=
  if f r = .panic then .panic
  else if highest f = 2 then .peerPanicked
  else if f r = .err then .callbackErr
  else if highest f = 1 then .peerCallbackFailed
  else .ok

private theorem highest_eq {l : ℕ} {c : Callback} (f : Fin k → Callback)
    (hb : ∀ i, status (f i) ≤ l + 1) (ht : ∀ i, l < status (f i) ↔ f i = c) :
    highest f = l + 1 ↔ ∃ i, f i = c := by
  have bound : highest f ≤ l + 1 := Finset.sup_le fun i _ => hb i
  have test : l < highest f ↔ ∃ i, f i = c := by
    simp [highest, Finset.lt_sup_iff, ht]
  rw [← test]; omega

theorem highest_panic (f : Fin k → Callback) : highest f = 2 ↔ ∃ i, f i = .panic :=
  highest_eq f (fun i => by cases f i <;> decide) (fun i => by cases f i <;> decide)

theorem highest_err (f : Fin k → Callback) (no : ¬ ∃ i, f i = .panic) :
    highest f = 1 ↔ ∃ i, f i = .err :=
  highest_eq f (fun i => by cases e : f i <;> simp_all [status])
    (fun i => by cases e : f i <;> simp_all [status])

theorem callback_precedence (f : Fin k → Callback) (s : State k)
    (seen : ∀ i, (s.rank i).result = some (f i)) (r : Fin k) :
    statusOutcome f r = result s r := by
  simp only [statusOutcome, result, seen, Option.some.injEq, highest_panic]
  by_cases panic : ∃ i, f i = .panic
  · simp [panic]
  · simp [panic, highest_err f panic]

theorem collective_agreement (f : Fin k → Callback) (r : Fin k) :
    statusOutcome f r = .ok ↔ ∀ i, f i = .ok := by
  by_cases panic : ∃ i, f i = .panic
  · obtain ⟨i, hi⟩ := panic
    have ne : ¬ ∀ i, f i = .ok := fun h => by simp [h i] at hi
    simp [ne, statusOutcome, (highest_panic f).mpr ⟨i, hi⟩]
    split <;> decide
  by_cases err : ∃ i, f i = .err
  · obtain ⟨i, hi⟩ := err
    have ne : ¬ ∀ i, f i = .ok := fun h => by simp [h i] at hi
    simp [ne, statusOutcome, (highest_err f panic).mpr ⟨i, hi⟩]
    split_ifs <;> decide
  have ok (i : Fin k) : f i = .ok := by
    cases e : f i with
    | ok => rfl
    | panic => exact (panic ⟨i, e⟩).elim
    | err => exact (err ⟨i, e⟩).elim
  simp [statusOutcome, highest_panic, highest_err f panic, ok]

theorem request_order (r : Fin k) (q : Phase m) :
    let x := requests p r q
    x.completedRecv ⊆ x.postedRecv ∧ x.completedSend ⊆ x.postedSend ∧
    x.postedRecv ⊆ incoming p r ∧ x.postedSend ⊆ outgoing p r ∧
    (x.postedSend ≠ ∅ → x.postedRecv = incoming p r) ∧
    (q = .run ∨ callback q ≠ none → x.completedRecv = incoming p r) ∧
    (x.completedSend ≠ ∅ → callback q ≠ none) ∧
    (atBarrier q = true → x.completedSend = outgoing p r) := by
  cases q <;> simp [requests, atBarrier, callback, Finset.sdiff_subset]

theorem callback_before_wait (o : Callback) (left : Finset (Fin m)) :
    callback (.waitSend o left) = some o := rfl

theorem no_comm_on_failure (sendReady : SendReady k m) {s : Machine k m}
    (h : (protocol p sendReady).Reachable s) (bad : passed p = false) :
    s = .enter ∨ s = .rejected := by
  have safe := reachable_safe p sendReady h
  cases s <;> simp_all [Safe]

end PencilSpec.Algorithm.Array.P2pOverlap.Safety
