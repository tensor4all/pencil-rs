import PencilSpec.Algorithm.P2pOverlap.WellFormed

namespace PencilSpec.Algorithm.P2pOverlap.Safety

open PencilSpec.Algorithm.P2pOverlap.Model PencilSpec.Algorithm.P2pOverlap.WellFormed
open PencilSpec.Spec.P2pTransposeContract

variable {n : ℕ} (p : Plan n)

theorem passed_iff : passed p = true ↔ Admitted (input p) := by
  simp [passed, Admitted, input]

/-- The two bits of the MIN reduction are tested in order. -/
def abortOutcome (i : Fin n) : Outcome :=
  if (List.finRange n).all p.preflight then
    if p.reserved i then .peerReserveErr else .localReserveErr
  else if p.preflight i then .peerPreflightErr else .localPreflightErr

theorem preflight_precedence (i : Fin n) : abortOutcome p i = failure (input p) i := by
  simp only [abortOutcome, PencilSpec.Spec.P2pTransposeContract.failure, input, List.all_eq_true, List.mem_finRange, true_implies]
  by_cases h : ∀ x, p.preflight x = true <;> simp [h]
  rfl

/-- The status reduction chooses 2 for panic, 1 for error, 0 for success. -/
def status : Callback → ℕ
  | .ok => 0
  | .err => 1
  | .panic => 2

def highest (f : Fin n → Callback) : ℕ := Finset.univ.sup (fun r => status (f r))

def statusOutcome (f : Fin n → Callback) (r : Fin n) : Outcome :=
  if f r = .panic then .panic
  else if highest f = 2 then .peerPanicked
  else if f r = .err then .callbackErr
  else if highest f = 1 then .peerCallbackFailed
  else .ok

theorem highest_panic (f : Fin n → Callback) : highest f = 2 ↔ ∃ i, f i = .panic := by
  have bound : highest f ≤ 2 := Finset.sup_le fun i _ => by cases f i <;> decide
  have test : 1 < highest f ↔ ∃ i, f i = .panic := by
    unfold highest
    rw [Finset.lt_sup_iff]
    simp only [Finset.mem_univ, true_and]
    apply exists_congr
    intro i
    cases f i <;> decide
  rw [← test]
  omega

theorem highest_err (f : Fin n → Callback) (no : ¬ ∃ i, f i = .panic) :
    highest f = 1 ↔ ∃ i, f i = .err := by
  have noP (i : Fin n) : f i ≠ .panic := fun h => no ⟨i, h⟩
  have bound : highest f ≤ 1 := Finset.sup_le fun i _ => by
    have h := noP i
    cases e : f i <;> simp_all [status]
  have test : 0 < highest f ↔ ∃ i, f i = .err := by
    unfold highest
    rw [Finset.lt_sup_iff]
    simp only [Finset.mem_univ, true_and]
    apply exists_congr
    intro i
    have h := noP i
    cases e : f i <;> simp_all [status]
  rw [← test]
  omega

theorem callback_precedence (f : Fin n → Callback) (s : State n)
    (seen : ∀ i, (s.rank i).result = some (f i)) (r : Fin n) :
    statusOutcome f r = result s r := by
  simp only [statusOutcome, result, seen, Option.some.injEq, highest_panic]
  by_cases panic : ∃ i, f i = .panic
  · simp [panic]
  · simp [panic, highest_err f panic]

theorem collective_agreement (f : Fin n → Callback) (r : Fin n) :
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
  have ok (i : Fin n) : f i = .ok := by
    cases e : f i with
    | ok => rfl
    | panic => exact (panic ⟨i, e⟩).elim
    | err => exact (err ⟨i, e⟩).elim
  simp [statusOutcome, highest_panic, highest_err f panic, ok]

theorem request_order (r : Fin n) (q : Phase n) :
    let x := requests p r q
    x.completedRecv ⊆ x.postedRecv ∧ x.completedSend ⊆ x.postedSend ∧
    x.postedRecv ⊆ incoming p r ∧ x.postedSend ⊆ outgoing p r ∧
    (x.postedSend ≠ ∅ → x.postedRecv = incoming p r) ∧
    (q = .run ∨ callback q ≠ none → x.completedRecv = incoming p r) ∧
    (x.completedSend ≠ ∅ → callback q ≠ none) ∧
    (atBarrier q = true → x.completedSend = outgoing p r) := by
  cases q <;> simp [requests, atBarrier, callback, Finset.sdiff_subset]

theorem callback_before_wait (o : Callback) (left : Finset (Fin n)) :
    callback (.waitSend o left) = some o := rfl

theorem no_comm_on_failure {m : Machine n} (h : (protocol p).Reachable m)
    (bad : passed p = false) : m = .enter ∨ m = .rejected := by
  have safe := reachable_safe p h
  cases m <;> simp_all [Safe]

end PencilSpec.Algorithm.P2pOverlap.Safety
