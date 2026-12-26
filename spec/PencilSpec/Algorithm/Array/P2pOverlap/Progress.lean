import Mathlib.Algebra.Order.BigOperators.Group.Finset
import PencilSpec.Algorithm.Array.P2pOverlap.WellFormed

namespace PencilSpec.Algorithm.Array.P2pOverlap.Progress

open PencilSpec.Algorithm.Array.P2pOverlap.Model
open PencilSpec.Algorithm.Array.P2pOverlap.WellFormed
open PencilSpec.Spec.Protocol

variable {n : ℕ} (p : Plan n)

/-- Changing phase pays for a fresh list of at most `n` peers. -/
def localWork : Phase n → ℕ
  | .postRecv left => 5 * (n + 1) + left.card
  | .postSend left => 4 * (n + 1) + left.card
  | .waitRecv left => 3 * (n + 1) + left.card
  | .run => 2 * (n + 1)
  | .waitSend _ left => n + 1 + left.card
  | .barrier _ => 0

def measure : Machine n → ℕ × ℕ
  | .enter => (2, 0)
  | .active a => (1, Finset.univ.sum fun r : Fin n => localWork (a r))
  | .rejected | .done _ => (0, 0)

def measureLT : (ℕ × ℕ) → (ℕ × ℕ) → Prop := Prod.Lex Nat.lt Nat.lt

theorem measureLT_wf : WellFounded measureLT :=
  WellFounded.prod_lex Nat.lt_wfRel.wf Nat.lt_wfRel.wf

theorem card_le_n (s : Finset (Fin n)) : s.card ≤ n := by
  simpa using Finset.card_le_card (Finset.subset_univ s)

private theorem mem_visit_phase {left : Finset (Fin n)} {ready : Fin n → Bool}
    {label : Option (Fin n) → Action n} {stay : Finset (Fin n) → Phase n}
    {advance : Phase n} {pick : left.Nonempty → Fin n} {e : Action n} {q : Phase n}
    (h : (e, q) ∈ visit left ready label stay advance pick) :
    (∃ hn : left.Nonempty, q = stay (left.erase (pick hn))) ∨ q = advance := by
  unfold visit at h
  split at h
  · next hn =>
    dsimp only at h; split at h
    · exact Or.inl ⟨hn, (Prod.mk.inj (List.mem_singleton.mp h)).2⟩
    · cases h
  · exact Or.inr (Prod.mk.inj (List.mem_singleton.mp h)).2

private theorem visit_ne_nil {left : Finset (Fin n)} {ready : Fin n → Bool}
    {label : Option (Fin n) → Action n} {stay : Finset (Fin n) → Phase n}
    {advance : Phase n} {pick : left.Nonempty → Fin n}
    (hr : ∀ h : left.Nonempty, ready (pick h) = true) :
    visit left ready label stay advance pick ≠ [] := by
  by_cases hn : left.Nonempty <;> simp [visit, hn, hr]

theorem localWork_decreases {a : Ranks n} {r : Fin n} {q : Phase n} {e : Action n}
    (h : (e, q) ∈ choices p a r (a r)) : localWork q < localWork (a r) := by
  have hc1 := card_le_n (outgoing p r)
  have hc2 := card_le_n (incoming p r)
  cases hphase : a r with
  | postRecv left =>
    rw [hphase] at h; unfold choices at h
    rcases mem_visit_phase h with ⟨hn, rfl⟩ | rfl
    · have := Finset.card_erase_lt_of_mem (left.min'_mem hn); simp only [localWork]; omega
    · simp only [localWork]; omega
  | postSend left =>
    rw [hphase] at h; unfold choices at h
    rcases mem_visit_phase h with ⟨hn, rfl⟩ | rfl
    · have := Finset.card_erase_lt_of_mem (sendPeer_mem r hn); simp only [localWork]; omega
    · simp only [localWork]; omega
  | waitRecv left =>
    rw [hphase] at h; unfold choices at h
    rcases mem_visit_phase h with ⟨hn, rfl⟩ | rfl
    · have := Finset.card_erase_lt_of_mem (left.min'_mem hn); simp only [localWork]; omega
    · simp only [localWork]; omega
  | run =>
    rw [hphase] at h
    obtain ⟨o, _, _, rfl⟩ := by simpa only [choices, List.mem_map, Prod.mk.injEq] using h
    simp only [localWork]; omega
  | waitSend o left =>
    rw [hphase] at h; unfold choices at h
    rcases mem_visit_phase h with ⟨hn, rfl⟩ | rfl
    · have := Finset.card_erase_lt_of_mem (sendPeer_mem r hn); simp only [localWork]; omega
    · simp only [localWork]; omega
  | barrier _ => rw [hphase] at h; simp [choices] at h

theorem postRecv_choice (a : Ranks n) (r : Fin n) (left : Finset (Fin n)) :
    choices p a r (.postRecv left) ≠ [] := by unfold choices; exact visit_ne_nil fun _ => rfl

theorem postSend_choice (a : Ranks n) (r : Fin n) (left : Finset (Fin n)) :
    choices p a r (.postSend left) ≠ [] := by unfold choices; exact visit_ne_nil fun _ => rfl

theorem run_choice (a : Ranks n) (r : Fin n) : choices p a r .run ≠ [] := by simp [choices]

theorem waitRecv_choice (a : Ranks n) (r : Fin n) (left : Finset (Fin n))
    (hphase : a r = .waitRecv left)
    (valid : ∀ i, Valid p i (a i))
    (noPostRecv : ∀ i l, a i ≠ .postRecv l)
    (noPostSend : ∀ i l, a i ≠ .postSend l) :
    choices p a r (.waitRecv left) ≠ [] := by
  unfold choices
  refine visit_ne_nil fun hn => decide_eq_true ?_
  let peer := left.min' hn
  have hv := valid r; rw [hphase] at hv
  have hout : r ∈ outgoing p peer :=
    Finset.mem_filter.mpr ⟨Finset.mem_univ _, (Finset.mem_filter.mp (hv (left.min'_mem hn))).2⟩
  cases hp : a peer with
  | postRecv l => exact (noPostRecv peer l hp).elim
  | postSend l => exact (noPostSend peer l hp).elim
  | _ => simpa [requests] using hout

theorem waitSend_choice (a : Ranks n) (r : Fin n)
    (o : PencilSpec.Spec.Array.P2pTransposeContract.Callback) (left : Finset (Fin n))
    (hphase : a r = .waitSend o left)
    (valid : ∀ i, Valid p i (a i))
    (noPostRecv : ∀ i l, a i ≠ .postRecv l)
    (noPostSend : ∀ i l, a i ≠ .postSend l)
    (noWaitRecv : ∀ i l, a i ≠ .waitRecv l) :
    choices p a r (.waitSend o left) ≠ [] := by
  unfold choices
  refine visit_ne_nil fun hn => decide_eq_true ?_
  let peer := sendPeer r left hn
  have hv := valid r; rw [hphase] at hv
  have hin : r ∈ incoming p peer :=
    Finset.mem_filter.mpr ⟨Finset.mem_univ _, (Finset.mem_filter.mp (hv (sendPeer_mem r hn))).2⟩
  cases hp : a peer with
  | postRecv l => exact (noPostRecv peer l hp).elim
  | postSend l => exact (noPostSend peer l hp).elim
  | waitRecv l => exact (noWaitRecv peer l hp).elim
  | _ => simpa [requests] using hin

theorem some_choice (a : Ranks n)
    (valid : ∀ r, Valid p r (a r))
    (notAllBarrier : ¬ ∀ r, atBarrier (a r) = true) :
    ∃ r, choices p a r (a r) ≠ [] := by
  by_contra h
  have noC (r) : choices p a r (a r) = [] := by by_contra hn; exact h ⟨r, hn⟩
  have noPR (r l) (he : a r = .postRecv l) : False := postRecv_choice p a r l (he ▸ noC r)
  have noPS (r l) (he : a r = .postSend l) : False := postSend_choice p a r l (he ▸ noC r)
  have noRun (r) (he : a r = .run) : False := run_choice p a r (he ▸ noC r)
  have noWR (r l) (he : a r = .waitRecv l) : False :=
    waitRecv_choice p a r l he valid noPR noPS (he ▸ noC r)
  have noWS (r o l) (he : a r = .waitSend o l) : False :=
    waitSend_choice p a r o l he valid noPR noPS noWR (he ▸ noC r)
  exact notAllBarrier fun r => by
    cases hp : a r with
    | postRecv l => exact (noPR r l hp).elim
    | postSend l => exact (noPS r l hp).elim
    | waitRecv l => exact (noWR r l hp).elim
    | run => exact (noRun r hp).elim
    | waitSend o l => exact (noWS r o l hp).elim
    | barrier _ => rfl

theorem terminates :
    (protocol p).Terminates (fun s => allDone s = true) measure measureLT := by
  refine ⟨measureLT_wf, ?_, ?_, ?_⟩
  · intro s hs hnotdone
    cases s with
    | enter =>
      exact ⟨afterCheck p, ⟨.preflight, by simp [successors]⟩, by
        cases hp : passed p <;> simp [afterCheck, hp]⟩
    | rejected | done _ => simp [allDone] at hnotdone
    | active a =>
      by_cases hall : ∀ r, atBarrier (a r) = true
      · exact ⟨.done (outcomes a), ⟨.status, by simp [successors, hall]⟩, fun h => by cases h⟩
      · obtain ⟨r, hchoices⟩ := some_choice p a (reachable_valid p a hs) hall
        obtain ⟨⟨event, q⟩, hmem⟩ := List.exists_mem_of_ne_nil _ hchoices
        refine ⟨.active (Function.update a r q),
          ⟨event, by simp only [successors, ite_eq_right hall, List.mem_flatMap, List.mem_map];
                     exact ⟨r, List.mem_finRange r, (event, q), hmem, rfl⟩⟩, fun h => ?_⟩
        have heval := congrFun (Machine.active.inj h) r
        rw [Function.update_self] at heval
        exact Nat.lt_irrefl _ (heval ▸ localWork_decreases p hmem)
  · rintro s t _ ⟨⟨event, hsucc⟩, hne⟩
    cases s with
    | enter =>
      obtain ⟨_, rfl⟩ := List.mem_singleton.mp hsucc
      cases hp : passed p <;> rw [afterCheck, hp]
      · exact Prod.Lex.left 0 0 (Nat.zero_lt_succ 1)
      · exact Prod.Lex.left _ 0 (Nat.lt_succ_self 1)
    | rejected | done _ =>
      obtain ⟨_, rfl⟩ := List.mem_singleton.mp hsucc; exact (hne rfl).elim
    | active a =>
      by_cases hall : ∀ r, atBarrier (a r) = true
      · simp only [successors, ite_eq_left hall, List.mem_singleton, Prod.mk.injEq] at hsucc
        rcases hsucc with ⟨_, rfl⟩; exact Prod.Lex.left _ _ Nat.zero_lt_one
      · simp only [successors, ite_eq_right hall, List.mem_flatMap, List.mem_map,
          Prod.exists, Prod.mk.injEq] at hsucc
        obtain ⟨r, _, _, q, hchoice, _, rfl⟩ := hsucc
        have hwork := localWork_decreases p hchoice
        change Prod.Lex (· < ·) (· < ·)
          (1, Finset.univ.sum fun i : Fin n => localWork (Function.update a r q i))
          (1, Finset.univ.sum fun i : Fin n => localWork (a i))
        apply Prod.Lex.right
        apply Finset.sum_lt_sum
        · intro i _
          by_cases hir : i = r
          · subst hir; rw [Function.update_self]; exact Nat.le_of_lt hwork
          · rw [Function.update_of_ne hir]
        · exact ⟨r, Finset.mem_univ r, by rw [Function.update_self]; exact hwork⟩
  · rintro s t _ hdone ⟨_, hsucc⟩
    cases s with
    | enter | active _ => simp [allDone] at hdone
    | rejected | done _ =>
      obtain ⟨_, rfl⟩ := List.mem_singleton.mp hsucc; exact hdone

theorem deadlock_free {s : Machine n} (h : (protocol p).Reachable s) (unfinished : allDone s ≠ true) :
    (protocol p).Enabled s := (terminates p).progress s h unfinished

theorem eventually_done
    {x : ℕ → Machine n} (trace : (protocol p).Trace x) (fair : (protocol p).Fair x) :
    ∃ i, ∀ j ≥ i, allDone (x j) = true :=
  System.eventually_done (protocol p) (terminates p) trace fair

end PencilSpec.Algorithm.Array.P2pOverlap.Progress
