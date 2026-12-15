import Mathlib.Algebra.Order.BigOperators.Group.Finset
import PencilSpec.Algorithm.P2pOverlap.WellFormed

namespace PencilSpec.Algorithm.P2pOverlap.Progress

open PencilSpec.Algorithm.P2pOverlap.Model
open PencilSpec.Algorithm.P2pOverlap.WellFormed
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
  calc
    s.card ≤ Finset.univ.card := Finset.card_le_card (Finset.subset_univ s)
    _ = n := by simp

theorem localWork_decreases {a : Ranks n} {r : Fin n} {q : Phase n} {e : Action n}
    (h : (e, q) ∈ choices p a r (a r)) : localWork q < localWork (a r) := by
  cases hphase : a r with
  | postRecv left =>
      rw [hphase] at h
      change (e, q) ∈ visit left (fun _ => true) (.postRecv r) .postRecv
        (.postSend (outgoing p r)) at h
      by_cases hn : left.Nonempty
      · simp [visit, hn] at h
        rcases h with ⟨_, rfl⟩
        have hcard := Finset.card_erase_lt_of_mem (Finset.min'_mem left hn)
        simp only [localWork]
        omega
      · simp [visit, hn] at h
        rcases h with ⟨_, rfl⟩
        simp only [localWork]
        have hcard := card_le_n (outgoing p r)
        omega
  | postSend left =>
      rw [hphase] at h
      change (e, q) ∈ visit left (fun _ => true) (.postSend r) .postSend
        (.waitRecv (incoming p r)) (sendPeer r left) at h
      by_cases hn : left.Nonempty
      · simp [visit, hn] at h
        rcases h with ⟨_, rfl⟩
        have hcard := Finset.card_erase_lt_of_mem (sendPeer_mem r hn)
        simp only [localWork]
        omega
      · simp [visit, hn] at h
        rcases h with ⟨_, rfl⟩
        simp only [localWork]
        have hcard := card_le_n (incoming p r)
        omega
  | waitRecv left =>
      rw [hphase] at h
      change (e, q) ∈ visit left (fun s => decide (r ∈ (requests p s (a s)).postedSend))
        (.waitRecv r) .waitRecv .run at h
      by_cases hn : left.Nonempty
      · let peer := left.min' hn
        by_cases hr : r ∈ (requests p peer (a peer)).postedSend
        · simp [visit, hn, peer, hr] at h
          rcases h with ⟨_, rfl⟩
          have hcard := Finset.card_erase_lt_of_mem (Finset.min'_mem left hn)
          simp only [localWork]
          omega
        · simp [visit, hn, peer, hr] at h
      · simp [visit, hn] at h
        rcases h with ⟨_, rfl⟩
        simp only [localWork]
        omega
  | run =>
      rw [hphase] at h
      simp only [choices, List.mem_map, Prod.mk.injEq] at h
      obtain ⟨o, _, rfl, rfl⟩ := h
      simp only [localWork]
      have hcard := card_le_n (outgoing p r)
      omega
  | waitSend o left =>
      rw [hphase] at h
      change (e, q) ∈ visit left (fun d => decide (r ∈ (requests p d (a d)).completedRecv))
        (.waitSend r) (.waitSend o) (.barrier o) (sendPeer r left) at h
      by_cases hn : left.Nonempty
      · let peer := sendPeer r left hn
        by_cases hr : r ∈ (requests p peer (a peer)).completedRecv
        · simp [visit, hn, peer, hr] at h
          rcases h with ⟨_, rfl⟩
          have hcard := Finset.card_erase_lt_of_mem (sendPeer_mem r hn)
          simp only [localWork]
          omega
        · simp [visit, hn, peer, hr] at h
      · simp [visit, hn] at h
        rcases h with ⟨_, rfl⟩
        simp only [localWork]
        omega
  | barrier o =>
      rw [hphase] at h
      simp only [choices] at h
      simp at h

theorem postRecv_choice (a : Ranks n) (r : Fin n) (left : Finset (Fin n)) :
    choices p a r (.postRecv left) ≠ [] := by
  by_cases hn : left.Nonempty <;> simp [choices, visit, hn]

theorem postSend_choice (a : Ranks n) (r : Fin n) (left : Finset (Fin n)) :
    choices p a r (.postSend left) ≠ [] := by
  by_cases hn : left.Nonempty <;> simp [choices, visit, hn]

theorem run_choice (a : Ranks n) (r : Fin n) : choices p a r .run ≠ [] := by
  simp [choices]

theorem waitRecv_choice (a : Ranks n) (r : Fin n) (left : Finset (Fin n))
    (hphase : a r = .waitRecv left)
    (valid : ∀ i, Valid p i (a i))
    (noPostRecv : ∀ i l, a i ≠ .postRecv l)
    (noPostSend : ∀ i l, a i ≠ .postSend l) :
    choices p a r (.waitRecv left) ≠ [] := by
  by_cases hn : left.Nonempty
  · let peer := left.min' hn
    have hleft : peer ∈ left := Finset.min'_mem left hn
    have hsubset : left ⊆ incoming p r := by
      have hv := valid r
      rw [hphase] at hv
      exact hv
    have hin : peer ∈ incoming p r := hsubset hleft
    have hedge : p.edge peer r = true := (Finset.mem_filter.mp hin).2
    have hout : r ∈ outgoing p peer := by
      change r ∈ Finset.univ.filter (fun d => p.edge peer d)
      exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, hedge⟩
    have hready : r ∈ (requests p peer (a peer)).postedSend := by
      cases hp : a peer with
      | postRecv l => exact (noPostRecv peer l hp).elim
      | postSend l => exact (noPostSend peer l hp).elim
      | waitRecv l => simpa [requests] using hout
      | run => simpa [requests] using hout
      | waitSend o l => simpa [requests] using hout
      | barrier o => simpa [requests] using hout
    simp [choices, visit, hn, peer, hready]
  · simp [choices, visit, hn]

theorem waitSend_choice (a : Ranks n) (r : Fin n)
    (o : PencilSpec.Spec.P2pTransposeContract.Callback) (left : Finset (Fin n))
    (hphase : a r = .waitSend o left)
    (valid : ∀ i, Valid p i (a i))
    (noPostRecv : ∀ i l, a i ≠ .postRecv l)
    (noPostSend : ∀ i l, a i ≠ .postSend l)
    (noWaitRecv : ∀ i l, a i ≠ .waitRecv l) :
    choices p a r (.waitSend o left) ≠ [] := by
  by_cases hn : left.Nonempty
  · let peer := sendPeer r left hn
    have hleft : peer ∈ left := sendPeer_mem r hn
    have hsubset : left ⊆ outgoing p r := by
      have hv := valid r
      rw [hphase] at hv
      exact hv
    have hout : peer ∈ outgoing p r := hsubset hleft
    have hedge : p.edge r peer = true := (Finset.mem_filter.mp hout).2
    have hin : r ∈ incoming p peer := by
      change r ∈ Finset.univ.filter (fun s => p.edge s peer)
      exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, hedge⟩
    have hready : r ∈ (requests p peer (a peer)).completedRecv := by
      cases hp : a peer with
      | postRecv l => exact (noPostRecv peer l hp).elim
      | postSend l => exact (noPostSend peer l hp).elim
      | waitRecv l => exact (noWaitRecv peer l hp).elim
      | run => simpa [requests] using hin
      | waitSend o l => simpa [requests] using hin
      | barrier o => simpa [requests] using hin
    simp [choices, visit, hn, peer, hready]
  · simp [choices, visit, hn]

theorem some_choice (a : Ranks n)
    (valid : ∀ r, Valid p r (a r))
    (notAllBarrier : ¬ ∀ r, atBarrier (a r) = true) :
    ∃ r, choices p a r (a r) ≠ [] := by
  by_contra h
  have noChoices : ∀ r, choices p a r (a r) = [] := by
    intro r
    by_contra hn
    exact h ⟨r, hn⟩
  have noPostRecv : ∀ r l, a r ≠ .postRecv l := by
    intro r left heq
    have hnil := noChoices r
    rw [heq] at hnil
    exact (postRecv_choice p a r left) hnil
  have noPostSend : ∀ r l, a r ≠ .postSend l := by
    intro r left heq
    have hnil := noChoices r
    rw [heq] at hnil
    exact (postSend_choice p a r left) hnil
  have noRun : ∀ r, a r ≠ .run := by
    intro r heq
    have hnil := noChoices r
    rw [heq] at hnil
    exact (run_choice p a r) hnil
  have noWaitRecv : ∀ r l, a r ≠ .waitRecv l := by
    intro r left heq
    have hnil := noChoices r
    rw [heq] at hnil
    exact (waitRecv_choice p a r left heq valid noPostRecv noPostSend) hnil
  have noWaitSend : ∀ r o l, a r ≠ .waitSend o l := by
    intro r o left heq
    have hnil := noChoices r
    rw [heq] at hnil
    exact (waitSend_choice p a r o left heq valid noPostRecv noPostSend noWaitRecv) hnil
  apply notAllBarrier
  intro r
  cases hp : a r with
  | postRecv left => exact False.elim (noPostRecv r left hp)
  | postSend left => exact False.elim (noPostSend r left hp)
  | waitRecv left => exact False.elim (noWaitRecv r left hp)
  | run => exact False.elim (noRun r hp)
  | waitSend o left => exact False.elim (noWaitSend r o left hp)
  | barrier o => rfl

theorem terminates :
    (protocol p).Terminates (fun s => allDone s = true) measure measureLT := by
  refine ⟨measureLT_wf, ?_, ?_, ?_⟩
  · intro s hs hnotdone
    cases s with
    | enter =>
        refine ⟨afterCheck p, ?_⟩
        change (∃ event, (event, afterCheck p) ∈ successors p .enter) ∧
          .enter ≠ afterCheck p
        constructor
        · exact ⟨.preflight, by simp [successors]⟩
        · cases hp : passed p <;> simp [afterCheck, hp]
    | rejected => simp [allDone] at hnotdone
    | active a =>
        by_cases hall : ∀ r, atBarrier (a r) = true
        · refine ⟨.done (outcomes a), ?_⟩
          change (∃ event, (event, Machine.done (outcomes a)) ∈ successors p (Machine.active a)) ∧
            Machine.active a ≠ Machine.done (outcomes a)
          constructor
          · exact ⟨.status, by simp [successors, hall]⟩
          · intro h
            cases h
        · have hvalid := reachable_valid p a hs
          obtain ⟨r, hchoices⟩ := some_choice p a hvalid hall
          cases hc : choices p a r (a r) with
          | nil => exact (hchoices hc).elim
          | cons head tail =>
              rcases head with ⟨event, q⟩
              have hmem : (event, q) ∈ choices p a r (a r) := by simp [hc]
              have hwork := localWork_decreases p hmem
              refine ⟨.active (Function.update a r q), ?_⟩
              change (∃ label,
                (label, Machine.active (Function.update a r q)) ∈ successors p (Machine.active a)) ∧
                Machine.active a ≠ Machine.active (Function.update a r q)
              constructor
              · refine ⟨event, ?_⟩
                simp only [successors, ite_eq_right hall, List.mem_flatMap, List.mem_map]
                exact ⟨r, List.mem_finRange r, (event, q), hmem, rfl⟩
              · intro h
                have hranks : a = Function.update a r q := by
                  injection h
                have heval := congrFun hranks r
                rw [Function.update_self] at heval
                subst q
                exact (Nat.lt_irrefl _ hwork)
    | done cb => simp [allDone] at hnotdone
  · intro s t hr hmove
    rcases hmove with ⟨hnext, hne⟩
    change ∃ event, (event, t) ∈ successors p s at hnext
    obtain ⟨event, hsucc⟩ := hnext
    cases s with
    | enter =>
        simp only [successors, List.mem_singleton, Prod.mk.injEq] at hsucc
        rcases hsucc with ⟨_, rfl⟩
        cases hp : passed p
        · rw [afterCheck, hp]
          change Prod.Lex Nat.lt Nat.lt (0, 0) (2, 0)
          exact Prod.Lex.left 0 0 (Nat.zero_lt_succ 1)
        · rw [afterCheck, hp]
          change Prod.Lex Nat.lt Nat.lt
            (1, Finset.univ.sum fun r : Fin n => localWork ((first p) r)) (2, 0)
          exact Prod.Lex.left (Finset.univ.sum fun r : Fin n => localWork ((first p) r)) 0
            (Nat.lt_succ_self 1)
    | rejected =>
        simp only [successors, List.mem_singleton, Prod.mk.injEq] at hsucc
        rcases hsucc with ⟨_, rfl⟩
        exact (hne rfl).elim
    | done cb =>
        simp only [successors, List.mem_singleton, Prod.mk.injEq] at hsucc
        rcases hsucc with ⟨_, rfl⟩
        exact (hne rfl).elim
    | active a =>
        by_cases hall : ∀ r, atBarrier (a r) = true
        · simp only [successors, ite_eq_left hall, List.mem_singleton, Prod.mk.injEq] at hsucc
          rcases hsucc with ⟨_, rfl⟩
          change Prod.Lex Nat.lt Nat.lt (0, 0)
            (1, Finset.univ.sum fun r : Fin n => localWork (a r))
          exact Prod.Lex.left 0 (Finset.univ.sum fun r : Fin n => localWork (a r))
            Nat.zero_lt_one
        · simp only [successors, ite_eq_right hall, List.mem_flatMap, List.mem_map,
            Prod.exists, Prod.mk.injEq] at hsucc
          obtain ⟨r, _, _, q, hchoice, _, rfl⟩ := hsucc
          have hwork := localWork_decreases p hchoice
          have hsum :
              (Finset.univ.sum fun i : Fin n => localWork (Function.update a r q i)) <
                Finset.univ.sum fun i : Fin n => localWork (a i) := by
            apply Finset.sum_lt_sum
            · intro i hi
              by_cases hir : i = r
              · subst i
                rw [Function.update_self]
                exact Nat.le_of_lt hwork
              · rw [Function.update_of_ne hir]
            · exact ⟨r, Finset.mem_univ r, by simp [Function.update_self, hwork]⟩
          change Prod.Lex Nat.lt Nat.lt
            (1, Finset.univ.sum fun i : Fin n => localWork (Function.update a r q i))
            (1, Finset.univ.sum fun i : Fin n => localWork (a i))
          exact Prod.Lex.right _ hsum
  · intro s t hr hdone hnext
    obtain ⟨event, hsucc⟩ := hnext
    cases s with
    | enter => simp [allDone] at hdone
    | active a => simp [allDone] at hdone
    | rejected =>
        simp only [successors, List.mem_singleton, Prod.mk.injEq] at hsucc
        rcases hsucc with ⟨_, rfl⟩
        rfl
    | done cb =>
        simp only [successors, List.mem_singleton, Prod.mk.injEq] at hsucc
        rcases hsucc with ⟨_, rfl⟩
        rfl

theorem deadlock_free {s : Machine n} (h : (protocol p).Reachable s) (unfinished : allDone s ≠ true) :
    (protocol p).Enabled s := (terminates p).progress s h unfinished

theorem eventually_done
    {x : ℕ → Machine n} (trace : (protocol p).Trace x) (fair : (protocol p).Fair x) :
    ∃ i, ∀ j ≥ i, allDone (x j) = true :=
  System.eventually_done (protocol p) (terminates p) trace fair

end PencilSpec.Algorithm.P2pOverlap.Progress
