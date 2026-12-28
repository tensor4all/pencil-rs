import Mathlib.Algebra.Order.BigOperators.Group.Finset
import PencilSpec.Algorithm.Array.P2pOverlap.WellFormed

/-! Progress under rendezvous, where a send completes only after its receive, and for every
buffering predicate that lets a send complete no later. -/
namespace PencilSpec.Algorithm.Array.P2pOverlap.Progress

open PencilSpec.Algorithm.Array.P2pOverlap.Model
open PencilSpec.Algorithm.Array.P2pOverlap.WellFormed
open PencilSpec.Spec.Protocol

variable {k m : ℕ} (p : Plan k m)

/-- Changing phase pays for a fresh list of at most `m` peers. -/
def localWork : Phase m → ℕ
  | .postRecv left => 5 * (m + 1) + left.card
  | .postSend left => 4 * (m + 1) + left.card
  | .waitRecv left => 3 * (m + 1) + left.card
  | .run => 2 * (m + 1)
  | .waitSend _ left => m + 1 + left.card
  | .barrier _ => 0

def measure : Machine k m → ℕ × ℕ
  | .enter => (2, 0)
  | .active a => (1, Finset.univ.sum fun r : Fin k => localWork (a r))
  | .rejected | .done _ => (0, 0)

def measureLT : (ℕ × ℕ) → (ℕ × ℕ) → Prop := Prod.Lex Nat.lt Nat.lt

theorem measureLT_wf : WellFounded measureLT :=
  WellFounded.prod_lex Nat.lt_wfRel.wf Nat.lt_wfRel.wf

theorem card_le (s : Finset (Fin m)) : s.card ≤ m := by
  simpa using Finset.card_le_card (Finset.subset_univ s)

private theorem visit_ne_nil {left : Finset (Fin m)} {ready : Fin m → Bool}
    {label : Option (Fin m) → Action k m} {stay : Finset (Fin m) → Phase m}
    {advance : Phase m} {pick : left.Nonempty → Fin m}
    (hr : ∀ h : left.Nonempty, ready (pick h) = true) :
    visit left ready label stay advance pick ≠ [] := by
  by_cases hn : left.Nonempty <;> simp [visit, hn, hr]

private theorem visit_mono {left : Finset (Fin m)} {ready ready' : Fin m → Bool}
    {label : Option (Fin m) → Action k m} {stay : Finset (Fin m) → Phase m}
    {advance : Phase m} {pick : left.Nonempty → Fin m} {x : Action k m × Phase m}
    (mono : ∀ j, ready j = true → ready' j = true)
    (h : x ∈ visit left ready label stay advance pick) :
    x ∈ visit left ready' label stay advance pick := by
  unfold visit at h ⊢
  split
  · next hn =>
    rw [dite_eq_left hn] at h
    dsimp only at h ⊢
    split at h
    · next hr => rw [ite_eq_left (mono _ hr)]; exact h
    · cases h
  · next hn => rwa [dite_eq_right hn] at h

variable (sendReady : SendReady k m)

theorem localWork_decreases {a : Ranks k m} {r : Fin k} {q : Phase m} {e : Action k m}
    (h : (e, q) ∈ choices p sendReady a r (a r)) : localWork q < localWork (a r) := by
  have hc1 := card_le (outgoing p r)
  have hc2 := card_le (incoming p r)
  cases hphase : a r with
  | postRecv left =>
    rw [hphase] at h; unfold choices at h
    rcases mem_visit_cases h with ⟨hn, rfl⟩ | ⟨rfl, rfl⟩
    · have := Finset.card_erase_lt_of_mem (left.min'_mem hn); simp only [localWork]; omega
    · simp only [localWork]; omega
  | postSend left =>
    rw [hphase] at h; unfold choices at h
    rcases mem_visit_cases h with ⟨hn, rfl⟩ | ⟨rfl, rfl⟩
    · have := Finset.card_erase_lt_of_mem (sendPeer_mem (p.index r) hn)
      simp only [localWork]; omega
    · simp only [localWork]; omega
  | waitRecv left =>
    rw [hphase] at h; unfold choices at h
    rcases mem_visit_cases h with ⟨hn, rfl⟩ | ⟨rfl, rfl⟩
    · have := Finset.card_erase_lt_of_mem (left.min'_mem hn); simp only [localWork]; omega
    · simp only [localWork]; omega
  | run =>
    rw [hphase] at h
    obtain ⟨o, _, _, rfl⟩ := by simpa only [choices, List.mem_map, Prod.mk.injEq] using h
    simp only [localWork]; omega
  | waitSend o left =>
    rw [hphase] at h; unfold choices at h
    rcases mem_visit_cases h with ⟨hn, rfl⟩ | ⟨rfl, rfl⟩
    · have := Finset.card_erase_lt_of_mem (sendPeer_mem (p.index r) hn)
      simp only [localWork]; omega
    · simp only [localWork]; omega
  | barrier _ => rw [hphase] at h; simp [choices] at h

theorem postRecv_choice (a : Ranks k m) (r : Fin k) (left : Finset (Fin m)) :
    choices p sendReady a r (.postRecv left) ≠ [] := by
  unfold choices; exact visit_ne_nil fun _ => rfl

theorem postSend_choice (a : Ranks k m) (r : Fin k) (left : Finset (Fin m)) :
    choices p sendReady a r (.postSend left) ≠ [] := by
  unfold choices; exact visit_ne_nil fun _ => rfl

theorem run_choice (a : Ranks k m) (r : Fin k) : choices p sendReady a r .run ≠ [] := by
  simp [choices]

theorem waitRecv_choice (a : Ranks k m) (r : Fin k) (left : Finset (Fin m))
    (hphase : a r = .waitRecv left)
    (valid : ∀ i, Valid p i (a i))
    (noPostRecv : ∀ i l, a i ≠ .postRecv l)
    (noPostSend : ∀ i l, a i ≠ .postSend l) :
    choices p sendReady a r (.waitRecv left) ≠ [] := by
  unfold choices
  refine visit_ne_nil fun hn => decide_eq_true ?_
  let peer := p.peer r (left.min' hn)
  have hv := valid r; rw [hphase] at hv
  have hout : p.index r ∈ outgoing p peer :=
    Finset.mem_filter.mpr ⟨Finset.mem_univ _, (Finset.mem_filter.mp (hv (left.min'_mem hn))).2⟩
  cases hp : a peer with
  | postRecv l => exact (noPostRecv peer l hp).elim
  | postSend l => exact (noPostSend peer l hp).elim
  | _ => simpa [requests, peer, hp] using hout

/-- Once every rank has completed its receives, rendezvous lets each send complete. -/
theorem waitSend_choice (a : Ranks k m) (r : Fin k)
    (o : PencilSpec.Spec.Array.P2pTransposeContract.Callback) (left : Finset (Fin m))
    (hphase : a r = .waitSend o left)
    (valid : ∀ i, Valid p i (a i))
    (noPostRecv : ∀ i l, a i ≠ .postRecv l)
    (noPostSend : ∀ i l, a i ≠ .postSend l)
    (noWaitRecv : ∀ i l, a i ≠ .waitRecv l) :
    choices p (rendezvous p) a r (.waitSend o left) ≠ [] := by
  unfold choices
  refine visit_ne_nil fun hn => decide_eq_true ?_
  let d := sendPeer (p.index r) left hn
  let peer := p.peer r d
  have hv := valid r; rw [hphase] at hv
  have edge : p.edge (p.peer peer (p.index r)) (p.index peer) = true := by
    rw [p.peer_peer, p.peer_index, p.index_peer]
    exact (Finset.mem_filter.mp (hv (sendPeer_mem (p.index r) hn))).2
  have hin : p.index r ∈ incoming p peer := Finset.mem_filter.mpr ⟨Finset.mem_univ _, edge⟩
  cases hp : a peer with
  | postRecv l => exact (noPostRecv peer l hp).elim
  | postSend l => exact (noPostSend peer l hp).elim
  | waitRecv l => exact (noWaitRecv peer l hp).elim
  | _ => simpa [requests, peer, d, hp] using hin

theorem some_choice (a : Ranks k m)
    (valid : ∀ r, Valid p r (a r))
    (notAllBarrier : ¬ ∀ r, atBarrier (a r) = true) :
    ∃ r, choices p (rendezvous p) a r (a r) ≠ [] := by
  by_contra h
  have noC (r) : choices p (rendezvous p) a r (a r) = [] := by by_contra hn; exact h ⟨r, hn⟩
  have noPR (r l) (he : a r = .postRecv l) : False := postRecv_choice p _ a r l (he ▸ noC r)
  have noPS (r l) (he : a r = .postSend l) : False := postSend_choice p _ a r l (he ▸ noC r)
  have noRun (r) (he : a r = .run) : False := run_choice p _ a r (he ▸ noC r)
  have noWR (r l) (he : a r = .waitRecv l) : False :=
    waitRecv_choice p _ a r l he valid noPR noPS (he ▸ noC r)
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

/-- **Eager completion cannot block progress.** In every unfinished state that some buffering
predicate reaches, also one in which sends completed before their receives, a move that rendezvous
allows exists. -/
theorem eager_progress {s : Machine k m} (h : (protocol p sendReady).Reachable s)
    (unfinished : allDone s ≠ true) : (protocol p (rendezvous p)).Enabled s := by
  cases s with
  | enter =>
    exact ⟨afterCheck p, ⟨.preflight, by simp [successors]⟩, by
      cases hp : passed p <;> simp [afterCheck, hp]⟩
  | rejected | done _ => simp [allDone] at unfinished
  | active a =>
    by_cases hall : ∀ r, atBarrier (a r) = true
    · exact ⟨.done (outcomes a), ⟨.status, by simp [successors, hall]⟩, fun h => by cases h⟩
    · obtain ⟨r, hchoices⟩ := some_choice p a (reachable_valid p sendReady a h) hall
      obtain ⟨⟨event, q⟩, hmem⟩ := List.exists_mem_of_ne_nil _ hchoices
      refine ⟨.active (Function.update a r q),
        ⟨event, by simp only [successors, ite_eq_right hall, List.mem_flatMap, List.mem_map];
                   exact ⟨r, List.mem_finRange r, (event, q), hmem, rfl⟩⟩, fun h => ?_⟩
      have heval := congrFun (Machine.active.inj h) r
      rw [Function.update_self] at heval
      exact Nat.lt_irrefl _ (heval ▸ localWork_decreases p _ hmem)

theorem rendezvous_legal : Legal p (rendezvous p) := fun _ _ _ h => h

/-- A legal predicate allows every move that rendezvous allows. -/
theorem legal_next {sendReady : SendReady k m} (legal : Legal p sendReady) {s t : Machine k m}
    (h : (protocol p (rendezvous p)).next s t) : (protocol p sendReady).next s t := by
  obtain ⟨event, step⟩ := h
  refine ⟨event, ?_⟩
  cases s with
  | enter | rejected | done => exact step
  | active a =>
    by_cases hall : ∀ r, atBarrier (a r) = true
    · simp only [successors, ite_eq_left hall] at step ⊢
      exact step
    · simp only [successors, ite_eq_right hall, List.mem_flatMap, List.mem_map] at step ⊢
      obtain ⟨r, hr, ⟨e, q⟩, hq, eq⟩ := step
      refine ⟨r, hr, (e, q), ?_, eq⟩
      cases hphase : a r with
      | waitSend o left => rw [hphase] at hq; exact visit_mono (fun j => legal a r j) hq
      | _ => rw [hphase] at hq; exact hq

/-- A legal predicate reaches every state that rendezvous reaches. -/
theorem legal_reachable {sendReady : SendReady k m} (legal : Legal p sendReady) {s : Machine k m}
    (h : (protocol p (rendezvous p)).Reachable s) : (protocol p sendReady).Reachable s := by
  obtain ⟨a, ha, path⟩ := h
  refine ⟨a, ha, ?_⟩
  induction path with
  | refl => exact .refl
  | tail _ step ih => exact ih.tail (legal_next p legal step)

/-- Progress for every legal buffering predicate: such a run terminates. -/
theorem terminatesWith {sendReady : SendReady k m} (legal : Legal p sendReady) :
    (protocol p sendReady).Terminates (fun s => allDone s = true) measure measureLT := by
  refine ⟨measureLT_wf, ?_, ?_, ?_⟩
  · intro s hs hnotdone
    obtain ⟨t, step, ne⟩ := eager_progress p sendReady hs hnotdone
    exact ⟨t, legal_next p legal step, ne⟩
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
      · obtain ⟨r, q, hchoice, rfl⟩ := mem_active_successors p sendReady hall hsucc
        have hwork := localWork_decreases p sendReady hchoice
        change Prod.Lex (· < ·) (· < ·)
          (1, Finset.univ.sum fun i : Fin k => localWork (Function.update a r q i))
          (1, Finset.univ.sum fun i : Fin k => localWork (a i))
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

theorem terminates :
    (protocol p (rendezvous p)).Terminates (fun s => allDone s = true) measure measureLT :=
  terminatesWith p (rendezvous_legal p)

theorem deadlock_free {s : Machine k m} (h : (protocol p (rendezvous p)).Reachable s)
    (unfinished : allDone s ≠ true) : (protocol p (rendezvous p)).Enabled s :=
  (terminates p).progress s h unfinished

theorem eventually_done
    {x : ℕ → Machine k m} (trace : (protocol p (rendezvous p)).Trace x)
    (fair : (protocol p (rendezvous p)).Fair x) :
    ∃ i, ∀ j ≥ i, allDone (x j) = true :=
  System.eventually_done (protocol p (rendezvous p)) (terminates p) trace fair

end PencilSpec.Algorithm.Array.P2pOverlap.Progress
