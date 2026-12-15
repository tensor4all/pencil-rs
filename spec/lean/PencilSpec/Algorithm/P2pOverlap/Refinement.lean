import PencilSpec.Algorithm.P2pOverlap.Safety

namespace PencilSpec.Algorithm.P2pOverlap.Refinement

open PencilSpec.Algorithm.P2pOverlap.Model PencilSpec.Algorithm.P2pOverlap.WellFormed
open PencilSpec.Algorithm.P2pOverlap.Safety PencilSpec.Spec.P2pTransposeContract

variable {n : ℕ} (p : Plan n)

def posted (r : Fin n) (q : Phase n) : Bool :=
  let x := requests p r q
  decide (x.postedRecv ≠ ∅ ∨ x.postedSend ≠ ∅)

def started (a : Ranks n) : Bool := decide (∃ i, posted p i (a i) = true)

def ready : RankState := { recvDone := true }

def ran (r : Fin n) (o : Callback) (drained : Bool) : RankState :=
  { ready with cbDone := true, result := some o, waiting := (input p).sends r, sendDone := drained }

def observe (r : Fin n) : Phase n → RankState
  | .postRecv _ | .postSend _ => {}
  | .waitRecv a => { recvDone := decide (a = ∅) }
  | .run => ready
  | .waitSend o a => ran p r o (decide (a = ∅))
  | .barrier o => ran p r o true

def live (a : Ranks n) : State n := ⟨started p a, fun r => observe p r (a r)⟩

def view : Machine n → State n
  | .enter => initial n
  | .rejected => finish (initial n) (abortOutcome p)
  | .active a => live p a
  | .done f => finish (live p fun r => .barrier (f r)) (statusOutcome f)

theorem pending (a : Ranks n) : Pending (live p a) := by
  intro r
  simp only [live]
  cases a r <;> exact ⟨rfl, rfl⟩

private theorem update_live (a : Ranks n) (r : Fin n) (q : Phase n)
    (same : posted p r (a r) = posted p r q) :
    live p (Function.update a r q) = change (live p a) r (observe p r q) := by
  have h : (fun i => posted p i (Function.update a r q i)) = fun i => posted p i (a i) := by
    funext i
    by_cases e : i = r
    · subst i; simp [same]
    · simp [Function.update_of_ne e]
  unfold change live
  congr 1
  · unfold started
    simp only [funext_iff] at h
    simp only [h]
  · funext i
    by_cases e : i = r
    · subst i; simp
    · simp [Function.update_of_ne e]

private theorem quiet_step [NeZero n] (a : Ranks n) (r : Fin n) (q : Phase n)
    (hp : posted p r (a r) = posted p r q) (ho : observe p r (a r) = observe p r q) :
    (contract (input p)).Allowed (live p a) (live p (Function.update a r q)) := by
  right
  rw [update_live p a r q hp, ← ho]
  unfold change
  rw [show observe p r (a r) = (live p a).rank r from rfl, Function.update_eq_self]

private theorem post_step [NeZero n] (a : Ranks n) (r : Fin n) (q : Phase n)
    (ok : Admitted (input p)) (hp : posted p r q = true)
    (ho : observe p r (a r) = observe p r q) :
    (contract (input p)).Allowed (live p a) (live p (Function.update a r q)) := by
  have h : started p (Function.update a r q) = true := by
    apply decide_eq_true
    exact ⟨r, by simpa using hp⟩
  have eq : live p (Function.update a r q) = { live p a with started := true } := by
    unfold live
    simp only [h, State.mk.injEq, true_and]
    funext i
    by_cases e : i = r
    · subst i; simp [ho]
    · simp [Function.update_of_ne e]
  rw [eq]
  cases e : (live p a).started with
  | false => exact Or.inl (Step.start ok e (pending p a))
  | true => right; cases h : live p a; simp_all

private theorem has_post (a : Ranks n) (r : Fin n) (hp : posted p r (a r) = true) :
    (live p a).started = true := by
  apply decide_eq_true
  exact ⟨r, hp⟩

variable [NeZero n]

private theorem mark_receive (a : Ranks n) (r : Fin n) (q : Phase n)
    (ok : Admitted (input p)) (hp : posted p r (a r) = posted p r q)
    (h : observe p r (a r) = {}) (t : observe p r q = ready)
    (comm : (input p).receives r = true → (live p a).started = true) :
    (contract (input p)).Allowed (live p a) (live p (Function.update a r q)) := by
  have hr : (live p a).rank r = {} := h
  rw [update_live p a r q hp, t, show ready = { (live p a).rank r with recvDone := true } by rw [hr]; rfl]
  exact Or.inl (Step.receive r ok comm (by rw [hr]) (by rw [hr]))

omit [NeZero n] in
private theorem new_post {left peers : Finset (Fin n)} (sub : left ⊆ peers) {i} (h : i ∈ left) :
    peers \ left.erase i ≠ ∅ := by
  intro eq
  exact Finset.notMem_erase _ _ (Finset.sdiff_eq_empty_iff_subset.mp eq (sub h))

private theorem local_step (a : Ranks n) (r : Fin n) (q t : Phase n) (event : Action n)
    (ok : Admitted (input p)) (eq : a r = q) (valid : Valid p r q)
    (step : (event, t) ∈ choices p a r q) :
    (contract (input p)).Allowed (live p a) (live p (Function.update a r t)) := by
  cases q with
  | postRecv left =>
    simp only [choices, visit] at step
    split at step
    · rename_i h
      simp only [ite_true, List.mem_singleton, Prod.mk.injEq] at step
      rw [step.2]
      apply post_step p a r _ ok _ (by rw [eq]; rfl)
      exact decide_eq_true (Or.inl (new_post valid (left.min'_mem h)))
    · rename_i h
      simp only [List.mem_singleton, Prod.mk.injEq] at step
      rw [step.2]
      apply quiet_step p a r _ _ (by rw [eq]; rfl)
      simp [eq, posted, requests, Finset.not_nonempty_iff_eq_empty.mp h]
  | postSend left =>
    simp only [choices, visit] at step
    split at step
    · rename_i h
      simp only [ite_true, List.mem_singleton, Prod.mk.injEq] at step
      rw [step.2]
      apply post_step p a r _ ok _ (by rw [eq]; rfl)
      exact decide_eq_true (Or.inr (new_post valid (sendPeer_mem r h)))
    · rename_i h
      simp only [List.mem_singleton, Prod.mk.injEq] at step
      rw [step.2]
      have hp : posted p r (a r) = posted p r (.waitRecv (incoming p r)) := by
        simp [eq, posted, requests, Finset.not_nonempty_iff_eq_empty.mp h]
      by_cases empty : incoming p r = ∅
      · apply mark_receive p a r _ ok hp (by rw [eq]; rfl)
        · simp [observe, ready, empty]
        · simp [input, empty]
      · exact quiet_step p a r _ hp (by simp [eq, observe, empty])
  | waitRecv left =>
    simp only [choices, visit] at step
    split at step
    · rename_i h
      split at step
      · simp only [List.mem_singleton, Prod.mk.injEq] at step
        rw [step.2]
        have hn := h.ne_empty
        by_cases empty : left.erase (left.min' h) = ∅
        · apply mark_receive p a r _ ok (by rw [eq]; rfl)
            (by simp [observe, eq, hn]) (by simp [observe, ready, empty])
          intro received
          apply has_post p a r
          rw [eq]
          exact decide_eq_true (Or.inl (of_decide_eq_true received))
        · exact quiet_step p a r _ (by rw [eq]; rfl) (by simp [eq, observe, empty, hn])
      · contradiction
    · rename_i h
      simp only [List.mem_singleton, Prod.mk.injEq] at step
      rw [step.2]
      exact quiet_step p a r _ (by rw [eq]; rfl)
        (by simp [eq, observe, ready, Finset.not_nonempty_iff_eq_empty.mp h])
  | run =>
    simp only [choices, List.mem_map, Prod.mk.injEq] at step
    obtain ⟨o, _, rfl, rfl⟩ := step
    rw [update_live p a r _ (by rw [eq]; rfl)]
    have hr : (live p a).rank r = ready := by simp [live, eq, observe]
    have hb := Step.callback (s := live p a) r o ok (by rw [hr]; rfl) (by rw [hr]; rfl)
      (by rw [hr]; rfl) (by rw [hr]; rfl) (by rw [hr]; rfl)
    rw [hr] at hb
    left
    simpa [observe, ran, input, contract] using hb
  | waitSend o left =>
    simp only [choices, visit] at step
    split at step
    · rename_i h
      split at step
      · simp only [List.mem_singleton, Prod.mk.injEq] at step
        rw [step.2]
        have hn := h.ne_empty
        by_cases empty : left.erase (sendPeer r left h) = ∅
        · have nonempty : outgoing p r ≠ ∅ := (h.mono valid).ne_empty
          have sender : (input p).sends r = true := decide_eq_true nonempty
          have comm := has_post p a r (by rw [eq]; exact decide_eq_true (Or.inr nonempty))
          have hr : (live p a).rank r = ran p r o false := by simp [live, eq, observe, hn]
          rw [update_live p a r _ (by rw [eq]; rfl)]
          have hd := Step.drain (s := live p a) r ok sender comm (by rw [hr]; rfl)
            (by rw [hr]; exact sender) (by rw [hr]; rfl) (by rw [hr]; rfl)
          rw [hr] at hd
          left
          simpa [contract, observe, ran, empty] using hd
        · exact quiet_step p a r _ (by rw [eq]; rfl) (by simp [eq, observe, empty, hn])
      · contradiction
    · rename_i h
      simp only [List.mem_singleton, Prod.mk.injEq] at step
      rw [step.2]
      exact quiet_step p a r _ (by rw [eq]; rfl)
        (by simp [eq, observe, Finset.not_nonempty_iff_eq_empty.mp h])
  | barrier => simp [choices] at step

omit [NeZero n] in
private theorem barrier_step (a : Ranks n) (ok : Admitted (input p))
    (all : ∀ i, atBarrier (a i) = true) :
    Step (input p) (live p a) (view p (.done (outcomes a))) := by
  have eq (i) : Phase.barrier (outcomes a i) = a i := by
    have hi := all i
    unfold outcomes
    cases e : a i <;> simp [e, atBarrier, callback] at hi ⊢
  have cb (i) : ((live p a).rank i).result = some (outcomes a i) := by
    change (observe p i (a i)).result = _
    rw [← eq i]
    rfl
  have res := funext (callback_precedence (outcomes a) (live p a) cb)
  simp only [view, funext eq, res]
  apply Step.complete ok (pending p a)
  intro i
  simp only [live]
  rw [← eq i]
  exact ⟨rfl, rfl, rfl⟩

theorem refinement : (protocol p).Refines (contract (input p)) (view p) where
  initial := by
    intro a ha
    change a = .enter at ha
    subst a
    exact ⟨by intro r h; simp [input] at h ⊢; simp [h], rfl⟩
  simulate := by
    rintro s t hr ⟨event, step⟩
    cases s with
    | enter =>
      simp [successors] at step
      rw [step.2]
      unfold afterCheck
      split
      · right
        simp [view, live, started, first, posted, requests, observe, initial]
      · rename_i bad
        left
        rw [view, view, funext (preflight_precedence p)]
        exact Step.abort (mt (passed_iff p).mpr bad) rfl (fun _ => ⟨rfl, rfl⟩)
          (fun _ => ⟨rfl, rfl, rfl, rfl⟩)
    | active a =>
      obtain ⟨ok, valid⟩ := reachable_safe p hr
      simp only [successors] at step
      split at step
      · rename_i all
        simp at step
        rw [step.2]
        exact Or.inl (barrier_step p a ((passed_iff p).mp ok) all)
      · simp only [List.mem_flatMap, List.mem_map, Prod.exists, Prod.mk.injEq] at step
        obtain ⟨r, _, e, q, hq, _, rfl⟩ := step
        exact local_step p a r _ q e ((passed_iff p).mp ok) rfl (valid r) hq
    | rejected | done =>
      simp [successors] at step
      right
      rw [step.2]

theorem trace_refines {x : ℕ → Machine n} (h : (protocol p).Trace x) :
    (contract (input p)).Trace (view p ∘ x) := (protocol p).map_trace (refinement p) h

end PencilSpec.Algorithm.P2pOverlap.Refinement
