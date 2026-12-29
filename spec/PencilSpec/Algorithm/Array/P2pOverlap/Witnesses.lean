import PencilSpec.Algorithm.Array.P2pOverlap.Observation
import PencilSpec.Algorithm.Array.P2pOverlap.Progress

namespace PencilSpec.Algorithm.Array.P2pOverlap.Witnesses

open PencilSpec.Spec.Array.P2pTransposeContract PencilSpec.Algorithm.Array.P2pOverlap.Model
open PencilSpec.Algorithm.Array.P2pOverlap.Safety

variable {k m : ℕ}

inductive Layout where
  | allPeers | skipSelf | idleRank | sparse

def edges : Layout → Fin 3 → Fin 3 → Bool
  | .allPeers, _, _ => true
  | .skipSelf, s, d => s != d
  | .idleRank, s, d => s != 2 && d != 2
  | .sparse, s, d => ![(0,2), (1,0), (2,2)].contains (s,d)

/-- One ternary digit per rank: preflight failure, reservation failure, success. -/
def scenario (l : Layout) (mask : Fin 27) : Plan 3 3 :=
  let flag := fun (i : Fin 3) => mask.val / 3 ^ i.val % 3
  ⟨Fibres.single 3, edges l, fun i => flag i != 0, fun i => flag i == 2⟩

theorem scenario_initial (layout : Layout) (mask : Fin 27) (sendReady : SendReady 3 3) :
    (protocol (scenario layout mask) sendReady).init .enter := rfl

theorem distinct_graphs :
    edges .allPeers 2 2 = true ∧ edges .skipSelf 2 2 = false ∧
    edges .idleRank 2 0 = false ∧ edges .skipSelf 2 0 = true ∧
    edges .sparse 0 2 = false ∧ edges .sparse 2 0 = true ∧
    edges .sparse 1 0 = false ∧ edges .sparse 2 2 = false := by decide

def full : Plan 3 3 := ⟨Fibres.single 3, edges .allPeers, fun _ => true, fun _ => true⟩
def idle : Plan 1 1 := ⟨Fibres.single 1, fun _ _ => false, fun _ => true, fun _ => true⟩

def partialSweep (a b : Ranks k m) (c : ℕ) : Ranks k m := fun i => if i.val < c then b i else a i

/-- Witness schedules take one step per rank, in rank order. The protocol itself permits all
interleavings. -/
theorem sweepWith {p : Plan k m} {sendReady : SendReady k m} {a : Ranks k m} (b : Ranks k m)
    (event : Fin k → Action k m) {I : Machine k m → Prop} (start : I (.active a))
    (moves : ∀ r, (event r, b r) ∈ choices p sendReady (partialSweep a b r.val) r (a r))
    (follow : ∀ s t r, I s → (event r, t) ∈ successors p sendReady s → I t) : I (.active b) := by
  have go : ∀ c ≤ k, I (.active (partialSweep a b c)) := by
    intro c
    induction c with
    | zero =>
      intro
      rw [show partialSweep a b 0 = a by funext i; simp [partialSweep]]
      exact start
    | succ c ih =>
      intro hc
      let r : Fin k := ⟨c, hc⟩
      have src : partialSweep a b c r = a r := by simp [partialSweep, r]
      have dst : partialSweep a b (c+1) = Function.update (partialSweep a b c) r (b r) := by
        funext i
        by_cases hi : i = r
        · subst i; simp [partialSweep, r]
        · rw [Function.update_of_ne hi]
          have hne : i.val ≠ c := fun he => hi (Fin.ext he)
          simp [partialSweep, show i.val < c+1 ↔ i.val < c by omega]
      have localMove := moves r
      have no : ¬ ∀ i, atBarrier (partialSweep a b c i) = true := by
        intro hall
        have hr := hall r
        rw [src] at hr
        cases h : a r <;> simp [h, atBarrier, choices] at hr localMove
      refine follow _ _ r (ih (by omega)) ?_
      rw [dst]
      simp only [successors, ite_eq_right no, List.mem_flatMap, List.mem_map]
      exact ⟨r, List.mem_finRange r, (event r, b r), by rw [src]; exact localMove, rfl⟩
  have eq : partialSweep a b k = b := funext fun i => ite_eq_left i.isLt
  simpa only [eq] using go k le_rfl

theorem sweep {p : Plan k m} {sendReady : SendReady k m} {a : Ranks k m} (b : Ranks k m)
    (event : Fin k → Action k m) (start : (protocol p sendReady).Reachable (.active a))
    (moves : ∀ r, (event r, b r) ∈ choices p sendReady (partialSweep a b r.val) r (a r)) :
    (protocol p sendReady).Reachable (.active b) :=
  sweepWith b event start moves (fun _ _ r h e => (protocol p sendReady).advance h ⟨event r, e⟩)

theorem begin_pass {p : Plan k m} {sendReady : SendReady k m} (h : passed p = true) :
    (protocol p sendReady).Reachable (.active (first p)) := by
  exact (protocol p sendReady).advance ((protocol p sendReady).initial (s := .enter) rfl)
    ⟨.preflight, by simp [successors, afterCheck, h]⟩

def allAt (q : Phase 3) : Ranks 3 3 := fun _ => q

def early (recv : Bool) : Action 3 3 → Bool
  | .preflight | .postRecv .. | .postSend .. => true
  | .waitRecv _ (some _) => recv
  | _ => false

def PrefixPath (recv : Bool) := Relation.ReflTransGen
  (fun s t => ∃ e, early recv e = true ∧ (e, t) ∈ successors full (rendezvous full) s) Machine.enter

private theorem earlySweep {recv : Bool} {a : Ranks 3 3} (b : Ranks 3 3)
    (event : Fin 3 → Action 3 3) (start : PrefixPath recv (.active a))
    (moves : ∀ r, (event r, b r) ∈ choices full (rendezvous full) (partialSweep a b r.val) r (a r))
    (ok : ∀ i, early recv (event i) = true := by intro; rfl) : PrefixPath recv (.active b) :=
  sweepWith (p := full) (sendReady := rendezvous full) b event start moves (fun _ _ r h e => Relation.ReflTransGen.tail h ⟨event r, ok r, e⟩)

theorem posts (recv : Bool) : PrefixPath recv (.active (allAt (.waitRecv Finset.univ))) := by
  have h : PrefixPath recv (.active (first full)) :=
    Relation.ReflTransGen.single ⟨.preflight, rfl, by simp [successors, afterCheck, show passed full = true by decide]⟩
  have a := earlySweep (allAt (.postRecv {1,2})) (fun r => .postRecv r (some 0)) h (by decide)
  have b := earlySweep (allAt (.postRecv {2})) (fun r => .postRecv r (some 1)) a (by decide)
  have c := earlySweep (allAt (.postRecv ∅)) (fun r => .postRecv r (some 2)) b (by decide)
  have d := earlySweep (allAt (.postSend Finset.univ)) (fun r => .postRecv r none) c (by decide)
  have e := earlySweep (fun r => .postSend {r+1,r+2}) (fun r => .postSend r (some r)) d (by
    simp only [allAt, choices, visit, dite_eq_left Finset.univ_nonempty, ite_true,
      List.mem_singleton, Prod.mk.injEq, Action.postSend.injEq, Phase.postSend.injEq]
    decide +kernel)
  have f := earlySweep (fun r => .postSend {r+2}) (fun r => .postSend r (some (r+1))) e (by
    simp [choices, visit]; decide +kernel)
  have g := earlySweep (allAt (.postSend ∅)) (fun r => .postSend r (some (r+2))) f (by
    simp [allAt, choices, visit]; decide +kernel)
  exact earlySweep _ (fun r => .postSend r none) g (by decide)

theorem receives : PrefixPath true (.active (allAt (.waitRecv ∅))) := by
  have a := earlySweep (allAt (.waitRecv {1,2})) (fun r => .waitRecv r (some 0)) (posts true) (by decide)
  have b := earlySweep (allAt (.waitRecv {2})) (fun r => .waitRecv r (some 1)) a (by decide)
  exact earlySweep _ (fun r => .waitRecv r (some 2)) b (by decide)

theorem prefix_reachable {x : Machine 3 3} {recv} (h : PrefixPath recv x) :
    (protocol full (rendezvous full)).Reachable x := by
  unfold PrefixPath at h
  induction h with
  | refl => exact (protocol full (rendezvous full)).initial rfl
  | tail _ step ih =>
    obtain ⟨event, _, move⟩ := step
    exact (protocol full (rendezvous full)).advance ih ⟨event, move⟩

theorem finish_schedule (f : Fin 3 → Callback) :
    (protocol full (rendezvous full)).Reachable (.done f) := by
  have a := sweep (allAt .run) (fun r => .waitRecv r none) (prefix_reachable receives) (by decide)
  have b := sweep (fun i => .waitSend (f i) Finset.univ) (fun i => .run i (f i)) a (by
    intro r; simp [choices, allAt, full, outgoing, edges]; cases f r <;> simp)
  have send (xs ys : Fin 3 → Finset (Fin 3)) (j : Fin 3 → Fin 3)
      (left : ∀ i, (xs i).Nonempty) (peer : ∀ i, sendPeer i (xs i) (left i) = j i)
      (rest : ∀ i, (xs i).erase (j i) = ys i)
      (prev : (protocol full (rendezvous full)).Reachable
        (.active (fun i => .waitSend (f i) (xs i)))) :
      (protocol full (rendezvous full)).Reachable (.active (fun i => .waitSend (f i) (ys i))) := by
    apply sweep _ (fun r => .waitSend r (some (j r))) prev
    intro r
    have hi : full.index r = r := rfl
    have hp (d : Fin 3) : full.peer r d = d := rfl
    simp only [choices, visit, dite_eq_left (left r), hi, hp, peer, rest, rendezvous, partialSweep]
    split_ifs <;> simp_all [requests, incoming, full, edges]
  have c := send (fun _ => Finset.univ) (fun r => {r+1,r+2}) id (by decide) (by decide +kernel) (by decide +kernel) b
  have d := send (fun r => {r+1,r+2}) (fun r => {r+2}) (· + 1) (by decide) (by decide +kernel) (by decide +kernel) c
  have e := send (fun r => {r+2}) (fun _ => ∅) (· + 2) (by decide) (by decide +kernel) (by decide +kernel) d
  have done := sweep (fun i => .barrier (f i)) (fun r => .waitSend r none) e (by
    intro r; simp [choices, visit])
  exact (protocol full (rendezvous full)).advance done ⟨.status, by simp [successors, atBarrier]; rfl⟩

theorem p2p_ok : ∃ f, (protocol full (rendezvous full)).Reachable (.done f) ∧
    ∀ i, statusOutcome f i = .ok :=
  ⟨fun _ => .ok, finish_schedule _, fun i => (collective_agreement _ i).mpr (fun _ => rfl)⟩

theorem p2p_panic_precedence : ∃ f, (protocol full (rendezvous full)).Reachable (.done f) ∧
    statusOutcome f 0 = .panic ∧ statusOutcome f 1 = .peerPanicked :=
  ⟨fun i => if i = 0 then .panic else .err, finish_schedule _, by decide⟩

theorem idle_ok : (protocol idle (rendezvous idle)).Reachable (.done (fun _ => .ok)) := by
  have h := begin_pass (p := idle) (sendReady := rendezvous idle) (by decide)
  have a := sweep (fun _ => .postSend ∅) (fun i => .postRecv i none) h (by decide)
  have b := sweep (fun _ => .waitRecv ∅) (fun i => .postSend i none) a (by decide)
  have c := sweep (fun _ => .run) (fun i => .waitRecv i none) b (by decide)
  have d := sweep (fun _ => .waitSend .ok ∅) (fun i => .run i .ok) c (by decide)
  have e := sweep (fun _ => .barrier .ok) (fun i => .waitSend i none) d (by decide)
  exact (protocol idle (rendezvous idle)).advance e ⟨.status, by simp [successors, atBarrier]; rfl⟩

/-- One rank moves; the others stay. -/
theorem single {p : Plan k m} {sendReady : SendReady k m} {a : Ranks k m} (r : Fin k)
    (q : Phase m) (event : Action k m) (start : (protocol p sendReady).Reachable (.active a))
    (move : (event, q) ∈ choices p sendReady a r (a r)) :
    (protocol p sendReady).Reachable (.active (Function.update a r q)) := by
  have no : ¬ ∀ i, atBarrier (a i) = true := fun hall => by
    have hr := hall r
    cases h : a r <;> simp [h, atBarrier, choices] at hr move
  exact (protocol p sendReady).advance start ⟨event, by
    simp only [successors, ite_eq_right no, List.mem_flatMap, List.mem_map]
    exact ⟨r, List.mem_finRange r, (event, q), move, rfl⟩⟩

/-- Two ranks that send to each other. -/
def pair : Plan 2 2 := ⟨Fibres.single 2, fun s d => s != d, fun _ => true, fun _ => true⟩

/-- **Eager completion.** Rank 0 has run its callback and waits for its send while rank 1 still
waits for its receive. Rendezvous holds rank 0 there; eager completion lets it reach the status
reduction first. -/
theorem eager_send :
    let a : Ranks 2 2 := fun r => if r = 0 then .waitSend .ok {1} else .waitRecv {0}
    (protocol pair (rendezvous pair)).Reachable (.active a) ∧
      choices pair (rendezvous pair) a 0 (a 0) = [] ∧
      (protocol pair fun _ _ _ => true).Reachable
        (.active fun r => if r = 0 then .barrier .ok else .waitRecv {0}) := by
  intro a
  have h := begin_pass (p := pair) (sendReady := rendezvous pair) (by decide)
  have b := sweep (fun _ => .postRecv ∅) (fun r => .postRecv r (some (1 - r))) h (by decide)
  have c := sweep (fun r => .postSend {1 - r}) (fun r => .postRecv r none) b (by decide)
  have d := sweep (fun _ => .postSend ∅) (fun r => .postSend r (some (1 - r))) c (by decide)
  have e := sweep (fun r => .waitRecv {1 - r}) (fun r => .postSend r none) d (by decide)
  have f := single 0 (.waitRecv ∅) (.waitRecv 0 (some 1)) e (by decide)
  have g := single 0 .run (.waitRecv 0 none) f (by decide)
  have i := single 0 (.waitSend .ok {1}) (.run 0 .ok) g (by decide)
  have waiting : (protocol pair (rendezvous pair)).Reachable (.active a) := by
    have eq : Function.update (Function.update (Function.update
        (fun r : Fin 2 => Phase.waitRecv {1 - r}) 0 (.waitRecv ∅)) 0 .run) 0 (.waitSend .ok {1}) =
        a := by decide
    rwa [eq] at i
  refine ⟨waiting, by decide, ?_⟩
  have early := Progress.legal_reachable pair (sendReady := fun _ _ _ => true)
    (fun _ _ _ _ => rfl) waiting
  have j := single 0 (.waitSend .ok ∅) (.waitSend 0 (some 1)) early (by decide)
  have l := single 0 (.barrier .ok) (.waitSend 0 none) j (by decide)
  have eq : Function.update (Function.update a 0 (.waitSend .ok ∅)) 0 (.barrier .ok) =
      fun r => if r = 0 then .barrier .ok else .waitRecv {0} := by decide
  rwa [eq] at l

/-- A 2 × 2 process grid whose sub-communicators along the changed axis are `{0, 1}` and `{2, 3}`. -/
def grid : Fibres 4 2 where
  peer r j := ⟨2 * (r.val / 2) + j.val, by omega⟩
  index r := ⟨r.val % 2, by omega⟩
  peer_index := by decide
  index_peer := by decide
  peer_peer := by decide

/-- Every rank sends to the other rank of its sub-communicator. -/
def split : Plan 4 2 :=
  { grid with edge := fun r j => j != grid.index r, preflight := fun _ => true,
              reserved := fun _ => true }

/-- The agreements run on four ranks and the posts on two sub-communicators of two ranks; the
exchange succeeds. -/
theorem split_ok : (protocol split (rendezvous split)).Reachable (.done fun _ => .ok) := by
  let other (r : Fin 4) : Fin 2 := 1 - grid.index r
  have h := begin_pass (p := split) (sendReady := rendezvous split) (by decide)
  have a := sweep (fun _ => .postRecv ∅) (fun r => .postRecv r (some (other r))) h (by decide)
  have b := sweep (fun r => .postSend {other r}) (fun r => .postRecv r none) a (by decide)
  have c := sweep (fun _ => .postSend ∅) (fun r => .postSend r (some (other r))) b (by decide)
  have d := sweep (fun r => .waitRecv {other r}) (fun r => .postSend r none) c (by decide)
  have e := sweep (fun _ => .waitRecv ∅) (fun r => .waitRecv r (some (other r))) d (by decide)
  have f := sweep (fun _ => .run) (fun r => .waitRecv r none) e (by decide)
  have g := sweep (fun r => .waitSend .ok {other r}) (fun r => .run r .ok) f (by decide)
  have i := sweep (fun _ => .waitSend .ok ∅) (fun r => .waitSend r (some (other r))) g (by decide)
  have j := sweep (fun _ => .barrier .ok) (fun r => .waitSend r none) i (by decide)
  exact (protocol split (rendezvous split)).advance j
    ⟨.status, by simp [successors, atBarrier]; rfl⟩

end PencilSpec.Algorithm.Array.P2pOverlap.Witnesses
