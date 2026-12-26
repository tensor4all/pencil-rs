import PencilSpec.Algorithm.Array.P2pOverlap.Observation

namespace PencilSpec.Algorithm.Array.P2pOverlap.Witnesses

open PencilSpec.Spec.Array.P2pTransposeContract PencilSpec.Algorithm.Array.P2pOverlap.Model
open PencilSpec.Algorithm.Array.P2pOverlap.Safety

variable {n : ℕ}

inductive Layout where
  | allPeers | skipSelf | idleRank | sparse

def edges : Layout → Fin 3 → Fin 3 → Bool
  | .allPeers, _, _ => true
  | .skipSelf, s, d => s != d
  | .idleRank, s, d => s != 2 && d != 2
  | .sparse, s, d => ![(0,2), (1,0), (2,2)].contains (s,d)

/-- One ternary digit per rank: preflight failure, reservation failure, success. -/
def scenario (l : Layout) (mask : Fin 27) : Plan 3 :=
  let flag := fun (i : Fin 3) => mask.val / 3 ^ i.val % 3
  ⟨edges l, fun i => flag i != 0, fun i => flag i == 2⟩

theorem scenario_initial (layout : Layout) (mask : Fin 27) :
    (protocol (scenario layout mask)).init .enter := rfl

theorem distinct_graphs :
    edges .allPeers 2 2 = true ∧ edges .skipSelf 2 2 = false ∧
    edges .idleRank 2 0 = false ∧ edges .skipSelf 2 0 = true ∧
    edges .sparse 0 2 = false ∧ edges .sparse 2 0 = true ∧
    edges .sparse 1 0 = false ∧ edges .sparse 2 2 = false := by decide

def full : Plan 3 := ⟨edges .allPeers, fun _ => true, fun _ => true⟩
def idle : Plan 1 := ⟨fun _ _ => false, fun _ => true, fun _ => true⟩

def partialSweep (a b : Ranks n) (k : ℕ) : Ranks n := fun i => if i.val < k then b i else a i

/-- Witness schedules take one step per rank, in rank order. The protocol itself permits all
interleavings. -/
theorem sweepWith {p : Plan n} {a : Ranks n} (b : Ranks n) (event : Fin n → Action n)
    {I : Machine n → Prop} (start : I (.active a))
    (moves : ∀ r, (event r, b r) ∈ choices p (partialSweep a b r.val) r (a r))
    (follow : ∀ s t r, I s → (event r, t) ∈ successors p s → I t) : I (.active b) := by
  have go : ∀ k ≤ n, I (.active (partialSweep a b k)) := by
    intro k
    induction k with
    | zero =>
      intro
      rw [show partialSweep a b 0 = a by funext i; simp [partialSweep]]
      exact start
    | succ k ih =>
      intro hk
      let r : Fin n := ⟨k, hk⟩
      have src : partialSweep a b k r = a r := by simp [partialSweep, r]
      have dst : partialSweep a b (k+1) = Function.update (partialSweep a b k) r (b r) := by
        funext i
        by_cases hi : i = r
        · subst i; simp [partialSweep, r]
        · rw [Function.update_of_ne hi]
          have hne : i.val ≠ k := fun he => hi (Fin.ext he)
          simp [partialSweep, show i.val < k+1 ↔ i.val < k by omega]
      have localMove := moves r
      have no : ¬ ∀ i, atBarrier (partialSweep a b k i) = true := by
        intro hall
        have hr := hall r
        rw [src] at hr
        cases h : a r <;> simp [h, atBarrier, choices] at hr localMove
      refine follow _ _ r (ih (by omega)) ?_
      rw [dst]
      simp only [successors, ite_eq_right no, List.mem_flatMap, List.mem_map]
      exact ⟨r, List.mem_finRange r, (event r, b r), by rw [src]; exact localMove, rfl⟩
  have eq : partialSweep a b n = b := funext fun i => ite_eq_left i.isLt
  simpa only [eq] using go n le_rfl

theorem sweep {p : Plan n} {a : Ranks n} (b : Ranks n) (event : Fin n → Action n)
    (start : (protocol p).Reachable (.active a))
    (moves : ∀ r, (event r, b r) ∈ choices p (partialSweep a b r.val) r (a r)) :
    (protocol p).Reachable (.active b) :=
  sweepWith (p := p) b event start moves (fun _ _ r h e => (protocol p).advance h ⟨event r, e⟩)

theorem begin_pass {p : Plan n} (h : passed p = true) :
    (protocol p).Reachable (.active (first p)) := by
  exact (protocol p).advance ((protocol p).initial (s := .enter) rfl)
    ⟨.preflight, by simp [successors, afterCheck, h]⟩

def allAt (q : Phase 3) : Ranks 3 := fun _ => q

def early (recv : Bool) : Action 3 → Bool
  | .preflight | .postRecv .. | .postSend .. => true
  | .waitRecv _ (some _) => recv
  | _ => false

def PrefixPath (recv : Bool) := Relation.ReflTransGen
  (fun s t => ∃ e, early recv e = true ∧ (e, t) ∈ successors full s) Machine.enter

private theorem earlySweep {recv : Bool} {a : Ranks 3} (b : Ranks 3) (event : Fin 3 → Action 3)
    (start : PrefixPath recv (.active a))
    (moves : ∀ r, (event r, b r) ∈ choices full (partialSweep a b r.val) r (a r))
    (ok : ∀ i, early recv (event i) = true := by intro; rfl) : PrefixPath recv (.active b) :=
  sweepWith (p := full) b event start moves (fun _ _ r h e => Relation.ReflTransGen.tail h ⟨event r, ok r, e⟩)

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

theorem prefix_reachable {x : Machine 3} {recv} (h : PrefixPath recv x) :
    (protocol full).Reachable x := by
  unfold PrefixPath at h
  induction h with
  | refl => exact (protocol full).initial rfl
  | tail _ step ih =>
    obtain ⟨event, _, move⟩ := step
    exact (protocol full).advance ih ⟨event, move⟩

theorem finish_schedule (f : Fin 3 → Callback) : (protocol full).Reachable (.done f) := by
  have a := sweep (allAt .run) (fun r => .waitRecv r none) (prefix_reachable receives) (by decide)
  have b := sweep (fun i => .waitSend (f i) Finset.univ) (fun i => .run i (f i)) a (by
    intro r; simp [choices, allAt, full, outgoing, edges]; cases f r <;> simp)
  have send (xs ys : Fin 3 → Finset (Fin 3)) (j : Fin 3 → Fin 3)
      (left : ∀ i, (xs i).Nonempty) (peer : ∀ i, sendPeer i (xs i) (left i) = j i)
      (rest : ∀ i, (xs i).erase (j i) = ys i)
      (prev : (protocol full).Reachable (.active (fun i => .waitSend (f i) (xs i)))) :
      (protocol full).Reachable (.active (fun i => .waitSend (f i) (ys i))) := by
    apply sweep _ (fun r => .waitSend r (some (j r))) prev
    intro r
    simp only [choices, visit, dite_eq_left (left r), peer, rest, partialSweep]
    split_ifs <;> simp_all [requests, incoming, full, edges]
  have c := send (fun _ => Finset.univ) (fun r => {r+1,r+2}) id (by decide) (by decide +kernel) (by decide +kernel) b
  have d := send (fun r => {r+1,r+2}) (fun r => {r+2}) (· + 1) (by decide) (by decide +kernel) (by decide +kernel) c
  have e := send (fun r => {r+2}) (fun _ => ∅) (· + 2) (by decide) (by decide +kernel) (by decide +kernel) d
  have done := sweep (fun i => .barrier (f i)) (fun r => .waitSend r none) e (by
    intro r; simp [choices, visit])
  exact (protocol full).advance done ⟨.status, by simp [successors, atBarrier]; rfl⟩

theorem p2p_ok : ∃ f, (protocol full).Reachable (.done f) ∧ ∀ i, statusOutcome f i = .ok :=
  ⟨fun _ => .ok, finish_schedule _, fun i => (collective_agreement _ i).mpr (fun _ => rfl)⟩

theorem p2p_panic_precedence : ∃ f, (protocol full).Reachable (.done f) ∧
    statusOutcome f 0 = .panic ∧ statusOutcome f 1 = .peerPanicked :=
  ⟨fun i => if i = 0 then .panic else .err, finish_schedule _, by decide⟩

theorem idle_ok : (protocol idle).Reachable (.done (fun _ => .ok)) := by
  have h := begin_pass (p := idle) (by decide)
  have a := sweep (fun _ => .postSend ∅) (fun i => .postRecv i none) h (by decide)
  have b := sweep (fun _ => .waitRecv ∅) (fun i => .postSend i none) a (by decide)
  have c := sweep (fun _ => .run) (fun i => .waitRecv i none) b (by decide)
  have d := sweep (fun _ => .waitSend .ok ∅) (fun i => .run i .ok) c (by decide)
  have e := sweep (fun _ => .barrier .ok) (fun i => .waitSend i none) d (by decide)
  exact (protocol idle).advance e ⟨.status, by simp [successors, atBarrier]; rfl⟩

end PencilSpec.Algorithm.Array.P2pOverlap.Witnesses
