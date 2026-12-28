import PencilSpec.Algorithm.Array.P2pOverlap.Refinement

/-! Concrete observations preserve requests even if a defective transition changes control phase
too early. -/
namespace PencilSpec.Algorithm.Array.P2pOverlap.Observation

open PencilSpec.Algorithm.Array.P2pOverlap.Model PencilSpec.Algorithm.Array.P2pOverlap.WellFormed
open PencilSpec.Algorithm.Array.P2pOverlap.Safety PencilSpec.Algorithm.Array.P2pOverlap.Refinement
open PencilSpec.Spec.Array.P2pTransposeContract

variable {k m : ℕ} (p : Plan k m)

inductive Pc where
  | enter | postRecv | postSend | waitRecv | run | waitSend | barrier | done
  deriving DecidableEq

structure Row (m : ℕ) where
  pc : Pc
  req : Requests m
  cb : Option Callback
  code : Int
  out : Outcome

abbrev Snapshot (k m : ℕ) := Fin k → Row m

def pc : Phase m → Pc
  | .postRecv _ => .postRecv
  | .postSend _ => .postSend
  | .waitRecv _ => .waitRecv
  | .run => .run
  | .waitSend .. => .waitSend
  | .barrier _ => .barrier

def code : Option Callback → Int
  | none => -1
  | some o => status o

def row (r : Fin k) (q : Phase m) : Row m :=
  ⟨pc q, requests p r q, callback q, code (callback q), .pending⟩

def empty (m : ℕ) : Requests m := ⟨∅, ∅, ∅, ∅⟩

def snapshot : Machine k m → Snapshot k m
  | .enter => fun _ => ⟨.enter, empty m, none, -1, .pending⟩
  | .rejected => fun i => ⟨.done, empty m, none, -1, abortOutcome p i⟩
  | .active a => fun i => row p i (a i)
  | .done f => fun i => { row p i (.barrier (f i)) with pc := .done, out := statusOutcome f i }

def traffic (x : Row m) := decide (x.req.postedRecv ≠ ∅ ∨ x.req.postedSend ≠ ∅ ∨
  x.req.completedRecv ≠ ∅ ∨ x.req.completedSend ≠ ∅)

def projectRank (r : Fin k) (x : Row m) : RankState where
  recvDone := if incoming p r = ∅ then
    decide (x.pc = .waitRecv ∨ x.pc = .run ∨ x.pc = .waitSend ∨ x.pc = .barrier ∨
      (x.pc = .done ∧ x.cb ≠ none)) else decide (x.req.completedRecv = incoming p r)
  cbDone := x.cb.isSome
  result := x.cb
  waiting := decide ((outgoing p r ≠ ∅ ∧ x.pc = .waitSend) ∨ x.req.completedSend ≠ ∅)
  sendDone := if outgoing p r = ∅ then
    decide (x.pc = .waitSend ∨ x.pc = .barrier ∨ (x.pc = .done ∧ x.cb ≠ none))
    else decide (x.req.completedSend = outgoing p r)
  returned := decide (x.pc = .done)
  outcome := x.out

def project (x : Snapshot k m) : State k :=
  ⟨decide (∃ i, traffic (x i) = true), fun i => projectRank p i (x i)⟩

private theorem empty_iff {a b : Finset (Fin m)} (h : b ⊆ a) :
    a \ b = a ↔ b = ∅ := by
  rw [Finset.sdiff_eq_self_iff_disjoint]
  constructor
  · intro d
    exact (Finset.disjoint_self_iff_empty b).mp (d.mono_left h)
  · rintro rfl; simp

private theorem traffic_row (i : Fin k) (q : Phase m) : traffic (row p i q) = posted p i q := by
  obtain ⟨hr, hs, _⟩ := request_order p i q
  unfold traffic row posted
  simp only [decide_eq_decide]
  constructor
  · rintro (r | s | r | s)
    · exact Or.inl r
    · exact Or.inr s
    · exact Or.inl (fun he => r (Finset.subset_empty.mp (he ▸ hr)))
    · exact Or.inr (fun he => s (Finset.subset_empty.mp (he ▸ hs)))
  · exact fun h => h.imp_right Or.inl

private theorem empty_eq (x : Finset (Fin m)) : ∅ = x ↔ x = ∅ := eq_comm

private theorem project_row (i : Fin k) (q : Phase m) (hv : Valid p i q) :
    projectRank p i (row p i q) = observe p i q := by
  cases q with
  | waitRecv a =>
    change a ⊆ incoming p i at hv
    by_cases h : incoming p i = ∅
    · have ha := Finset.subset_empty.mp (h ▸ hv)
      simp [projectRank, row, pc, requests, callback, observe, h, ha, empty_eq]
    · simp [projectRank, row, pc, requests, callback, observe, h, empty_iff hv, empty_eq]
  | waitSend o a =>
    change a ⊆ outgoing p i at hv
    by_cases h : outgoing p i = ∅
    · have ha := Finset.subset_empty.mp (h ▸ hv)
      simp [projectRank, row, pc, requests, callback, observe, ran, ready, input, h, ha]
    · simp [projectRank, row, pc, requests, callback, observe, ran, ready, input, h, empty_iff hv]
  | _ => simp [projectRank, row, pc, requests, callback, observe, ran, ready, input, empty_eq]

theorem agrees (sendReady : SendReady k m) {s : Machine k m}
    (h : (protocol p sendReady).Reachable s) : project p (snapshot p s) = view p s := by
  cases s with
  | active a =>
    have hv := reachable_valid p sendReady a h
    simp [project, snapshot, traffic_row, view, live, started, fun i => project_row p i _ (hv i)]
  | enter | rejected =>
    simp [project, snapshot, traffic, empty, projectRank, view, finish, initial, empty_eq]
  | done f =>
    have ht (i : Fin k) : traffic (snapshot p (.done f) i) = posted p i (.barrier (f i)) :=
      traffic_row p i (.barrier (f i))
    simp only [project, ht, view, finish, live, started, State.mk.injEq, true_and]
    funext i
    simp [snapshot, projectRank, row, pc, requests, callback, observe, ran, ready, input]

theorem outcome_agreement (s : Machine k m) (done : allDone s = true) :
    (∀ r, (snapshot p s r).out = .ok) ∨ (∀ r, (snapshot p s r).out ≠ .ok) := by
  cases s with
  | enter | active => contradiction
  | rejected =>
    right
    intro r
    simp only [snapshot, abortOutcome]
    split_ifs <;> decide
  | done f =>
    by_cases ok : ∀ i, f i = .ok
    · exact Or.inl fun r => (collective_agreement f r).mpr ok
    · exact Or.inr fun r h => ok ((collective_agreement f r).mp h)

end PencilSpec.Algorithm.Array.P2pOverlap.Observation
