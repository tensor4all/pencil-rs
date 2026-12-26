import PencilSpec.Spec.Array.P2pTransposeContract
import Mathlib.Data.Finset.Max
import Mathlib.Algebra.Group.Fin.Basic

/-! Synchronous overlap protocol from `Impl/P2pOverlapProtocol.tla`. -/
namespace PencilSpec.Algorithm.Array.P2pOverlap.Model

open PencilSpec.Spec.Protocol PencilSpec.Spec.Array.P2pTransposeContract

variable {n : ℕ}

structure Plan (n : ℕ) where
  edge : Fin n → Fin n → Bool
  preflight : Fin n → Bool
  reserved : Fin n → Bool

variable (p : Plan n)

def incoming (r : Fin n) := Finset.univ.filter (fun s => p.edge s r)
def outgoing (r : Fin n) := Finset.univ.filter (fun d => p.edge r d)

def input : Input n where
  preflight := p.preflight
  reserve r := p.preflight r && p.reserved r
  receives r := decide (incoming p r ≠ ∅)
  sends r := decide (outgoing p r ≠ ∅)

inductive Phase (n : ℕ) where
  | postRecv (left : Finset (Fin n))
  | postSend (left : Finset (Fin n))
  | waitRecv (left : Finset (Fin n))
  | run
  | waitSend (o : Callback) (left : Finset (Fin n))
  | barrier (o : Callback)
  deriving DecidableEq

abbrev Ranks (n : ℕ) := Fin n → Phase n

inductive Machine (n : ℕ) where
  | enter
  | rejected
  | active (ranks : Ranks n)
  | done (results : Fin n → Callback)

/-- Data exposed to the concrete comparison, not just the abstract contract. -/
structure Requests (n : ℕ) where
  postedRecv : Finset (Fin n)
  postedSend : Finset (Fin n)
  completedRecv : Finset (Fin n)
  completedSend : Finset (Fin n)

def requests (r : Fin n) : Phase n → Requests n
  | .postRecv a => ⟨incoming p r \ a, ∅, ∅, ∅⟩
  | .postSend a => ⟨incoming p r, outgoing p r \ a, ∅, ∅⟩
  | .waitRecv a => ⟨incoming p r, outgoing p r, incoming p r \ a, ∅⟩
  | .run => ⟨incoming p r, outgoing p r, incoming p r, ∅⟩
  | .waitSend _ a => ⟨incoming p r, outgoing p r, incoming p r, outgoing p r \ a⟩
  | .barrier _ => ⟨incoming p r, outgoing p r, incoming p r, outgoing p r⟩

def callback : Phase n → Option Callback
  | .waitSend o _ | .barrier o => some o
  | _ => none

def atBarrier : Phase n → Bool
  | .barrier _ => true
  | _ => false

def first : Ranks n := fun i => .postRecv (incoming p i)

def outcomes (a : Ranks n) (i : Fin n) := (callback (a i)).getD .ok

def passed : Bool := (List.finRange n).all fun r => p.preflight r && p.reserved r

def afterCheck : Machine n := if passed p then .active (first p) else .rejected

inductive Action (n : ℕ) where
  | preflight
  | postRecv (r : Fin n) (peer : Option (Fin n))
  | postSend (r : Fin n) (peer : Option (Fin n))
  | waitRecv (r : Fin n) (peer : Option (Fin n))
  | run (r : Fin n) (o : Callback)
  | waitSend (r : Fin n) (peer : Option (Fin n))
  | status
  | terminated
  deriving DecidableEq

/-- Choose the first remaining peer in the rotation starting at the sender. `Fin` addition is
modulo the subcommunicator size. -/
def sendPeer (r : Fin n) (left : Finset (Fin n)) (h : left.Nonempty) : Fin n :=
  r + (left.image (· - r)).min' (h.image _)

theorem sendPeer_mem (r : Fin n) {left : Finset (Fin n)} (h : left.Nonempty) :
    sendPeer r left h ∈ left := by
  let : NeZero n := ⟨Nat.ne_of_gt (Nat.zero_lt_of_lt r.isLt)⟩
  obtain ⟨i, hi, eq⟩ := Finset.mem_image.mp ((left.image (· - r)).min'_mem (h.image _))
  unfold sendPeer
  rw [← eq, add_sub_cancel]
  exact hi

theorem sendPeer_first (r : Fin n) {left : Finset (Fin n)} (h : left.Nonempty)
    {i : Fin n} (hi : i ∈ left) : sendPeer r left h - r ≤ i - r := by
  let : NeZero n := ⟨Nat.ne_of_gt (Nat.zero_lt_of_lt r.isLt)⟩
  unfold sendPeer
  rw [add_sub_cancel_left]
  exact Finset.min'_le _ _ (Finset.mem_image_of_mem _ hi)

/-- Filtering the rotated steps to active edges still selects each outgoing peer exactly once,
including for sparse and non-power-of-two groups. -/
theorem sends_once (r i : Fin n) :
    (∃! step : Fin n, r + step = i ∧ r + step ∈ outgoing p r) ↔ p.edge r i = true := by
  let : NeZero n := ⟨Nat.ne_of_gt (Nat.zero_lt_of_lt r.isLt)⟩
  constructor
  · rintro ⟨step, ⟨eq, h⟩, _⟩
    simpa [outgoing, eq] using h
  · intro active
    refine ⟨i - r, by simp [add_sub_cancel, outgoing, active], ?_⟩
    intro step h
    rw [← h.1, add_sub_cancel_left]

/-- A blocked head request cannot be skipped in favor of a later peer. -/
def visit (left : Finset (Fin n)) (ready : Fin n → Bool)
    (label : Option (Fin n) → Action n) (stay : Finset (Fin n) → Phase n)
    (advance : Phase n) (pick : left.Nonempty → Fin n := left.min') : List (Action n × Phase n) :=
  if h : left.Nonempty then
    let peer := pick h
    if ready peer then [(label (some peer), stay (left.erase peer))] else []
  else [(label none, advance)]

def choices (a : Ranks n) (r : Fin n) : Phase n → List (Action n × Phase n)
  | .postRecv left => visit left (fun _ => true) (.postRecv r) .postRecv (.postSend (outgoing p r))
  | .postSend left => visit left (fun _ => true) (.postSend r) .postSend (.waitRecv (incoming p r))
      (sendPeer r left)
  | .waitRecv left => visit left (fun s => decide (r ∈ (requests p s (a s)).postedSend))
      (.waitRecv r) .waitRecv .run
  | .run => [Callback.ok, .err, .panic].map fun o => (.run r o, .waitSend o (outgoing p r))
  | .waitSend o left => visit left (fun d => decide (r ∈ (requests p d (a d)).completedRecv))
      (.waitSend r) (.waitSend o) (.barrier o) (sendPeer r left)
  | .barrier _ => []

def successors : Machine n → List (Action n × Machine n)
  | .enter => [(.preflight, afterCheck p)]
  | .active a =>
    if ∀ r, atBarrier (a r) = true then [(.status, .done (outcomes a))]
    else (List.finRange n).flatMap fun r =>
      (choices p a r (a r)).map fun (label, q) => (label, .active (Function.update a r q))
  | .done cb => [(.terminated, .done cb)]
  | .rejected => [(.terminated, .rejected)]

theorem mem_visit_cases {left : Finset (Fin n)} {ready : Fin n → Bool}
    {label : Option (Fin n) → Action n} {stay : Finset (Fin n) → Phase n}
    {advance : Phase n} {pick : left.Nonempty → Fin n} {e : Action n} {t : Phase n}
    (h : (e, t) ∈ visit left ready label stay advance pick) :
    (∃ hn : left.Nonempty, t = stay (left.erase (pick hn))) ∨
      (left = ∅ ∧ t = advance) := by
  unfold visit at h
  split at h
  · next hn =>
    dsimp only at h
    split at h
    · exact Or.inl ⟨hn, (Prod.mk.inj (List.mem_singleton.mp h)).2⟩
    · cases h
  · next hn =>
    exact Or.inr ⟨Finset.not_nonempty_iff_eq_empty.mp hn,
      (Prod.mk.inj (List.mem_singleton.mp h)).2⟩

theorem mem_active_successors {a : Ranks n} {e : Action n} {s : Machine n}
    (hall : ¬ ∀ r, atBarrier (a r) = true) (h : (e, s) ∈ successors p (.active a)) :
    ∃ r q, (e, q) ∈ choices p a r (a r) ∧ s = .active (Function.update a r q) := by
  simp only [successors, ite_eq_right hall, List.mem_flatMap, List.mem_map,
    Prod.exists, Prod.mk.injEq] at h
  obtain ⟨r, _, _, q, hq, he, hs⟩ := h
  subst e
  subst s
  exact ⟨r, q, hq, rfl⟩

def protocol : System (Machine n) where
  init := (· = .enter)
  next s t := ∃ event, (event, t) ∈ successors p s

def allDone : Machine n → Bool
  | .rejected | .done _ => true
  | _ => false

end PencilSpec.Algorithm.Array.P2pOverlap.Model
