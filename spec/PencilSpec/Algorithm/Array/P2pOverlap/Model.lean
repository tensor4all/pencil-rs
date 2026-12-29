import PencilSpec.Spec.Array.P2pTransposeContract
import Mathlib.Data.Finset.Max
import Mathlib.Algebra.Group.Fin.Basic

/-! Overlap protocol from `Impl/P2pOverlapProtocol.tla`. The agreements run on the Cartesian
communicator of `k` ranks, the posts on each rank's 1-D sub-communicator of `m` ranks. A send
completes when a buffering predicate allows it. -/
namespace PencilSpec.Algorithm.Array.P2pOverlap.Model

open PencilSpec.Spec.Protocol PencilSpec.Spec.Array.P2pTransposeContract

variable {k m : ℕ}

/-- The embedding of each rank's 1-D sub-communicator into the Cartesian communicator: `peer r j`
is the Cartesian rank of rank `j` of `r`'s sub-communicator, and `index r` is the rank of `r`
there. The ranks of a sub-communicator share it (`MPI_Cart_sub`). -/
structure Fibres (k m : ℕ) where
  peer : Fin k → Fin m → Fin k
  index : Fin k → Fin m
  peer_index : ∀ r, peer r (index r) = r
  index_peer : ∀ r j, index (peer r j) = j
  peer_peer : ∀ r j, peer (peer r j) = peer r

/-- A single sub-communicator that is the whole communicator. -/
def Fibres.single (n : ℕ) : Fibres n n :=
  ⟨fun _ j => j, id, fun _ => rfl, fun _ _ => rfl, fun _ _ => rfl⟩

/-- `edge r j`: rank `r` sends to rank `j` of its sub-communicator. -/
structure Plan (k m : ℕ) extends Fibres k m where
  edge : Fin k → Fin m → Bool
  preflight : Fin k → Bool
  reserved : Fin k → Bool

variable (p : Plan k m)

/-- The ranks of the sub-communicator of `r` that send to `r`. -/
def incoming (r : Fin k) := Finset.univ.filter (fun j => p.edge (p.peer r j) (p.index r))
def outgoing (r : Fin k) := Finset.univ.filter (fun j => p.edge r j)

def input : Input k where
  preflight := p.preflight
  reserve r := p.preflight r && p.reserved r
  receives r := decide (incoming p r ≠ ∅)
  sends r := decide (outgoing p r ≠ ∅)

inductive Phase (m : ℕ) where
  | postRecv (left : Finset (Fin m))
  | postSend (left : Finset (Fin m))
  | waitRecv (left : Finset (Fin m))
  | run
  | waitSend (o : Callback) (left : Finset (Fin m))
  | barrier (o : Callback)
  deriving DecidableEq

abbrev Ranks (k m : ℕ) := Fin k → Phase m

inductive Machine (k m : ℕ) where
  | enter
  | rejected
  | active (ranks : Ranks k m)
  | done (results : Fin k → Callback)

/-- Data exposed to the concrete comparison, not just the abstract contract. -/
structure Requests (m : ℕ) where
  postedRecv : Finset (Fin m)
  postedSend : Finset (Fin m)
  completedRecv : Finset (Fin m)
  completedSend : Finset (Fin m)

def requests (r : Fin k) : Phase m → Requests m
  | .postRecv a => ⟨incoming p r \ a, ∅, ∅, ∅⟩
  | .postSend a => ⟨incoming p r, outgoing p r \ a, ∅, ∅⟩
  | .waitRecv a => ⟨incoming p r, outgoing p r, incoming p r \ a, ∅⟩
  | .run => ⟨incoming p r, outgoing p r, incoming p r, ∅⟩
  | .waitSend _ a => ⟨incoming p r, outgoing p r, incoming p r, outgoing p r \ a⟩
  | .barrier _ => ⟨incoming p r, outgoing p r, incoming p r, outgoing p r⟩

def callback : Phase m → Option Callback
  | .waitSend o _ | .barrier o => some o
  | _ => none

def atBarrier : Phase m → Bool
  | .barrier _ => true
  | _ => false

def first : Ranks k m := fun i => .postRecv (incoming p i)

def outcomes (a : Ranks k m) (i : Fin k) := (callback (a i)).getD .ok

def passed : Bool := (List.finRange k).all fun r => p.preflight r && p.reserved r

def afterCheck : Machine k m := if passed p then .active (first p) else .rejected

inductive Action (k m : ℕ) where
  | preflight
  | postRecv (r : Fin k) (peer : Option (Fin m))
  | postSend (r : Fin k) (peer : Option (Fin m))
  | waitRecv (r : Fin k) (peer : Option (Fin m))
  | run (r : Fin k) (o : Callback)
  | waitSend (r : Fin k) (peer : Option (Fin m))
  | status
  | terminated
  deriving DecidableEq

/-- When MPI lets the wait on the standard-mode send of `r` to rank `d` of its sub-communicator
return, given the phases of all ranks. -/
abbrev SendReady (k m : ℕ) := Ranks k m → Fin k → Fin m → Bool

/-- Rendezvous: a send completes only once its receiver has completed the matching receive. -/
def rendezvous : SendReady k m := fun a r d =>
  decide (p.index r ∈ (requests p (p.peer r d) (a (p.peer r d))).completedRecv)

/-- The buffering predicates of a standard-mode send lie between rendezvous and eager completion
(`fun _ _ _ => true`): a send may complete earlier, and can complete once its receive has. -/
def Legal (sendReady : SendReady k m) : Prop :=
  ∀ a r d, rendezvous p a r d = true → sendReady a r d = true

/-- Choose the first remaining peer in the rotation starting at the sender's index `i`. `Fin`
addition is modulo the subcommunicator size. -/
def sendPeer (i : Fin m) (left : Finset (Fin m)) (h : left.Nonempty) : Fin m :=
  i + (left.image (· - i)).min' (h.image _)

theorem sendPeer_mem (i : Fin m) {left : Finset (Fin m)} (h : left.Nonempty) :
    sendPeer i left h ∈ left := by
  let : NeZero m := ⟨Nat.ne_of_gt (Nat.zero_lt_of_lt i.isLt)⟩
  obtain ⟨j, hj, eq⟩ := Finset.mem_image.mp ((left.image (· - i)).min'_mem (h.image _))
  unfold sendPeer
  rw [← eq, add_sub_cancel]
  exact hj

theorem sendPeer_first (i : Fin m) {left : Finset (Fin m)} (h : left.Nonempty)
    {j : Fin m} (hj : j ∈ left) : sendPeer i left h - i ≤ j - i := by
  let : NeZero m := ⟨Nat.ne_of_gt (Nat.zero_lt_of_lt i.isLt)⟩
  unfold sendPeer
  rw [add_sub_cancel_left]
  exact Finset.min'_le _ _ (Finset.mem_image_of_mem _ hj)

/-- Filtering the rotated steps to active edges still selects each outgoing peer exactly once,
including for sparse and non-power-of-two groups. -/
theorem sends_once (r : Fin k) (j : Fin m) :
    (∃! step : Fin m, p.index r + step = j ∧ p.index r + step ∈ outgoing p r) ↔
      p.edge r j = true := by
  let : NeZero m := ⟨Nat.ne_of_gt (Nat.zero_lt_of_lt (p.index r).isLt)⟩
  constructor
  · rintro ⟨step, ⟨eq, h⟩, _⟩
    simpa [outgoing, eq] using h
  · intro active
    refine ⟨j - p.index r, by simp [add_sub_cancel, outgoing, active], ?_⟩
    intro step h
    rw [← h.1, add_sub_cancel_left]

/-- A blocked head request cannot be skipped in favor of a later peer. -/
def visit (left : Finset (Fin m)) (ready : Fin m → Bool)
    (label : Option (Fin m) → Action k m) (stay : Finset (Fin m) → Phase m)
    (advance : Phase m) (pick : left.Nonempty → Fin m := left.min') :
    List (Action k m × Phase m) :=
  if h : left.Nonempty then
    let peer := pick h
    if ready peer then [(label (some peer), stay (left.erase peer))] else []
  else [(label none, advance)]

variable (sendReady : SendReady k m)

/-- A receive from `j` completes once its sender has posted the send. -/
def choices (a : Ranks k m) (r : Fin k) : Phase m → List (Action k m × Phase m)
  | .postRecv left => visit left (fun _ => true) (.postRecv r) .postRecv (.postSend (outgoing p r))
  | .postSend left => visit left (fun _ => true) (.postSend r) .postSend (.waitRecv (incoming p r))
      (sendPeer (p.index r) left)
  | .waitRecv left =>
    visit left (fun j => decide (p.index r ∈ (requests p (p.peer r j) (a (p.peer r j))).postedSend))
      (.waitRecv r) .waitRecv .run
  | .run => [Callback.ok, .err, .panic].map fun o => (.run r o, .waitSend o (outgoing p r))
  | .waitSend o left => visit left (sendReady a r) (.waitSend r) (.waitSend o) (.barrier o)
      (sendPeer (p.index r) left)
  | .barrier _ => []

def successors : Machine k m → List (Action k m × Machine k m)
  | .enter => [(.preflight, afterCheck p)]
  | .active a =>
    if ∀ r, atBarrier (a r) = true then [(.status, .done (outcomes a))]
    else (List.finRange k).flatMap fun r =>
      (choices p sendReady a r (a r)).map fun (label, q) => (label, .active (Function.update a r q))
  | .done cb => [(.terminated, .done cb)]
  | .rejected => [(.terminated, .rejected)]

theorem mem_visit_cases {left : Finset (Fin m)} {ready : Fin m → Bool}
    {label : Option (Fin m) → Action k m} {stay : Finset (Fin m) → Phase m}
    {advance : Phase m} {pick : left.Nonempty → Fin m} {e : Action k m} {t : Phase m}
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

theorem mem_active_successors {a : Ranks k m} {e : Action k m} {s : Machine k m}
    (hall : ¬ ∀ r, atBarrier (a r) = true) (h : (e, s) ∈ successors p sendReady (.active a)) :
    ∃ r q, (e, q) ∈ choices p sendReady a r (a r) ∧ s = .active (Function.update a r q) := by
  simp only [successors, ite_eq_right hall, List.mem_flatMap, List.mem_map,
    Prod.exists, Prod.mk.injEq] at h
  obtain ⟨r, _, _, q, hq, he, hs⟩ := h
  subst e
  subst s
  exact ⟨r, q, hq, rfl⟩

def protocol : System (Machine k m) where
  init := (· = .enter)
  next s t := ∃ event, (event, t) ∈ successors p sendReady s

def allDone : Machine k m → Bool
  | .rejected | .done _ => true
  | _ => false

end PencilSpec.Algorithm.Array.P2pOverlap.Model
