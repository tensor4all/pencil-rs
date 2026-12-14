import PencilSpec.Spec.Protocol
import Mathlib.Data.Fintype.Pi

/-! P2P milestones from `Spec/P2pTransposeContract.tla`. The two admission
flags never change in a run. No ordering of peers is part of the contract. -/
namespace PencilSpec.Spec.P2pTransposeContract

open PencilSpec.Spec.Protocol

inductive Callback where
  | ok | err | panic
  deriving DecidableEq, Repr

inductive Outcome where
  | pending | ok | localPreflightErr | peerPreflightErr | localReserveErr | peerReserveErr
  | callbackErr | peerCallbackFailed | panic | peerPanicked
  deriving DecidableEq, Repr

structure Input (n : ℕ) where
  preflight : Fin n → Bool
  reserve : Fin n → Bool
  receives : Fin n → Bool
  sends : Fin n → Bool

structure RankState where
  recvDone : Bool := false
  cbDone : Bool := false
  result : Option Callback := none
  waiting : Bool := false
  sendDone : Bool := false
  returned : Bool := false
  outcome : Outcome := .pending
  deriving DecidableEq, Repr

structure State (n : ℕ) where
  started : Bool
  rank : Fin n → RankState

variable {n : ℕ} (c : Input n)

def initial (n : ℕ) : State n := ⟨false, fun _ => {}⟩

def Admitted : Prop := ∀ r, c.preflight r = true ∧ c.reserve r = true

def failure (r : Fin n) : Outcome :=
  if ∀ i, c.preflight i = true then
    if c.reserve r then .peerReserveErr else .localReserveErr
  else if c.preflight r then .peerPreflightErr else .localPreflightErr

def result (s : State n) (r : Fin n) : Outcome :=
  if (s.rank r).result = some .panic then .panic
  else if ∃ i, (s.rank i).result = some .panic then .peerPanicked
  else if (s.rank r).result = some .err then .callbackErr
  else if ∃ i, (s.rank i).result = some .err then .peerCallbackFailed
  else .ok

def Pending (s : State n) : Prop :=
  ∀ r, (s.rank r).returned = false ∧ (s.rank r).outcome = .pending

def finish (s : State n) (o : Fin n → Outcome) : State n :=
  { s with rank := fun r => { s.rank r with returned := true, outcome := o r } }

def change (s : State n) (r : Fin n) (a : RankState) : State n :=
  { s with rank := Function.update s.rank r a }

inductive Step : State n → State n → Prop where
  | abort {s} (bad : ¬ Admitted c) (quiet : s.started = false) (pending : Pending s)
      (idle : ∀ r, (s.rank r).recvDone = false ∧ (s.rank r).cbDone = false ∧
        (s.rank r).waiting = false ∧ (s.rank r).sendDone = false) :
      Step s (finish s (failure c))
  | start {s} (ok : Admitted c) (quiet : s.started = false) (pending : Pending s) :
      Step s { s with started := true }
  | receive {s} (r : Fin n) (ok : Admitted c) (posted : c.receives r = true → s.started = true)
      (fresh : (s.rank r).recvDone = false) (live : (s.rank r).returned = false) :
      Step s (change s r { s.rank r with recvDone := true })
  | callback {s} (r : Fin n) (o : Callback) (ok : Admitted c)
      (ready : (s.rank r).recvDone = true) (fresh : (s.rank r).cbDone = false)
      (early : (s.rank r).waiting = false) (unsent : (s.rank r).sendDone = false)
      (live : (s.rank r).returned = false) :
      Step s (change s r { s.rank r with
        cbDone := true, result := some o, waiting := c.sends r, sendDone := !(c.sends r) })
  | drain {s} (r : Fin n) (ok : Admitted c) (sender : c.sends r = true)
      (posted : s.started = true) (ran : (s.rank r).cbDone = true)
      (waiting : (s.rank r).waiting = true) (fresh : (s.rank r).sendDone = false)
      (live : (s.rank r).returned = false) :
      Step s (change s r { s.rank r with sendDone := true })
  | complete {s} (ok : Admitted c) (pending : Pending s)
      (done : ∀ r, (s.rank r).recvDone = true ∧ (s.rank r).cbDone = true ∧
        (s.rank r).sendDone = true) : Step s (finish s (result s))

def contract [NeZero n] : System (State n) where
  init s := (∀ r, c.preflight r = false → c.reserve r = false) ∧ s = initial n
  next := Step c

end PencilSpec.Spec.P2pTransposeContract
