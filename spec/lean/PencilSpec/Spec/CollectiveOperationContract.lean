import PencilSpec.Spec.Protocol

/-! Observable collective lifecycle, following `Spec/CollectiveOperationContract.tla`.
A write count distinguishes a second write from a silent step after return. -/
namespace PencilSpec.Spec.CollectiveOperationContract

open PencilSpec.Spec.Protocol

inductive Outcome where
  | pending | ok | err
  deriving DecidableEq, Repr

structure State (n : ℕ) where
  epoch : ℕ
  preflightDone : Bool
  rejected : Bool
  payloadActive : Bool
  workDone : Fin n → Bool
  writes : ℕ
  outcome : Fin n → Outcome

variable {n : ℕ}

def fresh (n epoch : ℕ) : State n :=
  ⟨epoch, false, false, false, fun _ => false, 0, fun _ => .pending⟩

def reject (n epoch : ℕ) : State n :=
  { fresh n epoch with preflightDone := true, rejected := true, outcome := fun _ => .err }

def commit (n epoch : ℕ) : State n :=
  { fresh n epoch with preflightDone := true, workDone := fun _ => true, outcome := fun _ => .ok }

def Working (s : State n) : Prop :=
  s.preflightDone = true ∧ s.rejected = false ∧ ∃ r, s.outcome r = .pending

/-- One data-plane action may complete several ranks but performs at most one write. -/
structure Work (s t : State n) : Prop where
  active : Working s
  epoch : t.epoch = s.epoch
  admitted : t.preflightDone = true
  accepted : t.rejected = false
  payload : s.payloadActive = true → t.payloadActive = true
  completed : ∀ r, s.workDone r = true → t.workDone r = true
  noError : ∀ r, t.outcome r ≠ .err
  returned : ∀ r, s.outcome r = .ok → t.outcome r = .ok
  ready : ∀ r, t.outcome r = .ok → t.workDone r = true
  write : t.writes = s.writes ∨ (t.payloadActive = true ∧ t.writes = s.writes + 1)

inductive Step : State n → State n → Prop where
  | rejectCall (e) : Step (fresh n e) (reject n e)
  | admitCall (e) (active : Bool) : Step (fresh n e)
      { fresh n e with preflightDone := true, payloadActive := active }
  | activate {s} (h : Working s) (idle : s.payloadActive = false) :
      Step s { s with payloadActive := true }
  | work {s t} (h : Work s t) : Step s t
  | admitAndCommitAll (e) : Step (fresh n e) (commit n e)
  | retryAfterRejection (e) : Step (reject n e) (fresh n (e + 1))

def contract (n : ℕ) [NeZero n] : System (State n) := ⟨(· = fresh n 1), Step⟩

end PencilSpec.Spec.CollectiveOperationContract
