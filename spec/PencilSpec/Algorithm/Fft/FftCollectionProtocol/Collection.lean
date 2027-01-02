import PencilSpec.Algorithm.Fft.FftCollectionProtocol.SingleRun

/-! The collection protocol of `crates/pencil-fft/src/distributed/unified/collections.rs`. -/
namespace PencilSpec.Algorithm.Fft.FftCollectionProtocol.Collection

open Finset
open PencilSpec.Spec.Fft.DistributedFft PencilSpec.Spec.Fft.DistributedFftExecution
  PencilSpec.Spec.Protocol

variable {n m : ℕ} {α : Type}
open FftCollectionProtocol.WireEntry FftCollectionProtocol.RouteWalk

/-! ## The collection -/

structure CBatch (n m : ℕ) (α : Type) where
  member : Fin n → Fin m → Member α
  work : Fin n → Ws

namespace CBatch

def abs (b : CBatch n m α) : Batch n m α := ⟨b.member, fun r => (b.work r).abs⟩

def column (b : CBatch n m α) (i : Fin m) (r : Fin n) : Member α := b.member r i

def update (b : CBatch n m α) (k : Fin m) (y : Fin n → Member α) (next : Fin n → Ws) :
    CBatch n m α :=
  ⟨fun r i => if i = k then y r else b.member r i, next⟩

end CBatch

/-- The agreed collection of `run_into` and `run_in_place`
(`crates/pencil-fft/src/distributed/unified/collections.rs::run_members`). -/
structure Setup (n m : ℕ) (α : Type) [NeZero n] where
  calls : Fin n → RankCall
  plan : ℕ
  collection : (calls 0).collection = true
  bounded : ∀ r, (calls r).Bounded
  wellFormed : ∀ r, (calls r).WellFormed
  count : (calls 0).sources = m
  checks : Fin n → Fin m → Option Error
  kind : Fin m → Execution
  transitions : ℕ
  faults : Fin m → Faults n α
  expected : Fin n → Fin m → α
  directFinal : Bool := false
  initial : Option Bool := none
  localMoves : List ℕ := []

namespace Setup
variable [NeZero n] (s : Setup n m α)

def run : Run := (s.calls 0).run s.plan

def spec : Collection n m α where
  run := s.run
  headers r := (s.calls r).header
  count := s.count
  descriptor := specDescriptor s.calls
  backends r := (s.calls r).planProvider
  engines r := (s.calls r).engine
  checks := s.checks
  kinds _ := s.kind
  expected := s.expected

/-- Member `k` runs the checked single call with the collection's shared workspace. -/
def job (k : Fin m) : Job n α :=
  { run := s.run
    kind := s.kind k
    transitions := s.transitions
    structural := fun r => s.checks r k
    faults := s.faults k
    expected := fun r => s.expected r k
    descriptorAgreed := decide (specDescriptor s.calls = .agreed)
    directFinal := s.directFinal
    backends := fun r => (s.calls r).planProvider
    engines := fun r => (s.calls r).engine
    initial := s.initial
    localMoves := s.localMoves }

def pre (b : CBatch n m α) (r : Fin n) (i : Fin m) : Option Error :=
  (s.job i).pre (b.column i) b.work r

end Setup

/-- `unified/collections.rs::member_result`: one MIN over the local outcome. A rank that succeeded
reports its peer's failure. -/
def memberResult (index : ℕ) (preflight : Bool) (results : Fin n → Option Error) :
    Option (Fin n → CollectionError) :=
  if ∀ r, results r = none then none
  else some fun r => match results r with
    | some e => .member index e
    | none => if preflight then .peerPreflight index else .peerExecution index

def outcomeError : RunOutcome → Error
  | .preflightErr e => e
  | _ => .stage

/-- The local result an execute callback hands to `member_result`. -/
def Reply.results : Reply n α → Fin n → Option Error
  | .rejected errors => fun r => some (errors r)
  | .done .success .. => fun _ => none
  | .done out .. => fun _ => some (outcomeError out)
  | .unwound _ => fun _ => none

inductive Machine (n m : ℕ) (α : Type) where
  | ready (b : CBatch n m α)
  | checking (b : CBatch n m α) (i : ℕ)
  | executing (b0 b : CBatch n m α) (k : ℕ)
  | returned (b : CBatch n m α) (out : CollectionOutcome n)
  | aborted

inductive Label (n m : ℕ) where
  | internal
  | step (op : CollectionOp m) (out : CollectionOutcome n)

section Collection
variable [NeZero n] (s : Setup n m α)

/-- Entry, the preflight loop of every member, then sequential execution. -/
inductive Move : Label n m → Machine n m α → Machine n m α → Prop where
  | refuse {b} {errors : Fin n → CollectionError} (bad : ∀ r, entryAt s.calls r = some (errors r)) :
      Move (.step .enter (.rejected errors)) (.ready b) (.returned b (.rejected errors))
  | agree {b} (ok : ∀ r, entryAt s.calls r = none) : Move .internal (.ready b) (.checking b 0)
  | pass {b i} (h : i < m) (ok : memberResult i true (fun r => s.pre b r ⟨i, h⟩) = none) :
      Move .internal (.checking b i) (.checking b (i + 1))
  | reject {b i errors} (h : i < m)
      (bad : memberResult i true (fun r => s.pre b r ⟨i, h⟩) = some errors) :
      Move (.step .enter (.rejected errors)) (.checking b i) (.returned b (.rejected errors))
  | begin {b} : Move (.step .enter .accepted) (.checking b m) (.executing b b 0)
  | member {b0 b k out failure y next} (h : k < m)
      (ran : (s.job ⟨k, h⟩).invoke (b.column ⟨k, h⟩) b.work = .done out failure y next)
      (ok : memberResult k false (Reply.results (.done out failure y next)) = none) :
      Move .internal (.executing b0 b k) (.executing b0 (b.update ⟨k, h⟩ y next) (k + 1))
  | fail {b0 b k out failure y next errors} (h : k < m)
      (ran : (s.job ⟨k, h⟩).invoke (b.column ⟨k, h⟩) b.work = .done out failure y next)
      (calm : out ≠ .oopOverlapPanic)
      (bad : memberResult k false (Reply.results (.done out failure y next)) = some errors) :
      Move (.step (.fail ⟨k, h⟩) (.rejected errors)) (.executing b0 b k)
        (.returned (b.update ⟨k, h⟩ y next) (.rejected errors))
  | panic {b0 b k} (h : k < m)
      (ran : (∃ o, (s.job ⟨k, h⟩).invoke (b.column ⟨k, h⟩) b.work = .unwound o) ∨
        ∃ failure y next, (s.job ⟨k, h⟩).invoke (b.column ⟨k, h⟩) b.work =
          .done .oopOverlapPanic failure y next) :
      Move (.step (.panic ⟨k, h⟩) .aborted) (.executing b0 b k) .aborted
  | finish {b0 b} : Move (.step .execute .success) (.executing b0 b m) (.returned b .success)

def system : System (Machine n m α) where
  init x := ∃ b, x = .ready b ∧ ∀ r, (b.work r).poisoned = false
  next x y := ∃ l, Move s l x y

def view : Machine n m α → CollectionState n m α
  | .ready b | .checking b _ => .ready b.abs
  | .executing b0 _ _ => .running b0.abs
  | .returned b _ => .returned b.abs
  | .aborted => .aborted

def done : Machine n m α → Prop
  | .returned .. | .aborted => True
  | _ => False

end Collection

end PencilSpec.Algorithm.Fft.FftCollectionProtocol.Collection
