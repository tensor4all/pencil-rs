import PencilSpec.Algorithm.Array.CollectiveProtocol.Refinement

/-! Reconstruct the variables and calls of `CollectiveProtocol.tla`. -/
namespace PencilSpec.Algorithm.Array.CollectiveProtocol.Observation

open PencilSpec.Spec.Array.CollectiveOperationContract PencilSpec.Algorithm.Array.CollectiveProtocol.Plan
open PencilSpec.Algorithm.Array.CollectiveProtocol.Model PencilSpec.Algorithm.Array.CollectiveProtocol.Refinement

variable {n : ℕ} [NeZero n] (p : Inputs n)

inductive Result where
  | pending | ok | err | allocErr
  deriving DecidableEq, Repr

def toOutcome : Result → Outcome
  | .pending => .pending
  | .ok => .ok
  | .err | .allocErr => .err

structure Data (n : ℕ) where
  round : ℕ := 1
  pc : ℕ := 1
  rejected : Bool := false
  packed : Finset (Fin n) := ∅
  wrote : Bool := false
  writes : ℕ := 0
  duplicated : Bool := false
  seedSent : Bool := false
  payloads : Finset (Fin n) := ∅
  cursor : ℕ := 0
  transposed : Bool := false
  outcome : Fin n → Result := fun _ => .pending

def requests (d s : Fin n) := (d.val + 2 * s.val + 1) % 3

def incoming (x : Data n) (s d : Fin n) := if x.transposed then requests d s else 0

def allocation (i : Fin n) := i == p.root && (p.fault == "allocation" || p.fault == "mixedFailure")

def delivered (k : ℕ) := Finset.univ.filter (fun i : Fin n => i ≠ p.root ∧ i.val < k)

def count (i : Fin n) :=
  match p.counts with
  | some c => c i
  | none => if i ∈ p.nonempty then i.val + 1 else 0

def first : Fin n := if h : p.nonempty.Nonempty then p.nonempty.min' h else p.root

inductive Message (n : ℕ) where
  | seed (sender root : Fin n)
  | payload (sender root : Fin n) (size : ℕ)
  deriving DecidableEq

def send (x : Data n) (i : Fin n) : Message n :=
  if i = first p ∧ needSeed p = true ∧ x.seedSent = false then .seed i p.root
  else .payload i p.root (count p i)

def receive (x : Data n) (i : Fin n) : Message n :=
  if needSeed p = true ∧ x.seedSent = false then .seed (first p) p.root
  else .payload i p.root (count p i)

def rendezvous (x : Data n) : Option (Message n × Message n) :=
  if !x.duplicated then none
  else if needSeed p && !x.seedSent then some (send p x (first p), receive p x (first p))
  else if h : x.cursor < n then
    let r := (⟨x.cursor,h⟩ : Fin n)
    if r = p.root then none else some (send p x r, receive p x r)
  else none

def received (i : ℕ) := p.api 0 == .apply ||
  (p.api 0 == .prepare && (trace p.shape .prepare p.fault).findIdx (fun c => c.phase == "counts") < i)

def gatherData (k : ℕ) : Data n :=
  { pc := (trace p.shape .gather "none").length + 1, duplicated := true, seedSent := needSeed p
    cursor := k, payloads := delivered p k, writes := writesBefore p.nonempty k
    wrote := decide (0 < writesBefore p.nonempty k)
    outcome := fun i => if served p.root k i then .ok else .pending }

def snapshot : Stage n → Data n
  | .check i => { pc := i+1, transposed := received p i }
  | .rejected => { pc := 0, rejected := true, transposed := received p (checks p)
                   outcome := fun r => if allocation p r then .allocErr else .err }
  | .retry i => { round := 2, pc := i+1, transposed := p.api 0 == .apply }
  | .summed => { round := if mixed p then 2 else 1, pc := sumLength p + 1,
                 transposed := p.api 0 == .apply, outcome := fun _ => .ok }
  | .prepared => { pc := (trace p.shape .prepare "none").length + 1, transposed := true
                   outcome := fun _ => .ok }
  | .packing left => { pc := (trace p.shape .apply "none").length, transposed := true
                       packed := Finset.univ \ left }
  | .applied => { pc := (trace p.shape .apply "none").length + 1, transposed := true
                  packed := Finset.univ, wrote := p.batches != 0
                  writes := if p.batches = 0 then 0 else 1, outcome := fun _ => .ok }
  | .seed => { gatherData p 0 with seedSent := false }
  | .blocks k => gatherData p k

def observe (s : Stage n) (i : Fin n) : Option Call :=
  match s with
  | .check j => (trace p.shape (p.api i) p.fault)[j]?
  | .retry j => (trace p.shape .sum "none")[j]?
  | .packing _ => some values
  | _ => none

def transfer (x : Data n) (phase : String) (s d : Fin n) :=
  if phase = "indices" then (requests s d, incoming x d s)
  else (incoming x s d * p.batches, requests d s * p.batches)

def payload (x : Data n) := x.duplicated || x.packed != ∅ || x.wrote || x.writes != 0 ||
  x.payloads != ∅ || x.seedSent

/-- Derive work from data-plane facts, never from the reported outcome. -/
def work (s : Stage n) (x : Data n) (r : Fin n) : Bool :=
  match s with
  | .blocks _ | .seed => if r = p.root then x.duplicated && x.cursor == n &&
      x.payloads == Finset.univ.erase p.root && (!needSeed p || x.seedSent)
    else x.duplicated && decide (r ∈ x.payloads)
  | .applied => x.packed == Finset.univ && decide ((trace p.shape .apply "none").length < x.pc)
  | .prepared => decide ((trace p.shape .prepare "none").length < x.pc)
  | .summed => decide (sumLength p < x.pc)
  | _ => false

def admitted : Stage n → Bool
  | .check _ | .retry _ => false
  | _ => true

def project (s : Stage n) (x : Data n) : State n :=
  ⟨x.round, admitted s, x.rejected, payload x, work p s x, x.writes, toOutcome ∘ x.outcome⟩

omit [NeZero n] in
theorem delivered_all : delivered p n = Finset.univ.erase p.root := by
  ext i
  simp [delivered]

omit [NeZero n] in
theorem block_work (k : ℕ) : work p (.blocks k) (gatherData p k) = served p.root k := by
  funext r
  by_cases h : r = p.root
  · by_cases last : k = n
    · subst k; simp [work, gatherData, h, served, delivered_all]
    · simp [work, gatherData, h, served, last]
  · simp [work, gatherData, h, served, delivered]

theorem agrees (s : Stage n) : project p s (snapshot p s) = view p s := by
  cases s with
  | blocks k =>
    simp only [project, view, snapshot, block_work, gather, State.mk.injEq]
    simp [gatherData, payload, admitted, Function.comp_def, toOutcome]
    funext i; cases served p.root k i <;> rfl
  | seed =>
    have none (i : Fin n) : served p.root 0 i = false := by simp [served, NeZero.ne' n]
    have noWork : work p .seed (snapshot p .seed) = served p.root 0 := by
      funext i
      simp [work, snapshot, gatherData, delivered, NeZero.ne' n, none]
    simp only [project, noWork, view, gather]
    simp [snapshot, gatherData, payload, admitted, Function.comp_def, none, toOutcome]
  | rejected =>
    simp [project, snapshot, view, reject, fresh, payload, work, admitted,
      Function.comp_def, funext_iff, toOutcome]
    intro i; cases allocation p i <;> rfl
  | packing left =>
    have eq : Finset.univ \ left = ∅ ↔ left = Finset.univ := by
      rw [Finset.sdiff_eq_empty_iff_subset, Finset.univ_subset_iff]
    simp [project, snapshot, view, pack, fresh, payload, work, admitted, funext_iff, Function.comp_def, toOutcome]
    apply Bool.eq_iff_iff.mpr
    simp [eq]
  | applied =>
    have h : (Finset.univ : Finset (Fin n)) ≠ ∅ := Finset.univ_nonempty.ne_empty
    simp [project, snapshot, view, applied, commit, fresh, payload, work, admitted, funext_iff,
      Function.comp_def, toOutcome, h]
  | _ => simp [project, snapshot, view, fresh, commit, payload, work, admitted,
      Function.comp_def, funext_iff, toOutcome]

end PencilSpec.Algorithm.Array.CollectiveProtocol.Observation
