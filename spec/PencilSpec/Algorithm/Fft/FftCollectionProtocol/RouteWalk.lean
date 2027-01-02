import PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry

/-! One single run: the gates of a route, deferred stage errors and panics. -/
namespace PencilSpec.Algorithm.Fft.FftCollectionProtocol.RouteWalk

open Finset
open PencilSpec.Spec.Fft.DistributedFft PencilSpec.Spec.Fft.DistributedFftExecution

variable {n m : ℕ} {α : Type}
open FftCollectionProtocol.WireEntry

/-! ## One single run -/

/-- The buffer an overlapped transition writes in place: the complex `ws.intermediate` or the real
`ws.staging.intermediate` of R2C/C2R plans. -/
inductive Site where
  | intermediate | staging
  deriving DecidableEq

/-- The plan identity, both intermediates and opaque scratch contents. -/
structure Ws where
  owner : ℕ
  intermediate : Option Bool
  staging : Option Bool
  scratch : ℕ
  deriving DecidableEq

namespace Ws

def poisoned (w : Ws) : Bool := w.intermediate == some false || w.staging == some false

def abs (w : Ws) : Workspace :=
  ⟨w.owner, w.intermediate.isNone, if w.poisoned then .unusable else .usable, w.scratch⟩

/-- A panicking overlapped callback drops the `LayoutWriteGuard` on every rank
(`PointToPointTransposePlan::execute_in_place_with_callback` and
`execute_point_to_point_exchange_callback` in
`crates/pencil-array/src/point_to_point_transpose.rs`), leaving that buffer poisoned. -/
def poison (w : Ws) : Site → Ws
  | .intermediate => { w with intermediate := some false }
  | .staging => { w with staging := some false }

theorem poison_poisoned (w : Ws) (site : Site) : (w.poison site).poisoned = true := by
  cases site <;> simp [poison, poisoned]

theorem abs_usable {w : Ws} (h : w.poisoned = false) : w.abs.state = .usable := by
  simp [abs, h]

end Ws

/-- Faults of one invocation, fixed when it begins. Gates are numbered from 0. -/
structure Faults (n : ℕ) (α : Type) where
  /-- A rank-local error code of the local stage at a gate. -/
  stage : Fin n → ℕ → Option ℕ
  /-- A transport error at a transition gate; the variant may differ per rank. -/
  transition : ℕ → Option (Fin n → ℕ)
  /-- The origin rank, transition gate and buffer of an overlapped callback panic. -/
  overlapPanic : Option (Fin n × ℕ × Site)
  /-- A panic inside the in-place poison transaction
  (`crates/pencil-fft/src/distributed/unified/same_type.rs::MpiFftPlan::execute_in_place`). -/
  ipPanic : Option (Fin n)
  /-- The arbitrary contents a failed run leaves in a destination it may have written. -/
  leftover : Fin n → α

/-- A stage can commit an intermediate layout or touch `dst`. A move may be local (including
identity), or collective with a callback into the named buffer. `copyOut` is a local copy, not
another FFT stage. -/
inductive Gate where
  | stage (commit output : Bool)
  | transition (output : Bool := false) (callback : Option Site := none) (collective : Bool := true)
  | check
  | copyOut
  deriving DecidableEq

/-- Execution after `begin_run` and before the implicit closing agreement. `transitions` counts
only inter-stage moves; `initial` is `none` for identity and `some collective` otherwise.
`localMoves` lists noncollective inter-stage moves in Rust's plan numbering (starting at 1,
even in reverse). `directFinal` selects the direct-to-`dst` inter-stage move, not the final
reverse initial move. Copy-in establishes the source layout on all ranks and cannot fail on an
agreed, prepared route. See `same_type.rs::{execute_into,run_in_place}`,
`unified.rs::{run_forward_tail,run_reverse_out_of_place}`, and `real.rs::{run_r2c,run_c2r}`. -/
def route (kind : Execution) (transitions : ℕ) (directFinal : Bool := false)
    (dir : ApiDir := .forward) (inPlace : Bool := false) (initial : Option Bool := none)
    (localMoves : List ℕ := []) (overlap : Bool := false) : List Gate :=
  let move (i : ℕ) (out : Bool) (site : Option Site) :=
    Gate.transition out (if overlap && !(localMoves.contains i) then site else none)
      (!(localMoves.contains i))
  let init (out : Bool) (site : Option Site) := initial.toList.map fun collective =>
    Gate.transition out (if overlap && collective then site else none) collective
  let stage := Gate.stage false false
  let pairs (indices : List ℕ) (site : Option Site) :=
    indices.flatMap fun i => [move i false site, stage]
  let forward (t : ℕ) := (List.range t).map (· + 1)
  let backward (t : ℕ) := (List.range t).map (transitions - ·)
  let mid := some Site.intermediate
  let finishForward (last : ℕ) :=
    pairs (forward (last - 1)) mid ++
      [move last directFinal (if directFinal then none else mid), Gate.stage false true]
  let finishReverse := if initial.isSome then init true none else [Gate.copyOut]
  if inPlace then
    match dir with
    | .forward => init false none ++ [stage] ++ pairs (forward transitions) none
    | .inverse => stage :: (pairs (backward transitions) none ++ init false none)
  else
    match kind, dir with
    | .complexToReal, .forward =>
      -- `irfftn` forward calls even the identity initial move, without a stage at the boundary.
      let cl := initial.getD false
      let before := match transitions with
        | 0 => [Gate.transition false none cl]
        | t + 1 => Gate.transition false (if overlap && cl then mid else none) cl :: stage ::
            (pairs (forward t) mid ++ [move (t + 1) false none])
      before ++ [Gate.check, Gate.stage false true]
    | .complexToReal, .inverse =>
      let boundary := Gate.check :: (if initial.isSome then Gate.stage true false :: init true none
        else [Gate.stage false true])
      match transitions with
      | 0 => boundary
      | t + 1 => Gate.stage true false :: ((pairs (backward t) mid ++ [move 1 false none]) ++ boundary)
    | .realToComplex, .forward =>
      init false (some .staging) ++ match transitions with
      | 0 => [Gate.stage false true]
      | t + 1 => Gate.stage true false :: finishForward (t + 1)
    | .sameType, .forward =>
      match transitions with
      | 0 => if initial.isNone then [Gate.stage false true]
        else init false mid ++ [stage, Gate.copyOut]
      | t + 1 => init false mid ++ (stage :: finishForward (t + 1))
    | _, .inverse =>
      match transitions with
      | 0 => if initial.isNone then [Gate.stage false true] else Gate.stage true false :: init true none
      | t + 1 => Gate.stage true false ::
          (pairs (backward t) mid ++
            if directFinal && initial.isNone then [move 1 true none, Gate.stage false true]
            else pairs [1] mid ++ finishReverse)

/-- The per-rank state the walk accumulates. -/
structure Acc (n : ℕ) where
  firstError : Fin n → Option ℕ
  layout : Fin n → Option ℕ
  written : Fin n → Bool

namespace Acc

def start : Acc n := ⟨fun _ => none, fun _ => none, fun _ => false⟩

def failed (a : Acc n) : Bool := decide (∃ r, (a.firstError r).isSome)

def synced (a : Acc n) : Bool := decide (∀ r s, a.layout r = a.layout s)

/-- The code `CollectivePreconditionFailed` a peer reports after a failed agreement. -/
def peerCode : ℕ := 0

def codes (a : Acc n) (r : Fin n) : ℕ := (a.firstError r).getD peerCode

/-- `unified.rs::StageOutcome::stage` skips a stage after the first error. A stage that runs
commits its layout even when it fails. -/
def stage (a : Acc n) (f : Faults n α) (p : ℕ) (commit output : Bool) : Acc n where
  firstError r := match a.firstError r with
    | some e => some e
    | none => f.stage r p
  layout r := if commit && (a.firstError r).isNone then some p else a.layout r
  written r := a.written r || (output && (a.firstError r).isNone)

end Acc

inductive Halt (n : ℕ) where
  | success
  | failed (codes : Fin n → ℕ) (written : Fin n → Bool)
  /-- A transition whose ranks hold different layouts fails its agreed preflight. -/
  | desync (written : Fin n → Bool)
  | overlapPanic (origin : Fin n) (site : Site) (written : Fin n → Bool)

def Faults.panicAt (f : Faults n α) (overlapped : Bool) (p : ℕ) : Option (Fin n × Site) :=
  match f.overlapPanic with
  | some (o, q, site) => if overlapped && q == p then some (o, site) else none
  | none => none

/-- The closing agreement (`StageOutcome::agree`) runs at the C2R boundary and at the end. -/
def walk (f : Faults n α) (overlapped : Bool) : ℕ → List Gate → Acc n → Halt n
  | _, [], a => if a.failed then .failed a.codes a.written else .success
  | p, .stage c o :: gs, a => walk f overlapped (p + 1) gs (a.stage f p c o)
  | p, .transition out callback collective :: gs, a =>
    if a.synced then
      match (if collective then f.transition p else none) with
      | some codes => .failed codes a.written
      | none =>
        match f.panicAt (overlapped && collective && callback.isSome) p with
        | some (o, _) =>
          -- The peer panic agreement follows the callbacks, including a last split stage.
          let output := match gs with | .stage _ out :: _ => out | _ => false
          .overlapPanic o (callback.getD .intermediate)
            (fun r => a.written r || (output && (a.firstError r).isNone))
        | none =>
          walk f overlapped (p + 1) gs
            { a with layout := fun _ => some p, written := fun r => a.written r || out }
    else .desync a.written
  | p, .copyOut :: gs, a => walk f overlapped (p + 1) gs
      { a with written := fun r => a.written r || (a.firstError r).isNone }
  | p, .check :: gs, a =>
    if a.failed then .failed a.codes a.written
    else walk f overlapped (p + 1) gs a

/-- One invocation. -/
structure Job (n : ℕ) (α : Type) where
  run : Run
  kind : Execution
  transitions : ℕ
  structural : Fin n → Option Error
  faults : Faults n α
  expected : Fin n → α
  descriptorAgreed : Bool := true
  directFinal : Bool := false
  backends : Fin n → Provider
  engines : Fin n → Engine
  initial : Option Bool := none
  localMoves : List ℕ := []

inductive Reply (n : ℕ) (α : Type) where
  | rejected (errors : Fin n → Error)
  /-- The panicking rank unwinds out of the poison transaction; peers stay in flight. -/
  | unwound (origin : Fin n)
  | done (out : RunOutcome) (failure : Fin n → RankFailure) (y : Fin n → Member α)
      (next : Fin n → Ws)

def Reply.toStandalone : Reply n α → StandaloneOutcome n
  | .rejected errors => .preflightRejected errors
  | .unwound origin => .unwound origin
  | .done out .. => .completed out

def Reply.postStates (reply : Reply n α) (x : Fin n → Member α) (ws : Fin n → Ws) :
    (Fin n → Member α) × (Fin n → Workspace) :=
  match reply with
  | .rejected _ => (x, fun r => (ws r).abs)
  | .unwound origin =>
      (fun r => if r = origin then { x r with carrier := .poisoned } else x r,
        fun r => (ws r).abs)
  | .done _ _ y next => (y, fun r => (next r).abs)

/-- A failed run poisons an in-place carrier and may leave partial output. -/
def failedMember (run : Run) (x : Member α) (leftover : α) (written : Bool) : Member α :=
  { x with dst := if run.inPlace || written then leftover else x.dst
           carrier := if run.inPlace then .poisoned else x.carrier }

namespace Job

/-- The local preflight. -/
def pre (j : Job n α) (x : Fin n → Member α) (ws : Fin n → Ws) (r : Fin n) : Option Error :=
  match runPreflightError j.run (j.kind == .sameType) (x r) (ws r).abs (j.structural r) true
      (j.backends r) (j.engines r) with
  | some e => some e
  | none => if !j.run.inPlace && (ws r).poisoned then some .otherPreflight else none

def failedOutcome (j : Job n α) : RunOutcome := if j.run.inPlace then .ipExecErr else .oopStageErr

/-- The in-place carrier commits only after the closing agreement
(`crates/pencil-fft/src/distributed/unified/same_type.rs::MpiFftPlan::execute_in_place`); C2R
writes `dst` only after its boundary agreement. -/
def publish (j : Job n α) (x : Fin n → Member α) (ws : Fin n → Ws) : Halt n → Reply n α
  | .success => .done .success (fun _ => .localError Acc.peerCode)
      (fun r => Completed j.run (x r) (j.expected r)) ws
  | .failed codes written => .done j.failedOutcome (fun r => .localError (codes r))
      (fun r => failedMember j.run (x r) (j.faults.leftover r) (written r)) ws
  | .desync written => .done j.failedOutcome (fun _ => .localError Acc.peerCode)
      (fun r => failedMember j.run (x r) (j.faults.leftover r) (written r)) ws
  | .overlapPanic o site written => .done .oopOverlapPanic
      (fun r => if r = o then .unwind else .peerPanicked)
      (fun r => failedMember j.run (x r) (j.faults.leftover r) (written r))
      (fun r => (ws r).poison site)

/-- Only an in-place run has a poison transaction. -/
def ipPanic (j : Job n α) : Option (Fin n) := if j.run.inPlace then j.faults.ipPanic else none

def route (j : Job n α) : List Gate :=
  RouteWalk.route j.kind j.transitions j.directFinal j.run.dir j.run.inPlace j.initial j.localMoves
    j.run.overlap

def halt (j : Job n α) : Halt n :=
  walk j.faults j.run.overlap 0 j.route .start

/-- In-place execution of a plan that is not same-type does not typecheck. -/
def static (j : Job n α) : Bool := j.run.inPlace && !(j.kind == .sameType)

/-- `execute_into`, `execute_in_place` and `execute_real`
(`crates/pencil-fft/src/distributed/unified/same_type.rs::MpiFftPlan::{execute_into,
execute_in_place}`, `crates/pencil-fft/src/distributed/unified/real.rs::execute_real`). -/
def invoke (j : Job n α) (x : Fin n → Member α) (ws : Fin n → Ws) : Reply n α :=
  if j.static = false ∧ j.descriptorAgreed = false then .rejected fun _ => .otherPreflight
  else if ∀ r, j.pre x ws r = none then
    match j.ipPanic with
    | some o => .unwound o
    | none => j.publish x ws j.halt
  else .rejected fun r => (j.pre x ws r).getD .otherPreflight

def withEntry [NeZero n] (j : Job n α) (calls : Fin n → RankCall) : Job n α :=
  { j with
    run := (calls 0).run j.run.plan
    descriptorAgreed := decide (standaloneEntryAt calls = none)
    backends := fun r => (calls r).planProvider
    engines := fun r => (calls r).engine }

end Job

/-! ## The walk -/

section Walk
variable {f : Faults n α} {ov : Bool}

private theorem Acc.stage_failed {a : Acc n} (h : a.failed = true) (f : Faults n α)
    (q : ℕ) (c o : Bool) : (a.stage f q c o).failed = true := by
  simp only [Acc.failed, decide_eq_true_eq] at h ⊢
  obtain ⟨r, hr⟩ := h; refine ⟨r, ?_⟩; simp only [Acc.stage]; split <;> simp_all

theorem walk_panic {p : ℕ} {gs : List Gate} {a : Acc n} {o : Fin n} {site : Site}
    {w : Fin n → Bool} (h : walk f ov p gs a = .overlapPanic o site w) : ov = true := by
  cases ov
  · cases hp : f.overlapPanic with
    | none => fun_induction walk f false p gs a <;> simp_all [Faults.panicAt]
    | some fault =>
      obtain ⟨_, _, _⟩ := fault
      fun_induction walk f false p gs a <;> simp_all [Faults.panicAt]
  · rfl

private theorem Acc.clean_of_not_failed {a : Acc n} (h : a.failed = false) :
    ∀ r, a.firstError r = none := by
  simpa [Acc.failed, Option.isSome_iff_ne_none] using h

private theorem Acc.stage_synced {a : Acc n} (clean : ∀ r, a.firstError r = none)
    (p : ℕ) (o : Bool) : (a.stage f p true o).synced = true := by
  simp [Acc.synced, Acc.stage, clean]

-- A layout-committing stage needs a clean outcome, supplied by entry or a C2R check.
private theorem walk_commitSafe {p : ℕ} {gs : List Gate} {a : Acc n} {clean : Bool}
    (safe : gs.foldr (fun g (rest : Bool → Prop) b => match g with
      | .stage commit _ => (commit = true → b = true) ∧ rest false
      | .check => rest true
      | _ => rest b) (fun _ => True) clean)
    (sync : a.synced = true)
    (fresh : clean = true → ∀ r, a.firstError r = none) (w : Fin n → Bool) :
    walk f ov p gs a ≠ .desync w := by
  induction gs generalizing p a clean with
  | nil => simp only [walk]; split <;> simp
  | cons g gs ih =>
    cases g with
    | stage c o =>
      have same : (a.stage f p c o).synced = true := by
        cases c
        · simpa [Acc.stage, Acc.synced] using sync
        · exact Acc.stage_synced (fresh (safe.1 rfl)) p o
      exact ih (clean := false) safe.2 same (by simp)
    | transition =>
      simp only [walk, sync, ite_true]
      split
      · simp
      · split
        · simp
        · exact ih safe (by simp [Acc.synced]) fresh
    | check =>
      simp only [walk]
      split
      · simp
      · rename_i h
        exact ih safe sync (fun _ => Acc.clean_of_not_failed (Bool.eq_false_iff.mpr h))
    | copyOut => exact ih safe sync fresh

/-- Layouts stay equal on every rank when later stages do not commit, even after a deferred
stage error. -/
theorem walk_synced {p : ℕ} {gs : List Gate} {a : Acc n} (sync : a.synced = true)
    (later : ∀ c o, Gate.stage c o ∈ gs → c = false) (w : Fin n → Bool) :
    walk f ov p gs a ≠ .desync w := by
  refine walk_commitSafe (clean := false) ?_ sync (by simp) w
  suffices good : ∀ b, gs.foldr (fun g (rest : Bool → Prop) b => match g with
      | .stage commit _ => (commit = true → b = true) ∧ rest false
      | .check => rest true
      | _ => rest b) (fun _ => True) b by exact good false
  induction gs with
  | nil => exact fun _ => trivial
  | cons g gs ih =>
    have tail := ih (fun c o h => later c o (List.mem_cons_of_mem _ h))
    intro b
    cases g with
    | stage c o => exact ⟨fun h => absurd h (by simp [later c o List.mem_cons_self]), tail false⟩
    | transition | copyOut => exact tail b
    | check => exact tail true

/-- `unified.rs::write_stage_and_commit_layout`: from any earlier layouts, a committing stage
leaves every rank on that stage's layout, including a rank whose stage fails there, and every
later transition still runs on agreed layouts. -/
theorem stage_error_activates_layout {p : ℕ} {o : Bool} (a : Acc n)
    (clean : ∀ r, a.firstError r = none) {r : Fin n} {e : ℕ} (fault : f.stage r p = some e) :
    (a.stage f p true o).firstError r = some e ∧ (∀ s, (a.stage f p true o).layout s = some p) ∧
      ∀ gs : List Gate, (∀ c o, Gate.stage c o ∈ gs → c = false) → ∀ w,
        walk f ov (p + 1) gs (a.stage f p true o) ≠ .desync w := by
  have layout (s : Fin n) : (a.stage f p true o).layout s = some p := by simp [Acc.stage, clean]
  exact ⟨by simp [Acc.stage, clean, fault], layout,
    fun gs later w => walk_synced (by simp [Acc.synced, layout]) later w⟩

/-- A committing stage runs on every rank, including a failing one: it is the first FFT
stage or immediately follows the C2R agreement. Routes without a commit start synchronized. -/
theorem halt_synced (j : Job n α) (w : Fin n → Bool) : j.halt ≠ .desync w := by
  let safe (gs : List Gate) := gs.foldr (fun g (rest : Bool → Prop) b => match g with
    | .stage commit _ => (commit = true → b = true) ∧ rest false
    | .check => rest true
    | _ => rest b) (fun _ => True)
  have nil (b : Bool) : safe [] b := trivial
  have stage (b c o : Bool) (gs : List Gate) :
      safe (.stage c o :: gs) b ↔ (c = true → b = true) ∧ safe gs false := Iff.rfl
  have move (b o : Bool) (site : Option Site) (cl : Bool) (gs : List Gate) :
      safe (.transition o site cl :: gs) b ↔ safe gs b := Iff.rfl
  have check (b : Bool) (gs : List Gate) : safe (.check :: gs) b ↔ safe gs true := Iff.rfl
  have copy (b : Bool) (gs : List Gate) : safe (.copyOut :: gs) b ↔ safe gs b := Iff.rfl
  have pairs (b : Bool) (xs : List ℕ) (site : ℕ → Option Site) (cl : ℕ → Bool)
      (gs : List Gate) (good : ∀ b, safe gs b) :
      safe (xs.flatMap (fun i => [.transition false (site i) (cl i), .stage false false]) ++ gs) b := by
    induction xs generalizing b with
    | nil => exact good b
    | cons _ _ ih => simpa [stage, move] using ih false
  have pairsNil (b : Bool) (xs : List ℕ) (site : ℕ → Option Site) (cl : ℕ → Bool) :
      safe (xs.flatMap (fun i => [.transition false (site i) (cl i), .stage false false])) b := by
    simpa using pairs b xs site cl [] nil
  unfold Job.halt
  refine walk_commitSafe (clean := true) ?_ (by simp [Acc.synced, Acc.start]) (fun _ _ => rfl) w
  change safe j.route true
  unfold Job.route route
  cases j.run.inPlace <;> cases j.run.dir <;> cases j.kind <;> cases j.transitions <;>
    cases j.initial <;> cases j.directFinal <;> simp [List.append_assoc, nil, stage, move, check, copy,
      pairs, pairsNil]

/-- A recorded local error is reported: the call does not succeed. -/
theorem walk_failed {p : ℕ} {gs : List Gate} {a : Acc n} (failed : a.failed = true) :
    walk f ov p gs a ≠ .success := by
  induction gs generalizing p a with
  | nil => simp [walk, failed]
  | cons g gs ih =>
    cases g with
    | stage c o => exact ih (a.stage_failed failed f p c o)
    | transition =>
      simp only [walk]
      split
      · split
        · simp
        · split
          · simp
          · exact ih failed
      · simp
    | check => simp [walk, failed]
    | copyOut => exact ih failed

/-- A stage fault on a reached stage makes the call fail. -/
theorem walk_stage_fault {p i : ℕ} {gs : List Gate} {a : Acc n} {c o : Bool} {r : Fin n} {e : ℕ}
    (hi : gs[i]? = some (.stage c o)) (fault : f.stage r (p + i) = some e) :
    walk f ov p gs a ≠ .success := by
  induction gs generalizing p a i with
  | nil => simp at hi
  | cons g gs ih =>
    cases i with
    | zero =>
      obtain rfl : g = .stage c o := Option.some.inj (by simpa using hi)
      have failed : (a.stage f p c o).failed = true := by
        simp only [Acc.failed, decide_eq_true_eq]; refine ⟨r, ?_⟩; simp only [Acc.stage]; split <;> simp_all
      exact walk_failed (f := f) (ov := ov) (p := p + 1) (gs := gs) failed
    | succ i =>
      simp only [List.getElem?_cons_succ] at hi
      rw [show p + (i + 1) = (p + 1) + i by omega] at fault
      cases g with
      | stage c' o' =>
        exact ih (a := a.stage f p c' o') hi fault
      | transition out =>
        simp only [walk]
        split
        · split
          · simp
          · split
            · simp
            · exact ih hi fault
        · simp
      | check =>
        simp only [walk]; split <;> [simp; exact ih hi fault]
      | copyOut => exact ih hi fault

/-- An agreed transition error returns at once with its own per-rank variants, ahead of any
deferred local stage error (`crates/pencil-fft/src/distributed/unified.rs::{StageOutcome,
execute_out_of_place}`, `same_type.rs::MpiFftPlan::execute_in_place`), and preserves `a.written`
because transport preflight and reservation failures agree before mutating the destination
(`crates/pencil-array/src/transpose.rs::TransposePlanCore::agree_execute_preflight`,
`crates/pencil-array/src/point_to_point_transpose.rs::agree_preflight_and_reservation`). -/
theorem walk_transition_priority {p : ℕ} {out : Bool} {gs : List Gate} {a : Acc n}
    {codes : Fin n → ℕ}
    (sync : a.synced = true) (_calm : f.panicAt ov p = none) (bad : f.transition p = some codes) :
    walk f ov p (.transition out :: gs) a = .failed codes a.written := by
  simp [walk, sync, bad]

/-- A stage fault on any stage the route reaches makes the call fail. -/
theorem halt_stage_fault (j : Job n α) {i : ℕ} {c o : Bool} {r : Fin n} {e : ℕ}
    (hi : j.route[i]? = some (.stage c o)) (fault : j.faults.stage r i = some e) :
    j.halt ≠ .success :=
  walk_stage_fault hi (by simpa using fault)

/-- If the route starts with a stage and an agreed move, the transport error at that move
wins over the recorded stage error, even for a stage/transition pair with a callback. -/
theorem halt_transition_priority (j : Job n α) {c o out : Bool} {cb : Option Site} {gs : List Gate}
    (first : j.route = .stage c o :: .transition out cb true :: gs) {codes : Fin n → ℕ}
    (bad : j.faults.transition 1 = some codes) :
    j.halt = .failed codes (fun _ => o) := by
  rw [Job.halt, first]
  cases c <;> simp [walk, Acc.synced, Acc.stage, Acc.start, bad]

private theorem walk_writes_or_succeeds {p : ℕ} {gs : List Gate} {a : Acc n}
    (sync : ∀ w, walk f ov p gs a ≠ .desync w) (noCheck : Gate.check ∉ gs)
    (hw : (∀ r, a.written r = true) ∨ ∃ cl, Gate.transition true none cl ∈ gs)
    (noPanic : ∀ q, f.panicAt ov q = none) (noTrans : ∀ q, f.transition q = none) :
    walk f ov p gs a = .success ∨
      ∃ codes w, walk f ov p gs a = .failed codes w ∧ ∀ r, w r = true := by
  have calm (q : ℕ) (cl : Bool) (cb : Option Site) : f.panicAt (ov && cl && cb.isSome) q = none := by
    cases cl <;> cases cb <;> simp only [Option.isSome, Bool.and_true, Bool.and_false]
    all_goals first | exact noPanic q | unfold Faults.panicAt; split <;> simp
  induction gs generalizing p a with
  | nil =>
    rcases hw with allW | ⟨_, hmem⟩
    · by_cases h : a.failed = true <;> simp [walk, h, allW]
    · cases hmem
  | cons g gs ih =>
    have tailNoCheck : Gate.check ∉ gs := fun m => noCheck (List.mem_cons_of_mem _ m)
    cases g with
    | stage c o =>
      simp only [walk] at sync ⊢
      exact ih sync tailNoCheck (hw.imp (fun allW r => by simp [Acc.stage, allW r]) (by simp))
    | copyOut =>
      simp only [walk] at sync ⊢
      exact ih sync tailNoCheck (hw.imp (fun allW r => by simp [allW r]) (by simp))
    | transition out cb cl =>
      by_cases synced : a.synced = true
      · have transport : (if cl then f.transition p else none) = none := by simp [noTrans]
        simp only [walk, synced, ite_true, transport, calm] at sync ⊢
        apply ih sync tailNoCheck
        cases out
        · exact hw.imp (fun allW r => by simp [allW r]) (by simp)
        · exact .inl fun _ => by simp
      · exact (sync a.written (by simp [walk, synced])).elim
    | check => exact absurd List.mem_cons_self noCheck

/-- A successful direct destination move writes on every rank even after a deferred FFT
error. This includes the reverse initial move. A C2R boundary check can prevent the move
from running; the no-check hypothesis excludes that early return. -/
theorem directFinalTransition_writes_dst_after_stage_fault (j : Job n α)
    (noCheck : Gate.check ∉ j.route) (dstMove : ∃ cl, Gate.transition true none cl ∈ j.route)
    (noPanic : ∀ q, j.faults.panicAt j.run.overlap q = none)
    (noTrans : ∀ q, j.faults.transition q = none)
    {i : ℕ} {c o : Bool} {r : Fin n} {e : ℕ}
    (hi : j.route[i]? = some (.stage c o)) (fault : j.faults.stage r i = some e) :
    ∃ codes w, j.halt = .failed codes w ∧ ∀ r, w r = true :=
  (walk_writes_or_succeeds (halt_synced j) noCheck (.inr dstMove) noPanic noTrans).resolve_left
    (halt_stage_fault j hi fault)

/-- A direct-to-destination collective failure before the first destination write preserves
`dst`. In the one-transition case with a first stage into scratch, this is gate 1. -/
theorem directFinalTransition_failure_preserves_written (j : Job n α) {c : Bool} {gs : List Gate}
    (first : j.route = .stage c false :: .transition true :: gs) {codes : Fin n → ℕ}
    (bad : j.faults.transition 1 = some codes) :
    j.halt = .failed codes (fun _ => false) := halt_transition_priority j first bad

/-- Both real orientations reach the C2R check before any gate that can write `dst`. -/
theorem c2r_route_boundary (j : Job n α) (kind : j.kind = .complexToReal) (oop : j.run.inPlace = false) :
    ∃ pre post, j.route = pre ++ Gate.check :: post ∧ ∀ g ∈ pre, match g with
      | .stage _ out | .transition out _ _ => out = false
      | _ => False := by
  unfold Job.route route
  simp only [kind, oop, Bool.false_eq_true, ite_false]
  cases j.run.dir <;> cases j.transitions
  · exact ⟨[_], [_], rfl, by simp⟩
  · refine ⟨_ :: _ :: (_ ++ [_]), [_], rfl, ?_⟩
    intro g hg
    simp only [List.mem_cons, List.mem_append, List.mem_flatMap, List.not_mem_nil, or_false] at hg
    rcases hg with rfl | rfl | ⟨_, _, rfl | rfl⟩ | rfl <;> rfl
  · exact ⟨[], _, rfl, by simp⟩
  · refine ⟨_ :: (_ ++ [_]), _, rfl, ?_⟩
    intro g hg
    simp only [List.mem_cons, List.mem_append, List.mem_flatMap, List.not_mem_nil, or_false] at hg
    rcases hg with rfl | ⟨_, _, rfl | rfl⟩ | rfl <;> rfl

/-- A failure at or before the C2R check leaves the write mask unchanged and never enters the
boundary stage (or its staged reverse move), even if a local error was saved in a callback. -/
theorem walk_boundary_failure {p : ℕ} {pre post : List Gate} {a : Acc n}
    (readOnly : ∀ g ∈ pre, match g with
      | .stage _ out | .transition out _ _ => out = false
      | _ => False) {codes : Fin n → ℕ} {w : Fin n → Bool}
    (failed : walk f ov p (pre ++ [.check]) a = .failed codes w) :
    walk f ov p (pre ++ .check :: post) a = .failed codes w ∧ w = a.written := by
  induction pre generalizing p a with
  | nil =>
    cases h : a.failed <;> simp_all [walk]
  | cons g pre ih =>
    have tail := fun g hg => readOnly g (List.mem_cons_of_mem _ hg)
    have gate := readOnly g List.mem_cons_self
    cases g with
    | stage c out =>
      cases out
      · simpa [walk, Acc.stage] using ih (a := a.stage f p c false) tail failed
      · cases gate
    | transition out cb cl =>
      cases out
      · simp only [List.cons_append, walk] at failed ⊢
        by_cases sync : a.synced = true <;> simp only [sync, ite_true] at failed ⊢
        · generalize (if cl then f.transition p else none) = tr at failed ⊢
          cases tr with
          | some => simp_all
          | none =>
            generalize f.panicAt (ov && cl && cb.isSome) p = panic at failed ⊢
            rcases panic with _ | ⟨o, site⟩
            · simpa using ih tail failed
            · cases failed
        · cases failed
      · cases gate
    | check | copyOut => cases gate

/-- The reported failure and the untouched destination extend from the checked prefix to the
whole C2R invocation, including the staged real tail. -/
theorem c2r_boundary_failure_preserves_written (j : Job n α) {pre post : List Gate}
    (routeEq : j.route = pre ++ .check :: post) (readOnly : ∀ g ∈ pre, match g with
      | .stage _ out | .transition out _ _ => out = false
      | _ => False)
    {codes : Fin n → ℕ} {w : Fin n → Bool}
    (failed : walk j.faults j.run.overlap 0 (pre ++ [.check]) .start = .failed codes w) :
    j.halt = .failed codes (fun _ => false) := by
  obtain ⟨halt, rfl⟩ := walk_boundary_failure (post := post) readOnly failed
  simpa only [Job.halt, routeEq, Acc.start] using halt

end Walk

end PencilSpec.Algorithm.Fft.FftCollectionProtocol.RouteWalk
