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
  /-- The arbitrary contents a failed run leaves in a written destination. -/
  leftover : Fin n → α

/-- A local stage, which may go through `write_stage_and_commit_layout` and may write the caller's
destination; a collective transition (with `output = true` when a succeeding
`run_transition_into` writes directly into `dst`); or the C2R boundary agreement. -/
inductive Gate where
  | stage (commit output : Bool)
  | transition (output : Bool := false)
  | check
  deriving DecidableEq

/-- The first stage writes the intermediate and commits its layout; each transition is followed by
an in-place stage; C2R agrees the run before its boundary stage (and any staged real tail)
writes `dst`. -/
def route (kind : Execution) (transitions : ℕ) (directFinal : Bool := false) : List Gate :=
  match kind with
  | .complexToReal =>
      .stage true false ::
        ((List.replicate transitions [Gate.transition false, .stage false false]).flatten ++
          [Gate.check, .stage false true])
  | _ =>
      match transitions with
      | 0 => [.stage true false, .stage false true]
      | t + 1 =>
          .stage true false ::
            ((List.replicate t [Gate.transition false, .stage false false]).flatten ++
              [Gate.transition directFinal, .stage false false, .stage false true])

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
  | p, .transition out :: gs, a =>
    match f.panicAt overlapped p with
    | some (o, site) => .overlapPanic o site a.written
    | none =>
      if a.synced then
        match f.transition p with
        | some codes => .failed codes a.written
        | none =>
          walk f overlapped (p + 1) gs
            { a with layout := fun _ => some p, written := fun r => a.written r || out }
      else .desync a.written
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
  RouteWalk.route j.kind j.transitions j.directFinal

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

private theorem Acc.start_stage_synced (f : Faults n α) :
    (Acc.start.stage f 0 true false).synced = true := by
  simp [Acc.synced, Acc.stage, Acc.start]

private theorem route_tail_stage_commit_false {t : ℕ} {tail : List Gate}
    (htail : ∀ c o, Gate.stage c o ∈ tail → c = false) {c o : Bool}
    (mem : Gate.stage c o ∈
      (List.replicate t [Gate.transition false, .stage false false]).flatten ++ tail) :
    c = false := by
  rcases List.mem_append.mp mem with h | h
  · obtain ⟨l, hrep, hl⟩ := List.mem_flatten.mp h
    obtain ⟨-, rfl⟩ := List.mem_replicate.mp hrep
    simp at hl; exact hl.1
  · exact htail c o h

private theorem check_not_mem_replicate_stages (t : ℕ) (tail : List Gate)
    (htail : Gate.check ∉ tail) :
    Gate.check ∉ (List.replicate t [Gate.transition false, .stage false false]).flatten ++ tail := by
  rw [List.mem_append, not_or]; refine ⟨fun h => ?_, htail⟩
  obtain ⟨l, hrep, hl⟩ := List.mem_flatten.mp h
  obtain ⟨-, rfl⟩ := List.mem_replicate.mp hrep; simp at hl

theorem walk_panic {p : ℕ} {gs : List Gate} {a : Acc n} {o : Fin n} {site : Site}
    {w : Fin n → Bool} (h : walk f ov p gs a = .overlapPanic o site w) : ov = true := by
  have overlapped {o site p} (h : f.panicAt ov p = some (o, site)) : ov = true := by
    unfold Faults.panicAt at h
    split at h <;> simp_all
  fun_induction walk f ov p gs a <;> first | exact overlapped ‹_› | simp_all

/-- Layouts stay equal on every rank when only the first stage commits, so a deferred stage error
never makes a later transition's agreed preflight fail. -/
theorem walk_synced {p : ℕ} {gs : List Gate} {a : Acc n} (sync : a.synced = true)
    (later : ∀ c o, Gate.stage c o ∈ gs → c = false) (w : Fin n → Bool) :
    walk f ov p gs a ≠ .desync w := by
  induction gs generalizing p a with
  | nil => simp only [walk]; split <;> simp
  | cons g gs ih =>
    have tail : ∀ c o, Gate.stage c o ∈ gs → c = false := fun c o m => later c o (List.mem_cons_of_mem _ m)
    cases g with
    | stage c o =>
      obtain rfl := later c o List.mem_cons_self
      exact ih (by simpa [Acc.synced, Acc.stage] using sync) tail
    | transition =>
      simp only [walk, sync, ite_true]; split <;> [simp; (split <;> [simp; exact ih (by simp [Acc.synced]) tail])]
    | check => simp only [walk]; split <;> [simp; exact ih sync tail]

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

/-- The start layout is none of the route's, so this fails unless the first stage commits on every
rank, failing ones included. -/
theorem halt_synced (j : Job n α) (w : Fin n → Bool) : j.halt ≠ .desync w := by
  unfold Job.halt Job.route RouteWalk.route
  cases j.kind with
  | complexToReal =>
    simp only [walk]
    exact walk_synced (Acc.start_stage_synced j.faults)
      (fun _ _ => route_tail_stage_commit_false (by simp)) w
  | sameType | realToComplex =>
    cases j.transitions with
    | zero => simp only [walk]; split <;> simp
    | succ t =>
      simp only [walk]
      exact walk_synced (Acc.start_stage_synced j.faults)
        (fun _ _ => route_tail_stage_commit_false (by simp)) w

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
      split <;> [simp; (split <;> [(split <;> [simp; exact ih (by simpa [Acc.failed] using failed)]); simp])]
    | check => simp [walk, failed]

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
        split <;> [simp; (split <;> [(split <;> [simp; (
          exact ih (a := { a with layout := fun _ => some p, written := fun r => a.written r || out }) hi fault)]); simp])]
      | check =>
        simp only [walk]; split <;> [simp; exact ih hi fault]

/-- An agreed transition error returns at once with its own per-rank variants, ahead of any
deferred local stage error (`crates/pencil-fft/src/distributed/unified.rs::{StageOutcome,
execute_out_of_place}`, `same_type.rs::MpiFftPlan::execute_in_place`), and preserves `a.written`
because transport preflight and reservation failures agree before mutating the destination
(`crates/pencil-array/src/transpose.rs::TransposePlanCore::agree_execute_preflight`,
`crates/pencil-array/src/point_to_point_transpose.rs::agree_preflight_and_reservation`). -/
theorem walk_transition_priority {p : ℕ} {out : Bool} {gs : List Gate} {a : Acc n}
    {codes : Fin n → ℕ}
    (sync : a.synced = true) (calm : f.panicAt ov p = none) (bad : f.transition p = some codes) :
    walk f ov p (.transition out :: gs) a = .failed codes a.written := by
  simp [walk, calm, sync, bad]

/-- A stage fault on any stage the route reaches makes the call fail. -/
theorem halt_stage_fault (j : Job n α) {i : ℕ} {c o : Bool} {r : Fin n} {e : ℕ}
    (hi : j.route[i]? = some (.stage c o)) (fault : j.faults.stage r i = some e) :
    j.halt ≠ .success :=
  walk_stage_fault hi (by simpa using fault)

/-- The first transition's error wins over every deferred stage error of the first stage, whatever
the ranks' stage faults. -/
theorem halt_transition_priority (j : Job n α) (more : 0 < j.transitions) {codes : Fin n → ℕ}
    (calm : j.faults.panicAt j.run.overlap 1 = none) (bad : j.faults.transition 1 = some codes) :
    ∃ w, j.halt = .failed codes w := by
  obtain ⟨t, ht⟩ := Nat.exists_eq_add_of_lt more
  unfold Job.halt Job.route RouteWalk.route; rw [ht, Nat.zero_add]
  have step (out : Bool) (gs : List Gate) := walk_transition_priority (f := j.faults)
    (ov := j.run.overlap) (p := 1) (out := out) (gs := gs)
    (Acc.start_stage_synced j.faults) calm bad
  cases j.kind with
  | complexToReal => rw [List.replicate_succ, List.flatten_cons]; simp only [walk]; exact ⟨_, step _ _⟩
  | sameType | realToComplex =>
    cases t <;> [skip; rw [List.replicate_succ, List.flatten_cons]] <;>
      (simp only [walk]; exact ⟨_, step _ _⟩)

private theorem walk_failed_written_of {p : ℕ} {gs : List Gate} {a : Acc n}
    (sync : a.synced = true) (failed : a.failed = true)
    (later : ∀ c o, Gate.stage c o ∈ gs → c = false) (noCheck : Gate.check ∉ gs)
    (hw : (∀ r, a.written r = true) ∨ Gate.transition true ∈ gs)
    (noPanic : ∀ q, f.panicAt ov q = none) (noTrans : ∀ q, f.transition q = none) :
    ∃ codes w, walk f ov p gs a = .failed codes w ∧ ∀ r, w r = true := by
  induction gs generalizing p a with
  | nil =>
    rcases hw with allW | hmem
    · exact ⟨a.codes, a.written, by simp [walk, failed], allW⟩
    · cases hmem
  | cons g gs ih =>
    have tailLater : ∀ c o, Gate.stage c o ∈ gs → c = false := fun c o m => later c o (List.mem_cons_of_mem _ m)
    have tailNoCheck : Gate.check ∉ gs := fun m => noCheck (List.mem_cons_of_mem _ m)
    cases g with
    | stage c o =>
      obtain rfl := later c o List.mem_cons_self
      refine ih (by simpa [Acc.synced, Acc.stage] using sync) (a.stage_failed failed f p false o)
        tailLater tailNoCheck ?_
      rcases hw with allW | hmem
      · exact .inl fun r => by simp [Acc.stage, allW r]
      · exact .inr (by simpa using hmem)
    | transition out =>
      simp only [walk, noPanic p, sync, ite_true, noTrans p]
      refine ih (by simp [Acc.synced]) (by simpa [Acc.failed] using failed) tailLater tailNoCheck ?_
      cases out
      · exact hw.imp (fun allW r => by simp [allW r]) (by simp)
      · exact .inl fun _ => by simp
    | check => exact absurd List.mem_cons_self noCheck

/-- Direct-to-destination final transition (`run_transition_into` in
`crates/pencil-fft/src/distributed/unified.rs::UnifiedCore::{run_forward_tail,
run_reverse_out_of_place}`, called by `same_type.rs` and `real.rs::UnifiedCore::run_r2c`): when
the concrete non-C2R route executes its final transition directly into `dst`
(`j.directFinal = true`, `transitions > 0`) and that transition succeeds, `dst` is written on
every rank even when stage 0 recorded a deferred local error, while still reporting `.failed`. -/
theorem directFinalTransition_writes_dst_after_stage_fault (j : Job n α)
    (hdirect : j.directFinal = true)
    (notC2r : j.kind ≠ .complexToReal)
    (more : 0 < j.transitions)
    (noPanic : ∀ q, j.faults.panicAt j.run.overlap q = none)
    (noTrans : ∀ q, j.faults.transition q = none)
    {r0 : Fin n} {e : ℕ} (fault : j.faults.stage r0 0 = some e) :
    ∃ codes w, j.halt = .failed codes w ∧ ∀ r, w r = true := by
  obtain ⟨t, ht⟩ := Nat.exists_eq_add_of_lt more
  have hfail : (Acc.start.stage j.faults 0 true false).failed = true :=
    decide_eq_true ⟨r0, by simp [Acc.stage, Acc.start, fault]⟩
  unfold Job.halt Job.route RouteWalk.route; rw [ht, Nat.zero_add, hdirect]
  cases hk : j.kind with
  | complexToReal => exact absurd hk notC2r
  | sameType | realToComplex =>
    simp only [walk]
    exact walk_failed_written_of (Acc.start_stage_synced j.faults) hfail
      (fun _ _ => route_tail_stage_commit_false (by simp))
      (check_not_mem_replicate_stages _ _ (by simp)) (.inr (by simp)) noPanic noTrans

/-- When a direct-to-destination final transition (`j.directFinal = true`) fails before writing
`dst` (e.g. descriptor, preflight, or P2P request-reservation failure), `written` remains
`false` on every rank. -/
theorem directFinalTransition_failure_preserves_written (j : Job n α)
    (hdirect : j.directFinal = true)
    (notC2r : j.kind ≠ .complexToReal)
    (one : j.transitions = 1) {codes : Fin n → ℕ}
    (calm : j.faults.panicAt j.run.overlap 1 = none)
    (bad : j.faults.transition 1 = some codes) :
    j.halt = .failed codes (fun _ => false) := by
  unfold Job.halt Job.route RouteWalk.route
  rw [one, hdirect]
  cases hk : j.kind with
  | complexToReal => exact absurd hk notC2r
  | sameType | realToComplex =>
    simp [walk, Acc.synced, Acc.stage, Acc.start, calm, bad]

end Walk

end PencilSpec.Algorithm.Fft.FftCollectionProtocol.RouteWalk
