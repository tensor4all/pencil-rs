import PencilSpec.Algorithm.Fft.FftCollectionProtocol.RunOptions
import PencilSpec.Impl.RunRouteWalk

/-! Refinement of `RunOptions.{lap, timedWalk, timedInvoke}`:
- `lap`: `StageOutcome::stage` reads clocks only when `timing` is enabled, records the gate duration,
  and never alters the saved error or the closing scalar MIN.
- `timedWalk`: walking gates with per-gate `lap` and `StageOutcome::report` reports total elapsed
  time exclusively on `.success` (`plan_gate_passed` over `MpiSemantics`).
- `timedInvoke`: `begin_run` agrees `operation_word(op, timing, overlap)` in the fused header, so
  mixed `timing` rejects before execution; timing values are free inputs and F18 unknown-provider
  rejections report `none`. -/
namespace PencilSpec.Impl.RunOptionsProtocol

open Aeneas Aeneas.Std
open PencilSpec.Algorithm (MpiSemantics)
open PencilSpec.Algorithm.Fft.FftCollectionProtocol
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.RouteWalk
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.RunOptions
open PencilSpec.Impl.ArrayControlKernel (commit_layout)
open PencilSpec.Impl.Fft.FftRoute.Words
open PencilSpec.Impl.Fft.PlanBuildAgreement (collectiveMin flagWord gateWord minReply minReply_wire)
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Impl.RunEntryBegin
open PencilSpec.Impl.RunEntryChecks (EngineInput engineError)
open PencilSpec.Impl.RunEntryPreflight (Local localCheck localAndEngine job)
open PencilSpec.Impl.RunEntrySingle (HeaderInputs runResultViaFused)
open PencilSpec.Impl.RunEntryStages (stageViaKernel stage_final failed_final)
open PencilSpec.Impl.RunEntryWire
open PencilSpec.Impl.RunRouteWalk
open PencilSpec.Spec.Fft.DistributedFft (TimingContract)
open PencilSpec.Spec.Fft.DistributedFftExecution (Member Completed)

local notation "FftError" => PencilSpec.Spec.Fft.DistributedFft.Error
variable {n N M : Nat} [NeZero n] [NeZero N] {α : Type}

/-- One rank's `StageOutcome::stage` call with optional timing: checks `stage_pending`, updates
the stage state, and records `clock r (p + 1) - clock r p` only when `timer` is `some`. -/
def stageLapViaKernel (saved layout : Option Nat) (written : Bool) (fault : Option Nat)
    (target registered : Std.Usize) (layoutKey : Nat → Nat) (commit output : Bool)
    (clock : Nat → Nat) (p : Nat) (timer : Option Timer) :
    Result ((Option Nat × Option Nat × Bool) × Option Timer) := do
  let step ← stageViaKernel saved layout written fault target registered layoutKey commit output
  let nextTimer := timer.map fun t =>
    { t with spent := Function.update t.spent p (clock (p + 1) - clock p) }
  .ok (step, nextTimer)

/-- **`RunOptions.lap`** (`unified.rs::StageOutcome::stage`): `stage_pending` gates the local
stage independently of timing, `lap` updates the timer only for ranks that requested timing,
and the closing scalar MIN over `MpiSemantics` is identical whether timed or untimed. -/
theorem lap_final (sem : MpiSemantics n) (a : Acc n) (f : Faults n α) (r : Fin n)
    (target registered : Std.Usize) (valid : target.val < registered.val)
    (layoutKey : Nat → Nat) (p : Nat) (key : layoutKey target.val = p) (commit output : Bool)
    (clock : Fin n → Nat → Nat) (t : Fin n → Option Timer) :
    stage_pending (a.firstError r) = .ok (a.firstError r).isNone ∧
    stageLapViaKernel (a.firstError r) (a.layout r) (a.written r) (f.stage r p)
        target registered layoutKey commit output (clock r) p (t r) =
      .ok (((a.stage f p commit output).firstError r,
            (a.stage f p commit output).layout r,
            (a.stage f p commit output).written r),
           RunOptions.lap clock p t r) ∧
    (t r = none → RunOptions.lap clock p t r = none) ∧
    plan_gate_passed (minReply sem (fun s => ((a.stage f p commit output).firstError s).isNone) r) =
      .ok (decide (∀ s, (a.stage f p commit output).firstError s = none)) := by
  have hst := stage_final sem a f r target registered valid layoutKey p key commit output
  refine ⟨hst.1, ?_, fun hn => by simp [RunOptions.lap, hn], hst.2.2.2⟩
  unfold stageLapViaKernel
  rw [hst.2.2.1, bind_ok]
  rfl

/-- Walks `gs` via `walkViaKernel` while advancing per-gate `lap` and emitting `StageOutcome::report`
exclusively on `.success`. -/
noncomputable def timedWalkViaKernel (sem : MpiSemantics n) (env : CommitEnv n)
    (f : Faults n α) (overlapped : Bool) (clock : Fin n → Nat → Nat)
    (p : Nat) (gs : List Gate) (a : Acc n) (t : Fin n → Option Timer) :
    Result (Halt n × (Fin n → Option Nat)) := do
  let halt ← walkViaKernel sem env f overlapped p gs a
  let report : Fin n → Option Nat := match halt with
    | .success => fun r => (t r).map fun tm => clock r (p + gs.length) - tm.started
    | _ => fun _ => none
  .ok (halt, report)

/-- **`RunOptions.timedWalk`** (`unified.rs::execute_out_of_place`): kernel-driven gate execution
(`stage_pending`, `commit_layout`, `plan_gate_word`, `plan_gate_passed`, `MpiSemantics`) reports
`clock r (p + gs.length) - t.started` exclusively on `.success`, matching `RunOptions.timedWalk`. -/
theorem timedWalk_final (sem : MpiSemantics n) (env : CommitEnv n) (f : Faults n α)
    (overlapped : Bool) (clock : Fin n → Nat → Nat) (p : Nat) (gs : List Gate)
    (a : Acc n) (t : Fin n → Option Timer) (r : Fin n) :
    (∀ s, stage_pending (a.firstError s) = .ok (a.firstError s).isNone ∧
      plan_gate_word (a.firstError s).isNone = .ok (flagWord (a.firstError s).isNone) ∧
      commit_layout (env.target s p) (env.registered s p) = .ok (.Ok (.Valid (env.target s p)))) ∧
    plan_gate_passed (minReply sem (fun s => (a.firstError s).isNone) r) = .ok (!a.failed) ∧
    timedWalkViaKernel sem env f overlapped clock p gs a t =
      .ok (RunOptions.timedWalk f overlapped clock p gs a t) := by
  have hw := walk_final sem env f overlapped p gs a r
  refine ⟨hw.1, hw.2.1, ?_⟩
  unfold timedWalkViaKernel RunOptions.timedWalk
  rw [hw.2.2, bind_ok]
  rfl

/-- Timed single-call invocation combining `begin_run` (fused wire with `operation_word` encoding
`timing`), `haltViaKernel`, `publishViaKernel`, and `StageOutcome::report`. -/
noncomputable def timedInvokeViaKernel (sem : MpiSemantics n) (env : CommitEnv n)
    (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation)
    (h : HeaderInputs p c) (validate preflight : Fin n → Option FftError)
    (j : Job n α) (clock : Fin n → Nat → Nat) (x : Fin n → Member α) (ws : Fin n → Ws)
    (sc : Std.Usize) (hfit : 2 * sc.val ≤ Usize.max) (r : Fin n) (single : (c r).collection = false) :
    Result (Reply n α × (Fin n → Option Nat)) := do
  let reply ← invokeViaKernel sem env p c h validate preflight j x ws sc hfit r single
  let report : Fin n → Option Nat := fun s =>
    if (c s).timing && succeeded reply then some (clock s j.route.length - clock s 0) else none
  .ok (reply, report)

/-- **`RunOptions.timedInvoke`** (`unified.rs::execute_out_of_place`): `operation_word` encodes
`timing` into the agreed header (`plan_header_words`), rejecting mixed `timing` across ranks;
on accepted calls, `timedInvokeViaKernel` matches `RunOptions.timedInvoke` and satisfies
`TimingContract` (with F18 unknown-provider rejections reporting `none`). -/
theorem timedInvoke_final (sem : MpiSemantics n) (env : CommitEnv n)
    (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation)
    (dim grid : Std.Usize) (hn : dim.val = N) (hm : grid.val = M)
    (raw : (s : Fin n) → EngineInput (c s).engine)
    (j : Job n α) (clock : Fin n → Nat → Nat) (x : Fin n → Member α)
    (owners scratch : Fin n → Nat) (fields : Fin n → Local)
    (sc : Std.Usize) (hlen : sc.val = j.transitions + 1) (hfit : 2 * sc.val ≤ Usize.max)
    (r : Fin n) (single : (c r).collection = false) :
    ∃ h : HeaderInputs p c, ∃ preflight : Fin n → Option FftError,
    let calls := fun s => attach (p s) (c s)
    let validate := fun s => (calls s).validateErr
    let j' := job (j.withEntry calls) fields
    let ws := fun s => (fields s).workspace (owners s) (scratch s)
    (∀ s, Header.build (calls s) (c s) dim grid (p s).length = .ok (h.output s) ∧
      operation_word (h.output s).op (c s).timing (c s).overlap = .ok (h.output s).operation ∧
      plan_header_words (h.output s).operation dim grid (some (p s).length) = .ok (h.output s).plan ∧
      start_stage_error Nat = .ok ((Acc.start (n := n)).firstError s) ∧
      stage_pending ((Acc.start (n := n)).firstError s) = .ok true) ∧
    plan_gate_passed (minReply sem (fun s => ((Acc.start (n := n)).firstError s).isNone) r) = .ok true ∧
    ((((calls 0).run j.run.plan).inPlace = true → j.kind = .sameType) →
      (∀ s, (fields s).inPlaceFlag = ((calls s).run j.run.plan).inPlace) →
      (∀ s, ¬ (raw s).unknown) →
      (specDescriptor calls = .agreed → validate r = none) →
      timedInvokeViaKernel sem env p c h validate preflight j' clock x ws sc hfit r single =
        .ok (RunOptions.timedInvoke j' (fun s => (c s).timing) clock x ws) ∧
      TimingContract (calls 0).timing (succeeded (RunOptions.timedInvoke j' (fun s => (c s).timing) clock x ws).1)
        (fun s => clock s j'.route.length - clock s 0)
        (RunOptions.timedInvoke j' (fun s => (c s).timing) clock x ws).2
        ((RunOptions.timedInvoke j' (fun s => (c s).timing) clock x ws).1.postStates x ws).1
        (fun s => Completed j'.run (x s) (j'.expected s))) ∧
    -- F18: unknown provider rejects before execution with no timing report:
    (specDescriptor calls = .agreed → validate r = none →
      (∀ s, localCheck ((calls s).run j.run.plan) (x s) (owners s) (scratch s) (fields s) = .ok none) →
      (∃ s, (raw s).unknown) →
      runResultViaFused sem p c h validate preflight r single =
        some ((engineError (c r).engine (raw r) (p r).provider).getD .otherPreflight)) := by
  obtain ⟨h, preflight, hbuilds, hinv, hF18⟩ :=
    invokeViaKernel_core sem env p c dim grid hn hm raw j x owners scratch fields sc hlen hfit r single
  have hgate : plan_gate_passed (minReply sem (fun s => ((Acc.start (n := n)).firstError s).isNone) r) = .ok true := by
    rw [collectiveMin sem _ r _ (minReply_wire sem _ r)]; simp [Acc.start]
  refine ⟨h, preflight, fun s => ?_, hgate, ?_, fun h1 h2 h3 h4 => (hF18 h1 h2 h3 h4).1⟩
  · have hb := (hbuilds s).1
    have hop : operation_word (h.output s).op (c s).timing (c s).overlap = .ok (h.output s).operation := by
      obtain ⟨opcode, operation, hc, hw, -⟩ := opWord_final (attach (p s) (c s))
      obtain ⟨plan, hplan, -, -⟩ := plan_header_words_planWords_final operation dim grid (some (p s).length)
      unfold Header.build at hb
      rw [hc, bind_ok, hw, bind_ok, hplan, bind_ok] at hb
      by_cases hcol : (attach (p s) (c s)).collection = true
      · obtain ⟨first, hf, -, -⟩ := collection_header_words_headerWords_final
          operation (c s).sources (c s).destinations (c s).family
        simp only [hcol, ite_true, hf, bind_ok, Result.ok.injEq] at hb
        rw [← hb]; exact hw
      · simp only [hcol, Bool.false_eq_true, ite_false, bind_ok, Result.ok.injEq] at hb
        rw [← hb]; exact hw
    exact ⟨hb, hop, (hbuilds s).2.1, rfl, rfl⟩
  · intro hkind hmode hknown hvalOk
    have hEq := hinv hkind hmode hknown hvalOk
    let calls := fun s => attach (p s) (c s)
    let j' := job (j.withEntry calls) fields
    let ws := fun s => (fields s).workspace (owners s) (scratch s)
    refine ⟨?_, ?_⟩
    · unfold timedInvokeViaKernel
      rw [hEq, bind_ok]
      apply congrArg Result.ok
      apply Prod.ext
      · exact (timedInvoke_reply j' (fun s => (c s).timing) clock x ws).symm
      · funext s
        exact (timedInvoke_report j' (fun s => (c s).timing) clock x ws s).symm
    · have hj'eq : j' = (job j fields).withEntry calls := by cases j; rfl
      dsimp only [j', calls, ws] at hj'eq ⊢
      rw [hj'eq]
      exact timedInvoke_timingContract (job j fields) (fun s => attach (p s) (c s)) clock x
        (fun s => (fields s).workspace (owners s) (scratch s))

end PencilSpec.Impl.RunOptionsProtocol
