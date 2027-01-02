import PencilSpec.Algorithm.Fft.FftCollectionProtocol.RouteWalk
import PencilSpec.Impl.Array.ManyStateRefinement
import PencilSpec.Impl.Fft.PlanBuildAgreement

/-! Rank-local stage outcomes and the closing scalar MIN. Timing and the
schedule that calls these operations are separate observations. -/
namespace PencilSpec.Impl.RunEntryStages

open Aeneas Aeneas.Std
open PencilSpec.Algorithm (MpiSemantics)
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.RouteWalk
open PencilSpec.Impl.ArrayControlKernel
open PencilSpec.Impl.Array.ManyStateRefinement (commit_layout_eq layoutActive)
open PencilSpec.Impl.Fft.PlanBuildAgreement (collectiveMin flagWord gateWord minReply minReply_wire)
open PencilSpec.Impl.FftRouteKernel

variable {n : Nat} [NeZero n] {α : Type}

/-- `StageOutcome::new` clears the saved error. Layout and destination writes
here count changes since the call began, not the incoming array's layout. -/
theorem start_final (sem : MpiSemantics n) (r : Fin n) :
    start_stage_error Nat = .ok ((Acc.start (n := n)).firstError r) ∧
    (Acc.start (n := n)).layout r = none ∧ (Acc.start (n := n)).written r = false ∧
    plan_gate_passed (minReply sem (fun s => ((Acc.start (n := n)).firstError s).isNone) r) = .ok true := by
  refine ⟨rfl, rfl, rfl, ?_⟩
  rw [collectiveMin sem _ r _ (minReply_wire sem _ r)]
  simp [Acc.start]

/-- The saved error is read before calling the stage closure. The guard in
`write_stage_and_commit_layout` returns `Ok` independently of the stage's
result; only then is the captured error recorded. -/
def stageViaKernel (saved layout : Option Nat) (written : Bool) (fault : Option Nat)
    (target registered : Std.Usize) (layoutKey : Nat → Nat) (commit output : Bool) :
    Result (Option Nat × Option Nat × Bool) := do
  let pending ← stage_pending saved
  if !pending then .ok (saved, layout, written)
  else if commit then
    let committed ← commit_layout target registered
    match committed with
    | .Ok active => .ok (fault, (layoutActive active).map layoutKey, written || output)
    | .Err _ => .fail .panic
  else .ok (fault, layout, written || output)

/-- At a committing stage the target is the registered layout of the write
closure. Ordinary FFT errors are not array-guard errors. -/
theorem stage_final (sem : MpiSemantics n) (a : Acc n) (f : Faults n α) (r : Fin n)
    (target registered : Std.Usize) (valid : target.val < registered.val)
    (layoutKey : Nat → Nat) (gate : Nat) (key : layoutKey target.val = gate) (commit output : Bool) :
    stage_pending (a.firstError r) = .ok (a.firstError r).isNone ∧
    commit_layout target registered = .ok (.Ok (.Valid target)) ∧
    stageViaKernel (a.firstError r) (a.layout r) (a.written r) (f.stage r gate)
        target registered layoutKey commit output = .ok
      ((a.stage f gate commit output).firstError r,
        (a.stage f gate commit output).layout r,
        (a.stage f gate commit output).written r) ∧
    plan_gate_passed (minReply sem (fun s => ((a.stage f gate commit output).firstError s).isNone) r) =
      .ok (decide (∀ s, (a.stage f gate commit output).firstError s = none)) := by
  have hreg : commit_layout target registered = .ok (.Ok (.Valid target)) := by
    simp [commit_layout_eq, valid]
  refine ⟨by cases a.firstError r <;> rfl, hreg, ?_, ?_⟩
  · unfold stageViaKernel
    cases h : a.firstError r <;> cases commit <;> simp [stage_pending, hreg, h, Acc.stage, layoutActive, key]
  · rw [collectiveMin sem _ r _ (minReply_wire sem _ r)]
    simp

omit [NeZero n] in
private lemma flags_all_clear (a : Acc n) : (∀ s, (a.firstError s).isNone = true) ↔ a.failed = false := by
  simp only [Acc.failed, decide_eq_false_iff_not, not_exists]
  apply forall_congr'
  intro s
  cases a.firstError s <;> simp

/-- The MIN is on validity, not on the diagnostic. The caller retains its
saved error, or uses the peer error only on a locally successful rank. -/
def closing (sem : MpiSemantics n) (firstError : Fin n → Option Nat) (r : Fin n) :
    Result (Except Nat Unit) := do
  let passed ← plan_gate_passed (minReply sem (fun s => (firstError s).isNone) r)
  .ok (if passed then .ok () else .error ((firstError r).getD Acc.peerCode))

theorem failed_final (sem : MpiSemantics n) (a : Acc n) (r : Fin n) :
    (∀ s, plan_gate_word (a.firstError s).isNone = .ok (flagWord (a.firstError s).isNone)) ∧
    plan_gate_passed (minReply sem (fun s => (a.firstError s).isNone) r) = .ok (!a.failed) := by
  refine ⟨fun _ => gateWord _, ?_⟩
  rw [collectiveMin sem _ r _ (minReply_wire sem _ r)]
  apply congrArg Result.ok
  rw [show (!a.failed) = decide (a.failed = false) by cases a.failed <;> rfl]
  exact decide_eq_decide.mpr (flags_all_clear a)

theorem codes_final (sem : MpiSemantics n) (a : Acc n) (r : Fin n) :
    plan_gate_passed (minReply sem (fun s => (a.firstError s).isNone) r) = .ok (!a.failed) ∧
    closing sem a.firstError r = .ok (if a.failed then .error (a.codes r) else .ok ()) := by
  have flag := (failed_final sem a r).2
  refine ⟨flag, ?_⟩
  rw [closing, flag, bind_ok]
  cases a.failed <;> rfl

/-- The operation that commits a stage is rank-local. Its output supplies
both the layouts seen by the next transpose and the errors seen by the
closing agreement. A stage error does not stop the layout commit. -/
theorem synced_final (sem : MpiSemantics n) (a : Acc n) (f : Faults n α) (r : Fin n)
    (target registered : Fin n → Std.Usize) (valid : ∀ s, (target s).val < (registered s).val)
    (key : Fin n → Nat → Nat) (gate : Nat) (label : ∀ s, key s (target s).val = gate) (output : Bool) :
    (∀ s, commit_layout (target s) (registered s) = .ok (.Ok (.Valid (target s)))) ∧
    (let next := a.stage f gate true output
     (∀ s, stageViaKernel (a.firstError s) (a.layout s) (a.written s) (f.stage s gate)
          (target s) (registered s) (key s) true output =
        .ok (next.firstError s, next.layout s, next.written s)) ∧
     (next.synced = true ↔ ∀ s t,
       (if (a.firstError s).isNone then some (key s (target s).val) else a.layout s) =
       (if (a.firstError t).isNone then some (key t (target t).val) else a.layout t)) ∧
     closing sem next.firstError r = .ok (if next.failed then .error (next.codes r) else .ok ())) := by
  have step (s : Fin n) := stage_final sem a f s (target s) (registered s) (valid s) (key s) gate (label s) true output
  refine ⟨fun s => (step s).2.1, fun s => (step s).2.2.1, ?_, (codes_final sem _ r).2⟩
  simp [Acc.synced, Acc.stage, label]

end PencilSpec.Impl.RunEntryStages
