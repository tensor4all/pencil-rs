import PencilSpec.Algorithm.Fft.FftCollectionProtocol.Safety
import PencilSpec.Impl.RunRouteWalk

/-! Refinement of `SingleRun.{physicalCarrier, runner}`:
- `physicalCarrier`: tracks Rust's `CarrierState` (`Input`/`Output`/`Poisoned`) through
  `same_type.rs::MpiFftPlan::execute_in_place` (`preflight_in_place` via `active_layout`,
  `begin_run` via `plan_header_words`, unconditional poison before `run_in_place`, and commit
  only after `StageOutcome::agree` via `plan_gate_passed` + `MpiSemantics`).
- `runner`: standalone call sequence executing `SingleRun.runner` (`reject`, `start`, `unwind`,
  `advance`, `finish`) driven by the real wire/route/agreement kernels. -/
namespace PencilSpec.Impl.RunSingleProtocol

open Aeneas Aeneas.Std
open PencilSpec.Algorithm (MpiSemantics)
open PencilSpec.Algorithm.Fft.FftCollectionProtocol
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.RouteWalk
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.SingleRun
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.Safety
open PencilSpec.Impl.ArrayControlKernel (active_layout)
open PencilSpec.Impl.Array.ManyStateRefinement (active_layout_eq)
open PencilSpec.Impl.Fft.PlanBuildAgreement (collectiveMin minReply minReply_wire)
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Impl.RunEntryChecks (EngineInput)
open PencilSpec.Impl.RunEntryPreflight (InPlace Local localAndEngine job)
open PencilSpec.Impl.RunEntrySingle (HeaderInputs runResultViaFused)
open PencilSpec.Impl.RunEntryWire
open PencilSpec.Impl.RunRouteWalk
open PencilSpec.Spec.Fft.DistributedFft (ApiDir)
open PencilSpec.Spec.Fft.DistributedFftExecution (CarrierState Completed Member carrierSystem)

local notation "FftError" => PencilSpec.Spec.Fft.DistributedFft.Error
variable {n N M : Nat} [NeZero n] [NeZero N] {α : Type}

/-- Rust's `enum CarrierState` (`crates/pencil-fft/src/distributed/unified.rs`). -/
inductive RustCarrierState where
  | Input | Output | Poisoned
  deriving DecidableEq

def RustCarrierState.abs : RustCarrierState → CarrierState
  | .Input => .active .forward
  | .Output => .active .inverse
  | .Poisoned => .poisoned

def carrierOf : CarrierState → RustCarrierState
  | .active .forward => .Input
  | .active .inverse => .Output
  | .poisoned => .Poisoned

lemma carrierOf_abs (s : CarrierState) : (carrierOf s).abs = s := by
  cases s with
  | active d => cases d <;> rfl
  | poisoned => rfl

/-- Tracks the live Rust `carrier.state` across every phase of `MpiFftPlan::execute_in_place`:
- `.idle`: the carrier's committed `CarrierState`.
- `.busy` / `.unwound`: unconditionally `.Poisoned` when `inPlace = true` (set at line 582 of
  `same_type.rs` right after `begin_run` succeeds and before `run_in_place`), untouched otherwise. -/
def rustCarrier (s : Runner n α) (r : Fin n) : RustCarrierState :=
  match s with
  | .idle x _ => carrierOf (x r).carrier
  | .busy x _ j _ | .unwound x j _ => if j.run.inPlace then .Poisoned else carrierOf (x r).carrier

omit [NeZero n] in
lemma rustCarrier_abs (s : Runner n α) (r : Fin n) :
    (rustCarrier s r).abs = SingleRun.physicalCarrier s r := by
  cases s with
  | idle x ws => exact carrierOf_abs (x r).carrier
  | busy x ws j l =>
    unfold rustCarrier SingleRun.physicalCarrier
    cases h : j.run.inPlace
    · simp [h, carrierOf_abs]
    · simp [h, RustCarrierState.abs]
  | unwound x j o =>
    unfold rustCarrier SingleRun.physicalCarrier
    cases h : j.run.inPlace
    · simp [h, carrierOf_abs]
    · simp [h, RustCarrierState.abs]

/-- **`SingleRun.physicalCarrier`** (`same_type.rs::MpiFftPlan::execute_in_place`, `observation=state`):
`preflight_in_place` reads the active layout via `active_layout`, `begin_run` agrees via
`plan_header_words` + `MpiSemantics`, in-flight/unwound in-place runs hold `CarrierState::Poisoned`,
and `StageOutcome::agree` (`plan_gate_passed` + `MpiSemantics`) commits the flipped endpoint only
on `.success`, matching `SingleRun.physicalCarrier` at every state. -/
theorem physicalCarrier_final (sem : MpiSemantics n) (env : CommitEnv n)
    (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation)
    (dim grid : Std.Usize) (hn : dim.val = N) (hm : grid.val = M)
    (raw : (s : Fin n) → EngineInput (c s).engine)
    (j : Job n α) (x : Fin n → Member α) (owners scratch : Fin n → Nat)
    (carriers : Fin n → InPlace) (sc : Std.Usize) (hlen : sc.val = j.transitions + 1)
    (hfit : 2 * sc.val ≤ Usize.max) (r : Fin n) (single : (c r).collection = false)
    (ip : (c 0).inPlace = true) (sameKind : j.kind = .sameType) :
    ∃ h : HeaderInputs p c, ∃ preflight : Fin n → Option FftError,
    let calls := fun s => attach (p s) (c s)
    let validate := fun s => (calls s).validateErr
    let fields := fun s => Local.inPlace (carriers s)
    let j' := job (j.withEntry calls) fields
    let ws := fun s => (fields s).workspace (owners s) (scratch s)
    -- Kernel citations at entry, preflight, and closing agreement:
    (∀ s, Header.build (calls s) (c s) dim grid (p s).length = .ok (h.output s) ∧
      plan_header_words (h.output s).operation dim grid (some (p s).length) = .ok (h.output s).plan ∧
      active_layout (carriers s).carrier.state (carriers s).carrier.count = .ok (match (carriers s).carrier.state with
        | .Valid index => if index.val < (carriers s).carrier.count.val then .Ok index
            else .Err (.InvalidActiveLayout index (carriers s).carrier.count)
        | .Poisoned => .Err .Poisoned)) ∧
    plan_gate_passed (minReply sem (fun s => ((Acc.start (n := n)).firstError s).isNone) r) = .ok true ∧
    -- Exact state correspondence across idle, in-flight busy, and unwound states:
    (∀ st : Runner n α, (rustCarrier st r).abs = SingleRun.physicalCarrier st r) ∧
    (∀ l, SingleRun.physicalCarrier (.busy x ws j' l) r = .poisoned) ∧
    (∀ o, SingleRun.physicalCarrier (.unwound x j' o) r = .poisoned) ∧
    -- End-to-end carrier transition on invocation completion:
    ((∀ s, (fields s).inPlaceFlag = ((calls s).run j.run.plan).inPlace) →
      (∀ s, ¬ (raw s).unknown) →
      (specDescriptor calls = .agreed → validate r = none) →
      invokeViaKernel sem env p c h validate preflight j' x ws sc hfit r single =
        .ok (j'.invoke x ws) ∧
      (∀ out failure y next, j'.invoke x ws = .done out failure y next →
        (out = .success → SingleRun.physicalCarrier (.idle y next) r = .active j'.run.dir.flip) ∧
        (out ≠ .success → SingleRun.physicalCarrier (.idle y next) r = .poisoned))) := by
  let fields := fun s => Local.inPlace (carriers s)
  obtain ⟨h, preflight, hbuilds, hinv, -⟩ :=
    invokeViaKernel_core sem env p c dim grid hn hm raw j x owners scratch fields sc hlen hfit r single
  have hgate : plan_gate_passed (minReply sem (fun s => ((Acc.start (n := n)).firstError s).isNone) r) = .ok true := by
    rw [collectiveMin sem _ r _ (minReply_wire sem _ r)]; simp [Acc.start]
  have hip' : (job (j.withEntry (fun s => attach (p s) (c s))) (fun s => Local.inPlace (carriers s))).run.inPlace = true := ip
  refine ⟨h, preflight, fun s => ⟨(hbuilds s).1, (hbuilds s).2.1, active_layout_eq _ _⟩,
    hgate, fun st => rustCarrier_abs st r,
    fun l => by simp [SingleRun.physicalCarrier, hip'],
    fun o => by simp [SingleRun.physicalCarrier, hip'],
    fun hmode hknown hval => ?_⟩
  refine ⟨hinv (fun _ => sameKind) hmode hknown hval, fun out failure y next hdone => ?_⟩
  unfold Job.invoke at hdone
  by_cases h1 : (job (j.withEntry (fun s => attach (p s) (c s))) (fun s => Local.inPlace (carriers s))).static = false ∧
      (job (j.withEntry (fun s => attach (p s) (c s))) (fun s => Local.inPlace (carriers s))).descriptorAgreed = false
  · simp [h1] at hdone
  · by_cases h2 : ∀ q, (job (j.withEntry (fun s => attach (p s) (c s))) (fun s => Local.inPlace (carriers s))).pre x
        (fun s => (Local.inPlace (carriers s)).workspace (owners s) (scratch s)) q = none
    · simp only [h1, ite_false, h2, forall_const, ite_true] at hdone
      cases hipP : (job (j.withEntry (fun s => attach (p s) (c s))) (fun s => Local.inPlace (carriers s))).ipPanic with
      | some _ => rw [hipP] at hdone; cases hdone
      | none =>
        rw [hipP] at hdone
        cases hh : (job (j.withEntry (fun s => attach (p s) (c s))) (fun s => Local.inPlace (carriers s))).halt with
        | success =>
          rw [hh] at hdone
          simp only [Job.publish, Reply.done.injEq] at hdone
          obtain ⟨rfl, -, rfl, -⟩ := hdone
          exact ⟨fun _ => by simp [SingleRun.physicalCarrier, Completed, hip'], fun hne => absurd rfl hne⟩
        | failed codes w =>
          rw [hh] at hdone
          simp only [Job.publish, Reply.done.injEq] at hdone
          obtain ⟨rfl, -, rfl, -⟩ := hdone
          exact ⟨fun hs => by simp [Job.failedOutcome, hip'] at hs,
            fun _ => by simp [SingleRun.physicalCarrier, failedMember, hip']⟩
        | desync w =>
          rw [hh] at hdone
          simp only [Job.publish, Reply.done.injEq] at hdone
          obtain ⟨rfl, -, rfl, -⟩ := hdone
          exact ⟨fun hs => by simp [Job.failedOutcome, hip'] at hs,
            fun _ => by simp [SingleRun.physicalCarrier, failedMember, hip']⟩
        | overlapPanic o site w =>
          rw [hh] at hdone
          simp only [Job.publish, Reply.done.injEq] at hdone
          obtain ⟨rfl, -, rfl, -⟩ := hdone
          exact ⟨(fun hs => by cases hs),
            fun _ => by simp [SingleRun.physicalCarrier, failedMember, hip']⟩
    · simp [h1, h2] at hdone

omit [NeZero n] in
/-- Multi-step walk of `advance` moves from `l` gates remaining down to `0`. -/
lemma runner_advance_star (x : Fin n → Member α) (ws : Fin n → Ws) (j : Job n α) (l : Nat) :
    Relation.ReflTransGen (SingleRun.runner (n := n) (α := α)).next
      (.busy x ws j l) (.busy x ws j 0) := by
  induction l with
  | zero => exact Relation.ReflTransGen.refl
  | succ k ih => exact Relation.ReflTransGen.head RunMove.advance ih

/-- **`SingleRun.runner`** (`same_type.rs::MpiFftPlan::execute_in_place`): one kernel-driven
invocation (`plan_header_words`, `active_layout`, `run_action`, `plan_gate_passed`, `MpiSemantics`)
executes a valid multi-step path in `SingleRun.runner` (`reject`, `start` + `advance^*` + `finish`,
or `unwind`), preserving `runner_refines_carrier` and `inFlightCarrier` / `physicalCarrier`. -/
theorem runner_final (sem : MpiSemantics n) (env : CommitEnv n)
    (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation)
    (dim grid : Std.Usize) (hn : dim.val = N) (hm : grid.val = M)
    (raw : (s : Fin n) → EngineInput (c s).engine)
    (j : Job n α) (x : Fin n → Member α) (owners scratch : Fin n → Nat)
    (carriers : Fin n → InPlace) (sc : Std.Usize) (hlen : sc.val = j.transitions + 1)
    (hfit : 2 * sc.val ≤ Usize.max) (r : Fin n) (single : (c r).collection = false)
    (_ip : (c 0).inPlace = true) (sameKind : j.kind = .sameType) :
    ∃ h : HeaderInputs p c, ∃ preflight : Fin n → Option FftError,
    let calls := fun s => attach (p s) (c s)
    let validate := fun s => (calls s).validateErr
    let fields := fun s => Local.inPlace (carriers s)
    let j' := job (j.withEntry calls) fields
    let ws := fun s => (fields s).workspace (owners s) (scratch s)
    (∀ s, Header.build (calls s) (c s) dim grid (p s).length = .ok (h.output s) ∧
      plan_header_words (h.output s).operation dim grid (some (p s).length) = .ok (h.output s).plan ∧
      active_layout (carriers s).carrier.state (carriers s).carrier.count = .ok (match (carriers s).carrier.state with
        | .Valid index => if index.val < (carriers s).carrier.count.val then .Ok index
            else .Err (.InvalidActiveLayout index (carriers s).carrier.count)
        | .Poisoned => .Err .Poisoned)) ∧
    (∃ act, run_action sc (decide (j'.run.dir = .inverse)) (mkStep 0 (by omega)) = .ok (.Ok act)) ∧
    plan_gate_passed (minReply sem (fun s => ((Acc.start (n := n)).firstError s).isNone) r) = .ok true ∧
    -- Initial state predicate:
    ((∀ s, (x s).carrier = .active .forward ∧ (ws s).poisoned = false) →
      (SingleRun.runner (n := n) (α := α)).init (.idle x ws)) ∧
    -- Every invocation executes a valid `SingleRun.runner` trace from `.idle x ws`:
    (Obliged j' ws →
      (∀ s, (fields s).inPlaceFlag = ((calls s).run j.run.plan).inPlace) →
      (∀ s, ¬ (raw s).unknown) →
      (specDescriptor calls = .agreed → validate r = none) →
      ∃ reply,
        invokeViaKernel sem env p c h validate preflight j' x ws sc hfit r single = .ok reply ∧
        match reply with
        | .rejected _ => (SingleRun.runner (n := n) (α := α)).next (.idle x ws) (.idle x ws)
        | .unwound o => (SingleRun.runner (n := n) (α := α)).next (.idle x ws) (.unwound x j' o)
        | .done _ _ y next =>
          Relation.ReflTransGen (SingleRun.runner (n := n) (α := α)).next (.idle x ws) (.idle y next)) ∧
    (SingleRun.runner (n := n) (α := α)).Refines carrierSystem (fun st => inFlightCarrier st r) := by
  let fields := fun s => Local.inPlace (carriers s)
  obtain ⟨h, preflight, hbuilds, hinv, -⟩ :=
    invokeViaKernel_core sem env p c dim grid hn hm raw j x owners scratch fields sc hlen hfit r single
  have hact : ∃ act, run_action sc (decide ((job (j.withEntry (fun s => attach (p s) (c s))) fields).run.dir = .inverse))
      (mkStep 0 (by omega)) = .ok (.Ok act) := by
    cases (job (j.withEntry (fun s => attach (p s) (c s))) fields).run.dir with
    | forward =>
      obtain ⟨t, ht, _⟩ := run_action_move_fwd sc 0 (by omega) (by omega)
      exact ⟨.Move t false, ht⟩
    | inverse =>
      obtain ⟨s, hs, _⟩ := run_action_stage_inv sc 0 (by omega) (by omega)
      exact ⟨.Stage s, hs⟩
  have hgate : plan_gate_passed (minReply sem (fun s => ((Acc.start (n := n)).firstError s).isNone) r) = .ok true := by
    rw [collectiveMin sem _ r _ (minReply_wire sem _ r)]; simp [Acc.start]
  refine ⟨h, preflight, fun s => ⟨(hbuilds s).1, (hbuilds s).2.1, active_layout_eq _ _⟩,
    hact, hgate, fun hinit => ⟨x, _, rfl, hinit⟩, fun hob hmode hknown hval => ?_,
    runner_refines_carrier r⟩
  let calls := fun s => attach (p s) (c s)
  let j' := job (j.withEntry calls) fields
  let ws := fun s => (fields s).workspace (owners s) (scratch s)
  have heq := hinv (fun _ => sameKind) hmode hknown hval
  refine ⟨j'.invoke x ws, heq, ?_⟩
  cases hrep : j'.invoke x ws with
  | rejected errs => exact RunMove.reject hrep
  | unwound o => exact RunMove.unwind hob hrep
  | done out failure y next =>
    exact Relation.ReflTransGen.head (RunMove.start hob hrep)
      (Relation.ReflTransGen.tail (runner_advance_star x ws j' j'.route.length) (RunMove.finish hob hrep))

end PencilSpec.Impl.RunSingleProtocol
