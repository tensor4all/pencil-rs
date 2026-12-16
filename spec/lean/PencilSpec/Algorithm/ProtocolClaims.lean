import PencilSpec.Algorithm.ArrayOps
import PencilSpec.Algorithm.P2pOverlap.Progress
import PencilSpec.Algorithm.P2pOverlap.Mutations
import PencilSpec.Algorithm.CollectiveProtocol.Progress
import PencilSpec.Algorithm.CollectiveProtocol.Mutations

/-! Independently stated protocol obligations. The right sides must still
typecheck without extra hypotheses. -/
namespace PencilSpec.Algorithm.ProtocolClaims

open PencilSpec.Spec.Protocol

/-- This condition deliberately does not use `Enabled`, `Moves` or `Fair`.
An action may be delayed, but may not stay enabled forever without a move. -/
def weakFair {S : Type} (p : System S) (x : ℕ → S) : Prop :=
  ∀ i, (∀ j ≥ i, ∃ t, p.next (x j) t ∧ x j ≠ t) →
    ∃ k ≥ i, p.next (x k) (x (k+1)) ∧ x k ≠ x (k+1)

theorem fair_semantics {S : Type} (p : System S) (x : ℕ → S) :
    p.Fair x ↔ weakFair p x := p.fair_iff

theorem finite_stuttering (n : ℕ) :
    let once : System Bool := ⟨(· = false), fun a b => a = false ∧ b = true⟩
    let x := fun i => decide (n + 1 ≤ i)
    once.Trace x ∧ once.Fair x := finite_delay n

namespace P2P

open PencilSpec.Algorithm.P2pOverlap PencilSpec.Algorithm.P2pOverlap.Model
open PencilSpec.Spec.P2pTransposeContract

variable {n : ℕ} [NeZero n] (p : Plan n)

theorem initial (l : Witnesses.Layout) (mask : Fin 27) :
    (protocol (Witnesses.scenario l mask)).init .enter := Witnesses.scenario_initial l mask

theorem simulation : (protocol p).Refines (contract (input p)) (Refinement.view p) :=
  Refinement.refinement p

theorem trace {x : ℕ → Machine n} (h : (protocol p).Trace x) :
    (contract (input p)).Trace (Refinement.view p ∘ x) := Refinement.trace_refines p h

omit [NeZero n] in
theorem projection {s : Machine n} (h : (protocol p).Reachable s) :
    Observation.project p (Observation.snapshot p s) = Refinement.view p s := Observation.agrees p h

omit [NeZero n] in
theorem progress {s : Machine n} (h : (protocol p).Reachable s) (u : allDone s ≠ true) :
    ∃ t, (protocol p).next s t ∧ s ≠ t := Progress.deadlock_free p h u

omit [NeZero n] in
theorem liveness {x : ℕ → Machine n} (h : (protocol p).Trace x) (wf : weakFair (protocol p) x) :
    ∃ i, ∀ j ≥ i, allDone (x j) = true :=
  Progress.eventually_done p h ((fair_semantics _ _).mpr wf)

omit [NeZero n] in
theorem admission {m : Machine n} (h : (protocol p).Reachable m) (fail : passed p = false) :
    m = .enter ∨ m = .rejected := Safety.no_comm_on_failure p h fail

omit [NeZero n] in
theorem requests_in_order (r : Fin n) (q : Phase n) :
    let x := requests p r q
    x.completedRecv ⊆ x.postedRecv ∧ x.completedSend ⊆ x.postedSend ∧
    x.postedRecv ⊆ incoming p r ∧ x.postedSend ⊆ outgoing p r ∧
    (x.postedSend ≠ ∅ → x.postedRecv = incoming p r) ∧
    (q = .run ∨ callback q ≠ none → x.completedRecv = incoming p r) ∧
    (x.completedSend ≠ ∅ → callback q ≠ none) ∧
    (atBarrier q = true → x.completedSend = outgoing p r) := Safety.request_order p r q

omit [NeZero n] in
theorem before_wait (o : Callback) (left : Finset (Fin n)) :
    callback (.waitSend o left) = some o := Safety.callback_before_wait o left

omit [NeZero n] in
theorem outcomes_agree (m : Machine n) (h : allDone m = true) :
    (∀ r, (Observation.snapshot p m r).out = .ok) ∨ (∀ r, (Observation.snapshot p m r).out ≠ .ok) :=
  Observation.outcome_agreement p m h

omit [NeZero n] in
theorem failure_order (r : Fin n) :
    Safety.abortOutcome p r = PencilSpec.Spec.P2pTransposeContract.failure (input p) r :=
  Safety.preflight_precedence p r

omit [NeZero n] in
theorem status_order (f : Fin n → Callback) (s : State n)
    (seen : ∀ i, (s.rank i).result = some (f i)) (r : Fin n) :
    Safety.statusOutcome f r = result s r := Safety.callback_precedence f s seen r

theorem success : ∃ f, (protocol Witnesses.full).Reachable (.done f) ∧
    ∀ i, Safety.statusOutcome f i = .ok := Witnesses.p2p_ok

theorem panic : ∃ f, (protocol Witnesses.full).Reachable (.done f) ∧
    Safety.statusOutcome f 0 = .panic ∧ Safety.statusOutcome f 1 = .peerPanicked :=
  Witnesses.p2p_panic_precedence

theorem bad_traces (m : Mutations.Fault) :
    ∃ x y, Relation.ReflTransGen (Mutations.Edge m) (Observation.snapshot (Mutations.plan m) .enter) x ∧
      Mutations.Edge m x y ∧ ¬ (contract (input (Mutations.plan m))).Allowed
        (Observation.project (Mutations.plan m) x) (Observation.project (Mutations.plan m) y) := by
  cases m with
  | m5 => exact Mutations.m5
  | m6 => exact Mutations.m6
  | m7 => exact Mutations.m7
  | m7b => exact Mutations.m7b
  | m8 => exact Mutations.m8
  | m9 => exact Mutations.m9

end P2P

namespace Collective

open PencilSpec.Algorithm.CollectiveProtocol PencilSpec.Algorithm.CollectiveProtocol.Plan
open PencilSpec.Algorithm.CollectiveProtocol.Model PencilSpec.Algorithm.CollectiveProtocol.Observation
open PencilSpec.Spec.CollectiveOperationContract

variable {n : ℕ} [NeZero n] (p : Inputs n) {s : Stage n}

theorem initial : (protocol Witnesses.gatherInput).init (.check 0) ∧
    (protocol Witnesses.localInput).init (.check 0) ∧ (protocol Witnesses.crossInput).init (.check 0) ∧
    (protocol Witnesses.remapInput).init (.check 0) := Witnesses.four_initial

theorem simulation : (protocol p).Refines (contract n) (Refinement.view p) := Refinement.refinement p

theorem trace_refinement {x : ℕ → Stage n} (h : (protocol p).Trace x) :
    (contract n).Trace (Refinement.view p ∘ x) := Refinement.trace_refines p h

theorem projection : project p s (snapshot p s) = Refinement.view p s := agrees p s

theorem progress (h : (protocol p).Reachable s) (u : finished p s ≠ true) :
    ∃ t, (protocol p).next s t ∧ s ≠ t := Progress.deadlock_free p h u

theorem liveness {x : ℕ → Stage n} (h : (protocol p).Trace x) (wf : weakFair (protocol p) x) :
    ∃ i, ∀ j ≥ i, finished p (x j) = true :=
  Progress.eventually_finished p h ((fair_semantics _ _).mpr wf)

theorem shape (h : (protocol p).Reachable s) (r : Fin n) : observe p s r = observe p s 0 ∧
    ((snapshot p s).round = 1 → mixed p = true → (snapshot p s).pc ≤ 1) := Safety.shape_and_phase p h r

theorem all_waiting (h : (protocol p).Reachable s) :
    (∃ c, ∀ r, observe p s r = some c) ∨
    ((∀ r, observe p s r = none) ∧ ∀ t, (protocol p).next s t →
      (Action.join, t) ∉ successors p s) := Safety.all_waiting p h

theorem counts (h : (protocol p).Reachable s) (a b : Fin n) (c : Call)
    (obs : observe p s 0 = some c) (phase : c.phase = "indices" ∨ c.phase = "values") :
    let pair := transfer p (snapshot p s) c.phase a b
    pair.1 = pair.2 := Safety.alltoallv_count p h a b c obs phase

theorem rejection (h : (protocol p).Reachable s) (hf : finished p s = true) :
    (snapshot p s).rejected = true ↔ p.fault ≠ "none" := Safety.rejection_iff p h hf

theorem agreement (h : (protocol p).Reachable s)
    (done : ∀ i, (snapshot p s).outcome i ≠ .pending) (r : Fin n) :
    (snapshot p s).outcome r = (if (snapshot p s).rejected then
      if allocation p r then .allocErr else .err else .ok) ∧
    (mixed p = true → (snapshot p s).round = 1 → (snapshot p s).rejected = true) :=
  Safety.done_agreement p h done r

theorem no_payload (h : (protocol p).Reachable s)
    (bad : (snapshot p s).rejected = true ∨ p.fault ≠ "none" ∨
      ((snapshot p s).round = 1 ∧ mixed p = true)) : payload (snapshot p s) = false :=
  Safety.no_payload_on_failure p h bad

theorem exchange (h : (protocol p).Reachable s) (hf : finished p s = true)
    (ok : (snapshot p s).rejected = false) (first : (snapshot p s).round = 1) :
    (p.api 0 = .apply → (snapshot p s).packed = Finset.univ ∧
      ((snapshot p s).wrote = true ↔ p.batches > 0)) ∧
    (p.api 0 = .prepare → ∀ a b, incoming (snapshot p s) a b = requests b a) :=
  Safety.successful_exchange p h hf ok first

theorem gather (h : (protocol p).Reachable s) :
    let x := snapshot p s
    (x.seedSent = true → needSeed p = true ∧ x.duplicated = true) ∧
    x.payloads ⊆ Finset.univ.erase p.root ∧
    (x.duplicated = true → (∀ i, x.outcome i ≠ .pending) →
      x.payloads = Finset.univ.erase p.root ∧ x.seedSent = needSeed p ∧ x.cursor = n) ∧
    ((∀ i, x.outcome i ≠ .pending) → x.rejected = false → x.round = 1 → p.api 0 = .gather →
      x.duplicated = true ∧ (x.wrote = true ↔ p.nonempty.Nonempty)) := Safety.gather_safety p h

theorem success : ∃ s, (protocol Witnesses.gatherInput).Reachable s ∧
    finished Witnesses.gatherInput s = true ∧ ∀ i, (snapshot Witnesses.gatherInput s).outcome i = .ok :=
  Witnesses.gather_ok

theorem retry : (protocol Witnesses.crossInput).Reachable .rejected ∧
    Relation.ReflTransGen (protocol Witnesses.crossInput).next .rejected .summed ∧
    (snapshot Witnesses.crossInput .summed).round = 2 ∧ finished Witnesses.crossInput .summed = true ∧
    ∀ i, (snapshot Witnesses.crossInput .summed).outcome i = .ok := Witnesses.retry_success

theorem m1_flag :
    let x := Mutations.edit .m1 .join (snapshot Witnesses.crossInput .rejected)
    x.wrote = true ∧ x.writes = 0 := Mutations.m1_only_flag

theorem bad_traces (f : Mutations.Fault) :
    ∃ s t e, (protocol (Mutations.inputs f)).init (.check 0) ∧
      Relation.ReflTransGen (Mutations.sameEdge f) (.check 0) s ∧
      (e,t) ∈ successors (Mutations.inputs f) s ∧ ¬ (contract 3).Allowed
        (project (Mutations.inputs f) s (snapshot (Mutations.inputs f) s))
        (project (Mutations.inputs f) t (Mutations.edit f e (snapshot (Mutations.inputs f) t))) := by
  cases f with
  | m1 => exact Mutations.m1
  | m1b => exact Mutations.m1b
  | m2 => exact Mutations.m2
  | m3 => exact Mutations.m3
  | m4 => exact Mutations.m4

end Collective

namespace ManyGuard
open PencilSpec.Spec.ArrayOps PencilSpec.Algorithm.ArrayOps

variable {N M k : ℕ} {α : Type} (R : ManyRegistry N M k)

theorem construction (r : RegistryInput N M k) (active cap len required : ℕ)
    (ok : validateRegistryRust r active cap len = .ok required) :
    active < k ∧ required ≤ cap ∧ len = required ∧
    len = Finset.univ.sup (fun i => r.localLen i * r.extra.prod) ∧
    ∀ i, r.localLen i * r.extra.prod ≤ len :=
  validateRegistryRust_exact_len r active cap len required ok

theorem rejected_storage (r : RegistryInput N M k) (active cap : ℕ) (xs : List α)
    {e} (err : validateRegistryRust r active cap xs.length = .error e) :
    fromVecPreserving r active cap xs = (.error e, xs) := fromVecPreserving_error r active cap xs err

theorem guard_state {s : Concrete R α} (h : (rustMany R).Reachable s)
    (active : s.activeGuard.isSome = true) : s.raw = .poisoned := by
  obtain ⟨⟨i, b⟩, eq⟩ := Option.isSome_iff_exists.mp active
  exact (rustMany_invariant R h i b eq).1

theorem simulation : (rustMany R (α := α)).Refines (manySystem R) (absManyState R) :=
  rustMany_refines_spec R

theorem labelled {s t : Concrete R α} {op out} (reach : (rustMany R).Reachable s)
    (step : RustManyStep R (.call (op, out)) s t) :
    ManyStep R op out (absManyState R s) (absManyState R t) := rustMany_labelled R reach step

theorem complete {raw : RustLayoutState k} {i : Fin k} {before after : Buffer R α}
    {values : Fin (R.activeLen i) → α}
    (step : RustManyStep R (.call (.write .overwriteWith i values, .ok))
      ⟨raw, none, before⟩ ⟨.valid i, none, after⟩) : takeActive R i after = values :=
  complete_overwrite R step

theorem stage_failure {s t : Concrete R α} {i} (reach : (rustMany R).Reachable s)
    (step : RustManyStep R (.activateOnStageError i) s t) :
    ManyStep R (.write .overwriteWith i (takeActive R i t.buf)) .ok
      (absManyState R s) (absManyState R t) := rustMany_labelled R reach step

theorem internal_write {s t : Concrete R α} (reach : (rustMany R).Reachable s)
    (step : RustManyStep R .internal s t) : absManyState R s = absManyState R t :=
  rustMany_labelled R reach step

theorem invalid_commit_and_recovery (i : Fin k) (b : Buffer R α) :
    let start : Concrete R α := ⟨.valid i, none, b⟩
    let guard : Concrete R α := ⟨.poisoned, some (i, b), b⟩
    let failed : Concrete R α := ⟨.poisoned, none, b⟩
    (rustMany R).init start ∧ (rustMany R).next start guard ∧
      RustManyStep R (.call (.abortOrUnwindInPlaceWrite, .errorOrUnwind)) guard failed ∧
      (rustMany R).next failed start := guard_witness R i b

theorem bad_tail {i : Fin k} (j : Fin R.storageLen) (tail : R.activeLen i ≤ j.val) :
    let before := fun _ : Fin R.storageLen => 0
    let after := Function.update before j 1
    ¬ ManyStep R (.write .commitInPlaceWrite i (takeActive R i after)) .ok
      (.writing i, before) (.valid i, after) := unrestricted_storage_breaks_tail R j tail

theorem stage_error_preserves_layout_only :
    let b := fun _ : Fin tailRegistry.storageLen => 0
    let s : Concrete tailRegistry ℕ := ⟨.valid 0, none, b⟩
    let t : Concrete tailRegistry ℕ := ⟨.valid 1, none, b⟩
    RustManyStep tailRegistry (.activateOnStageError 1) s t ∧
    ¬ RustManyStep tailRegistry (.call (.write .overwriteWith 1 (fun _ => 1), .ok)) s t :=
  stage_error_not_complete

theorem concrete_bad_tail :
    ∃ j : Fin tailRegistry.storageLen,
      let b := fun _ : Fin tailRegistry.storageLen => 0
      let changed := Function.update b j 1
      (rustMany tailRegistry).Reachable ⟨.poisoned, some (0, b), b⟩ ∧
      ¬ RustManyStep tailRegistry .internal ⟨.poisoned, some (0, b), b⟩
        ⟨.poisoned, some (0, b), changed⟩ ∧
      ¬ ManyStep tailRegistry (.write .commitInPlaceWrite 0 (takeActive tailRegistry 0 changed)) .ok
        (.writing 0, b) (.valid 0, changed) := reachable_bad_tail

end ManyGuard
end PencilSpec.Algorithm.ProtocolClaims
