import PencilSpec.Spec.Fft.TransformLaws.Parseval
import PencilSpec.Spec.Fft.TransformLaws.Convolution
import PencilSpec.Algorithm.Array.ArrayOps.Pointwise
import PencilSpec.Algorithm.Array.ArrayOps.GridAndGuards
import PencilSpec.Algorithm.Array.ArrayOps.Norms
import PencilSpec.Algorithm.Array.P2pOverlap.Progress
import PencilSpec.Algorithm.Array.P2pOverlap.Mutations
import PencilSpec.Algorithm.Array.CollectiveProtocol.Progress
import PencilSpec.Algorithm.Array.CollectiveProtocol.Mutations
import PencilSpec.Algorithm.Io.IoSession.Mutations
import PencilSpec.Algorithm.Fft.DistributedFftRoute.StorageRoute
import PencilSpec.Algorithm.Fft.FftCollectionProtocol.Mutations
import PencilSpec.Algorithm.Fft.FftCollectionProtocol.Values
import PencilSpec.Algorithm.Fft.FftCollectionProtocol.RunOptions
import PencilSpec.Algorithm.Fft.PlanBuild
import PencilSpec.Algorithm.Array.Reductions
import PencilSpec.Algorithm.Array.MapReduce
import PencilSpec.Algorithm.Array.TransposeExecution
import PencilSpec.Algorithm.Array.SpatialRemap.Agreement
import PencilSpec.Algorithm.Array.LocalAccess
import PencilSpec.Algorithm.Array.Construction
import PencilSpec.Algorithm.Array.ArrayOps.PointwiseFixed
import PencilSpec.Algorithm.Io.AgreementEntry
import PencilSpec.Algorithm.Io.Collections
import PencilSpec.Algorithm.Io.HeaderDecisions
import PencilSpec.Algorithm.Io.IoSession.ScanContracts
import PencilSpec.Algorithm.Io.NamedCollections
import PencilSpec.Algorithm.Io.SerialPersistence

/-! Independently stated protocol obligations. -/
namespace PencilSpec.Algorithm.ProtocolClaims

open PencilSpec.Spec.Protocol

/-- This condition deliberately does not use `Enabled`, `Moves` or `Fair`. An action may be
delayed, but may not stay enabled forever without a move. -/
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

open PencilSpec.Algorithm.Array.P2pOverlap PencilSpec.Algorithm.Array.P2pOverlap.Model
open PencilSpec.Spec.Array.P2pTransposeContract

variable {k m : ℕ} [NeZero k] (p : Plan k m)

theorem initial (l : Witnesses.Layout) (mask : Fin 27) (sendReady : SendReady 3 3) :
    (protocol (Witnesses.scenario l mask) sendReady).init .enter :=
  Witnesses.scenario_initial l mask sendReady

/-- Safety holds for every buffering predicate, eager completion included. -/
theorem simulation (sendReady : SendReady k m) :
    (protocol p sendReady).Refines (contract (input p)) (Refinement.view p) :=
  Refinement.refinement p sendReady

theorem trace (sendReady : SendReady k m) {x : ℕ → Machine k m}
    (h : (protocol p sendReady).Trace x) :
    (contract (input p)).Trace (Refinement.view p ∘ x) := Refinement.trace_refines p sendReady h

omit [NeZero k] in
theorem projection (sendReady : SendReady k m) {s : Machine k m}
    (h : (protocol p sendReady).Reachable s) :
    Observation.project p (Observation.snapshot p s) = Refinement.view p s :=
  Observation.agrees p sendReady h

omit [NeZero k] in
theorem progress {s : Machine k m} (h : (protocol p (rendezvous p)).Reachable s)
    (u : allDone s ≠ true) : ∃ t, (protocol p (rendezvous p)).next s t ∧ s ≠ t :=
  Progress.deadlock_free p h u

omit [NeZero k] in
theorem liveness {x : ℕ → Machine k m} (h : (protocol p (rendezvous p)).Trace x)
    (wf : weakFair (protocol p (rendezvous p)) x) : ∃ i, ∀ j ≥ i, allDone (x j) = true :=
  Progress.eventually_done p h ((fair_semantics _ _).mpr wf)

omit [NeZero k] in
/-- Sends that complete before their receives never leave a state without a move that rendezvous
allows. -/
theorem eager_progress (sendReady : SendReady k m) {s : Machine k m}
    (h : (protocol p sendReady).Reachable s) (u : allDone s ≠ true) :
    ∃ t, (protocol p (rendezvous p)).next s t ∧ s ≠ t :=
  Progress.eager_progress p sendReady h u

omit [NeZero k] in
theorem eager_liveness {sendReady : SendReady k m} (legal : Legal p sendReady)
    {x : ℕ → Machine k m} (h : (protocol p sendReady).Trace x)
    (wf : weakFair (protocol p sendReady) x) : ∃ i, ∀ j ≥ i, allDone (x j) = true :=
  System.eventually_done _ (Progress.terminatesWith p legal) h ((fair_semantics _ _).mpr wf)

omit [NeZero k] in
theorem admission (sendReady : SendReady k m) {s : Machine k m}
    (h : (protocol p sendReady).Reachable s) (fail : passed p = false) :
    s = .enter ∨ s = .rejected := Safety.no_comm_on_failure p sendReady h fail

omit [NeZero k] in
theorem requests_in_order (r : Fin k) (q : Phase m) :
    let x := requests p r q
    x.completedRecv ⊆ x.postedRecv ∧ x.completedSend ⊆ x.postedSend ∧
    x.postedRecv ⊆ incoming p r ∧ x.postedSend ⊆ outgoing p r ∧
    (x.postedSend ≠ ∅ → x.postedRecv = incoming p r) ∧
    (q = .run ∨ callback q ≠ none → x.completedRecv = incoming p r) ∧
    (x.completedSend ≠ ∅ → callback q ≠ none) ∧
    (atBarrier q = true → x.completedSend = outgoing p r) := Safety.request_order p r q

omit [NeZero k] in
theorem before_wait (o : Callback) (left : Finset (Fin m)) :
    callback (.waitSend o left) = some o := Safety.callback_before_wait o left

omit [NeZero k] in
theorem outcomes_agree (s : Machine k m) (h : allDone s = true) :
    (∀ r, (Observation.snapshot p s r).out = .ok) ∨ (∀ r, (Observation.snapshot p s r).out ≠ .ok) :=
  Observation.outcome_agreement p s h

omit [NeZero k] in
theorem failure_order (r : Fin k) :
    Safety.abortOutcome p r = PencilSpec.Spec.Array.P2pTransposeContract.failure (input p) r :=
  Safety.preflight_precedence p r

omit [NeZero k] in
theorem status_order (f : Fin k → Callback) (s : State k)
    (seen : ∀ i, (s.rank i).result = some (f i)) (r : Fin k) :
    Safety.statusOutcome f r = result s r := Safety.callback_precedence f s seen r

theorem success : ∃ f, (protocol Witnesses.full (rendezvous Witnesses.full)).Reachable (.done f) ∧
    ∀ i, Safety.statusOutcome f i = .ok := Witnesses.p2p_ok

theorem panic : ∃ f, (protocol Witnesses.full (rendezvous Witnesses.full)).Reachable (.done f) ∧
    Safety.statusOutcome f 0 = .panic ∧ Safety.statusOutcome f 1 = .peerPanicked :=
  Witnesses.p2p_panic_precedence

theorem eager_send :
    let a : Ranks 2 2 := fun r => if r = 0 then .waitSend .ok {1} else .waitRecv {0}
    (protocol Witnesses.pair (rendezvous Witnesses.pair)).Reachable (.active a) ∧
      choices Witnesses.pair (rendezvous Witnesses.pair) a 0 (a 0) = [] ∧
      (protocol Witnesses.pair fun _ _ _ => true).Reachable
        (.active fun r => if r = 0 then .barrier .ok else .waitRecv {0}) :=
  Witnesses.eager_send

theorem split_fibres :
    (protocol Witnesses.split (rendezvous Witnesses.split)).Reachable (.done fun _ => .ok) :=
  Witnesses.split_ok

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

open PencilSpec.Algorithm.Array.CollectiveProtocol PencilSpec.Algorithm.Array.CollectiveProtocol.Plan
open PencilSpec.Algorithm.Array.CollectiveProtocol.Model PencilSpec.Algorithm.Array.CollectiveProtocol.Observation
open PencilSpec.Spec.Array.CollectiveOperationContract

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
open PencilSpec.Spec.Array.ArrayOps PencilSpec.Algorithm.Array.ArrayOps.Pointwise
  PencilSpec.Algorithm.Array.ArrayOps.GridAndGuards PencilSpec.Algorithm.Array.ArrayOps.Norms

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
namespace IoSession
open PencilSpec.Spec.Io.IoSession PencilSpec.Algorithm.Io.IoSession
open PencilSpec.Algorithm.Io.IoSession.Protocol PencilSpec.Algorithm.Io.IoSession.Hdf5TreeWalk

variable {n : ℕ} [NeZero n]

omit [NeZero n] in
theorem mpi_open (counter : ℕ) (opts : Options) (m : OpenMode) (f : Native n)
    {c : NamedScan.Container} (idx : Option (Index c)) :
    match openResult .mpi counter opts m (mpiSetup m idx).1 (mpiNativeOpen f (mpiSetup m idx).2) with
    | .ok s => s.options = opts ∧ 0 < s.identity ∧
        ∃ m store, s.phase = .open_ m store ∧ MpiOpen PublicMpiMaxRecords m store
    | _ => True := by
  have h := mpiSession_open_outcome_spec counter opts m f idx
  dsimp only at h
  generalize openResult _ _ _ _ _ _ = o at h ⊢
  cases o <;> trivial

theorem hdf5_open (counter : ℕ) (opts : Options) (m : OpenMode) (f : Native n) (snap : Snapshot n) :
    match openResult .hdf5 counter opts m (hdf5Setup m snap).1
      (hdf5NativeOpen f (!opts.hints.isEmpty) (hdf5Setup m snap).2) with
    | .ok s => s.options = opts ∧ 0 < s.identity ∧ ∃ m store, s.phase = .open_ m store ∧
        Hdf5Open PublicHdf5PathLimits PublicHdf5TreeLimits m store
    | _ => True := by
  have h := hdf5Session_open_outcome_spec counter opts m f snap
  dsimp only at h
  generalize openResult _ _ _ _ _ _ = o at h ⊢
  cases o <;> trivial

theorem mpi_simulation : (mpiProtocol n).Refines (mpiSystem PublicMpiMaxRecords) view :=
  mpiSession_refines_spec

theorem hdf5_simulation (opts : Options) :
    (hdf5Protocol n opts).Refines (hdf5System PublicHdf5PathLimits PublicHdf5TreeLimits opts) view :=
  hdf5Session_refines_spec opts

theorem mpi_labelled {s e} (call : Invoke (MpiCall n) s e) (errors : Fin n → Option ℕ) :
    ((∀ r, rankResults e.result errors r = .ok) ∨ (∀ r, rankResults e.result errors r ≠ .ok)) ∧
      MpiSessionStep PublicMpiMaxRecords e.op e.out s e.phase :=
  let h := mpiSession_perRank_labelled_refines call errors; ⟨h.2.1, h.2.2⟩

theorem hdf5_labelled (opts : Options) {s e} (call : Invoke (Hdf5Call n opts) s e)
    (errors : Fin n → Option ℕ) :
    ((∀ r, rankResults e.result errors r = .ok) ∨ (∀ r, rankResults e.result errors r ≠ .ok)) ∧
      Hdf5SessionStep PublicHdf5PathLimits PublicHdf5TreeLimits opts e.op e.out s e.phase :=
  let h := hdf5Session_perRank_labelled_refines opts call errors; ⟨h.2.1, h.2.2⟩

theorem mpi_nonOpen (s : MpiNamedStore) (op : MpiOp) :
    entry .mpi true (.closed s) = (some .closed, .closed s) ∧
    entry .mpi true (.poisoned s) = (some .poisoned, .poisoned s) ∧
    (¬ ∃ out t, MpiSessionStep PublicMpiMaxRecords (.data op) out (.closed s) t) ∧
    (¬ ∃ out t, MpiSessionStep PublicMpiMaxRecords (.data op) out (.poisoned s) t) ∧
    ∀ e, Invoke (MpiCall n) (.closed s) e ∨ Invoke (MpiCall n) (.poisoned s) e →
      e.op = .close ∨ e.op = .drop :=
  let ⟨a, b, c, d⟩ := mpiSession_nonOpen_entry_rejected s op
  ⟨a, b, c, d, fun _ h => nonOpen_invocations h⟩

theorem hdf5_nonOpen (opts : Options) (s : Hdf5Store) (op : Hdf5Op) :
    entry .hdf5 true (.closed s) = (some .closedOrPoisoned, .closed s) ∧
    entry .hdf5 true (.poisoned s) = (some .closedOrPoisoned, .poisoned s) ∧
    (¬ ∃ out t, Hdf5SessionStep PublicHdf5PathLimits PublicHdf5TreeLimits opts (.data op) out (.closed s) t) ∧
    (¬ ∃ out t, Hdf5SessionStep PublicHdf5PathLimits PublicHdf5TreeLimits opts (.data op) out (.poisoned s) t) ∧
    ∀ e, Invoke (Hdf5Call n opts) (.closed s) e ∨ Invoke (Hdf5Call n opts) (.poisoned s) e →
      e.op = .close ∨ e.op = .drop :=
  let ⟨a, b, c, d⟩ := hdf5Session_nonOpen_entry_rejected opts s op
  ⟨a, b, c, d, fun _ h => nonOpen_invocations h⟩

theorem open_fail_stop (f : Native n) (hints : Bool) (setup : Result Unit) :
    ((f.installFailed = true ∨ f.restoreFailed = true ∨ ∃ r, f.duplicate r = .wrapperAbort) →
      duplicateComm f = .aborted) ∧
    (f.info = .wrapperAbort ∨ (f.info = .opened ∧ duplicateComm f = .aborted) →
      mpiNativeOpen f setup = .aborted) ∧
    (f.info = .opened → duplicateComm f = .ok () → (∀ r, f.file r = .failed) →
      mpiNativeOpen f setup = if f.commFreeFailed || f.infoDropFailed then .aborted else .err) ∧
    (duplicateComm f = .aborted ∨
      (duplicateComm f = .ok () ∧ f.faplOk = true ∧ hints = true ∧ f.info = .wrapperAbort) →
      hdf5NativeOpen f hints setup = .aborted) ∧
    (duplicateComm f = .ok () → f.faplOk = false →
      hdf5NativeOpen f hints setup = if f.commFreeFailed then .aborted else .err) :=
  ⟨duplicateComm_fail_stop f, mpiNativeOpen_fail_stop f setup, mpiNativeOpen_file_error f setup,
    hdf5NativeOpen_fail_stop f hints setup, hdf5NativeOpen_fapl_error f hints setup⟩

theorem error_priority (f : Finish) (returns : f.typeFreeFailed = false) (m : OpenMode)
    (s : MpiNamedStore) (key : String) (before value : ℕ) (finalFailed : Bool) :
    (f.primaryFailed = true → f.result = .error .primary) ∧
    (f.primaryFailed = false → f.resetFailed = true →
      f.result = .error (if f.markerAttempted then .commitUncertain else .cleanup)) ∧
    (readExit m s key before value true true false finalFailed).result = .error .primary ∧
    (readExit m s key before value true true false finalFailed).phase = .poisoned s :=
  ⟨(finish_result_priority f returns).1, (finish_result_priority f returns).2,
    read_result_priority m s key before value finalFailed⟩

theorem mpi_write_poison (m : OpenMode) (s : MpiNamedStore) (key : String) (r : Rec) (f : Finish)
    (image : WriteImage) (returns : f.typeFreeFailed = false) :
    (∃ t, (writeExit m s key r f image).phase = .poisoned t) ↔
      f.resetFailed = true ∨ (f.mutated = true ∧ (f.primaryFailed = true ∨ f.resetFailed = true)) :=
  Protocol.mpi_write_poison m s key r f image returns

theorem aborted_terminal {D A S : Type} [Schedule D A] (init : OpenMode → S → Prop)
    (calls : Calls D A S) (t : Machine D A S) : ¬ (protocol init calls).next (.idle .aborted) t :=
  Protocol.aborted_terminal t

theorem poisoned_never_reopens {D A S : Type} [Schedule D A] {init : OpenMode → S → Prop}
    {calls : Calls D A S} {effect : Effect D A S} (sound : Sound calls effect) {x y}
    (reach : (protocol init calls).Reachable x) (step : (protocol init calls).Allowed x y)
    {s m t} (poison : view x = .poisoned s) (opened : view y = .open_ m t) : False :=
  Protocol.poisoned_never_reopens sound reach step poison opened

theorem mpi_monotone {x y} (reach : (mpiProtocol n).Reachable x)
    (path : Relation.ReflTransGen (mpiProtocol n).next x y) {a b}
    (hx : contents (view x) = some a) (hy : contents (view y) = some b) :
    a.committed <+: b.committed := mpi_committed_monotone reach path hx hy

theorem hdf5_monotone {opts x y} (reach : (hdf5Protocol n opts).Reachable x)
    (path : Relation.ReflTransGen (hdf5Protocol n opts).next x y) {a b}
    (hx : contents (view x) = some a) (hy : contents (view y) = some b) :
    a.root = b.root ∧ a.links <+: b.links := hdf5_committed_monotone reach path hx hy

/-- Fairness only for the invocation in progress. -/
theorem active_returns {D A S : Type} [Schedule D A] {init : OpenMode → S → Prop}
    {calls : Calls D A S} {x : ℕ → Machine D A S} (trace : (protocol init calls).Trace x)
    (fair : weakFair (protocol init calls) x) (i : ℕ) {p e rest} (atCall : x i = .busy p e rest) :
    ∃ j ≥ i, x j = .idle e.phase :=
  active_eventually_returns trace ((fair_semantics _ _).mpr fair) i atCall

theorem tree_catalog {tree : Input n} (dir : Directory (project tree)) {ds}
    (ok : inspectTree PublicHdf5TreeLimits tree = .ok ds) :
    InspectTree PublicHdf5PathLimits PublicHdf5TreeLimits (project tree) ∧
      Hdf5Catalog (project tree) ds := inspectTree_refines_spec dir ok

theorem witnesses (m : OpenMode) (s : MpiNamedStore) (op : MpiOp) (key : String) (r : Rec) (b : ℕ) :
    MpiCall n m s ⟨.data op, .data .preflightErr, .error .cleanup, .open_ m s⟩ ∧
    (writeExit m s key r ⟨false, true, false, true, true⟩ .committed).phase =
      .poisoned (appendRecord s key r) ∧
    MpiCall n m Mutations.readable
      ⟨.data (.read "b" b), .data (.normalReadErr b), .error .notFound, .open_ m Mutations.readable⟩ :=
  ⟨Mutations.scan_reset_retries m s op, (Mutations.finish_reset_poisons m s key r).1,
    Mutations.read_not_found_retries m b⟩

theorem mutations (opts : Options) :
    ¬ MpiSessionStep PublicMpiMaxRecords
      (Mutations.readExitNoPoison .read Mutations.readable "a" 0 7 false true false false).op
      (Mutations.readExitNoPoison .read Mutations.readable "a" 0 7 false true false false).out
      (.open_ .read Mutations.readable)
      (Mutations.readExitNoPoison .read Mutations.readable "a" 0 7 false true false false).phase ∧
    ¬ Hdf5SessionStep PublicHdf5PathLimits PublicHdf5TreeLimits opts Mutations.flushCleared.op
      Mutations.flushCleared.out (.open_ .create Mutations.emptyTree) Mutations.flushCleared.phase ∧
    (¬ ∃ out, MpiSessionStep PublicMpiMaxRecords .drop out (.open_ .read Mutations.readable)
      (.closed Mutations.readable)) ∧
    inspectTree PublicHdf5TreeLimits Mutations.aliased = .err ∧
    Mutations.inspectNoSeen PublicHdf5TreeLimits Mutations.aliased = .ok [] ∧
    ¬ InspectTree PublicHdf5PathLimits PublicHdf5TreeLimits (project Mutations.aliased) ∧
    NamedScan.scanRoot Mutations.shortTail 1 = .error .recordLimit ∧
    Mutations.scanTailFirst Mutations.shortTail 1 32 [] = .ok ([⟨Mutations.oneField, 129⟩], 145) :=
  ⟨(Mutations.m_mpi_read_cleanup_no_poison (n := 1)).2.2.2.2,
    (Mutations.m_hdf5_clear_poison_on_flush_err (n := 1) opts).2.2.2,
    (Mutations.m_drop_implicit_close _ _ Mutations.readable_initial.1).2.2,
    Mutations.m_tree_walk_no_seen.1, Mutations.m_tree_walk_no_seen.2.1, Mutations.m_tree_walk_no_seen.2.2,
    Mutations.m_scan_tail_before_limit.1, Mutations.m_scan_tail_before_limit.2.1⟩

end IoSession
namespace FftLaws
open Finset PencilSpec.Spec.Fft.Dft PencilSpec.Spec.Fft.FftApi PencilSpec.Spec.Fft.DistributedFft
open PencilSpec.Spec.Fft.TransformLaws.Inversion PencilSpec.Spec.Fft.TransformLaws.Parseval
  PencilSpec.Spec.Fft.TransformLaws.Convolution
open PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteExecution

variable {N : ℕ}

theorem globalTransform_linear (p : Plan N) (d : ApiDir) (a b : ℝ) (x y : Field N) :
    globalTransform p d (fun g => a * x g + b * y g) =
      fun g => a * globalTransform p d x g + b * globalTransform p d y g :=
  PencilSpec.Spec.Fft.TransformLaws.Inversion.globalTransform_linear
    p d a b x y

theorem globalTransform_linear_complex (p : Plan N) (d : ApiDir) (h : p.transform.realAxis = none)
    (a b : ℂ) (x y : Field N) :
    globalTransform p d (fun g => a * x g + b * y g) =
      fun g => a * globalTransform p d x g + b * globalTransform p d y g :=
  PencilSpec.Spec.Fft.TransformLaws.Inversion.globalTransform_linear_complex
    p d h a b x y

theorem globalTransform_round_trip (p : Plan N) (hp : ValidTransform p) (d : ApiDir) (x : Field N)
    (hx : Recoverable p d x) (g : Coord N) (hg : ∀ a, g a < p.endpoint d a) :
    globalTransform p d.flip (globalTransform p d x) g = roundTripScale p * x g :=
  PencilSpec.Spec.Fft.TransformLaws.Inversion.globalTransform_round_trip
    p hp d x hx g hg

theorem recoverable_globalTransform (p : Plan N) (hp : ValidTransform p) (d : ApiDir)
    (x : Field N) : Recoverable p d.flip (globalTransform p d x) :=
  PencilSpec.Spec.Fft.TransformLaws.Inversion.recoverable_globalTransform
    p hp d x

theorem globalTransform_congr (p : Plan N) (hp : ValidTransform p) (d : ApiDir) (x y : Field N)
    (h : ∀ g, (∀ a, g a < p.endpoint d a) → x g = y g) (g : Coord N)
    (hg : ∀ a, g a < p.endpoint d.flip a) : globalTransform p d x g = globalTransform p d y g :=
  PencilSpec.Spec.Fft.TransformLaws.Inversion.globalTransform_congr
    p hp d x y h g hg

theorem recoverable_congr (p : Plan N) (hp : ValidTransform p) (d : ApiDir)
    (x y : Field N) (h : ∀ g, (∀ a, g a < p.endpoint d a) → x g = y g) :
    Recoverable p d x ↔ Recoverable p d y :=
  PencilSpec.Spec.Fft.TransformLaws.Inversion.recoverable_congr
    p hp d x y h

theorem circConv_congr (s : Coord N) (l : List (Fin N)) (x x' y y' : Field N)
    (g : Coord N)
    (hx : ∀ g', (∀ a ∈ l, g' a < s a) → (∀ a ∉ l, g' a = g a) → x g' = x' g')
    (hy : ∀ g', (∀ a ∈ l, g' a < s a) → (∀ a ∉ l, g' a = g a) → y g' = y' g') :
    circConv s l x y g = circConv s l x' y' g :=
  PencilSpec.Spec.Fft.TransformLaws.Convolution.circConv_congr
    s l x x' y y' g hx hy

theorem c2c_parseval (p : Plan N) (d : ApiDir) (norm : FftNorm) (ht : p.transform = .c2c norm)
    (x : Field N) : ∑ g ∈ box p.full, ‖globalTransform p d x g‖ ^ 2 =
      p.scale d ^ 2 * ((p.axes.map p.factor).prod : ℕ) * ∑ g ∈ box p.full, ‖x g‖ ^ 2 :=
  PencilSpec.Spec.Fft.TransformLaws.Parseval.c2c_parseval
    p d norm ht x

theorem dht_parseval (p : Plan N) (d : ApiDir) (norm : R2rNorm) (ht : p.transform = .dht norm)
    (x : Field N) : ∑ g ∈ box p.full, ‖globalTransform p d x g‖ ^ 2 =
      p.scale d ^ 2 * ((p.axes.map p.factor).prod : ℕ) * ∑ g ∈ box p.full, ‖x g‖ ^ 2 :=
  PencilSpec.Spec.Fft.TransformLaws.Parseval.dht_parseval
    p d norm ht x

theorem r2r_parseval (p : Plan N) (hp : ValidTransform p) (d : ApiDir) (kind : Fin N → R2rKind)
    (norm : R2rNorm) (ht : p.transform = .r2r kind norm) (x : Field N) :
    let k := fun a => effectiveKind d (kind a)
    ∑ g ∈ box p.full, (p.axes.map fun a => r2rInWeight (k a).backwardKind (p.full a) (g a)).prod *
        ‖globalTransform p d x g‖ ^ 2 =
      p.scale d ^ 2 * ((p.axes.map p.factor).prod : ℕ) *
        ∑ g ∈ box p.full, (p.axes.map fun a => r2rInWeight (k a) (p.full a) (g a)).prod *
          ‖x g‖ ^ 2 :=
  PencilSpec.Spec.Fft.TransformLaws.Parseval.r2r_parseval
    p hp d kind norm ht x

theorem r2c_parseval (p : Plan N) (hp : ValidTransform p) (d : ApiDir) (a : Fin N)
    (hr : p.transform.realAxis = some a) (hd : p.transform.direction d = .forward)
    (x : Field N) (hx : Recoverable p d x) :
    ∑ g ∈ box (p.endpoint d.flip), halfWeight (p.full a) (g a) * ‖globalTransform p d x g‖ ^ 2 =
      p.scale d ^ 2 * ((p.axes.map p.full).prod : ℕ) * ∑ g ∈ box p.full, ‖x g‖ ^ 2 :=
  PencilSpec.Spec.Fft.TransformLaws.Parseval.r2c_parseval
    p hp d a hr hd x hx

theorem c2r_parseval (p : Plan N) (hp : ValidTransform p) (d : ApiDir) (a : Fin N)
    (hr : p.transform.realAxis = some a) (hd : p.transform.direction d = .backward)
    (x : Field N) (hx : Recoverable p d x) :
    ∑ g ∈ box p.full, ‖globalTransform p d x g‖ ^ 2 =
      p.scale d ^ 2 * ((p.axes.map p.full).prod : ℕ) *
        ∑ g ∈ box (p.endpoint d), halfWeight (p.full a) (g a) * ‖x g‖ ^ 2 :=
  PencilSpec.Spec.Fft.TransformLaws.Parseval.c2r_parseval
    p hp d a hr hd x hx

theorem c2c_convolution (p : Plan N) (d : ApiDir) (norm : FftNorm) (ht : p.transform = .c2c norm)
    (x y : Field N) (g : Coord N) :
    p.scale d * globalTransform p d (circConv p.full p.axes x y) g =
      globalTransform p d x g * globalTransform p d y g :=
  PencilSpec.Spec.Fft.TransformLaws.Convolution.c2c_convolution
    p d norm ht x y g

theorem r2c_convolution (p : Plan N) (hp : ValidTransform p) (d : ApiDir) (a : Fin N)
    (hr : p.transform.realAxis = some a) (hd : p.transform.direction d = .forward)
    (x y : Field N) (hx : Recoverable p d x) (hy : Recoverable p d y) (g : Coord N)
    (hg : ∀ i, g i < p.endpoint d.flip i) :
    p.scale d * globalTransform p d (circConv p.full p.axes x y) g =
      globalTransform p d x g * globalTransform p d y g :=
  PencilSpec.Spec.Fft.TransformLaws.Convolution.r2c_convolution
    p hp d a hr hd x y hx hy g hg

theorem c2c_convolution_by_spectrum (p : Plan N) (hp : ValidTransform p) (d : ApiDir)
    (norm : FftNorm) (ht : p.transform = .c2c norm) (x y : Field N) (g : Coord N)
    (hg : ∀ a, g a < p.full a) :
    globalTransform p d.flip (fun k => globalTransform p d x k * globalTransform p d y k) g =
      p.scale d * circConv p.full p.axes x y g :=
  PencilSpec.Spec.Fft.TransformLaws.Convolution.c2c_convolution_by_spectrum
    p hp d norm ht x y g hg

theorem r2c_convolution_by_spectrum (p : Plan N) (hp : ValidTransform p) (d : ApiDir) (a : Fin N)
    (hr : p.transform.realAxis = some a) (hd : p.transform.direction d = .forward)
    (x y : Field N) (hx : Recoverable p d x) (hy : Recoverable p d y) (g : Coord N)
    (hg : ∀ a, g a < p.full a) :
    globalTransform p d.flip (fun k => globalTransform p d x k * globalTransform p d y k) g =
      p.scale d * circConv p.full p.axes x y g :=
  PencilSpec.Spec.Fft.TransformLaws.Convolution.r2c_convolution_by_spectrum
    p hp d a hr hd x y hx hy g hg

theorem executeRoute_round_trip (p : Plan N) (listed : List ℤ) (shape : Option (List ℕ))
    (kinds : List R2rKind) (pos : ∀ a, 0 < p.full a) (hreq : ValidRequest p listed shape kinds)
    (d : ApiDir) (x : Field N) (hx : Recoverable p d x) (g : Coord N)
    (hg : ∀ a, g a < p.endpoint d a) :
    executeRoute p (bindKinds p.axes kinds) d.flip
      (executeRoute p (bindKinds p.axes kinds) d x) g = roundTripScale p * x g :=
  PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteRefinement.executeRoute_round_trip
    p listed shape kinds pos hreq d x hx g hg

end FftLaws

namespace FftStorage
open PencilSpec.Spec.Fft.Dft PencilSpec.Spec.Fft.DistributedFft
open PencilSpec.Algorithm.Array.TransposeDistributed (Pencil)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.StageRoute (Canonical)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.UnifiedBuildRoute
  PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteExecution
  PencilSpec.Algorithm.Fft.DistributedFftRoute.StorageRun
  PencilSpec.Algorithm.Fft.DistributedFftRoute.StorageRoute

variable {N M : ℕ}

theorem storageRoute_represents [NeZero N] (p : Plan N) (listed : List ℤ)
    (shape : Option (List ℕ)) (kinds : List R2rKind) (pos : ∀ a, 0 < p.full a)
    (hreq : ValidRequest p listed shape kinds) (hM : 0 < M) (hMN : M < N) (P : Pencil N M)
    (can : Canonical (layoutOf P)) (hs : P.globalShape = p.endpoint .forward) (pd : Bool)
    (topo : ℕ) :
    ∃ parts, unifiedBuildRoute (layoutOf P) p.axes p.nonempty (orientationOf p.transform)
        (p.full (p.axes.getLast p.nonempty)) pd = some parts ∧
      let Q := outputPencil p P parts
      ValidRoute p (specLayout topo P) (specLayout topo Q) (specStages topo P parts) ∧
      (∀ b x, Represents (storageOf P p.extra b) x →
        Represents (storageOf Q p.extra (forwardInto p kinds P parts b))
          fun e => globalTransform p .forward (x e)) ∧
      ∀ b x, Represents (storageOf Q p.extra b) x →
        Represents (storageOf P p.extra (inverseInto p kinds P Q parts b))
          fun e => globalTransform p .inverse (x e) :=
  PencilSpec.Algorithm.Fft.DistributedFftRoute.StorageRoute.storageRoute_represents
    p listed shape kinds pos hreq hM hMN P can hs pd topo

theorem storageRoute_refines_distributedFft [NeZero N] (p : Plan N) (listed : List ℤ)
    (shape : Option (List ℕ)) (kinds : List R2rKind) (pos : ∀ a, 0 < p.full a)
    (hreq : ValidRequest p listed shape kinds) (hM : 0 < M) (hMN : M < N) (P : Pencil N M)
    (can : Canonical (layoutOf P)) (hs : P.globalShape = p.endpoint .forward) (pd : Bool)
    (topo : ℕ) :
    ∃ parts, unifiedBuildRoute (layoutOf P) p.axes p.nonempty (orientationOf p.transform)
        (p.full (p.axes.getLast p.nonempty)) pd = some parts ∧
      let Q := outputPencil p P parts
      let real (d : ApiDir) (x : Fin p.extra.prod → Field N) :=
        p.transform.realAxis ≠ none → p.transform.direction d = .forward →
          ∀ e g, (∀ a, g a < p.full a) → (x e g).im = 0
      (∀ b x, Represents (storageOf P p.extra b) x → real .forward x →
        DistributedFftPreservesGlobal p (specLayout topo P) (specLayout topo Q)
          (specStages topo P parts) .forward (storageOf P p.extra b)
          (storageOf Q p.extra (forwardInto p kinds P parts b))) ∧
      ∀ b x, Represents (storageOf Q p.extra b) x → real .inverse x →
        DistributedFftPreservesGlobal p (specLayout topo P) (specLayout topo Q)
          (specStages topo P parts) .inverse (storageOf Q p.extra b)
          (storageOf P p.extra (inverseInto p kinds P Q parts b)) :=
  PencilSpec.Algorithm.Fft.DistributedFftRoute.StorageRoute.storageRoute_refines_distributedFft
    p listed shape kinds pos hreq hM hMN P can hs pd topo

end FftStorage

namespace FftValues
open PencilSpec.Spec.Fft.DistributedFft PencilSpec.Spec.Fft.DistributedFftExecution
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.RouteWalk
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.SingleRun
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.Collection
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.Safety
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.Values

variable {N M n m : ℕ} [NeZero N] (v : Built N M n)

theorem kind_executionFor (d : ApiDir) : ExecutionFor v.plan d (kindOf (v.stages d)) :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.Values.kind_executionFor
    v d

theorem invoke_singleRun [NeZero n] (j : Job n (ℕ → ℂ)) (x : Fin n → Member (ℕ → ℂ))
    (ws : Fin n → Ws) (obliged : Obliged j ws)
    {out failure y next} (ran : (withValues v j x).invoke x ws = .done out failure y next)
    (Xs Xd : Fin v.plan.extra.prod → Field N)
    (input : v.Stored j.run.dir (fun r => inputOf j.run (x r)) (if j.run.inPlace then Xd else Xs)) :
    ∃ Yd, v.Stored j.run.dir.flip (fun r => (y r).dst) Yd ∧
      ∀ r, SingleRun v.plan j.run out (lift Xs Xd (x r)) (lift Xs Yd (y r)) (ws r).abs (next r).abs :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.Values.invoke_singleRun
    v j x ws obliged ran Xs Xd input

theorem invoke_unwound_singleRun [NeZero n] (j : Job n (ℕ → ℂ)) (x : Fin n → Member (ℕ → ℂ))
    (ws : Fin n → Ws) (obliged : Obliged j ws)
    {o} (ran : (withValues v j x).invoke x ws = .unwound o)
    (Xs Xd : Fin v.plan.extra.prod → Field N) :
    SingleRun v.plan j.run .ipPanic (lift Xs Xd (x o))
      { lift Xs Xd (x o) with carrier := .poisoned } (ws o).abs (ws o).abs :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.Values.invoke_unwound_singleRun
    v j x ws obliged ran Xs Xd

theorem member_singleRun [NeZero n] (s : Setup n m (ℕ → ℂ)) (B b : CBatch n m (ℕ → ℂ)) (k : Fin m)
    (reach : (system (setupWithValues v s B)).Reachable (.executing B b k))
    {out failure y next}
    (ran : ((setupWithValues v s B).job k).invoke (b.column k) b.work = .done out failure y next)
    (Xs Xd : Fin v.plan.extra.prod → Field N)
    (input : v.Stored s.run.dir (fun r => inputOf s.run (B.member r k))
      (if s.run.inPlace then Xd else Xs)) :
    ∃ Yd, v.Stored s.run.dir.flip (fun r => (y r).dst) Yd ∧
      ∀ r, SingleRun v.plan s.run out (lift Xs Xd (B.member r k)) (lift Xs Yd (y r))
        (b.work r).abs (next r).abs :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.Values.member_singleRun
    v s B b k reach ran Xs Xd input

theorem collection_values [NeZero n] (s : Setup n m (ℕ → ℂ)) (B b : CBatch n m (ℕ → ℂ))
    (reach : (system (setupWithValues v s B)).Reachable (.executing B b m))
    (X : Fin m → Fin v.plan.extra.prod → Field N)
    (input : ∀ i, v.Stored s.run.dir (fun r => inputOf s.run (B.member r i)) (X i)) :
    CollectionValues v.plan (setupWithValues v s B).spec X (v.slice s.run.dir.flip) ∧
      ∀ i, v.Stored s.run.dir.flip (fun r => (b.member r i).dst)
        fun e => globalTransform v.plan s.run.dir (X i e) :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.Values.collection_values
    v s B b reach X input

end FftValues

namespace FftPlans
open PencilSpec.Algorithm.Array.TransposeDistributed (Pencil)
open PencilSpec.Spec.Fft.Dft PencilSpec.Spec.Fft.FftApi
open PencilSpec.Spec.Fft.DistributedFft PencilSpec.Spec.Fft.DistributedFftExecution
open PencilSpec.Algorithm.Fft.DistributedFftRoute.StageRoute (StageLayout)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.UnifiedBuildRoute (RouteParts unifiedBuildRoute)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteExecution (orientationOf)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.StorageRoute
open PencilSpec.Algorithm.Fft.PlanRequest PencilSpec.Algorithm.Fft.PlanBuild
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.RouteWalk
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.RunOptions

variable {N M n : ℕ} {α : Type}

theorem resolveRequest_valid (global : Coord N) (axes : List ℤ) (shape : Option (List ℕ))
    (family : Family) (extra : List ℕ) (q : Request N) (pos : ∀ a, 0 < global a)
    (ok : resolveRequest global axes shape family = .ok q) (ne : q.listed ≠ [])
    (lens : ∀ kind norm, q.transform = .r2r kind norm → ∀ a ∈ q.listed,
      (kind a).ValidLen (q.full a)) :
    ∃ nd : q.listed.Nodup,
      let p := q.plan nd ne extra
      (∀ a, 0 < p.full a) ∧ ValidRequest p axes shape family.kinds ∧ p.endpoint .forward = global :=
  PencilSpec.Algorithm.Fft.PlanRequest.resolveRequest_valid global axes shape family extra q pos ok
      ne lens

theorem resolveRequest_c2rShapeError (global : Coord N) (axes : List ℤ) (shape : Option (List ℕ))
    (norm : FftNorm) (l : List (Fin N)) (hr : resolveAxes N axes = some l) (ne : l ≠ []) :
    (match resolveRequest global axes shape (.irfftn norm) with
      | .ok _ => none
      | .error e => some e) = c2rShapeError global l shape :=
  PencilSpec.Algorithm.Fft.PlanRequest.resolveRequest_c2rShapeError global axes shape norm l hr ne

theorem geometryError_eq_inputError (topo : ℕ) (P : Pencil N M) :
    geometryError (layoutOf P) = inputError (specLayout topo P) :=
  PencilSpec.Algorithm.Fft.PlanRequest.geometryError_eq_inputError topo P

theorem buildCore_ok_iff [NeZero n] [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (r : Fin n) (q : Request N) (parts : RouteParts N M) (d : DescriptorFields) (b : Provider) :
    buildCore calls res r = .ok (q, parts, d, b) ↔ CallsAgree calls res ∧
      TransitionsClear calls res ∧
      (∀ s, ∃ q b parts, RankOk (calls s) res s q b parts) ∧
      ∃ b', RankOk (calls r) res r q b' parts ∧ d = descriptor (calls r) q b' ∧ b = b' :=
  PencilSpec.Algorithm.Fft.PlanBuild.buildCore_ok_iff calls res r q parts d b

theorem buildCore_valid [NeZero n] [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (r : Fin n) (q : Request N) (parts : RouteParts N M) (d : DescriptorFields) (b : Provider)
    (topo : ℕ) (built : buildCore calls res r = .ok (q, parts, d, b)) :
    ∃ (nd : q.listed.Nodup) (ne : q.listed ≠ []),
      let c := calls r
      let p := q.plan nd ne c.extra
      ValidPlan p (specLayout topo c.input) ∧
        ValidRequest p c.axes c.shape c.family.kinds ∧
        inputError (specLayout topo c.input) = none ∧
        unifiedBuildRoute (layoutOf c.input) p.axes p.nonempty (orientationOf p.transform)
          (p.full (p.axes.getLast p.nonempty)) c.permuteDims = some parts :=
  PencilSpec.Algorithm.Fft.PlanBuild.buildCore_valid calls res r q parts d b topo built

theorem buildCore_succeeds [NeZero n] [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (topo : ℕ) (agree : CallsAgree calls res)
    (requests : ∀ s, ∃ q b, (calls s).resolve = .ok (q, b) ∧
      ∀ parts, (calls s).route q none = .ok parts →
      (calls s).prepare q parts res.usizeMax (res.prepareSetup s) (res.prepareWarm s) = .ok ())
    (geometry : ∀ s, inputError (specLayout topo (calls s).input) = none)
    (routed : ∀ s, res.route s = none)
    (layouts : ∀ s, res.initialLayouts s = none ∧ res.transitionLayouts s = none ∧
      res.initialVec s = none ∧ res.routeVec s = none)
    (clear : TransitionsClear calls res) (r : Fin n) :
    ∃ v, buildCore calls res r = .ok v :=
  PencilSpec.Algorithm.Fft.PlanBuild.buildCore_succeeds calls res topo agree requests geometry
      routed layouts clear r

theorem buildCore_header_error [NeZero n] [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (r : Fin n) (mixed : ¬ HeaderAgrees calls) : buildCore calls res r = .error .otherPreflight :=
  PencilSpec.Algorithm.Fft.PlanBuild.buildCore_header_error calls res r mixed

theorem buildCore_request_error [NeZero n] [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (r : Fin n) (header : HeaderAgrees calls) (bad : ∃ s e, (calls s).resolve = .error e) :
    buildCore calls res r = .error (reported (calls r).resolve) :=
  PencilSpec.Algorithm.Fft.PlanBuild.buildCore_request_error calls res r header bad

theorem buildCore_descriptor_error [NeZero n] [NeZero N] (calls : Fin n → Call N M)
    (res : Resources n) (r : Fin n) (header : HeaderAgrees calls)
    (requests : ∀ s, ∃ a, (calls s).resolve = .ok a)
    (bad : ¬ CallsAgree calls res) : buildCore calls res r = .error .otherPreflight :=
  PencilSpec.Algorithm.Fft.PlanBuild.buildCore_descriptor_error calls res r header requests bad

theorem buildCore_route_error [NeZero n] [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (r : Fin n) (agree : CallsAgree calls res) (requests : ∀ s, ∃ a, (calls s).resolve = .ok a)
    (bad : ∃ s e, rankRoute calls res s = .error e) :
    buildCore calls res r = .error (reported (rankRoute calls res r)) :=
  PencilSpec.Algorithm.Fft.PlanBuild.buildCore_route_error calls res r agree requests bad

theorem buildCore_input_error [NeZero n] [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (topo : ℕ) (r : Fin n) (agree : CallsAgree calls res)
    (requests : ∀ s, ∃ a, (calls s).resolve = .ok a) (e : Error)
    (bad : inputError (specLayout topo (calls r).input) = some e) :
    buildCore calls res r = .error e :=
  PencilSpec.Algorithm.Fft.PlanBuild.buildCore_input_error calls res topo r agree requests e bad

theorem buildCore_prepare_error [NeZero n] [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (r : Fin n) (agree : CallsAgree calls res) (requests : ∀ s, ∃ a, (calls s).resolve = .ok a)
    (routes : ∀ s, ∃ parts, rankRoute calls res s = .ok parts)
    (bad : ∃ s e, rankPrepare calls res s = .error e) :
    buildCore calls res r = .error (reported (rankPrepare calls res r)) :=
  PencilSpec.Algorithm.Fft.PlanBuild.buildCore_prepare_error calls res r agree requests routes bad

theorem buildCore_initialLayouts_error [NeZero n] [NeZero N] (calls : Fin n → Call N M)
    (res : Resources n) (r : Fin n) (agree : CallsAgree calls res)
    (requests : ∀ s, ∃ a, (calls s).resolve = .ok a)
    (routes : ∀ s, ∃ parts, rankRoute calls res s = .ok parts)
    (prepared : ∀ s, ∃ u, rankPrepare calls res s = .ok u)
    (bad : ∃ s e, res.initialLayouts s = some e) :
    buildCore calls res r = .error ((res.initialLayouts r).getD .otherPreflight) :=
  PencilSpec.Algorithm.Fft.PlanBuild.buildCore_initialLayouts_error calls res r agree requests
      routes prepared bad

theorem buildCore_initialVec_error [NeZero n] [NeZero N] (calls : Fin n → Call N M)
    (res : Resources n) (r : Fin n) (agree : CallsAgree calls res)
    (requests : ∀ s, ∃ a, (calls s).resolve = .ok a)
    (routes : ∀ s, ∃ parts, rankRoute calls res s = .ok parts)
    (prepared : ∀ s, ∃ u, rankPrepare calls res s = .ok u)
    (initialLayouts : ∀ s, res.initialLayouts s = none)
    (bad : ∃ s e, res.initialVec s = some e) :
    buildCore calls res r = .error ((res.initialVec r).getD .otherPreflight) :=
  PencilSpec.Algorithm.Fft.PlanBuild.buildCore_initialVec_error calls res r agree requests routes
      prepared initialLayouts bad

theorem buildCore_transitionLayouts_error [NeZero n] [NeZero N] (calls : Fin n → Call N M)
    (res : Resources n) (r : Fin n) (agree : CallsAgree calls res)
    (requests : ∀ s, ∃ a, (calls s).resolve = .ok a)
    (routes : ∀ s, ∃ parts, rankRoute calls res s = .ok parts)
    (prepared : ∀ s, ∃ u, rankPrepare calls res s = .ok u)
    (initial : ∀ s, res.initialLayouts s = none ∧ res.initialVec s = none)
    (first : ∀ gate, GateClear calls res 0 gate)
    (bad : ∃ s e, res.transitionLayouts s = some e) :
    buildCore calls res r = .error ((res.transitionLayouts r).getD .otherPreflight) :=
  PencilSpec.Algorithm.Fft.PlanBuild.buildCore_transitionLayouts_error calls res r agree requests
      routes prepared initial first bad

theorem buildCore_routeVec_error [NeZero n] [NeZero N] (calls : Fin n → Call N M)
    (res : Resources n) (r : Fin n) (agree : CallsAgree calls res)
    (requests : ∀ s, ∃ a, (calls s).resolve = .ok a)
    (routes : ∀ s, ∃ parts, rankRoute calls res s = .ok parts)
    (prepared : ∀ s, ∃ u, rankPrepare calls res s = .ok u)
    (initial : ∀ s, res.initialLayouts s = none ∧ res.initialVec s = none)
    (first : ∀ gate, GateClear calls res 0 gate)
    (columns : ∀ s, res.transitionLayouts s = none)
    (bad : ∃ s e, res.routeVec s = some e) :
    buildCore calls res r = .error ((res.routeVec r).getD .otherPreflight) :=
  PencilSpec.Algorithm.Fft.PlanBuild.buildCore_routeVec_error calls res r agree requests routes
      prepared initial first columns bad

theorem buildCore_transition_error [NeZero n] [NeZero N] (calls : Fin n → Call N M)
    (res : Resources n) (r : Fin n) (agree : CallsAgree calls res)
    (requests : ∀ s, ∃ a, (calls s).resolve = .ok a)
    (routes : ∀ s, ∃ parts, rankRoute calls res s = .ok parts)
    (prepared : ∀ s, ∃ u, rankPrepare calls res s = .ok u)
    (initial : ∀ s, res.initialLayouts s = none ∧ res.initialVec s = none)
    (slot : ℕ) (gate : TransitionGate)
    (later : slot ≠ 0 → ∀ s, res.transitionLayouts s = none ∧ res.routeVec s = none)
    (before : ∀ slot' gate', Before (slot', gate') (slot, gate) → GateClear calls res slot' gate')
    (bad : ∃ s e, gateLocal calls res s slot gate = .error e) :
    buildCore calls res r = .error (reported (gateLocal calls res r slot gate)) :=
  PencilSpec.Algorithm.Fft.PlanBuild.buildCore_transition_error calls res r agree requests routes
      prepared initial slot gate later before bad

theorem entryAt_engineAgreement [NeZero n] (calls : Fin n → RankCall)
    (ok : entryAt calls 0 = none) : EngineAgreement fun r => (calls r).engine :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.RunOptions.entryAt_engineAgreement calls ok

theorem validateErr_overlapContract (c : RankCall) :
    OverlapContract c.inPlace c.overlap c.desc.method c.validateErr :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry.RankCall.validateErr_overlapContract c

theorem mixed_timing_rejected [NeZero n] (calls : Fin n → RankCall) (r : Fin n)
    (mixed : (calls r).timing ≠ (calls 0).timing) :
    standaloneEntryAt calls = some .otherPreflight :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.RunOptions.mixed_timing_rejected calls r mixed

theorem mixed_timing_rejected_collection [NeZero n] (calls : Fin n → RankCall) (r s : Fin n)
    (mixed : (calls r).timing ≠ (calls 0).timing) : entryAt calls s ≠ none :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.RunOptions.mixed_timing_rejected_collection calls r
      s mixed

theorem timedInvoke_reply (j : Job n α) (asked : Fin n → Bool) (clock : Fin n → ℕ → ℕ)
    (x : Fin n → Member α) (ws : Fin n → Ws) :
    (timedInvoke j asked clock x ws).1 = j.invoke x ws :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.RunOptions.timedInvoke_reply j asked clock x ws

theorem timedInvoke_timingContract [NeZero n] (j : Job n α) (calls : Fin n → RankCall)
    (clock : Fin n → ℕ → ℕ) (x : Fin n → Member α) (ws : Fin n → Ws) :
    let job := j.withEntry calls
    let out := timedInvoke job (fun r => (calls r).timing) clock x ws
    TimingContract (calls 0).timing (succeeded out.1)
      (fun r => clock r job.route.length - clock r 0) out.2 (out.1.postStates x ws).1
      (fun r => Completed job.run (x r) (job.expected r)) :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.RunOptions.timedInvoke_timingContract j calls clock
      x ws

end FftPlans

namespace ArrayReductions
open PencilSpec.Spec.Array.Collectives PencilSpec.Spec.Array.ArrayOps
open PencilSpec.Algorithm.Array.LayoutPreflight PencilSpec.Algorithm.Array.Reductions
open PencilSpec.Algorithm.Array.ArrayOps.Norms (NormScalar edgeInput)
open PencilSpec.Algorithm.Array.MapReduce
open Finset

section Layout
variable {k : ℕ} [NeZero k]

theorem prepareLayout_contract (calls : Fin k → Call) (m : Machine k)
    (bounded : ∀ r, (calls r).Bounded) :
    CollectivePreflightContract .descriptorMismatch .preparationFailed .preconditionFailed
      (fun r => (calls r).header m.usizeMax)
      (fun r => (calls r).ready m.usizeMax (m.allocates r)) (fun r => (calls r).payload)
      (fun r => (calls r).count m.usizeMax) (prepareLayout calls m) :=
  PencilSpec.Algorithm.Array.LayoutPreflight.prepareLayout_contract calls m bounded

theorem prepareLayout_same (calls : Fin k → Call) (m : Machine k)
    (bounded : ∀ r, (calls r).Bounded)
    (square : ∀ r, (calls r).perm.length = (calls r).shape.length) (r s : Fin k) :
    prepareLayout calls m r = prepareLayout calls m s :=
  PencilSpec.Algorithm.Array.Reductions.prepareLayout_same calls m bounded square r s

end Layout

section Norm
variable (shards : List (List NormScalar)) [NeZero shards.length]
  (calls : Fin shards.length → Call) (m : Machine shards.length)

theorem norm_contract (valid : ∀ xs ∈ shards, ∀ x ∈ xs, x.Valid)
    (bounded : ∀ r, (calls r).Bounded)
    (total : ∀ r, (calls r).extra.prod * (calls r).shape.prod = ∑ s, (shards.get s).length) :
    ∀ result ∈ [l2Norm shards calls m, normBy shards calls m],
      AsymmetricNormContract (edgeInput univ shards.get) (fun x => x.mag.value ^ 2) shards
        (agreed calls m) result :=
  PencilSpec.Algorithm.Array.Reductions.norm_contract shards calls m valid bounded total

theorem norm_contract_uniform (valid : ∀ xs ∈ shards, ∀ x ∈ xs, x.Valid)
    (bounded : ∀ r, (calls r).Bounded)
    (square : ∀ r, (calls r).perm.length = (calls r).shape.length)
    (total : ∀ r, (calls r).extra.prod * (calls r).shape.prod = ∑ s, (shards.get s).length) :
    ∀ result ∈ [l2Norm shards calls m, normBy shards calls m],
      NormContract (agreed calls m 0) (edgeInput univ shards.get) (fun x => x.mag.value ^ 2) shards
        result :=
  PencilSpec.Algorithm.Array.Reductions.norm_contract_uniform shards calls m valid bounded square
    total

end Norm

section MapReduce
variable {k : ℕ} {α β : Type}

theorem prepareFixed_sound [NeZero k] {bits : β → List ℕ} (faithful : Function.Injective bits)
    (width : ∀ a b, (bits a).length = (bits b).length) (ranks : Fin k → Rank α β)
    (m : Resources k) (bounded : ∀ s, (ranks s).Bounded) (common : Bool) :
    Prepared (prepareFixed bits ranks m common) ranks :=
  PencilSpec.Algorithm.Array.MapReduce.prepareFixed_sound faithful width ranks m bounded common

theorem prepareMany_sound [NeZero k] {bits : β → List ℕ} (faithful : Function.Injective bits)
    (width : ∀ a b, (bits a).length = (bits b).length) (ranks : Fin k → Rank α β)
    (m : Resources k) (bounded : ∀ s, (ranks s).Bounded) :
    Prepared (prepareMany bits ranks m) ranks :=
  PencilSpec.Algorithm.Array.MapReduce.prepareMany_sound faithful width ranks m bounded

theorem mapReduce_contract [NeZero k] {prepare : Fin k → Except Error Unit}
    {ranks : Fin k → Rank α β} (prepared : Prepared prepare ranks) (f : List α → β)
    (op : β → β → β) :
    AsymmetricMapReduceContract f op (ranks 0).neutral (List.ofFn fun s => specVisits (ranks s))
      (fun r => prepare (r.cast List.length_ofFn))
      (fun r => mapReduce prepare ranks f op (r.cast List.length_ofFn)) :=
  PencilSpec.Algorithm.Array.MapReduce.mapReduce_contract prepared f op

theorem mapReduce_contract_uniform [NeZero k] {prepare : Fin k → Except Error Unit}
    {ranks : Fin k → Rank α β} (prepared : Prepared prepare ranks) (f : List α → β)
    (op : β → β → β) (preflight : Except Error Unit) (uniform : ∀ r, prepare r = preflight) :
    MapReduceContract preflight f op (ranks 0).neutral
      (List.ofFn fun s => specVisits (ranks s))
      (fun r => mapReduce prepare ranks f op (r.cast List.length_ofFn)) :=
  PencilSpec.Algorithm.Array.MapReduce.mapReduce_contract_uniform prepared f op preflight uniform

theorem visits_eq (c : Rank α β) (ok : c.shape?.isSome) : visits c = specVisits c :=
  PencilSpec.Algorithm.Array.MapReduce.visits_eq c ok

end MapReduce

end ArrayReductions

namespace ArrayTransposes
open PencilSpec.Spec.Array.Collectives PencilSpec.Spec.Array.Transpose PencilSpec.Spec.Array.Remap
open PencilSpec.Algorithm.Array.TransposePreflight PencilSpec.Algorithm.Array.TransposeExecution
open PencilSpec.Algorithm.Array.TransposeDistributed
    PencilSpec.Algorithm.Array.SpatialRemap.Agreement
open Finset

section Preflight
variable {k : ℕ} {γ σ : Type} [NeZero k]

theorem allToAllPreflight_contract (calls : Fin k → ExecCall)
    (bounded : ∀ r, (calls r).Bounded) (localRes : Fin k → Except TransposePreflightError γ) :
    AllToAllvExecutionPreflightContract (fun s => (calls s).header) (fun s => (calls s).words)
      localRes (allToAllPreflight calls localRes) :=
  PencilSpec.Algorithm.Array.TransposePreflight.allToAllPreflight_contract calls bounded localRes

theorem pointToPointPreflight_contract (calls : Fin k → ExecCall)
    (bounded : ∀ r, (calls r).Bounded) (localRes : Fin k → Except TransposePreflightError γ)
    (reserved : Fin k → Bool) :
    PointToPointExecutionPreflightContract (fun s => (calls s).header) (fun s => (calls s).words)
      localRes reserved (pointToPointPreflight calls localRes reserved) :=
  PencilSpec.Algorithm.Array.TransposePreflight.pointToPointPreflight_contract calls bounded
      localRes reserved

theorem pointToPointPreflight_result (calls : Fin k → ExecCall)
    (bounded : ∀ r, (calls r).Bounded) (localRes : Fin k → Except TransposePreflightError γ)
    (reserved : Fin k → Bool) (same : CollectiveAgree univ (fun s => (calls s).header) true)
    (eq : CollectiveAgree univ (fun s => (calls s).words) true) :
    pointToPointPreflight calls localRes reserved = p2pExecutionPreflightResult localRes reserved :=
  PencilSpec.Algorithm.Array.TransposePreflight.pointToPointPreflight_result calls bounded localRes
      reserved same eq

theorem pointToPointPreflight_failure (calls : Fin k → ExecCall)
    (bounded : ∀ r, (calls r).Bounded) (localRes : Fin k → Except TransposePreflightError γ)
    (reserved : Fin k → Bool) (same : CollectiveAgree univ (fun s => (calls s).header) true)
    (eq : CollectiveAgree univ (fun s => (calls s).words) true)
    (c : PencilSpec.Spec.Array.P2pTransposeContract.Input k)
    (preflight : ∀ r, c.preflight r = (localRes r).isOk)
    (reserve : ∀ r, c.reserve r = ((localRes r).isOk && reserved r))
    (bad : ¬ PencilSpec.Spec.Array.P2pTransposeContract.Admitted c) (r : Fin k) :
    (match pointToPointPreflight calls localRes reserved r with
      | .error e => some e
      | .ok _ => none) = p2pOutcomeToError
        (match localRes r with | .error e => e | .ok _ => .preparationFailed)
        (PencilSpec.Spec.Array.P2pTransposeContract.failure c r) :=
  PencilSpec.Algorithm.Array.TransposePreflight.pointToPointPreflight_failure calls bounded localRes
    reserved same eq c preflight reserve bad r

theorem observe_timingContract {N M : ℕ} {α : Type} (T : Setting N M k)
    (calls : Fin k → TimedCall) (alike : ∀ r s, (calls r).call = (calls s).call)
    (bounded : ∀ r, ((calls r).exec T.mode T.inPlace).Bounded) (before : Fin k → RankState α)
    (encode : Buffers α → ℕ) :
    TransposeTimingContract T.mode (operations T.mode T.inPlace).1 (operations T.mode T.inPlace).2
      (observe T calls before encode) :=
  PencilSpec.Algorithm.Array.TransposeExecution.observe_timingContract T calls alike bounded before
      encode

theorem agreePlan_offsets {N M : ℕ} (calls : Fin k → RemapCall N M) (allocates : Fin k → Bool)
    (range : ∀ r, (calls r).InRange) (r : Fin k) (ok : agreePlan calls allocates r = .ok ())
    (s t : Fin k) : RawOffsetAgreement (calls s).offsets (calls t).offsets :=
  PencilSpec.Algorithm.Array.SpatialRemap.Agreement.agreePlan_offsets calls allocates range r ok s t

end Preflight

section Local

theorem requirements_eq_spec (usizeMax countMax : ℕ) (mode : TransportMode)
    (peers : List PeerSpatialSegment) (batch : ℕ) :
    requirements usizeMax countMax mode peers batch =
      workspaceRequirementsSpec usizeMax countMax mode peers batch :=
  PencilSpec.Algorithm.Array.TransposePreflight.requirements_eq_spec usizeMax countMax mode peers
      batch

theorem prepareCommon_eq_spec (c : Common) (wf : c.WellFormed) :
    prepareCommon c = workspaceAndCountsPreflight c.usizeMax c.countMax c.mode c.peers c.batch
      c.workspace
      (c.allocates || decide (c.cached = some (c.batch, c.sourceLen, c.destinationLen))) :=
  PencilSpec.Algorithm.Array.TransposePreflight.prepareCommon_eq_spec c wf

theorem prepareViews_eq_spec (c : Common) (wf : c.WellFormed)
    (planSource planDestination source destination : ℕ) (srcExtra dstExtra : List ℕ) :
    prepareViews c planSource planDestination source destination srcExtra dstExtra =
      transposeViewsLocalPreflight c.usizeMax c.countMax c.mode c.peers planSource planDestination
        source destination srcExtra dstExtra c.batch c.workspace
        (c.allocates || decide (c.cached = some (c.batch, c.sourceLen, c.destinationLen))) :=
  PencilSpec.Algorithm.Array.TransposePreflight.prepareViews_eq_spec c wf planSource planDestination
      source destination
    srcExtra dstExtra

theorem prepareInPlace_eq_spec (c : Common) (wf : c.WellFormed) (planSource source : ℕ)
    (poisoned registered : Bool) :
    prepareInPlace c planSource (if poisoned then none else some source) registered =
      transposeInPlaceLocalPreflight c.usizeMax c.countMax c.mode c.peers planSource source poisoned
        registered c.batch c.workspace
        (c.allocates || decide (c.cached = some (c.batch, c.sourceLen, c.destinationLen))) :=
  PencilSpec.Algorithm.Array.TransposePreflight.prepareInPlace_eq_spec c wf planSource source
      poisoned registered

end Local

section Values
variable {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M) (h : DecompChange PS PD t)
  (extra : ℕ) (src : (Fin M → ℕ) → ℕ → α)
open PencilSpec.Algorithm.Array.TransposeExchange (valid_of_change)
open PencilSpec.Algorithm.Array

theorem callback_boundary {k : ℕ} (F : P2pOverlap.Model.Fibres k (PS.parts t))
    (coords : Fin k → Fin M → ℕ) (lookup : Fin (PS.parts t) → ℕ) (rankIsCoord : RankIsCoord lookup)
    (r : Fin k) (hc : PD.Valid (coords r))
    (embeds : ∀ j, coords (F.peer r j) = Function.update (coords r) t (lookup j))
    {expected : ℕ → α} (spec : Expected PS PD extra src (coords r) expected)
    (preflight reserved : Fin k → Bool) (ranks : P2pOverlap.Model.Ranks k (PS.parts t))
    (inPlace : Bool) (running : ranks r = .run)
    (stale : Fin (recvLen PS PD t (coords r) extra) → α) (before : ℕ → α) :
    PreCallbackValueBoundary ((PD.layout (coords r)).localLen * extra)
      (unpackFrom PS PD t h extra (coords r) hc
        (if inPlace then selfPacked PS PD t extra src (coords r) (valid_of_change h hc t)
          else selfCopy PS src (coords r))
        (received PS PD t extra src (coords r) (valid_of_change h hc t)
          (P2pOverlap.Model.requests (plan PS PD t extra F coords lookup preflight reserved) r
            (ranks r)).completedRecv
          stale)
        before) expected :=
  PencilSpec.Algorithm.Array.TransposeExecution.callback_boundary PS PD t h extra src F coords lookup
    rankIsCoord r hc embeds spec preflight reserved ranks inPlace running stale before

end Values

section Call
variable {N M k : ℕ} {α : Type} (T : Setting N M k)

theorem common_wellFormed (r : Fin k) (s : RankState α) (cache : T.CacheOk r s.cache)
    (rankIsCoord : RankIsCoord T.lookup) : (T.common r s).WellFormed :=
  T.common_wellFormed r s cache rankIsCoord

theorem cached_ok [NeZero k] (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (ok : T.CacheOk r (before r).cache) : T.CacheOk r (T.cached calls before r) :=
  T.cached_ok calls before r ok

theorem run_preserves_on_error [NeZero k] (calls : Fin k → ExecCall)
    (before : Fin k → RankState α) :
    PreflightPreservesStateOnError (T.agreed calls before) (fun r => (before r).data)
      fun r => (T.run calls before r).2.data :=
  T.run_preserves_on_error calls before

theorem run_values [NeZero k] (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (ok : (T.run calls before r).1 = .ok ()) {expected : ℕ → α}
    (spec : Expected T.source T.destination T.extra (T.sources before) (T.coords r) expected)
    (cap : ℕ) :
    let after := (T.run calls before r).2.data
    InPlaceSuccessPreservesTail ((T.destination.layout (T.coords r)).localLen * T.extra) cap
      (before r).data.storage after.storage expected ∧
    after.source = (before r).data.source ∧
    after.active = if T.inPlace then some (T.locals r).planDestination
      else (before r).data.active :=
  T.run_values calls before r ok spec cap

end Call

end ArrayTransposes

namespace ArrayAccess
open PencilSpec.Spec.Array.ArrayOps PencilSpec.Algorithm.Array.ArrayLayout
open PencilSpec.Algorithm.Array.TransposeDistributed PencilSpec.Algorithm.Array.LocalAccess
open PencilSpec.Algorithm.Array.ArrayOps.GridAndGuards (spatialOrder)
open PencilSpec.Algorithm.Array.ArrayOps.PointwiseFixed

variable {N M : ℕ} {α β : Type}

theorem columnMajorOffset_ok (usizeMax : ℕ) (shape indices : List ℕ)
    (fits : shape.prod ≤ usizeMax) (v : ℕ) : columnMajorOffset usizeMax shape indices = .ok v ↔
      ValidExtra shape indices ∧ v = colMajorOffset shape indices :=
  PencilSpec.Algorithm.Array.LocalAccess.columnMajorOffset_ok usizeMax shape indices fits v

theorem memoryOrder_eq {γ : Type} (axes : Equiv.Perm (Fin N)) (logical : Fin N → γ) :
    memoryOrder axes logical = PencilSpec.Spec.Array.ArrayConstruction.permute axes logical :=
  PencilSpec.Algorithm.Array.LocalAccess.memoryOrder_eq axes logical

theorem fromSlice_contract (usizeMax : ℕ) (P : Pencil N M) (c : Fin M → ℕ) (extra : List ℕ)
    (storage : List α) (slice : storage.length ≤ usizeMax) :
    ExternalViewLenContract (P.layout c).localLen extra storage.length
      (fromSlice usizeMax P c extra storage).isSome :=
  PencilSpec.Algorithm.Array.LocalAccess.fromSlice_contract usizeMax P c extra storage slice

theorem view_publicLocalAccess (P : Pencil N M) (c : Fin M → ℕ) (hc : P.Valid c)
    (extra : List ℕ) (storage : List α) (usizeMax : ℕ) (slice : storage.length ≤ usizeMax)
    (V : View N M α) (built : fromSlice usizeMax P c extra storage = some V)
    (axes : Fin N → List β) :
    ∃ (L : PencilSpec.Spec.Array.Distribution.LocalStorageLayout (Point P.toPencilDist c extra)
        (P.layout c).localLen extra.prod) (length : storage.length =
          (P.layout c).localLen * extra.prod),
      PublicLocalAccess P.perm (spatialOrder P c hc) L (fun i =>
          storage[i.val]'(by rw [length]; exact i.isLt))
        (V.getGlobal usizeMax) (fun a => (axes a).length) (fun a j => (axes a)[j]?)
        (grid P c axes) :=
  PencilSpec.Algorithm.Array.LocalAccess.view_publicLocalAccess P c hc extra storage usizeMax slice
      V built axes

theorem view_write (P : Pencil N M) (c : Fin M → ℕ) (hc : P.Valid c)
    (extra : List ℕ) (storage : List α) (usizeMax : ℕ) (slice : storage.length ≤ usizeMax)
    (V : View N M α) (built : fromSlice usizeMax P c extra storage = some V)
    (g : Fin N → ℕ) (e : List ℕ) (value : α) :
    ∃ (L : PencilSpec.Spec.Array.Distribution.LocalStorageLayout (Point P.toPencilDist c extra)
        (P.layout c).localLen extra.prod) (length : storage.length =
          (P.layout c).localLen * extra.prod),
      StorageFactorization (spatialOrder P c hc) L ∧
      ((V.setGlobal usizeMax g e value).isSome ↔
        P.toPencilDist.Owns c g ∧ ValidExtra extra e) ∧
      ∀ after, V.setGlobal usizeMax g e value = some after →
        ∃ (h : P.toPencilDist.Owns c g ∧ ValidExtra extra e) (same : after.length = storage.length),
          MutableViewWrite L ⟨(g, e), h⟩ (fun i => storage[i.val]'(by rw [length]; exact i.isLt))
            (fun i => after[i.val]'(by rw [same, length]; exact i.isLt)) value :=
  PencilSpec.Algorithm.Array.LocalAccess.view_write P c hc extra storage usizeMax slice V built g e
      value

theorem pointwise2_contract (spatial : ℕ) (dst : ℕ → β) (c : Fin M → ℕ)
    (offset : (Fin N → ℕ) → ℕ) {A : Fin 2 → Type} (inputs : Fin 2 → Operand N M)
    (output : Operand N M) (src : ∀ i, ℕ → A i) (f : (∀ i, A i) → β)
    (bounded : ∀ g, output.layout.dist.Owns c g → offset g < spatial) :
    let error := twoError (inputs 0) (inputs 1) output
    PointwiseContract .two .layoutsFirst inputs output none c
      (fun i => shown spatial offset (inputs i).extra (src i)) (fun _ => f)
      (shown spatial offset output.extra dst) (shown spatial offset output.extra
        (runFixed inputs output spatial src dst error false fun _ => f)) error :=
  PencilSpec.Algorithm.Array.ArrayOps.PointwiseFixed.pointwise2_contract spatial dst c offset
    inputs output src f bounded

theorem pointwise2_inPlace_contract (spatial : ℕ) (dst : ℕ → β) (c : Fin M → ℕ)
    (offset : (Fin N → ℕ) → ℕ) {A : Fin 1 → Type} (right : Fin 1 → Operand N M)
    (output : Operand N M) (src : ∀ i, ℕ → A i) (f : β → (∀ i, A i) → β)
    (bounded : ∀ g, output.layout.dist.Owns c g → offset g < spatial) :
    let error := twoError output (right 0) output
    let call := fun (old : Option β) values => f (old.getD (dst 0)) values
    PointwiseContract .two .layoutsFirst right output (some output) c
      (fun i => shown spatial offset (right i).extra (src i)) call
      (shown spatial offset output.extra dst) (shown spatial offset output.extra
        (runFixed right output spatial src dst error true call)) error :=
  PencilSpec.Algorithm.Array.ArrayOps.PointwiseFixed.pointwise2_inPlace_contract spatial dst c
      offset
    right output src f bounded

theorem pointwise3_contract (spatial : ℕ) (dst : ℕ → β) (c : Fin M → ℕ)
    (offset : (Fin N → ℕ) → ℕ) {A : Fin 3 → Type} (inputs : Fin 3 → Operand N M)
    (output : Operand N M) (src : ∀ i, ℕ → A i) (f : (∀ i, A i) → β)
    (bounded : ∀ g, output.layout.dist.Owns c g → offset g < spatial) :
    let error := (inputError 0 (inputs 0) output).or
      ((inputError 1 (inputs 1) output).or (inputError 2 (inputs 2) output))
    PointwiseContract .three (.perInput 0) inputs output none c
      (fun i => shown spatial offset (inputs i).extra (src i)) (fun _ => f)
      (shown spatial offset output.extra dst) (shown spatial offset output.extra
        (runFixed inputs output spatial src dst error false fun _ => f)) error :=
  PencilSpec.Algorithm.Array.ArrayOps.PointwiseFixed.pointwise3_contract spatial dst c offset
    inputs output src f bounded

theorem pointwise3_inPlace_contract (spatial : ℕ) (dst : ℕ → β) (c : Fin M → ℕ)
    (offset : (Fin N → ℕ) → ℕ) {A : Fin 2 → Type} (inputs : Fin 2 → Operand N M)
    (output : Operand N M) (src : ∀ i, ℕ → A i) (f : β → (∀ i, A i) → β)
    (bounded : ∀ g, output.layout.dist.Owns c g → offset g < spatial) :
    let error := (inputError 1 (inputs 0) output).or (inputError 2 (inputs 1) output)
    let call := fun (old : Option β) values => f (old.getD (dst 0)) values
    PointwiseContract .three (.perInput 1) inputs output (some output) c
      (fun i => shown spatial offset (inputs i).extra (src i)) call
      (shown spatial offset output.extra dst) (shown spatial offset output.extra
        (runFixed inputs output spatial src dst error true call)) error :=
  PencilSpec.Algorithm.Array.ArrayOps.PointwiseFixed.pointwise3_inPlace_contract spatial dst c
      offset
    inputs output src f bounded

end ArrayAccess

namespace ArrayConstruction
open PencilSpec.Spec.Array.ArrayConstruction PencilSpec.Algorithm.Array.Construction

variable {N M k : ℕ}

theorem markAxes_eq (dimensions : ℕ) (axes : List ℕ) :
    markAxes dimensions (fun _ => false) axes = firstAxisError dimensions axes :=
  PencilSpec.Algorithm.Array.Construction.markAxes_eq dimensions axes

theorem spatialAxisNew_eq (dimensions index : ℕ) :
    spatialAxisNew dimensions index = validateSpatialAxis dimensions index :=
  PencilSpec.Algorithm.Array.Construction.spatialAxisNew_eq dimensions index

theorem logicalToMemory_eq (perm : Equiv.Perm (Fin N)) (out : Fin N → Fin N) :
    logicalToMemory perm out = inversePosition perm :=
  PencilSpec.Algorithm.Array.Construction.logicalToMemory_eq perm out

theorem unpermute_eq {γ : Type} (perm : Equiv.Perm (Fin N)) (out : Fin N → Fin N)
    (memory : Fin N → γ) :
    (fun a => memory (logicalToMemory perm out a)) = unpermute perm memory :=
  PencilSpec.Algorithm.Array.Construction.unpermute_eq perm out memory

theorem completeProcessGrid_eq (axes : Fin M → Fin N) (injective : Function.Injective axes)
    (grid : Fin M → ℕ) : scatter axes grid (fun _ => 1) = completeProcessGrid axes grid :=
  PencilSpec.Algorithm.Array.Construction.completeProcessGrid_eq axes injective grid

theorem completeProcessCoords_eq (axes : Fin M → Fin N) (injective : Function.Injective axes)
    (coords : Fin M → ℕ) :
    scatter axes coords (fun _ => 0) = completeProcessCoords axes coords :=
  PencilSpec.Algorithm.Array.Construction.completeProcessCoords_eq axes injective coords

theorem decompositionNew_eq (N M : ℕ) (axes : List ℕ) (len : axes.length = M) :
    decompositionNew N M axes = (validateDecomposition N M axes len).map
      fun d => List.ofFn fun t => (d.1 t).val :=
  PencilSpec.Algorithm.Array.Construction.decompositionNew_eq N M axes len

theorem gridError_eq (usizeMax countMax : ℕ) (pos : 0 < usizeMax) (grid : List ℕ)
    (communicatorSize : ℤ) : gridError usizeMax countMax grid communicatorSize =
      validateGridLocal usizeMax countMax grid communicatorSize :=
  PencilSpec.Algorithm.Array.Construction.gridError_eq usizeMax countMax pos grid communicatorSize

theorem topologyNew_eq [NeZero k] (usizeMax countMax : ℕ) (pos : 0 < usizeMax)
    (interCommunicator : Bool) (dimensions : Fin k → ℕ) (communicatorSize : ℤ)
    (grids : Fin k → List ℕ) (len : ∀ r, (grids r).length = dimensions r) :
    topologyNew usizeMax countMax interCommunicator dimensions communicatorSize grids =
      fun r => match topologyNewOutcome usizeMax countMax interCommunicator dimensions
          communicatorSize grids len r with
        | .error e => .error e.toPublic
        | .ok grid => .ok grid :=
  PencilSpec.Algorithm.Array.Construction.topologyNew_eq usizeMax countMax pos interCommunicator
    dimensions communicatorSize grids len

theorem rankAt_eq (countMax : ℕ) (grid coords : List ℕ) (rankOf : List ℕ → ℤ) :
    rankAt countMax grid coords rankOf = rankAtOutcome countMax grid coords rankOf :=
  PencilSpec.Algorithm.Array.Construction.rankAt_eq countMax grid coords rankOf

theorem rangesAt_eq (countMax : ℕ) (shape : Fin N → ℕ) (grid coords : List ℕ)
    (hGrid : grid.length = M) (hCoords : coords.length = M)
    (axes : {f : Fin M → Fin N // Function.Injective f}) :
    rangesAt countMax shape grid coords axes.1 =
      pencilRangesAtOutcome countMax N M shape grid hGrid axes coords hCoords :=
  PencilSpec.Algorithm.Array.Construction.rangesAt_eq countMax shape grid coords hGrid hCoords axes

theorem pencilNew_eq (usizeMax countMax N M : ℕ) (pos : 0 < usizeMax)
    (shape axes grid coords : List ℕ) (hShape : shape.length = N) (hAxes : axes.length = M)
    (hGrid : grid.length = M) (hCoords : coords.length = M) :
    pencilNew usizeMax countMax N M shape axes grid coords =
      pencilNewPermutedOutcome usizeMax countMax N M shape axes hShape hAxes grid coords hGrid
        hCoords :=
  PencilSpec.Algorithm.Array.Construction.pencilNew_eq usizeMax countMax N M pos shape axes grid
      coords
    hShape hAxes hGrid hCoords

theorem pencilNew_eq_new (usizeMax countMax N M : ℕ) (pos : 0 < usizeMax)
    (shape axes grid coords : List ℕ) (hShape : shape.length = N) (hAxes : axes.length = M)
    (hGrid : grid.length = M) (hCoords : coords.length = M) :
    pencilNew usizeMax countMax N M shape axes grid coords =
      pencilNewOutcome usizeMax countMax N M shape axes hShape hAxes grid coords hGrid hCoords ∧
    pencilNew usizeMax countMax N M shape axes grid coords =
      pencilReconfiguredOutcome usizeMax countMax N M shape axes hShape hAxes grid coords hGrid
        hCoords :=
  PencilSpec.Algorithm.Array.Construction.pencilNew_eq_new usizeMax countMax N M pos shape axes grid
      coords
    hShape hAxes hGrid hCoords

theorem pencilNewDefault_eq (usizeMax countMax N M : ℕ) (pos : 0 < usizeMax)
    (shape grid coords : List ℕ) (hShape : shape.length = N) (hGrid : grid.length = M)
    (hCoords : coords.length = M) : pencilNewDefault usizeMax countMax N M shape grid coords =
      pencilNewDefaultOutcome usizeMax countMax N M shape hShape grid coords hGrid hCoords :=
  PencilSpec.Algorithm.Array.Construction.pencilNewDefault_eq usizeMax countMax N M pos shape grid
      coords
    hShape hGrid hCoords

end ArrayConstruction

namespace IoAgreement
open PencilSpec.Spec.Io.IoPersistence
open PencilSpec.Algorithm.Io.IoControls (hintsValid)
open PencilSpec.Algorithm.Io.IoSession.NamedScan (validName)
open PencilSpec.Algorithm.Io.Agreement PencilSpec.Algorithm.Io.AgreementEntry

variable {n : ℕ} {σ : Type} [NeZero n]

theorem descriptorAgreement_contract (access : Access) (calls : Fin n → Primary) :
    FullDescriptorAgreementContract access (fun s => (calls s).input)
      fun r => gate access.boundary (descriptorAgreement calls r) :=
  PencilSpec.Algorithm.Io.Agreement.descriptorAgreement_contract access calls

theorem descriptorAgreement_ok (calls : Fin n → Primary) (r : Fin n) :
    descriptorAgreement calls r = .ok () ↔
      (∀ s, (calls s).input.localError = none) ∧ Agrees (fun s => (calls s).operation) ∧
      ¬ PublicTotalDescriptorMax < n * (calls 0).input.byteLen ∧
      (∀ s, (calls s).allocates = true) ∧ Agrees fun s => (calls s).input.payload :=
  PencilSpec.Algorithm.Io.AgreementEntry.descriptorAgreement_ok calls r

theorem descriptorAgreement_prepared (access : Access) (calls : Fin n → Primary)
    (operation : Agrees fun s => (calls s).operation)
    (built : ∀ s, (calls s).build.isOk = true)
    (length : Agrees fun s => (calls s).input.payload.length)
    (total : n * (calls 0).input.payload.length ≤ PublicTotalDescriptorMax)
    (allocates : ∀ s, (calls s).allocates = true) :
    ∃ result : Fin n → Gate,
      DescriptorAgreement access (fun s => (calls s).input.payload) result ∧
      ∀ r, (result r).toPreAgreement =
        some (gate access.boundary (descriptorAgreement calls r)) :=
  PencilSpec.Algorithm.Io.AgreementEntry.descriptorAgreement_prepared access calls operation built
    length total allocates

omit [NeZero n] in
theorem hintsOk_iff (maxKey maxVal : ℕ) (hints : List (Bytes × Bytes)) :
    Controls.hintsOk maxKey maxVal none hints = true ↔ hintsValid maxKey maxVal hints :=
  PencilSpec.Algorithm.Io.Agreement.Controls.hintsOk_iff maxKey maxVal hints

theorem agreeControls_contract (calls : Fin n → Controls) :
    OptionsControlAgreementContract (fun s => (calls s).input)
      fun r => gate .fileOpen (agreeControls calls r) :=
  PencilSpec.Algorithm.Io.Agreement.agreeControls_contract calls

theorem agreeControls_ok (calls : Fin n → Controls) (r : Fin n) :
    agreeControls calls r = .ok () ↔
      (∀ s, (calls s).input.localError.isNone = true) ∧
      Agrees (fun s => (calls s).input.sizeBytes) ∧
      ¬ PublicTotalDescriptorMax < n * (calls 0).input.sizeBytes.getD 0 ∧
      (∀ s, (calls s).allocates = true) ∧ Agrees fun s => (calls s).bytes :=
  PencilSpec.Algorithm.Io.AgreementEntry.agreeControls_ok calls r

theorem agreeBytes_eq (bytes : Fin n → Bytes) (r : Fin n) [Decidable (ChunkedByteAgreement bytes)] :
    agreeBytes bytes r = if ChunkedByteAgreement bytes then .ok ()
      else .error .collectiveDescriptorMismatch :=
  PencilSpec.Algorithm.Io.Agreement.agreeBytes_eq bytes r

theorem agreePath_contract (calls : Fin n → CatalogPathInput) :
    CatalogPathAgreementContract calls fun r => gate .fileOpen (agreePath calls r) :=
  PencilSpec.Algorithm.Io.Agreement.agreePath_contract calls

theorem agreeName_contract (access : Access) (names : Fin n → Bytes)
    (valid : ∀ s, validName (names s) = true) (ranks : n ≤ 65536) :
    ∃ result, KeyAgreement (.flatName access) names result ∧
      ∀ r, keyGate access.boundary (agreeName names r) = some (result r) :=
  PencilSpec.Algorithm.Io.Agreement.agreeName_contract access names valid ranks

theorem agreeSessionKey_contract (keys : Fin n → Bytes)
    (limit : ∀ s, (keys s).length ≤ 64 * 1024) : ∃ result, KeyAgreement .hdf5Group keys result ∧
      ∀ r, keyGate .memberAccess (agreeSessionKey keys r) = some (result r) :=
  PencilSpec.Algorithm.Io.Agreement.agreeSessionKey_contract keys limit

theorem entry_run (calls : Fin n → Call)
    (later : Fin n → ExceptT PreAgreementError (StateM σ) Unit) (r : Fin n) (before : σ) :
    (entry calls later r).run before = match gates calls r with
      | .error e => (.error e, before)
      | .ok _ => (later r).run before :=
  PencilSpec.Algorithm.Io.AgreementEntry.entry_run calls later r before

theorem entry_rejected (calls : Fin n → Call)
    (later : Fin n → ExceptT PreAgreementError (StateM σ) Unit) (r : Fin n) (before : σ)
    (boundary : Boundary) (e : PreAgreementError)
    (rejected : fullDescriptorGate .single (fun s => (calls s).descriptor.input) r =
      .rejectBefore boundary e) :
    boundary = .fileOpen ∧ (entry calls later r).run before = (.error e, before) :=
  PencilSpec.Algorithm.Io.AgreementEntry.entry_rejected calls later r before boundary e rejected

theorem gates_uniform (calls : Fin n → Call) (r s : Fin n) (passed : gates calls r = .ok ()) :
    gates calls s = .ok () :=
  PencilSpec.Algorithm.Io.AgreementEntry.gates_uniform calls r s passed

end IoAgreement

namespace IoHeaders
open PencilSpec.Spec.Io.IoPersistence PencilSpec.Algorithm.Io.HeaderDecisions
open PencilSpec.Algorithm.Io.IoChunkedRaw (markerOf)
open PencilSpec.Algorithm.Io.IoFormat (retired)

variable {n : ℕ}

theorem v1_headerDecision (f : V1File) (view : Requested) (sound : f.defect = none)
    (asked : PublicScalarCodes .mpiV1 f.code f.width = .supported → f.matchesView view = true) :
    ∃ o, scalarOutcome (f.read view) = some o ∧
      PublicHeaderDecision .mpiV1 f.code f.width (commitState f.commit) o :=
  PencilSpec.Algorithm.Io.HeaderDecisions.V1File.read_headerDecision f view sound asked

theorem v1_fileContract (f : V1File) (view : Requested)
    (identified : 96 ≤ f.size → f.magicOk = true ∧ f.version = 4)
    (type : PublicScalarCodes .mpiV1 f.code f.width = .supported)
    (asked : f.matchesView view = true) :
    ∃ outcome, failureOutcome (f.read view) = some outcome ∧
      MpiFileContract f.defect (commitState f.commit) outcome :=
  PencilSpec.Algorithm.Io.HeaderDecisions.V1File.read_fileContract f view identified type asked

theorem v1_commitContract (f : V1File) (view : Requested) (sound : f.defect = none)
    (type : PublicScalarCodes .mpiV1 f.code f.width = .supported)
    (asked : f.matchesView view = true) (ranks : f.rank ≠ 0 ∧ f.gridRank ≠ 0) :
    (∃ o, failureOutcome (f.read view) = some o ∧ CommitContract .mpiV1 (commitState f.commit) o) ∧
    (f.size ≤ f.usizeMax → ∃ o, failureOutcome f.catalog = some o ∧
      CommitContract .mpiV1Catalog (commitState f.commit) o) :=
  PencilSpec.Algorithm.Io.HeaderDecisions.V1File.commitContract f view sound type asked ranks

theorem chunked_headerDecision (f : ChunkedHeader)
    (sound : (f.magicOk && f.version == 4 && f.lengthsOk && f.ranksOk && f.tableOk) = true) :
    ∃ o, scalarOutcome f.read = some o ∧
      PublicHeaderDecision .chunked f.code f.width (markerOf f.marker) o :=
  PencilSpec.Algorithm.Io.HeaderDecisions.ChunkedHeader.read_headerDecision f sound

theorem serialHdf5_headerDecision (a : Attributes) (view : Requested) (version : a.version = 4)
    (shapes : a.shapesOk = true) (known : PublicScalarCodes .serialHdf5 view.code view.width =
      .supported)
    (asked : PublicScalarCodes .serialHdf5 a.code a.width = .supported →
      a.matchesView view = true) :
    ∃ o, scalarOutcome (a.readSerial view) = some o ∧
      PublicHeaderDecision .serialHdf5 a.code a.width (commitState a.commit) o :=
  PencilSpec.Algorithm.Io.HeaderDecisions.Attributes.readSerial_headerDecision a view version
    shapes known asked

theorem parallelHdf5_headerDecision [NeZero n] (a : Attributes) (view : Requested)
    (bound : view.extra.length ≤ 1024) (version : a.version = 4) (shapes : a.shapesOk = true)
    (known : PublicScalarCodes .parallelHdf5 view.code view.width = .supported)
    (asked : PublicScalarCodes .parallelHdf5 a.code a.width = .supported →
      a.matchesView view = true) (r : Fin n) :
    ∃ o, scalarOutcome (a.readParallel view r) = some o ∧
      PublicHeaderDecision .parallelHdf5 a.code a.width (commitState a.commit) o :=
  PencilSpec.Algorithm.Io.HeaderDecisions.Attributes.readParallel_headerDecision a view bound
    version shapes known asked r

theorem hdf5_commitContract [NeZero n] (a : Attributes) (view : Requested)
    (bound : view.extra.length ≤ 1024) (asked : a.matchesView view = true)
    (fresh : (retired.lookup a.code).isSome = false) (shapes : a.shapesOk = true) (r : Fin n) :
    ∃ o, failureOutcome (a.readSerial view) = some o ∧
      failureOutcome (a.readParallel view r) = some o ∧
      CommitContract .serialHdf5 (commitState a.commit) o ∧
      CommitContract .parallelHdf5 (commitState a.commit) o :=
  PencilSpec.Algorithm.Io.HeaderDecisions.Attributes.read_commitContract a view bound asked fresh
    shapes r

end IoHeaders

namespace IoScans
open PencilSpec.Spec.Io.IoPersistence PencilSpec.Spec.Io.IoSession
open PencilSpec.Algorithm.Io.IoFormat (Bytes)
open PencilSpec.Algorithm.Io.IoSession.Hdf5TreeWalk (Result)
open PencilSpec.Algorithm.Io.IoSession.NamedScan PencilSpec.Algorithm.Io.IoSession.Protocol
open PencilSpec.Algorithm.Io.IoSession.ScanContracts


theorem scanLoop_eq_scan (c : Container) (left : ℕ) (accepted : List Record) (p : ℕ) :
    scanLoop c left accepted p = (scan c left p (accepted.map fun r => r.fields.name).reverse).map
      fun t => (accepted ++ t.1, t.2) :=
  PencilSpec.Algorithm.Io.IoSession.ScanContracts.scanLoop_eq_scan c left accepted p

theorem scanStep_contract (c : Container) (accepted : List Record) (p : ℕ)
    (reads : (c.atOffset p).headerRead = true ∧ (c.atOffset p).bodyRead = true ∧
      (c.atOffset p).markerRead = true) :
    ∃ outcome result, visible (scanStep c accepted p) = some result ∧
      PublicScalarDecoder .namedMpi (c.atOffset p).fields.typ (c.atOffset p).fields.width
        (recordValid c (accepted.map fun r => r.fields.name).reverse p) outcome ∧
      NamedScanContract accepted ((c.atOffset p).record p) outcome result :=
  PencilSpec.Algorithm.Io.IoSession.ScanContracts.scanStep_contract c accepted p reads

theorem scanStep_headerDecision (c : Container) (accepted : List Record) (p : ℕ) (marker : Marker)
    (reads : (c.atOffset p).headerRead = true ∧ (c.atOffset p).bodyRead = true ∧
      (c.atOffset p).markerRead = true)
    (stored : (marker == .committed) = (c.atOffset p).committed)
    (sound : (c.atOffset p).committed = true →
      recordValid c (accepted.map fun r => r.fields.name).reverse p = true) :
    ∃ outcome result, visible (scanStep c accepted p) = some result ∧
      PublicHeaderDecision .namedMpi (c.atOffset p).fields.typ (c.atOffset p).fields.width marker
        outcome ∧ NamedScanContract accepted ((c.atOffset p).record p) outcome result :=
  PencilSpec.Algorithm.Io.IoSession.ScanContracts.scanStep_headerDecision c accepted p marker reads
    stored sound

theorem checkAppendTarget_reported {c : Container} (i : Index c) (key : String) :
    checkAppendTarget i.records i.tail c.size key.toUTF8.data.toList (some PublicMpiMaxRecords) =
      (appendError PublicMpiMaxRecords true i.store key).map reported ∧
    scanLimitError = reported .catalogDatasetCount :=
  PencilSpec.Algorithm.Io.IoSession.ScanContracts.checkAppendTarget_reported i key

theorem append_commitContract {c : Container} {k p : ℕ} {seen : List Bytes}
    (reach : Prefix c k p seen) (limit : ℕ) (room : k < limit) (marker : Marker)
    (stored : (marker == .committed) = (c.atOffset p).committed) (last : Record)
    (committed : (c.atOffset p).committed = true → inspect c seen p = .advance last c.size)
    (uncommitted : (c.atOffset p).committed = false → inspect c seen p = .stop ∧ p < c.size) :
    ∃ records tail, scanRoot c limit = .ok (records, tail) ∧
      CommitContract .strictNamedTail marker
        ((ensureCompleteTail tail c.size).map fun _ => Failure.invalidTail) :=
  PencilSpec.Algorithm.Io.IoSession.ScanContracts.append_commitContract reach limit room marker
    stored last committed uncommitted

theorem open_identityCheck {S : Type} (backend : Backend) (counter : ℕ) (opts : Options)
    (m : OpenMode) (s : S) (native : Result Unit) :
    IdentityCheck backend (nextSessionId counter).isSome
      (openingError (openResult backend counter opts m s native)) :=
  PencilSpec.Algorithm.Io.IoSession.ScanContracts.open_identityCheck backend counter opts m s native

theorem mpiSession_options (n : ℕ) [NeZero n] (opts : Options) {s : MpiSession}
    (reach : (mpiSessions n opts).Reachable s) :
    MpiOptions opts s.options ∧ s.fixed = opts ∧ decide (s.options = s.fixed) = true :=
  PencilSpec.Algorithm.Io.IoSession.ScanContracts.mpiSession_options n opts reach

end IoScans

namespace IoCollections
open PencilSpec.Spec.Io.IoPersistence PencilSpec.Spec.Io.IoSession
open PencilSpec.Algorithm.Io.IoFormat (Bytes PhysicalDecodePlan CodecValid packView collectionPack)
open PencilSpec.Algorithm.Io.Collections PencilSpec.Algorithm.Io.NamedCollections

variable {N M n count : ℕ} {α E : Type}

theorem prepare_collectionCheck [NeZero n] (calls : Fin n → Call N M count)
    (words : ∀ [NeZero count] s, Words (calls s).primary) (r : Fin n) (result : CollectionResult)
    (preflight : Bool) (countBound : count < 2 ^ 64)
    (returned : checkResult (prepare preflight calls r) = some result) :
    CollectionCheck (fun s => (calls s).communicator) (fun s => (calls s).members) result :=
  PencilSpec.Algorithm.Io.Collections.prepare_collectionCheck calls words r result preflight
    countBound returned

theorem readCollection_contract (plan : PhysicalDecodePlan N) (decode : Bytes → α)
    (width perMember : ℕ) (agreed : Except E Unit) (payload : Except E Bytes)
    (checked cleanup : Except E Unit) (before : Fin count → List α) :
    let run :=
      (readCollection plan decode width perMember agreed payload checked cleanup).run before
    CollectionRead before run.2 (run.1.bind fun _ => payload.map fun packed =>
      decodedMember plan decode packed width perMember before) :=
  PencilSpec.Algorithm.Io.Collections.readCollection_contract plan decode width perMember agreed
    payload checked cleanup before

theorem readCollection_values [NeZero count] (writer reader : PhysicalDecodePlan N)
    (shape : writer.spatial = reader.spatial) (extra : writer.extra = reader.extra)
    (members : ℕ → ℕ → α) {perMember len width cap : ℕ} {encode : α → Bytes} {decode : Bytes → α}
    {packed : Bytes} (size : perMember = writer.logical.prod) (total : perMember * count = len)
    (codec : CodecValid width encode decode) (positive : 0 < cap)
    (written : packView (writer.combined count) encode (collectionPack members perMember) len width
      cap = some packed) (before : Fin count → List α)
    (lengths : ∀ i, (before i).length = perMember) (i : Fin count) {x : Fin N → ℕ} {e : List ℕ}
    (hx : ∀ j, x j < writer.spatial j)
    (he : PencilSpec.Spec.Array.ArrayOps.ValidExtra writer.extra e) :
    (decodedMember reader decode packed width perMember before i)[reader.slot x e]? =
      some (members i.val (writer.slot x e)) :=
  PencilSpec.Algorithm.Io.Collections.readCollection_values writer reader shape extra members size
    total codec positive written before lengths i hx he

theorem exclusiveCreate_contract (flags : OpenFlags)
    (creating : flags = mpiFlags .create ∨ flags = mpiFlags .write ∨ flags = hdf5CreateFlags)
    (blank : α) (works : Bool) (before : Option α) :
    ExclusiveCreateContract before (nativeOpen flags blank works before).1
      (nativeOpen flags blank works before).2 :=
  PencilSpec.Algorithm.Io.NamedCollections.exclusiveCreate_contract flags creating blank works
    before

theorem mpiWrite_contract (count : ℕ) (append : Bool) (key : String) (value : α) (s : Steps)
    (before after : Option (MpiFile α))
    (ok : (mpiWrite count append key value s).run before = (.ok (), after)) :
    NamedCollection (if append then .append else .create) key value (before.map MpiFile.entries)
      (after.map MpiFile.entries) :=
  PencilSpec.Algorithm.Io.NamedCollections.mpiWrite_contract count append key value s before after ok

theorem mpiWrite_refused (count : ℕ) (append : Bool) (key : String) (value : α) (s : Steps)
    (before after : Option (MpiFile α)) (e : NamedError)
    (refused : e = .empty ∨ e = .invalidName ∨ e = .invalidTail ∨ e = .duplicateName)
    (failed : (mpiWrite count append key value s).run before = (.error e, after)) :
    after = before :=
  PencilSpec.Algorithm.Io.NamedCollections.mpiWrite_refused count append key value s before after e
    refused failed

theorem mpiRead_contract (count : ℕ) (key : String) (value : α) (s : Steps)
    (before after : Option (MpiFile α)) (ok : (mpiRead count key s).run before = (.ok value, after)) :
    NamedCollection .read key value (before.map MpiFile.entries) (after.map MpiFile.entries) :=
  PencilSpec.Algorithm.Io.NamedCollections.mpiRead_contract count key value s before after ok

theorem hexLink_injective : Function.Injective hexLink :=
  PencilSpec.Algorithm.Io.NamedCollections.hexLink_injective

theorem hdf5Write_contract (count : ℕ) (append : Bool) (key : String) (value : α) (s : Steps)
    (before after : Option (Hdf5File α)) (linked : ∀ file ∈ before, Linked file)
    (ok : (hdf5Write count append key value s).run before = (.ok (), after)) :
    NamedCollection (if append then .append else .create) key value (before.map entries)
      (after.map entries) ∧ ∀ file ∈ after, Linked file :=
  PencilSpec.Algorithm.Io.NamedCollections.hdf5Write_contract count append key value s before after
    linked ok

theorem hdf5Read_contract (count : ℕ) (key : String) (value : α) (s : Steps)
    (before after : Option (Hdf5File α))
    (ok : (hdf5Read count key s).run before = (.ok value, after)) :
    NamedCollection .read key value (before.map entries) (after.map entries) :=
  PencilSpec.Algorithm.Io.NamedCollections.hdf5Read_contract count key value s before after ok

end IoCollections

namespace IoSerial
open PencilSpec.Spec.Array.Distribution PencilSpec.Spec.Array.ArrayOps
open PencilSpec.Spec.Io.IoPersistence PencilSpec.Algorithm.Io.IoFormat
open PencilSpec.Algorithm.Array.ArrayLayout PencilSpec.Algorithm.Io.SerialPersistence

variable {α : Type} {N M width : ℕ} {encode : α → Bytes} {decode : Bytes → α}

theorem serialPack_image (shape : Fin N → ℕ) (extra : List ℕ) (values : ℕ → α)
    (codec : CodecValid width encode decode) (j : ℕ) (hj : j < width * (dims shape extra).prod) :
    (serialPack encode values (dims shape extra).prod)[j]? =
      some (wireByte (serialDist shape) 1 extra (fun _ => values) encode width j) :=
  PencilSpec.Algorithm.Io.SerialPersistence.serialPack_image shape extra values codec j hj

theorem serial_write_roundTrip (shape : Fin N → ℕ) (extra : List ℕ) (PR : PencilDist N M)
    (same : shape = PR.globalShape) (perm : Equiv.Perm (Fin N)) (values : ℕ → α)
    (codec : CodecValid width encode decode) :
    LogicalPersistenceRoundTrip (serialDist shape) PR extra extra
      (fun _ g e => values (colMajorOffset (dims shape extra)
        (List.ofFn g ++ ((extraEquiv extra).symm e).val)))
      (readFile PR perm extra (wireByte (serialDist shape) 1 extra (fun _ => values) encode width)
        width decode) :=
  PencilSpec.Algorithm.Io.SerialPersistence.serial_write_roundTrip shape extra PR same perm values
    codec

theorem serial_read_roundTrip (PW : PencilDist N M) (perm : Equiv.Perm (Fin N)) (extra : List ℕ)
    (src : (Fin M → ℕ) → ℕ → α) (codec : CodecValid width encode decode) (packed : Bytes)
    (payload : ∀ j < width * (dims PW.globalShape extra).prod,
      packed[j]? = some (wireByte PW perm extra src encode width j)) :
    LogicalPersistenceRoundTrip PW (serialDist PW.globalShape) extra extra
      (readPhysical PW perm extra src)
      (fun _ g e => serialRead decode packed width (colMajorOffset (dims PW.globalShape extra)
        (List.ofFn g ++ ((extraEquiv extra).symm e).val))) :=
  PencilSpec.Algorithm.Io.SerialPersistence.serial_read_roundTrip PW perm extra src codec packed
    payload

end IoSerial

namespace Fft
open PencilSpec.Spec.Fft.DistributedFft PencilSpec.Spec.Fft.DistributedFftExecution
open PencilSpec.Spec.Protocol
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.RouteWalk
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.SingleRun
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.Collection
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.Safety

variable {n m : ℕ} {α : Type}

theorem operationWord_injective {a b : BitVec 32} {t t' o o' : Bool}
    (h : operationWord a t o = operationWord b t' o') : a = b ∧ t = t' ∧ o = o' :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry.operationWord_injective h

theorem collectionHeader_fixes_counts {a b : RankCall} (ha : a.collection = true)
    (ba : a.Bounded) (bb : b.Bounded) (h : a.headerWords = b.headerWords) :
    a.opWord = b.opWord ∧ b.collection = true ∧ a.sources = b.sources ∧
      a.destinations = b.destinations ∧ a.family = b.family :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry.collectionHeader_fixes_counts ha ba bb h

theorem agreed_iff [NeZero n] (w : Fin n → Fin 5 → ℕ) (bound : ∀ r i, w r i < 2 ^ 64) :
    Agreed w ↔ ∀ r, w r = w 0 :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry.agreed_iff w bound

theorem descriptor_fixes_transposeMethod {d e : DescriptorFields}
    (shape : d.shape.length = e.shape.length) (grid : d.grid.length = e.grid.length)
    (axes : d.axes.length = e.axes.length) (h : d.words = e.words) : d.method = e.method :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry.descriptor_fixes_transposeMethod shape grid axes h

theorem halt_synced (j : Job n α) (w : Fin n → Bool) : j.halt ≠ .desync w :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.RouteWalk.halt_synced j w

theorem invoke_contract [NeZero n] (j : Job n α) (x : Fin n → Member α) (ws : Fin n → Ws)
    (structural : ∀ r, j.structural r = none ∨ j.structural r = some .otherPreflight)
    (usable : ∀ r, (ws r).poisoned = false) : Contract j x ws (j.invoke x ws) :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.SingleRun.invoke_contract j x ws structural usable

theorem invoke_rejects_poisoned (j : Job n α) (x : Fin n → Member α) (ws : Fin n → Ws)
    (op : j.run.inPlace = false) {r : Fin n} (poisoned : (ws r).poisoned = true) :
    ∃ errors, j.invoke x ws = .rejected errors :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.SingleRun.invoke_rejects_poisoned j x ws op poisoned

theorem invoke_descriptor_mismatch (j : Job n α) (x : Fin n → Member α) (ws : Fin n → Ws)
    (static : j.static = false) (bad : j.descriptorAgreed = false) :
    j.invoke x ws = .rejected fun _ => .otherPreflight :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.SingleRun.invoke_descriptor_mismatch j x ws static bad

theorem invoke_descriptor_mismatch_contract (j : Job n α) (x : Fin n → Member α)
    (ws : Fin n → Ws) (static : j.static = false) (bad : j.descriptorAgreed = false)
    (usable : ∀ r, (ws r).poisoned = false) :
    ∃ errors, j.invoke x ws = .rejected errors ∧ ∀ r, errors r = .otherPreflight ∧
      RunContract j.run j.kind (j.expected r) (.preflightErr (errors r)) (x r) (x r) (ws r).abs
        (ws r).abs :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.SingleRun.invoke_descriptor_mismatch_contract j x ws static
    bad usable

theorem invoke_agreed_rejection (j : Job n α) (x : Fin n → Member α) (ws : Fin n → Ws)
    (agreed : j.descriptorAgreed = true) (bad : ¬ ∀ r, j.pre x ws r = none) :
    j.invoke x ws = .rejected fun r => (j.pre x ws r).getD .otherPreflight :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.SingleRun.invoke_agreed_rejection j x ws agreed bad

theorem runValidate_uniform_after_begin [NeZero n] {calls : Fin n → RankCall}
    (coll : (calls 0).collection = true) (bounded : ∀ r, (calls r).Bounded)
    (wf : ∀ r, (calls r).WellFormed) (header : Agreed fun s => (calls s).headerWords)
    (plan : Agreed fun s => (calls s).planWords) (descriptor : DescriptorAgrees calls) (r : Fin n) :
    overlapUnsupported (calls r).inPlace (calls r).overlap (calls r).desc.method =
      overlapUnsupported (calls 0).inPlace (calls 0).overlap (calls 0).desc.method :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.Safety.runValidate_uniform_after_begin coll bounded wf header plan descriptor r

theorem runner_refines_carrier [NeZero n] (r : Fin n) :
    (runner (n := n) (α := α)).Refines carrierSystem fun s => inFlightCarrier s r :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.Safety.runner_refines_carrier r

theorem inFlight_hides_poison {x : Fin n → Member α} {ws : Fin n → Ws} {j : Job n α} {l : ℕ}
    (reach : runner.Reachable (.busy x ws j l)) (ip : j.run.inPlace = true) (r : Fin n) :
    physicalCarrier (.busy x ws j l) r = .poisoned ∧
      inFlightCarrier (.busy x ws j l) r = .active j.run.dir :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.Safety.inFlight_hides_poison reach ip r

theorem halt_stage_fault (j : Job n α) {i : ℕ} {c o : Bool} {r : Fin n} {e : ℕ}
    (hi : j.route[i]? = some (.stage c o)) (fault : j.faults.stage r i = some e) :
    j.halt ≠ .success :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.RouteWalk.halt_stage_fault j hi fault

theorem directFinalTransition_writes_dst_after_stage_fault (j : Job n α)
    (hdirect : j.directFinal = true)
    (notC2r : j.kind ≠ .complexToReal)
    (more : 0 < j.transitions)
    (noPanic : ∀ q, j.faults.panicAt j.run.overlap q = none)
    (noTrans : ∀ q, j.faults.transition q = none)
    {r0 : Fin n} {e : ℕ} (fault : j.faults.stage r0 0 = some e) :
    ∃ codes w, j.halt = .failed codes w ∧ ∀ r, w r = true :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.RouteWalk.directFinalTransition_writes_dst_after_stage_fault
    j hdirect notC2r more noPanic noTrans fault

theorem directFinalTransition_failure_preserves_written (j : Job n α)
    (hdirect : j.directFinal = true)
    (notC2r : j.kind ≠ .complexToReal)
    (one : j.transitions = 1) {codes : Fin n → ℕ}
    (calm : j.faults.panicAt j.run.overlap 1 = none)
    (bad : j.faults.transition 1 = some codes) :
    j.halt = .failed codes (fun _ => false) :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.RouteWalk.directFinalTransition_failure_preserves_written
    j hdirect notC2r one calm bad

section Walk
variable {f : Faults n α} {ov : Bool}

theorem stage_error_activates_layout {p : ℕ} {o : Bool} (a : Acc n)
    (clean : ∀ r, a.firstError r = none) {r : Fin n} {e : ℕ} (fault : f.stage r p = some e) :
    (a.stage f p true o).firstError r = some e ∧ (∀ s, (a.stage f p true o).layout s = some p) ∧
      ∀ gs : List Gate, (∀ c o, Gate.stage c o ∈ gs → c = false) → ∀ w,
        walk f ov (p + 1) gs (a.stage f p true o) ≠ .desync w :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.RouteWalk.stage_error_activates_layout a clean fault

theorem walk_transition_priority {p : ℕ} {out : Bool} {gs : List Gate} {a : Acc n}
    {codes : Fin n → ℕ}
    (sync : a.synced = true) (calm : f.panicAt ov p = none) (bad : f.transition p = some codes) :
    walk f ov p (.transition out :: gs) a = .failed codes a.written :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.RouteWalk.walk_transition_priority sync calm bad

end Walk

section Collection
variable [NeZero n] (s : Setup n m α)

theorem fftCollection_refines_spec : (system s).Refines (collectionSystem s.spec) view :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.Safety.fftCollection_refines_spec s

theorem fftCollection_perRank_labelled_refines {l : Label n m} {a b : Machine n m α}
    (reach : (system s).Reachable a) (step : Move s l a b) :
    Simulates s l (view a) (view b) :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.Safety.fftCollection_perRank_labelled_refines s reach step

theorem executing_invoke_not_rejected {b0 b : CBatch n m α} {k : ℕ} (h : k < m)
    (reach : (system s).Reachable (.executing b0 b k)) (errors : Fin n → Error) :
    (s.job ⟨k, h⟩).invoke (b.column ⟨k, h⟩) b.work ≠ .rejected errors :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.Safety.executing_invoke_not_rejected s h reach errors

theorem fftCollection_safety_and_progress :
    (∀ a, (system s).Reachable a → ¬ done a → (system s).Enabled a) ∧
    (∀ x : ℕ → Machine n m α, (system s).Trace x → (system s).Fair x →
      ∃ i, ∀ j ≥ i, done (x j)) ∧
    (∀ t, ¬ (system s).next .aborted t) ∧
    (∀ {b0 b : CBatch n m α} {k : ℕ} (h : k < m) {errors t},
      (system s).Reachable (.executing b0 b k) →
      Move s (.step (.fail ⟨k, h⟩) (.rejected errors)) (.executing b0 b k) t →
      ∃ b', t = .returned b' (.rejected errors) ∧ ∀ r (i : Fin m), k < i.val →
        b'.member r i = b0.member r i) ∧
    (∀ {b : CBatch n m α} {errors}, (system s).Reachable (.returned b (.rejected errors)) →
      ∀ r i, errors r ≠ .peerExecution i) ∧
    (∀ x : ℕ → Runner n α, runner.Trace x → runner.Fair x →
      ∀ i xs ws j l, x i = .busy xs ws j l → ∃ k ≥ i, ∃ y next, x k = .idle y next) ∧
    (∀ (xs : Fin n → Member α) (j : Job n α) (o : Fin n) t, ¬ runner.next (.unwound xs j o) t) ∧
    (∀ {a b : Runner n α} (r : Fin n) (d : ApiDir), runner.Reachable a → runner.Allowed a b →
      inFlightCarrier a r = .poisoned → inFlightCarrier b r ≠ .active d) ∧
    (∀ (j : Job n α) (x : Fin n → Member α) (ws : Fin n → Ws) (site : Site) (r : Fin n),
      j.run.inPlace = false →
      ∃ errors, j.invoke x (Function.update ws r ((ws r).poison site)) = .rejected errors) :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.Safety.fftCollection_safety_and_progress s

end Collection

section Mutations
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.Mutations

theorem m_exec_before_all_preflight :
    (system s1).Reachable (.checking (batch oopWs) 1) ∧
    ∃ f y next errors, (s1.job 0).invoke ((batch oopWs).column 0) (batch oopWs).work =
        .done .success f y next ∧
      memberResult 1 true (fun r => s1.pre ((batch oopWs).update 0 y next) r 1) = some errors ∧
      ¬ (collectionSystem s1.spec).Allowed (view (.checking (batch oopWs) 1))
        (view (.returned ((batch oopWs).update 0 y next) (.rejected errors))) :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.Mutations.m_exec_before_all_preflight

theorem m_skip_inner_agreement :
    (¬ ∃ out, ∀ r, RunContract ipJob.run ipJob.kind (ipJob.expected r) out member
      (skipped ipJob (fun _ => member) (fun _ => ipWs) r) ipWs.abs ipWs.abs) ∧
    (system s2).Reachable (.executing (batch ipWs) (batch ipWs) 0) ∧
    ¬ (collectionSystem s2.spec).Allowed (view (.executing (batch ipWs) (batch ipWs) 0))
      (view (.returned ((batch ipWs).update 0
        (skipped (s2.job 0) ((batch ipWs).column 0) (batch ipWs).work) (batch ipWs).work)
        (.rejected fun _ => .member 0 .stage))) :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.Mutations.m_skip_inner_agreement

theorem m_generic_execute_member_skip_agreement :
    (system s3).Reachable (.executing (batch oopWs) (batch oopWs) 0) ∧
    memberResult 0 false mixed =
      some (fun r => if r = 0 then .member 0 .stage else .peerExecution 0) ∧
    ¬ (collectionSystem s3.spec).Allowed (view (.executing (batch oopWs) (batch oopWs) 0))
      (view (.returned diverged (.rejected fun _ => .member 0 .stage))) :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.Mutations.m_generic_execute_member_skip_agreement

theorem m_panic_collective_recovery :
    (system s4).Reachable (.executing (batch oopWs) (batch oopWs) 0) ∧
    ∃ f y next, (s4.job 0).invoke ((batch oopWs).column 0) (batch oopWs).work =
        .done .oopOverlapPanic f y next ∧
      (system s4).next (.executing (batch oopWs) (batch oopWs) 0) .aborted ∧
      ¬ (collectionSystem s4.spec).Allowed (view (.executing (batch oopWs) (batch oopWs) 0))
        (view (.returned ((batch oopWs).update 0 y next) (.rejected fun _ => .member 0 .peerPanicked))) :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.Mutations.m_panic_collective_recovery

theorem m_descriptor_mismatch_wrong_variant :
    (system s5).Reachable (.ready (batch oopWs)) ∧
    (∀ r, entryAt s5.calls r = some .headerMismatch) ∧
    (system s5).next (.ready (batch oopWs)) (.returned (batch oopWs) (.rejected fun _ => .headerMismatch)) ∧
    ¬ CollectionStep s5.spec .enter (.rejected fun _ => .descriptor) (view (.ready (batch oopWs)))
      (view (.returned (batch oopWs) (.rejected fun _ => .descriptor))) :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.Mutations.m_descriptor_mismatch_wrong_variant

theorem m_early_carrier_commit :
    (runner (n := 2) (α := ℕ)).Reachable (.idle (fun _ => member) fun _ => ipWs) ∧
    ∃ f y, ipJob.invoke (fun _ => member) (fun _ => ipWs) = .done .ipExecErr f y (fun _ => ipWs) ∧
      (∀ r, (y r).carrier = .poisoned) ∧
      ∀ r, ¬ RunContract ipJob.run ipJob.kind (ipJob.expected r) .ipExecErr member
        { y r with carrier := ApiDir.forward.flip |> .active } ipWs.abs ipWs.abs :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.Mutations.m_early_carrier_commit

theorem m_reuse_unusable_workspace_single_run :
    (runner (n := 2) (α := ℕ)).Reachable (.idle (fun _ => member) fun _ => poisonedWs) ∧
    ¬ Obliged reuseJob (fun _ => poisonedWs) ∧
    (∃ f y next, reuseJob.invoke (fun _ => member) (fun _ => poisonedWs) = .done .success f y next) ∧
    (∀ out y next r, ¬ RunContract reuseJob.run reuseJob.kind (reuseJob.expected r) out member y
      poisonedWs.abs next) ∧
    ∃ errors, (single false false .sameType quiet).invoke (fun _ => member) (fun _ => poisonedWs) =
      .rejected errors :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.Mutations.m_reuse_unusable_workspace_single_run

theorem m_fail_mutates_suffix :
    (system s9).Reachable (.executing (batch oopWs) (batch oopWs) 0) ∧
    ∃ f y next errors, (s9.job 0).invoke ((batch oopWs).column 0) (batch oopWs).work =
        .done .oopStageErr f y next ∧
      Move s9 (.step (.fail 0) (.rejected errors)) (.executing (batch oopWs) (batch oopWs) 0)
        (.returned ((batch oopWs).update 0 y next) (.rejected errors)) ∧
      ¬ (collectionSystem s9.spec).Allowed (view (.executing (batch oopWs) (batch oopWs) 0))
        (view (.returned (touchSuffix ((batch oopWs).update 0 y next)) (.rejected errors))) :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.Mutations.m_fail_mutates_suffix

theorem w_collection_member_descriptor_infallible :
    (system s10).Reachable (.executing (batch ipWs) afterFirst 1) ∧
    (∀ errors, (s10.job 1).invoke (afterFirst.column 1) afterFirst.work ≠ .rejected errors) ∧
    (system s10).Reachable (.returned
      (afterFirst.update 1 (fun _ => Completed s10.run member 1) afterFirst.work) .success) :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.Mutations.w_collection_member_descriptor_infallible

theorem w_standalone_descriptor_preempts_resource :
    (runner (n := 2) (α := ℕ)).Reachable (.idle (fun _ => member) fun _ => wrongOwnerWs) ∧
    (inverseJob true false).invoke (fun _ => member) (fun _ => wrongOwnerWs) =
      .rejected (fun _ => .otherPreflight) ∧
    Contract (inverseJob true false) (fun _ => member) (fun _ => wrongOwnerWs)
      ((inverseJob true false).invoke (fun _ => member) (fun _ => wrongOwnerWs)) ∧
    (inverseJob true true).invoke (fun _ => member) (fun _ => wrongOwnerWs) =
      .rejected (fun _ => .unsupported) ∧
    (inverseJob false true).invoke (fun _ => member) (fun _ => wrongOwnerWs) =
      .rejected (fun _ => .workspaceMismatch) ∧
    (inverseJob false true).invoke (fun _ => member) (fun _ => ipWs) =
      .rejected fun _ => .invalidCarrierState :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.Mutations.w_standalone_descriptor_preempts_resource

theorem m_fused_without_descriptor_check :
    (∀ r, standaloneInverseFused r = some .otherPreflight) ∧
    (inverseJob true false).invoke (fun _ => member) (fun _ => wrongOwnerWs) =
      .rejected (fun _ => .otherPreflight) ∧
    (∀ r, standaloneInverseFusedNoDesc r = some .unsupported) ∧
    ¬ CheckedStandaloneCall standaloneWireEncode
        (fun r => (standaloneInverseCalls true false r).standaloneHeader)
        (specDescriptor (standaloneInverseCalls true false))
        (inverseJob true false).run .sameType (inverseJob true false).expected (fun _ => none)
        (.preflightRejected fun r => (standaloneInverseFusedNoDesc r).getD .otherPreflight)
        (fun _ => member) (fun _ => member) (fun _ => wrongOwnerWs.abs) (fun _ => wrongOwnerWs.abs) :=
  PencilSpec.Algorithm.Fft.FftCollectionProtocol.Mutations.m_fused_without_descriptor_check

end Mutations
end Fft
end PencilSpec.Algorithm.ProtocolClaims
