import PencilSpec.Algorithm.ArrayOps
import PencilSpec.Algorithm.P2pOverlap.Progress
import PencilSpec.Algorithm.P2pOverlap.Mutations
import PencilSpec.Algorithm.CollectiveProtocol.Progress
import PencilSpec.Algorithm.CollectiveProtocol.Mutations
import PencilSpec.Algorithm.IoSession.Mutations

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
namespace IoSession
open PencilSpec.Spec.IoSession PencilSpec.Algorithm.IoSession
open PencilSpec.Algorithm.IoSession.Protocol PencilSpec.Algorithm.IoSession.Hdf5TreeWalk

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
end PencilSpec.Algorithm.ProtocolClaims
