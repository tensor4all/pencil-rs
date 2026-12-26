import PencilSpec.Spec.Array.Transpose
import PencilSpec.Spec.Protocol
import PencilSpec.Spec.Fft.DistributedFft

/-! The observable state of single and collection calls: preflight, in-place carriers, workspaces
and fail-stop. -/
namespace PencilSpec.Spec.Fft.DistributedFftExecution

open PencilSpec.Spec.Array PencilSpec.Spec.Fft.FftApi PencilSpec.Spec.Fft.DistributedFft

variable {N n m : ℕ} {α : Type}

/-! ## Single-call transactions -/

inductive CarrierState where
  | active (dir : ApiDir) | poisoned
  deriving DecidableEq

inductive WorkspaceState where
  | usable | unusable
  deriving DecidableEq

structure Workspace where
  owner : ℕ
  inPlaceOnly : Bool
  state : WorkspaceState
  scratch : ℕ
  deriving DecidableEq

structure Member (α : Type) where
  src : α
  dst : α
  carrierOwner : ℕ
  carrier : CarrierState
  deriving DecidableEq

structure Run where
  plan : ℕ
  dir : ApiDir
  inPlace : Bool
  method : Method
  overlap : Bool
  deriving DecidableEq

def OwnershipContract (run : Run) (x : Member α) (ws : Workspace) : Prop :=
  ws.owner = run.plan ∧ (run.inPlace = true → x.carrierOwner = run.plan)

/-- The same-type carrier stores its current payload in `dst`; `src` is an immutable out-of-place
input. -/
def resourceError (run : Run) (sameType : Bool) (x : Member α) (ws : Workspace)
    (structural : Option Error := none) (descriptorReady : Bool := true) : Option Error := by
  letI : Decidable (OwnershipContract run x ws) := by unfold OwnershipContract; infer_instance
  exact if run.inPlace && !sameType then some .unsupported
    else if !descriptorReady then some .otherPreflight
    else if overlapUnsupported run.inPlace run.overlap run.method then some .unsupported
    else if ¬ OwnershipContract run x ws then some .workspaceMismatch
    else if run.inPlace && x.carrier != .active run.dir then some .invalidCarrierState
    else if structural.isSome then structural
    else if !run.inPlace && ws.inPlaceOnly then some .workspaceMismatch else none

def runPreflightError (run : Run) (sameType : Bool) (x : Member α) (ws : Workspace)
    (structural : Option Error) (descriptorReady : Bool) (backend : Provider) (engine : Engine) :
    Option Error :=
  match resourceError run sameType x ws structural descriptorReady with
  | some error => some error
  | none => executionEngineError backend engine

theorem runPreflightError_none_resource {run : Run} {sameType : Bool} {x : Member α}
    {ws : Workspace} {structural : Option Error} {descriptorReady : Bool}
    {backend : Provider} {engine : Engine}
    (h : runPreflightError run sameType x ws structural descriptorReady backend engine = none) :
    resourceError run sameType x ws structural descriptorReady = none := by
  unfold runPreflightError at h
  cases hr : resourceError run sameType x ws structural descriptorReady with
  | some error => simp [hr] at h
  | none => rfl

theorem runPreflightError_none_engine {run : Run} {sameType : Bool} {x : Member α}
    {ws : Workspace} {structural : Option Error} {descriptorReady : Bool}
    {backend : Provider} {engine : Engine}
    (h : runPreflightError run sameType x ws structural descriptorReady backend engine = none) :
    executionEngineError backend engine = none := by
  unfold runPreflightError at h
  cases hr : resourceError run sameType x ws structural descriptorReady with
  | some error => simp [hr] at h
  | none => simpa [hr] using h

@[simp] theorem runPreflightError_serial (run : Run) (sameType : Bool) (x : Member α)
    (ws : Workspace) (structural : Option Error) (descriptorReady : Bool) :
    runPreflightError run sameType x ws structural descriptorReady .cpu serialEngine =
      resourceError run sameType x ws structural descriptorReady := by
  unfold runPreflightError
  cases resourceError run sameType x ws structural descriptorReady with
  | some error => rfl
  | none => simp [executionEngineError, EngineAdmissible, serialEngine]

inductive Execution where
  | sameType | realToComplex | complexToReal (accepted : Bool)
  deriving DecidableEq

inductive RunOutcome where
  | preflightErr (error : Error)
  | success | invalidSpectrum | oopStageErr | oopOverlapPanic | ipExecErr | ipPanic
  deriving DecidableEq

inductive StandaloneOutcome (n : ℕ) where
  | preflightRejected (errors : Fin n → Error)
  | unwound (origin : Fin n)
  | completed (out : RunOutcome)

def Completed (run : Run) (before : Member α) (expected : α) : Member α :=
  { before with dst := expected, carrier := if run.inPlace then .active run.dir.flip else before.carrier }

/-- A failed descriptor agreement may preempt every resource check except the static in-place gate
(`resource_structural_subsumed` covers a structural error). -/
def RunContract (run : Run) (kind : Execution) (expected : α) (outcome : RunOutcome)
    (x y : Member α) (ws next : Workspace) (backend : Provider := .cpu)
    (engine : Engine := serialEngine) : Prop :=
  let err := runPreflightError run (kind == .sameType) x ws none true backend engine
  ws.state = .usable ∧ match outcome with
  | .preflightErr e => (err = some e ∨
      resourceError run (kind == .sameType) x ws none false = some e) ∧
      Transpose.PreflightFailurePreservesState (x, ws) (y, next)
  | _ => err = none ∧ y.src = x.src ∧ y.carrierOwner = x.carrierOwner ∧
      next.owner = ws.owner ∧ next.inPlaceOnly = ws.inPlaceOnly ∧
      match outcome with
      | .success => kind ≠ .complexToReal false ∧ y = Completed run x expected ∧ next.state = .usable
      | .invalidSpectrum => kind = .complexToReal false ∧ y = x ∧ next.state = .usable
      | .oopStageErr => run.inPlace = false ∧ y.carrier = x.carrier ∧ next.state = .usable
      | .oopOverlapPanic => run.inPlace = false ∧ run.overlap = true ∧ y.carrier = x.carrier ∧
          next.state = .unusable
      | .ipExecErr => run.inPlace = true ∧ y.carrier = .poisoned ∧ next.state = .usable
      | .ipPanic => run.inPlace = true ∧ y.carrier = .poisoned
      | .preflightErr _ => False

/-- The agreed standalone preflight retains each rank's diagnostic and the origin of an unwind. -/
def standalonePreflightErrors (run : Run) (kind : Execution) (x : Fin n → Member α)
    (ws : Fin n → Workspace) (structural : Fin n → Option Error) (descriptorReady : Bool)
    (backends : Fin n → Provider := fun _ => .cpu)
    (engines : Fin n → Engine := fun _ => serialEngine) : Option (Fin n → Error) :=
  let loc := fun r => runPreflightError run (kind == .sameType) (x r) (ws r)
    (structural r) descriptorReady (backends r) (engines r)
  if ∀ r, loc r = none then none
  else some fun r => (loc r).getD .otherPreflight

def CheckedStandaloneRun [NeZero n] (run : Run) (kind : Execution)
    (expected : Fin n → α) (structural : Fin n → Option Error) (descriptorReady : Bool)
    (outcome : StandaloneOutcome n) (x y : Fin n → Member α)
    (ws next : Fin n → Workspace) (backends : Fin n → Provider := fun _ => .cpu)
    (engines : Fin n → Engine := fun _ => serialEngine) : Prop :=
  (∀ r, (ws r).state = .usable) ∧
  (∀ r, structural r = none ∨ structural r = some .otherPreflight) ∧
  match outcome with
  | .preflightRejected actual =>
      match standalonePreflightErrors run kind x ws structural descriptorReady backends engines with
      | some errs =>
          actual = errs ∧ ∀ r, Transpose.PreflightFailurePreservesState (x r, ws r) (y r, next r)
      | none => False
  | .unwound o =>
      match standalonePreflightErrors run kind x ws structural descriptorReady backends engines with
      | none => RunContract run kind (expected o) .ipPanic (x o) (y o) (ws o) (next o)
          (backends o) (engines o)
      | some _ => False
  | .completed out =>
      match standalonePreflightErrors run kind x ws structural descriptorReady backends engines with
      | none =>
          (∀ e, out ≠ .preflightErr e) ∧ out ≠ .ipPanic ∧
            ∀ r, RunContract run kind (expected r) out (x r) (y r) (ws r) (next r)
              (backends r) (engines r)
      | some _ => False

/-- An asymmetric stage error still poisons all carriers. -/
inductive RankFailure where
  | localError (code : ℕ) | unwind | peerPanicked
  deriving DecidableEq

def AgreedFailure [NeZero n] (run : Run) (kind : Execution) (expected : Fin n → α)
    (out : RunOutcome) (failure : Fin n → RankFailure) (x y : Fin n → Member α)
    (ws next : Fin n → Workspace) (backends : Fin n → Provider := fun _ => .cpu)
    (engines : Fin n → Engine := fun _ => serialEngine) : Prop :=
  (∀ r, RunContract run kind (expected r) out (x r) (y r) (ws r) (next r)
    (backends r) (engines r)) ∧
  match out with
  | .ipExecErr => ∀ r, ∃ code, failure r = .localError code
  | .oopOverlapPanic => (∃ r, failure r = .unwind) ∧
      ∀ r, failure r = .unwind ∨ failure r = .peerPanicked
  | _ => False

def carrierSystem : Protocol.System CarrierState where
  init c := c = .active .forward
  next c t := ∃ d, c = .active d ∧ (t = .active d.flip ∨ t = .poisoned)

/-- The widened disjunct of `RunContract` still admits every result of a structural
`otherPreflight`. -/
theorem resource_structural_subsumed {run : Run} {sameType : Bool} {x : Member α}
    {ws : Workspace} {e : Error}
    (h : resourceError run sameType x ws (some .otherPreflight) = some e) :
    resourceError run sameType x ws = some e ∨ resourceError run sameType x ws none false = some e := by
  unfold resourceError at h ⊢
  split_ifs at h ⊢ <;> simp_all

private theorem standalonePreflightErrors_apply {run : Run} {kind : Execution}
    {x : Fin n → Member α} {ws : Fin n → Workspace} {structural : Fin n → Option Error}
    {descriptorReady : Bool} {errs : Fin n → Error}
    (h : standalonePreflightErrors run kind x ws structural descriptorReady = some errs)
    (r : Fin n) : errs r =
      (resourceError run (kind == .sameType) (x r) (ws r) (structural r) descriptorReady).getD
        .otherPreflight := by
  simp only [standalonePreflightErrors, runPreflightError_serial] at h
  by_cases hall : ∀ s, resourceError run (kind == .sameType) (x s) (ws s)
      (structural s) descriptorReady = none
  · simp [hall] at h
  · have hfun : (fun s =>
        (resourceError run (kind == .sameType) (x s) (ws s) (structural s) descriptorReady).getD
          .otherPreflight) = errs := by
      simpa [hall] using h
    exact (congrFun hfun r).symm

private theorem resourceError_none_implies_nonstatic {run : Run} {sameType : Bool}
    {x : Member α} {ws : Workspace} {structural : Option Error} {descriptorReady : Bool}
    (h : resourceError run sameType x ws structural descriptorReady = none) :
    (run.inPlace && !sameType) = false := by
  unfold resourceError at h
  split_ifs at h with hstatic <;> simp_all

private theorem resourceError_unready_exact {run : Run} {sameType : Bool}
    {x : Member α} {ws : Workspace} {structural : Option Error}
    (h : (run.inPlace && !sameType) = false) :
    resourceError run sameType x ws structural false = some .otherPreflight := by
  unfold resourceError
  split_ifs <;> simp_all

private theorem resourceError_structural_isSome {run : Run} {sameType : Bool}
    {x : Member α} {ws : Workspace} {e : Error} {ready : Bool} :
    (resourceError run sameType x ws (some e) ready).isSome = true := by
  unfold resourceError
  split_ifs <;> simp_all

private theorem resourceError_structural_subsumed_ready {run : Run} {sameType : Bool}
    {x : Member α} {ws : Workspace} {e : Error} {ready : Bool}
    (h : resourceError run sameType x ws (some .otherPreflight) ready = some e) :
    resourceError run sameType x ws = some e ∨
      resourceError run sameType x ws none false = some e := by
  cases ready with
  | false => cases hip : run.inPlace <;> cases hsk : sameType <;> simp_all [resourceError]
  | true => exact resource_structural_subsumed h

theorem checkedStandaloneRun_refines_runContract [NeZero n]
    (run : Run) (kind : Execution) (expected : Fin n → α)
    (structural : Fin n → Option Error) (descriptorReady : Bool)
    (outcome : StandaloneOutcome n) (x y : Fin n → Member α)
    (ws next : Fin n → Workspace)
    (h : CheckedStandaloneRun run kind expected structural descriptorReady outcome x y ws next) :
    (∀ errors, outcome = .preflightRejected errors →
      ∀ r, RunContract run kind (expected r) (.preflightErr (errors r))
        (x r) (y r) (ws r) (next r)) ∧
    (∀ origin, outcome = .unwound origin →
      RunContract run kind (expected origin) .ipPanic (x origin) (y origin) (ws origin) (next origin)) ∧
    (∀ out, outcome = .completed out →
      ∀ r, RunContract run kind (expected r) out (x r) (y r) (ws r) (next r)) := by
  revert h
  cases outcome with
  | preflightRejected actual =>
    intro h
    simp [CheckedStandaloneRun] at h
    rcases h with ⟨husable, hstructural, hcontract⟩
    refine ⟨?_, fun _ heq => (by cases heq), fun _ heq => (by cases heq)⟩
    rintro errors ⟨⟩
    cases hpre : standalonePreflightErrors run kind x ws structural descriptorReady with
    | none => simp only [hpre] at hcontract
    | some errs =>
      simp only [hpre] at hcontract
      rcases hcontract with ⟨herrors, hpersistent⟩
      intro r
      rw [herrors]
      refine ⟨husable r, ?_, hpersistent r⟩
      have hvalue := standalonePreflightErrors_apply hpre r
      cases herror : resourceError run (kind == .sameType) (x r) (ws r)
          (structural r) descriptorReady with
      | some e =>
        have hreported : resourceError run (kind == .sameType) (x r) (ws r)
            (structural r) descriptorReady = some (errs r) := by
          simpa [show errs r = e by simpa [herror] using hvalue] using herror
        rcases hstructural r with hnone | hother
        · cases descriptorReady
          · right; simpa [hnone] using hreported
          · left; simpa [hnone] using hreported
        · simpa only [runPreflightError_serial] using
            (resourceError_structural_subsumed_ready (by simpa [hother] using hreported))
      | none =>
        have hcode : errs r = .otherPreflight := by simpa [herror] using hvalue
        rcases hstructural r with hnone | hother
        · right
          have hstatic := resourceError_none_implies_nonstatic (by simpa [hnone] using herror)
          simpa [hcode] using (resourceError_unready_exact (run := run)
            (sameType := kind == .sameType) (x := x r) (ws := ws r) (structural := none) hstatic)
        · have hsome := resourceError_structural_isSome (run := run)
            (sameType := kind == .sameType) (x := x r) (ws := ws r) (e := .otherPreflight)
            (ready := descriptorReady)
          rw [hother] at herror; rw [herror] at hsome; cases hsome
  | unwound origin =>
    intro h
    simp [CheckedStandaloneRun] at h
    rcases h with ⟨_, _, hcontract⟩
    refine ⟨fun _ heq => (by cases heq), ?_, fun _ heq => (by cases heq)⟩
    rintro o ⟨⟩
    cases hpre : standalonePreflightErrors run kind x ws structural descriptorReady with
    | none => simp only [hpre] at hcontract; exact hcontract
    | some _ => simp only [hpre] at hcontract
  | completed result =>
    intro h
    simp [CheckedStandaloneRun] at h
    rcases h with ⟨_, _, hcontract⟩
    refine ⟨fun _ heq => (by cases heq), fun _ heq => (by cases heq), ?_⟩
    rintro out ⟨⟩
    cases hpre : standalonePreflightErrors run kind x ws structural descriptorReady with
    | none => simp only [hpre] at hcontract; exact hcontract.2.2
    | some _ => simp only [hpre] at hcontract

theorem checkedStandaloneRun_unusable_rejected [NeZero n]
    (run : Run) (kind : Execution) (expected : Fin n → α)
    (structural : Fin n → Option Error) (descriptorReady : Bool)
    (outcome : StandaloneOutcome n) (x y : Fin n → Member α)
    (ws next : Fin n → Workspace) (r : Fin n)
    (hunusable : (ws r).state = .unusable) :
    ¬ CheckedStandaloneRun run kind expected structural descriptorReady outcome x y ws next := by
  intro h
  exact WorkspaceState.noConfusion (hunusable.symm.trans (h.1 r))

theorem checkedStandaloneRun_invalid_structural_rejected [NeZero n]
    (run : Run) (kind : Execution) (expected : Fin n → α)
    (structural : Fin n → Option Error) (descriptorReady : Bool)
    (outcome : StandaloneOutcome n) (x y : Fin n → Member α)
    (ws next : Fin n → Workspace) (r : Fin n)
    (hinvalid : structural r ≠ none ∧ structural r ≠ some .otherPreflight) :
    ¬ CheckedStandaloneRun run kind expected structural descriptorReady outcome x y ws next := by
  intro h
  rcases h.2.1 r with hnone | hother
  · exact hinvalid.1 hnone
  · exact hinvalid.2 hother

theorem checkedStandaloneRun_pins_structural_before_inPlaceOnly
    [NeZero n] (run overlapRun : Run) (kind : Execution) (r : Fin n)
    (x : Fin n → Member α) (ws : Fin n → Workspace) (structural : Fin n → Option Error)
    (hOut : run.inPlace = false) (hNoOverlap : run.overlap = false)
    (hOwner : (ws r).owner = run.plan) (hInPlaceOnly : (ws r).inPlaceOnly = true)
    (hStructural : structural r = some .otherPreflight)
    (hOverlap : overlapUnsupported overlapRun.inPlace overlapRun.overlap overlapRun.method = true) :
    (standalonePreflightErrors run kind x ws structural true).map (fun errs => errs r) =
        some .otherPreflight ∧
    resourceError run (kind == .sameType) (x r) (ws r) none true = some .workspaceMismatch ∧
    (standalonePreflightErrors overlapRun kind x ws structural true).map
      (fun errs => errs r) = some .unsupported := by
  have hLocal : resourceError run (kind == .sameType) (x r) (ws r)
      (structural r) true = some .otherPreflight := by
    simp [resourceError, OwnershipContract, overlapUnsupported, hOut, hNoOverlap,
      hOwner, hStructural]
  have hLate : resourceError run (kind == .sameType) (x r) (ws r) none true =
      some .workspaceMismatch := by
    simp [resourceError, OwnershipContract, overlapUnsupported, hOut, hNoOverlap,
      hOwner, hInPlaceOnly]
  have hOverlapLocal : resourceError overlapRun (kind == .sameType) (x r) (ws r)
      (structural r) true = some .unsupported := by
    unfold resourceError
    by_cases hStatic : overlapRun.inPlace && !(kind == .sameType)
    · simp [hStatic]
    · simp [hStatic, hOverlap]
  have hMap (run' : Run) (e : Error)
      (hloc : resourceError run' (kind == .sameType) (x r) (ws r) (structural r) true = some e) :
      (standalonePreflightErrors run' kind x ws structural true).map
        (fun errs => errs r) = some e := by
    have hnot : ¬ ∀ s, resourceError run' (kind == .sameType) (x s) (ws s)
        (structural s) true = none := by
      intro hall
      have h := hall r
      rw [hloc] at h
      cases h
    unfold standalonePreflightErrors
    by_cases hall : ∀ s, resourceError run' (kind == .sameType) (x s) (ws s)
        (structural s) true = none
    · exact (hnot hall).elim
    · simp [hall, hloc]
  exact ⟨hMap run .otherPreflight hLocal, hLate,
    hMap overlapRun .unsupported hOverlapLocal⟩

theorem poisoned_never_recovers (dir) : ¬ carrierSystem.Allowed .poisoned (.active dir) := by
  rintro (⟨_, h, _⟩ | h) <;> cases h

theorem poisoned_run_rejected {run : Run} {kind : Execution} {expected : α}
    {outcome} {x y : Member α} {ws next} (ip : run.inPlace = true) (poison : x.carrier = .poisoned)
    (step : RunContract run kind expected outcome x y ws next) : y = x ∧ next = ws := by
  have blocked : resourceError run (kind == .sameType) x ws ≠ none := by
    simp only [resourceError, ip, poison]; split_ifs <;> simp_all
  replace step := step.2
  cases outcome <;> simp only at step
  · exact Prod.mk.inj step.2
  all_goals exact (blocked (runPreflightError_none_resource step.1)).elim

/-- A caller obligation, not a promise that Rust detects a dead workspace. -/
theorem unusable_outside_contract (run : Run) (kind : Execution) (expected : α)
    (outcome x y) (ws next : Workspace) (dead : ws.state = .unusable) :
    ¬ RunContract run kind expected outcome x y ws next := by
  intro h
  exact WorkspaceState.noConfusion (dead.symm.trans h.1)

def ExecutionFor (p : Plan N) (dir : ApiDir) (input : Fin p.extra.prod → Field N)
    (absTol relTol : ℝ) (planes : Fin p.extra.prod → ℕ → Plane) (kind : Execution) : Prop :=
  match p.transform with
  | .c2r a norm | .r2c a norm =>
    match p.transform.direction dir with
    | .forward => kind = .realToComplex
    | .backward => BoundaryStatistics p a norm input planes ∧
      ∃ accepted, kind = .complexToReal accepted ∧
        (accepted = true ↔ SpectrumAccepted (p.full a) p.extra.prod absTol relTol planes)
  | _ => kind = .sameType

/-- Attach a transaction to the concrete transform of the immutable input (or to the old carrier
payload for an in-place call). -/
def SingleRun (p : Plan N) (run : Run) (absTol relTol : ℝ)
    (planes : Fin p.extra.prod → ℕ → Plane) (outcome : RunOutcome)
    (x y : Member (Fin p.extra.prod → Field N)) (ws next : Workspace) : Prop :=
  let input := if run.inPlace then x.dst else x.src
  ValidTransform p ∧ ∃ kind, ExecutionFor p run.dir input absTol relTol planes kind ∧
    RunContract run kind (fun e => globalTransform p run.dir (input e)) outcome x y ws next

/-! ## Collection entry, execution and fail-stop -/

inductive Call where
  | single | collection
  deriving DecidableEq

structure Header where
  call : Call
  operation : ℕ
  family : ℕ
  srcCount : ℕ
  dstCount : ℕ
  deriving DecidableEq

theorem single_collection_disjoint (a b : Header) (ha : a.call = .single)
    (hb : b.call = .collection) : a ≠ b := by
  intro eq; rw [eq, hb] at ha; contradiction

inductive Descriptor where
  | agreed | mismatch | preparationError
  deriving DecidableEq

structure StandaloneHeader where
  call : Call
  operation : ℕ
  spatialRank : ℕ
  topologyRank : ℕ
  descriptorLen : ℕ
  deriving DecidableEq

theorem StandaloneHeader.ext {a b : StandaloneHeader} (hcall : a.call = b.call)
    (hoperation : a.operation = b.operation) (hspatial : a.spatialRank = b.spatialRank)
    (htopology : a.topologyRank = b.topologyRank) (hdescriptor : a.descriptorLen = b.descriptorLen) :
    a = b := by
  cases a
  cases b
  simp_all

/-- The single-call entry agreement completes before `run.validate`. -/
def standaloneEntryError [NeZero n] (headers : Fin n → StandaloneHeader)
    (descriptor : Descriptor) : Option Error :=
  let first := headers 0
  if first.call != .single ∨ ∃ r, headers r != first then some .otherPreflight
  else match descriptor with
    | .agreed => none
    | .mismatch | .preparationError => some .otherPreflight

/-- The operation word must identify direction and all three run flags. -/
def StandaloneOpEncodeInjective (encode : ApiDir → Bool → Bool → Bool → ℕ) : Prop :=
  ∀ d1 i1 t1 o1 d2 i2 t2 o2,
    encode d1 i1 t1 o1 = encode d2 i2 t2 o2 →
      d1 = d2 ∧ i1 = i2 ∧ t1 = t2 ∧ o1 = o2

def StandaloneHeaderConsistent (encode : ApiDir → Bool → Bool → Bool → ℕ)
    (hdr : StandaloneHeader) (run : Run) : Prop :=
  hdr.call = .single ∧
    ∃ timing : Bool, hdr.operation = encode run.dir run.inPlace timing run.overlap

theorem standaloneHeaderConsistent_pins_run
    {encode : ApiDir → Bool → Bool → Bool → ℕ}
    (hInj : StandaloneOpEncodeInjective encode)
    {hdr : StandaloneHeader} {run1 run2 : Run}
    (h1 : StandaloneHeaderConsistent encode hdr run1)
    (h2 : StandaloneHeaderConsistent encode hdr run2) :
    run1.dir = run2.dir ∧ run1.inPlace = run2.inPlace ∧ run1.overlap = run2.overlap := by
  rcases h1 with ⟨_, ⟨t1, h1⟩⟩
  rcases h2 with ⟨_, ⟨t2, h2⟩⟩
  obtain ⟨hdir, hip, _, hov⟩ := hInj _ _ t1 _ _ _ t2 _ (h1.symm.trans h2)
  exact ⟨hdir, hip, hov⟩

def CheckedStandaloneCall [NeZero n] (encode : ApiDir → Bool → Bool → Bool → ℕ)
    (headers : Fin n → StandaloneHeader) (descriptor : Descriptor) (run : Run)
    (kind : Execution) (expected : Fin n → α) (structural : Fin n → Option Error)
    (outcome : StandaloneOutcome n) (x y : Fin n → Member α)
    (ws next : Fin n → Workspace) (backends : Fin n → Provider := fun _ => .cpu)
    (engines : Fin n → Engine := fun _ => serialEngine) : Prop :=
  StandaloneOpEncodeInjective encode ∧
  (standaloneEntryError headers descriptor = none →
    StandaloneHeaderConsistent encode (headers 0) run) ∧
  CheckedStandaloneRun run kind expected structural
    (decide (standaloneEntryError headers descriptor = none)) outcome x y ws next backends engines

inductive CollectionError where
  | headerMismatch | countMismatch | empty | descriptor
  | member (index : ℕ) (error : Error)
  | peerPreflight (index : ℕ) | peerExecution (index : ℕ)
  deriving DecidableEq

/-- Header equality covers operation, family and both counts. The complete plan descriptor is
compared only after the count and empty checks. -/
def entryError [NeZero n] (headers : Fin n → Header) (descriptor : Descriptor)
    (run : Run) (backends : Fin n → Provider := fun _ => .cpu)
    (engines : Fin n → Engine := fun _ => serialEngine) : Option (Fin n → CollectionError) :=
  let first := headers 0
  if first.call ≠ .collection ∨ ∃ r, headers r ≠ first then some fun _ => .headerMismatch
  else if first.srcCount ≠ first.dstCount then some fun _ => .countMismatch
  else match descriptor with
    | .mismatch => some fun _ => .headerMismatch
    | .preparationError => some fun _ => .descriptor
    | .agreed =>
      if overlapUnsupported run.inPlace run.overlap run.method then
        some fun _ => .member 0 .unsupported
      else if ∀ r, executionEngineError (backends r) (engines r) = none then
        if first.srcCount = 0 then some fun _ => .empty else none
      else
        some fun r => .member 0
          ((executionEngineError (backends r) (engines r)).getD .otherPreflight)

def entryErrorAt [NeZero n] (headers : Fin n → Header) (descriptor : Descriptor)
    (run : Run) (backends : Fin n → Provider) (engines : Fin n → Engine) (r : Fin n) :
    Option CollectionError :=
  (entryError headers descriptor run backends engines).map (fun errors => errors r)

structure Batch (n m : ℕ) (α : Type) where
  member : Fin n → Fin m → Member α
  work : Fin n → Workspace

inductive CollectionState (n m : ℕ) (α : Type) where
  | ready (data : Batch n m α)
  | running (data : Batch n m α)
  | returned (data : Batch n m α)
  | aborted

inductive CollectionOp (m : ℕ) where
  | enter | execute | fail (index : Fin m) | panic (index : Fin m)

inductive CollectionOutcome (n : ℕ) where
  | accepted | success | rejected (errors : Fin n → CollectionError) | aborted

structure Collection (n m : ℕ) (α : Type) [NeZero n] where
  run : Run
  headers : Fin n → Header
  count : (headers 0).srcCount = m
  descriptor : Descriptor
  backends : Fin n → Provider
  engines : Fin n → Engine
  checks : Fin n → Fin m → Option Error
  kinds : Fin n → Fin m → Execution
  expected : Fin n → Fin m → α

/-- Instantiate the resource protocol with the same exact logical fields as `SingleRun`. Each rank
observes its projection of the same global result. -/
def CollectionValues [NeZero n] (p : Plan N) (c : Collection n m α)
    (input : Fin m → Fin p.extra.prod → Field N)
    (project : Fin n → (Fin p.extra.prod → Field N) → α)
    (absTol relTol : ℝ) (planes : Fin m → Fin p.extra.prod → ℕ → Plane) : Prop :=
  ValidTransform p ∧ ∀ r i,
    ExecutionFor p c.run.dir (input i) absTol relTol (planes i) (c.kinds r i) ∧
    c.expected r i = project r (fun e => globalTransform p c.run.dir (input i e))

section BatchRun
variable [NeZero n] (c : Collection n m α)

def preflight (b : Batch n m α) (r : Fin n) (i : Fin m) : Option Error :=
  runPreflightError c.run (c.kinds r i == .sameType) (b.member r i) (b.work r) (c.checks r i)
    true (c.backends r) (c.engines r)

def Prepared (b : Batch n m α) : Prop :=
  entryError c.headers c.descriptor c.run c.backends c.engines = none ∧
    (∀ r, (b.work r).state = .usable) ∧ ∀ r i, preflight c b r i = none

def FirstRejected (b : Batch n m α) (i : Fin m) : Prop :=
  (∀ j < i, ∀ r, preflight c b r j = none) ∧ ∃ r, preflight c b r i ≠ none

def memberError (b : Batch n m α) (i : Fin m) (rank : Fin n) : CollectionError :=
  match preflight c b rank i with
  | some e => .member i.val e
  | none => .peerPreflight i.val

/-- In-place failure poisons every rank. A rank whose out-of-place member returned successfully
reports the peer's failure, not its own. -/
def FailedMember (run : Run) (kind : Execution) (expected : α) (index : ℕ)
    (x y : Member α) (ws next : Workspace) (error : CollectionError) : Prop :=
  (run.inPlace = true ∧ (∃ e, error = .member index e) ∧
    RunContract run kind expected .ipExecErr x y ws next) ∨
  (run.inPlace = false ∧ (
    (error = .member index .invalidSpectrum ∧ RunContract run kind expected .invalidSpectrum x y ws next) ∨
    (error = .member index .stage ∧ RunContract run kind expected .oopStageErr x y ws next) ∨
    (error = .peerExecution index ∧ RunContract run kind expected .success x y ws next)))

/-- A member fails before its transaction starts, in place or out of place, with its own preflight
error and the member and workspace unchanged. -/
def PreTransactionFailure (run : Run) (kind : Execution) (expected : α) (index : ℕ)
    (x y : Member α) (ws next : Workspace) (error : CollectionError) : Prop :=
  ∃ e, error = .member index e ∧ RunContract run kind expected (.preflightErr e) x y ws next

/-- Member `k` fails the same way on every rank: either every rank fails before its transaction,
or every rank takes a `FailedMember` outcome. -/
def FailureAt (k : Fin m) (before after : Batch n m α) (errors : Fin n → CollectionError) : Prop :=
  (∃ rank e, errors rank = .member k.val e) ∧
  (∀ r, (∀ i < k, after.member r i = Completed c.run (before.member r i) (c.expected r i) ∧
      c.kinds r i ≠ .complexToReal false) ∧
    ∀ i > k, after.member r i = before.member r i) ∧
  ((∀ r, PreTransactionFailure c.run (c.kinds r k) (c.expected r k) k.val (before.member r k)
      (after.member r k) (before.work r) (after.work r) (errors r)) ∨
    ∀ r, FailedMember c.run (c.kinds r k) (c.expected r k) k.val (before.member r k)
      (after.member r k) (before.work r) (after.work r) (errors r))

inductive CollectionStep : CollectionOp m → CollectionOutcome n →
    CollectionState n m α → CollectionState n m α → Prop where
  | entryFailure {b errors}
      (bad : entryError c.headers c.descriptor c.run c.backends c.engines = some errors) :
      CollectionStep .enter (.rejected errors) (.ready b) (.returned b)
  | memberFailure {b i}
      (ok : entryError c.headers c.descriptor c.run c.backends c.engines = none)
      (bad : FirstRejected c b i) :
      CollectionStep .enter (.rejected (memberError c b i)) (.ready b) (.returned b)
  | begin {b} (ok : Prepared c b) : CollectionStep .enter .accepted (.ready b) (.running b)
  | success {b b'} (ok : Prepared c b) (done : ∀ r i,
      RunContract c.run (c.kinds r i) (c.expected r i) .success (b.member r i)
        (b'.member r i) (b.work r) (b'.work r)) :
      CollectionStep .execute .success (.running b) (.returned b')
  | fail {b b' k errors} (ok : Prepared c b) (bad : FailureAt c k b b' errors) :
      CollectionStep (.fail k) (.rejected errors) (.running b) (.returned b')
  | panic {b k} (ok : Prepared c b) (prior : ∀ r, ∀ i < k, c.kinds r i ≠ .complexToReal false) :
      CollectionStep (.panic k) .aborted (.running b) .aborted

/-- A member of a `Prepared` batch passed its preflight, so its failure before the transaction is
`otherPreflight` and changes nothing. -/
theorem prepared_member_preflightErr {b : Batch n m α} (ok : Prepared c b) (r : Fin n)
    (k : Fin m) {error : CollectionError} {y : Member α} {next : Workspace}
    (h : PreTransactionFailure c.run (c.kinds r k) (c.expected r k) k.val (b.member r k) y
      (b.work r) next error) :
    error = .member k.val .otherPreflight ∧ y = b.member r k ∧ next = b.work r := by
  have pass := runPreflightError_none_resource (ok.2.2 r k)
  obtain ⟨e, rfl, -, err, same⟩ := h
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj same
  simp only [runPreflightError_serial] at err
  unfold resourceError at pass err
  refine ⟨?_, rfl, rfl⟩
  rcases err with err | err <;> split_ifs at pass err <;> simp_all

def collectionSystem : Protocol.System (CollectionState n m α) where
  init s := ∃ b, s = .ready b ∧ ∀ r, (b.work r).state = .usable
  next s t := ∃ op out, CollectionStep c op out s t

theorem aborted_terminal (t) : ¬ (collectionSystem c).next .aborted t := by
  rintro ⟨_, _, step⟩; cases step

theorem panic_reachable (b : Batch n m α) (ok : Prepared c b) (k : Fin m)
    (prior : ∀ r, ∀ i < k, c.kinds r i ≠ .complexToReal false) :
    (collectionSystem c).Reachable .aborted := by
  have start : (collectionSystem c).Reachable (.ready b) :=
    (collectionSystem c).initial ⟨b, rfl, ok.2.1⟩
  have running := (collectionSystem c).advance start ⟨_, _, .begin ok⟩
  exact (collectionSystem c).advance running ⟨_, _, .panic (k := k) ok prior⟩

end BatchRun
end PencilSpec.Spec.Fft.DistributedFftExecution
