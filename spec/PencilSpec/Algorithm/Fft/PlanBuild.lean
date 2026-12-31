import PencilSpec.Algorithm.Fft.PlanRequest
import PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry

/-! `build_core`: the collective plan constructor over all ranks. -/
namespace PencilSpec.Algorithm.Fft.PlanBuild

open PencilSpec.Algorithm.Array.TransposeDistributed (Pencil)
open PencilSpec.Spec.Fft.Dft PencilSpec.Spec.Fft.FftApi PencilSpec.Spec.Fft.DistributedFft
open DistributedFftRoute.StageRoute (StageLayout RouteStage StageValid Chained)
open DistributedFftRoute.StageTransitions (Transition classify)
open DistributedFftRoute.StageFold (stageFold foldDims)
open DistributedFftRoute.UnifiedBuildRoute (RouteParts unifiedBuildRoute unifiedBuildRoute_sameType)
open DistributedFftRoute.RouteExecution (orientationOf transverse_perm_none)
open DistributedFftRoute.StorageRoute
open FftCollectionProtocol.WireEntry (DescriptorFields Agreed agreed_iff backendWords countWord
  countWord_lt)
open R2rRequest (r2rPrepareValidate opAccepts PrepareFailure checkedLogicalDftLen_isSome_iff)
open PlanRequest

variable {N M n : ℕ}

/-! ## The arguments of one rank -/

/-- One rank's constructor call; `coord` is its place in the process grid. -/
structure Call (N M : ℕ) where
  input : Pencil N M
  coord : Fin M → ℕ
  extra : List ℕ
  axes : List ℤ
  shape : Option (List ℕ)
  family : Family
  method : Method
  permuteDims : Bool
  scalarWidth : ℕ
  /-- Whether an R2R or DHT plan transforms complex values. -/
  complexValues : Bool
  /-- The caller's engine, or the error of its setup. -/
  engine : Except Error Engine

/-- `classify_engine`: a broken engine, then two thread pools. -/
def classifyEngine (e : Engine) : Except Error Provider :=
  if e.broken then .error .otherPreflight
  else if ¬ EngineAdmissible e then .error .unsupported
  else .ok e.provider

/-- The local result that is agreed first: the request, then the engine. -/
def Call.resolve (c : Call N M) : Except Error (Request N × Provider) :=
  (resolveRequest c.input.globalShape c.axes c.shape c.family).bind fun q =>
    c.engine.bind fun e => (classifyEngine e).map fun b => (q, b)

def kindWord : R2rKind → ℕ
  | .dctI => 0 | .dctII => 1 | .dctIII => 2 | .dctIV => 3
  | .dstI => 4 | .dstII => 5 | .dstIII => 6 | .dstIV => 7

def fftNormWord : FftNorm → ℕ
  | .backward => 0 | .forward => 1 | .ortho => 2

/-- `build_descriptor`. It sends the set of transformed axes, not their listed order. -/
def descriptor (c : Call N M) (q : Request N) (b : Provider) : DescriptorFields where
  shape := List.ofFn c.input.globalShape
  grid := List.ofFn c.input.parts
  extra := c.extra
  scalarWidth := c.scalarWidth
  axes := List.ofFn fun a => if a ∈ q.listed then
    (match q.transform with | .r2r kind _ => 2 + kindWord (kind a) | .dht _ => 10 | _ => 1) else 0
  values := match q.transform with
    | .c2c _ => (1, 1)
    | .r2c .. => (2, 1)
    | .c2r .. => (1, 2)
    | _ => if c.complexValues then (2, 2) else (1, 1)
  realAxis := match q.transform.realAxis with | some a => a.val | none => 0
  realLen := match q.transform.realAxis with | some a => q.full a | none => 0
  norm := match q.transform with
    | .c2c x | .r2c _ x | .c2r _ x => fftNormWord x
    | .r2r _ x | .dht x => if x = .inverse then 1 else 0
  method := c.method
  permute := c.permuteDims
  backend := backendWords b
  tag := 0x0000120011001100

/-! ## Agreements -/

/-- One rank-local result of an agreement in `build_transitions`. An identity transition has none,
a local transition has one, and a distributed transition has four: forward plan, forward
workspace requirements, backward plan and backward workspace requirements
(`distributed.rs::build_transitions`, `distributed.rs::build_one_distributed`). -/
inductive TransitionGate where
  | local
  | forwardPlan
  | forwardRequirements
  | backwardPlan
  | backwardRequirements
  deriving DecidableEq

/-- The gates of one transition kind: none for identity, one for local, four for distributed. -/
def transitionGates : Transition → List TransitionGate
  | .identity => []
  | .local => [.local]
  | .distributed => [.forwardPlan, .forwardRequirements, .backwardPlan, .backwardRequirements]

/-- The right-hand side of `transitionGates` in program order: `local` and the four distributed
gates never share a slot. -/
def gateOrder : List TransitionGate :=
  [.local, .forwardPlan, .forwardRequirements, .backwardPlan, .backwardRequirements]

/-- The transition kind at slot `slot`: slot `0` is the initial transition from the input layout to
`initialTarget`; slot `i > 0` joins stage `i - 1`'s output to stage `i`'s output, with stage `i`'s
distributed flag. -/
def transitionKindAt (parts : RouteParts N M) (slot : ℕ) : Option Transition :=
  match parts.stages with
  | [] => none
  | first :: _ =>
    if slot = 0 then some (classify { first with output := parts.initialTarget })
    else match parts.stages[slot - 1]?, parts.stages[slot]? with
      | some prev, some cur => some (classify { cur with source := prev.output })
      | _, _ => none


/-- `agree_result`: a rank keeps its own error, and its peers report the shared failure. -/
noncomputable def agreeResult {α : Type} (results : Fin n → Except Error α) (r : Fin n) :
    Except Error α := by
  classical exact
  if ∀ q, ∃ a, results q = .ok a then results r
  else match results r with
    | .error e => .error e
    | .ok _ => .error .otherPreflight

/-- What the model does not compute: whether a rank can build its descriptor, the allocations of its
route, the local preparation, the layout columns and transition vectors, and the construction of
the transposes. A failing step may carry any error. `prepareSetup` holds the pre-validation faults
of `prepare_stages` (allocation, stage layout check, `Fold::new` including its `fold_dims` overflow
reported as `.invalidAxes`) and `real::prepare_boundary`; `prepareWarm` holds the post-validation
warm-up faults (`initialized_vec`, tenferro warm-up). `transitionFault rank slot gate` is the
rank-local result of gate `gate` at transition slot `slot` (`0` the initial transition, `i > 0`
between stage `i - 1` and stage `i`); identity transitions have no gate, local transitions one and
distributed transitions four (`TransitionGate`). -/
structure Resources (n : ℕ) where
  usizeMax : ℕ
  descriptor : Fin n → Bool
  route : Fin n → Option Error
  prepareSetup : Fin n → Option Error
  prepareWarm : Fin n → Option Error
  initialLayouts : Fin n → Option Error
  transitionLayouts : Fin n → Option Error
  initialVec : Fin n → Option Error
  routeVec : Fin n → Option Error
  transitionFault : Fin n → ℕ → TransitionGate → Option Error

/-- `build_route` on one rank. Rust checks the geometry before it reads the axes. -/
def Call.route [NeZero N] (c : Call N M) (q : Request N) (fault : Option Error) :
    Except Error (RouteParts N M) :=
  match geometryError (layoutOf c.input) with
  | some e => .error e
  | none =>
    match fault with
    | some e => .error e
    | none =>
      if ne : q.listed ≠ [] then
        match unifiedBuildRoute (layoutOf c.input) q.listed ne (orientationOf q.transform)
            (q.full (q.listed.getLast ne)) c.permuteDims with
        | some parts => .ok parts
        | none => .error .otherPreflight
      else .error .otherPreflight

lemma route_ok [NeZero N] (c : Call N M) (q : Request N) (fault : Option Error)
    (parts : RouteParts N M) : c.route q fault = .ok parts ↔
      geometryError (layoutOf c.input) = none ∧ fault = none ∧ ∃ ne : q.listed ≠ [],
        unifiedBuildRoute (layoutOf c.input) q.listed ne (orientationOf q.transform)
          (q.full (q.listed.getLast ne)) c.permuteDims = some parts := by
  unfold Call.route
  cases geometryError (layoutOf c.input) with
  | some => simp
  | none =>
    cases fault with
    | some => simp
    | none =>
      by_cases ne : q.listed ≠ []
      · simp only [ne, not_false_eq_true, ↓reduceDIte, true_and, exists_true_left, ne_eq]
        split <;> simp_all
      · simp [ne]

/-- The R2R operation of an axis; the other families have no length check. -/
def stageKind (t : Transform N) (a : Fin N) : Option R2rKind :=
  match t with
  | .r2r kind _ => some (kind a)
  | _ => none

/-- The route parts of rank `s` when its request and route succeeded. -/
noncomputable def routePartsAt [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (s : Fin n) : Option (RouteParts N M) :=
  match (calls s).resolve with
  | .error _ => none
  | .ok q =>
    match (calls s).route q.1 (res.route s) with
    | .error _ => none
    | .ok parts => some parts

/-- The transition kind of rank `s` at `slot`, when its route succeeded. -/
noncomputable def routeKindAt [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (s : Fin n) (slot : ℕ) : Option Transition :=
  match routePartsAt calls res s with
  | none => none
  | some parts => transitionKindAt parts slot

/-- The maximum number of transition slots over all ranks. -/
noncomputable def maxTransitionSlots [NeZero N] (calls : Fin n → Call N M)
    (res : Resources n) : ℕ :=
  Finset.univ.sup fun s =>
    match routePartsAt calls res s with
    | some parts => parts.stages.length
    | none => 0

/-- Whether the rank-local kind runs gate `gate`. -/
def gateActiveAt (kind : Option Transition) (gate : TransitionGate) : Bool :=
  match kind with
  | none => false
  | some k => decide (gate ∈ transitionGates k)

/-- The ordered transition agreement events of `count` slots starting at `start`. -/
def transitionEvents (start count : ℕ) : List (ℕ × TransitionGate) :=
  (List.range count).flatMap fun i => gateOrder.map fun gate => (start + i, gate)

/-- The rank-local result of gate `gate` at slot `slot`, before it is agreed. -/
noncomputable def gateLocal [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (s : Fin n) (slot : ℕ) (gate : TransitionGate) : Except Error Unit :=
  if gateActiveAt (routeKindAt calls res s slot) gate then
    match res.transitionFault s slot gate with
    | some e => .error e
    | none => .ok ()
  else .ok ()

/-- One transition agreement event: skipped when no rank runs the gate. -/
noncomputable def checkGate [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (r : Fin n) (slot : ℕ) (gate : TransitionGate) : Except Error Unit :=
  if (List.finRange n).any (fun s => gateActiveAt (routeKindAt calls res s slot) gate) then
    agreeResult (fun s => gateLocal calls res s slot gate) r
  else .ok ()

/-- Runs ordered transition agreement events, stopping at the first failure. -/
noncomputable def checkGates [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (r : Fin n) : List (ℕ × TransitionGate) → Except Error Unit
  | [] => .ok ()
  | (slot, gate) :: rest =>
    match checkGate calls res r slot gate with
    | .error e => .error e
    | .ok () => checkGates calls res r rest

/-- `agree_result` over one resource fault. -/
noncomputable def agreeFault {n : ℕ} (fault : Fin n → Option Error) (r : Fin n) :
    Except Error Unit :=
  agreeResult (fun s => match fault s with
    | some e => .error e
    | none => .ok ()) r

/-- `build_core`'s local preparation on one rank. `setup` holds the faults of `prepare_stages` and
`real::prepare_boundary` and `warm` the warm-up faults; the R2R length and fold-length loop
(`check_stage_lengths`) sits between them. -/
noncomputable def Call.prepare (c : Call N M) (q : Request N) (parts : RouteParts N M)
    (usizeMax : ℕ) (setup warm : Option Error) : Except Error Unit :=
  match setup with
  | some e => .error e
  | none =>
    match r2rPrepareValidate usizeMax (parts.stages.map fun s =>
        (stageFold ((onGrid c.input s.output).layout c.coord) s.axis c.extra.prod,
          stageKind q.transform s.axis)) with
    | some f => .error f.toError
    | none => match warm with
      | some e => .error e
      | none => .ok ()

/-- `agree_plan_header` under `operation`: `OPERATION_PLAN` (`138`) or `OPERATION_PREPARE` (`139`). -/
def HeaderAgreesOp [NeZero n] (calls : Fin n → Call N M) (operation : ℕ) : Prop :=
  Agreed fun s => ![6, operation, countWord N, countWord M,
    countWord (2 * N + M + (calls s).extra.length + 13)]

/-- `agree_plan_header` with `OPERATION_PLAN`. -/
def HeaderAgrees [NeZero n] (calls : Fin n → Call N M) : Prop :=
  HeaderAgreesOp calls 138

lemma headerAgreesOp_iff [NeZero n] (calls : Fin n → Call N M) (operation : ℕ)
    (hoperation : operation < 2 ^ 64) : HeaderAgreesOp calls operation ↔
    ∀ s, countWord (2 * N + M + (calls s).extra.length + 13) =
      countWord (2 * N + M + (calls 0).extra.length + 13) := by
  unfold HeaderAgreesOp
  refine (agreed_iff _ fun s i => ?_).trans (forall_congr' fun s =>
      ⟨fun h => congrFun h 4, fun h => ?_⟩)
  · fin_cases i <;> first | exact hoperation | exact countWord_lt _ | norm_num
  · simp only [h]

lemma headerAgrees_iff [NeZero n] (calls : Fin n → Call N M) : HeaderAgrees calls ↔
    ∀ s, countWord (2 * N + M + (calls s).extra.length + 13) =
      countWord (2 * N + M + (calls 0).extra.length + 13) :=
  (headerAgreesOp_iff calls 138 (by norm_num))

lemma headerAgreesOp_congr [NeZero n] (calls : Fin n → Call N M) {a b : ℕ}
    (ha : a < 2 ^ 64) (hb : b < 2 ^ 64) :
    HeaderAgreesOp calls a ↔ HeaderAgreesOp calls b := by
  rw [headerAgreesOp_iff calls a ha, headerAgreesOp_iff calls b hb]

/-- `build_core` as seen by rank `r`: the request, route, stored descriptor and provider. The
header, resolve, descriptor, route, `OPERATION_PREPARE` header, preparation, layout-column,
transition-vector and per-transition agreements run in program order and stop at the first
failure. The `OPERATION_PREPARE` header differs from the first header only in its operation
word, so it cannot fail once `HeaderAgrees` holds (`headerAgreesOp_congr`): within one API call
it has no error of its own. -/
noncomputable def buildCore [NeZero n] [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (r : Fin n) : Except Error (Request N × RouteParts N M × DescriptorFields × Provider) := by
  classical exact
  if ¬ HeaderAgrees calls then .error .otherPreflight
  else (agreeResult (fun s => (calls s).resolve) r).bind fun q =>
    if ¬ ∀ s, res.descriptor s then .error .otherPreflight
    else if ¬ ∀ s, ((calls s).resolve.map fun q => (descriptor (calls s) q.1 q.2).words) =
        (calls 0).resolve.map fun q => (descriptor (calls 0) q.1 q.2).words then
      .error .otherPreflight
    else (agreeResult (fun s => (calls s).resolve.bind fun q =>
        (calls s).route q.1 (res.route s)) r).bind fun parts =>
      if ¬ HeaderAgreesOp calls 139 then .error .otherPreflight
      else (agreeResult (fun s => (calls s).resolve.bind fun q =>
          ((calls s).route q.1 (res.route s)).bind fun parts =>
            (calls s).prepare q.1 parts res.usizeMax (res.prepareSetup s) (res.prepareWarm s)) r).bind fun _ =>
        (agreeFault res.initialLayouts r).bind fun _ =>
          (agreeFault res.initialVec r).bind fun _ =>
            (checkGates calls res r (transitionEvents 0 1)).bind fun _ =>
              (agreeFault res.transitionLayouts r).bind fun _ =>
                (agreeFault res.routeVec r).bind fun _ =>
                  (checkGates calls res r (transitionEvents 1 (maxTransitionSlots calls res - 1))).bind fun _ =>
                    .ok (q.1, parts, descriptor (calls r) q.1 q.2, q.2)

/-! ## When a build succeeds -/

lemma bind_ok {α β : Type} (x : Except Error α) (f : α → Except Error β) (b : β) :
    x.bind f = .ok b ↔ ∃ a, x = .ok a ∧ f a = .ok b := by
  cases x <;> simp [Except.bind]

lemma map_ok {α β : Type} (x : Except Error α) (f : α → β) (b : β) :
    x.map f = .ok b ↔ ∃ a, x = .ok a ∧ f a = b := by
  cases x <;> simp [Except.map]

lemma agreeResult_ok {α : Type} (results : Fin n → Except Error α) (r : Fin n) (a : α) :
    agreeResult results r = .ok a ↔ (∀ q, ∃ a, results q = .ok a) ∧ results r = .ok a := by
  unfold agreeResult
  split_ifs with h
  · exact ⟨fun e => ⟨h, e⟩, fun e => e.2⟩
  · refine ⟨fun e => ?_, fun e => absurd e.1 h⟩
    split at e <;> cases e

lemma agreeResult_all {α : Type} {results : Fin n → Except Error α}
    (h : ∀ q, ∃ a, results q = .ok a) (r : Fin n) : agreeResult results r = results r := by
  unfold agreeResult; exact ite_eq_left h

/-- A failed agreement: the failing rank keeps its error, a peer reports the shared one. -/
lemma agreeResult_error {α : Type} {results : Fin n → Except Error α}
    (h : ∃ s e, results s = .error e) (r : Fin n) :
    agreeResult results r = .error (match results r with
      | .error e => e
      | .ok _ => .otherPreflight) := by
  have : ¬ ∀ s, ∃ a, results s = .ok a := fun all => by
    obtain ⟨s, e, hs⟩ := h; obtain ⟨a, ha⟩ := all s; rw [hs] at ha; cases ha
  unfold agreeResult
  rw [ite_eq_right this]
  cases results r <;> rfl

lemma agreeFault_ok {n : ℕ} (fault : Fin n → Option Error) (r : Fin n) :
    agreeFault fault r = .ok () ↔ ∀ s, fault s = none := by
  unfold agreeFault
  rw [agreeResult_ok]
  constructor
  · rintro ⟨all, -⟩ s
    obtain ⟨a, ha⟩ := all s
    cases h : fault s with
    | none => rfl
    | some e => simp [h] at ha
  · intro h
    constructor
    · intro s; refine ⟨(), ?_⟩; simp [h s]
    · simp [h r]

lemma agreeFault_error {n : ℕ} {fault : Fin n → Option Error}
    (bad : ∃ s e, fault s = some e) (r : Fin n) :
    agreeFault fault r = .error (match fault r with
      | some e => e
      | none => .otherPreflight) := by
  have h : ∃ s e, (match fault s with
      | some e => (Except.error e : Except Error Unit)
      | none => .ok ()) = .error e := by
    obtain ⟨s, e, hs⟩ := bad
    exact ⟨s, e, by simp [hs]⟩
  unfold agreeFault
  rw [agreeResult_error h r]
  cases fault r <;> rfl

lemma routePartsAt_eq_some [NeZero N] {calls : Fin n → Call N M} {res : Resources n}
    {s : Fin n} {q : Request N × Provider} {parts : RouteParts N M}
    (resolve : (calls s).resolve = .ok q)
    (route : (calls s).route q.1 (res.route s) = .ok parts) :
    routePartsAt calls res s = some parts := by
  unfold routePartsAt
  rw [resolve]
  dsimp only
  rw [route]

lemma routeKindAt_eq_of [NeZero N] {calls : Fin n → Call N M} {res : Resources n}
    {s : Fin n} {parts : RouteParts N M} (h : routePartsAt calls res s = some parts)
    (slot : ℕ) : routeKindAt calls res s slot = transitionKindAt parts slot := by
  unfold routeKindAt
  rw [h]

lemma gateActiveAt_eq_true_iff {kind : Option Transition} {gate : TransitionGate} :
    gateActiveAt kind gate = true ↔ ∃ k, kind = some k ∧ gate ∈ transitionGates k := by
  cases kind with
  | none => simp [gateActiveAt]
  | some k => simp [gateActiveAt]

lemma gateLocal_eq_ok_iff [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (s : Fin n) (slot : ℕ) (gate : TransitionGate) :
    gateLocal calls res s slot gate = .ok () ↔
      gateActiveAt (routeKindAt calls res s slot) gate = true →
        res.transitionFault s slot gate = none := by
  unfold gateLocal
  cases h : gateActiveAt (routeKindAt calls res s slot) gate with
  | false => simp
  | true =>
    cases hf : res.transitionFault s slot gate <;> simp

lemma checkGate_ok_iff [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (r : Fin n) (slot : ℕ) (gate : TransitionGate) :
    checkGate calls res r slot gate = .ok () ↔
      ∀ s, gateActiveAt (routeKindAt calls res s slot) gate = true →
        res.transitionFault s slot gate = none := by
  unfold checkGate
  by_cases h : (List.finRange n).any
      (fun s => gateActiveAt (routeKindAt calls res s slot) gate) = true
  · rw [ite_eq_left h, agreeResult_ok]
    constructor
    · rintro ⟨all, -⟩ s hs
      obtain ⟨a, ha⟩ := all s
      exact (gateLocal_eq_ok_iff calls res s slot gate).mp ha hs
    · intro hall
      constructor
      · intro s
        refine ⟨(), (gateLocal_eq_ok_iff calls res s slot gate).mpr ?_⟩
        exact hall s
      · rw [gateLocal_eq_ok_iff]; exact hall r
  · rw [ite_eq_right h]
    constructor
    · intro _ s hs
      exact absurd (List.any_eq_true.mpr ⟨s, List.mem_finRange s, hs⟩) h
    · intro _; rfl

lemma checkGates_ok_iff [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (r : Fin n) (events : List (ℕ × TransitionGate)) :
    checkGates calls res r events = .ok () ↔
      ∀ e ∈ events, checkGate calls res r e.1 e.2 = .ok () := by
  induction events with
  | nil => simp [checkGates]
  | cons ev rest ih =>
    obtain ⟨slot, gate⟩ := ev
    unfold checkGates
    cases h : checkGate calls res r slot gate with
    | error e => simp [h]
    | ok u =>
      cases u
      simp [h, ih]

lemma transitionKindAt_slot_lt {parts : RouteParts N M} {slot : ℕ} {kind : Transition}
    (h : transitionKindAt parts slot = some kind) : slot < parts.stages.length := by
  rcases hs : parts.stages with _ | ⟨first, rest⟩
  · unfold transitionKindAt at h
    simp [hs] at h
  · unfold transitionKindAt at h
    simp only [hs] at h
    by_cases h0 : slot = 0
    · subst h0; simp
    · rw [ite_eq_right h0] at h
      by_contra hlt
      have hnone : (first :: rest)[slot]? = none :=
        List.getElem?_eq_none (Nat.le_of_not_lt hlt)
      simp [hnone] at h

lemma stages_length_le_maxTransitionSlots [NeZero n] [NeZero N]
    {calls : Fin n → Call N M} {res : Resources n} {s : Fin n} {parts : RouteParts N M}
    (h : routePartsAt calls res s = some parts) :
    parts.stages.length ≤ maxTransitionSlots calls res := by
  unfold maxTransitionSlots
  have hs : (fun s => match routePartsAt calls res s with
      | some parts => parts.stages.length
      | none => 0) s = parts.stages.length := by simp [h]
  rw [← hs]
  exact Finset.le_sup (f := fun s => match routePartsAt calls res s with
    | some parts => parts.stages.length
    | none => 0) (Finset.mem_univ s)

lemma gate_mem_gateOrder {kind : Transition} {gate : TransitionGate}
    (h : gate ∈ transitionGates kind) : gate ∈ gateOrder := by
  cases kind <;> cases gate <;> simp_all [transitionGates, gateOrder]

lemma mem_transitionEvents {start count slot : ℕ} {gate : TransitionGate} :
    (slot, gate) ∈ transitionEvents start count ↔
      start ≤ slot ∧ slot < start + count ∧ gate ∈ gateOrder := by
  unfold transitionEvents
  simp only [List.mem_flatMap, List.mem_map, List.mem_range]
  constructor
  · rintro ⟨i, hi, gate', hg, hp⟩
    obtain ⟨h1, h2⟩ := Prod.mk.inj hp
    exact ⟨by omega, by omega, h2 ▸ hg⟩
  · rintro ⟨h1, h2, hg⟩
    refine ⟨slot - start, by omega, gate, hg, ?_⟩
    rw [Prod.mk.injEq]
    exact ⟨by omega, rfl⟩

/-- Every active transition agreement gate of every rank is fault-free. -/
def TransitionsClear [NeZero N] (calls : Fin n → Call N M) (res : Resources n) : Prop :=
  ∀ s slot kind gate, routeKindAt calls res s slot = some kind →
    gate ∈ transitionGates kind → res.transitionFault s slot gate = none

/-- Gate `gate` at slot `slot` is fault-free on every rank that runs it. -/
def GateClear [NeZero N] (calls : Fin n → Call N M) (res : Resources n) (slot : ℕ)
    (gate : TransitionGate) : Prop :=
  ∀ s kind, routeKindAt calls res s slot = some kind → gate ∈ transitionGates kind →
    res.transitionFault s slot gate = none

/-- Transition agreement event `a` runs before event `b`: an earlier slot, or an earlier gate of
`gateOrder` in the same slot. -/
def Before (a b : ℕ × TransitionGate) : Prop :=
  a.1 < b.1 ∨ a.1 = b.1 ∧ gateOrder.idxOf a.2 < gateOrder.idxOf b.2

lemma checkTransitionEvents_ok_iff [NeZero n] [NeZero N] (calls : Fin n → Call N M)
    (res : Resources n) (r : Fin n) :
    (checkGates calls res r (transitionEvents 0 1) = .ok () ∧
      checkGates calls res r (transitionEvents 1 (maxTransitionSlots calls res - 1)) = .ok ()) ↔
    TransitionsClear calls res := by
  rw [checkGates_ok_iff, checkGates_ok_iff]
  constructor
  · rintro ⟨h0, h1⟩ s slot kind gate hkind hgate
    have hact : gateActiveAt (routeKindAt calls res s slot) gate = true := by
      rw [gateActiveAt_eq_true_iff]; exact ⟨kind, hkind, hgate⟩
    obtain ⟨parts, hp, hk⟩ : ∃ parts, routePartsAt calls res s = some parts ∧
        transitionKindAt parts slot = some kind := by
      unfold routeKindAt at hkind
      cases h : routePartsAt calls res s with
      | none => simp [h] at hkind
      | some parts => simp [h] at hkind; exact ⟨parts, rfl, hkind⟩
    have hle := stages_length_le_maxTransitionSlots hp
    have hlt := transitionKindAt_slot_lt hk
    have hg := gate_mem_gateOrder hgate
    have hcheck : checkGate calls res r slot gate = .ok () := by
      by_cases hslot : slot = 0
      · subst hslot
        exact h0 (0, gate) (mem_transitionEvents.mpr ⟨by omega, by omega, hg⟩)
      · have hpos : 1 ≤ slot := by omega
        have hmax : 1 ≤ maxTransitionSlots calls res := by omega
        exact h1 (slot, gate) (mem_transitionEvents.mpr ⟨hpos, by omega, hg⟩)
    exact (checkGate_ok_iff calls res r slot gate).mp hcheck s hact
  · intro hclear
    constructor
    · intro e he
      obtain ⟨slot, gate⟩ := e
      rw [mem_transitionEvents] at he
      rw [checkGate_ok_iff]
      intro s hs
      rw [gateActiveAt_eq_true_iff] at hs
      obtain ⟨kind, hkind, hgate⟩ := hs
      exact hclear s slot kind gate hkind hgate
    · intro e he
      obtain ⟨slot, gate⟩ := e
      rw [mem_transitionEvents] at he
      rw [checkGate_ok_iff]
      intro s hs
      rw [gateActiveAt_eq_true_iff] at hs
      obtain ⟨kind, hkind, hgate⟩ := hs
      exact hclear s slot kind gate hkind hgate

lemma agreeFault_eq_none {n : ℕ} {fault : Fin n → Option Error} {r : Fin n} {u : Unit}
    (h : agreeFault fault r = .ok u) : ∀ s, fault s = none := by
  cases u
  exact (agreeFault_ok fault r).mp h

lemma ok_unit_eq {x : Except Error Unit} {u : Unit} (h : x = .ok u) : x = .ok () := by
  cases u
  exact h

lemma checkGates_ok_of_unit [NeZero N] {calls : Fin n → Call N M} {res : Resources n}
    {r : Fin n} {evs : List (ℕ × TransitionGate)} {u : Unit}
    (h : checkGates calls res r evs = .ok u) : checkGates calls res r evs = .ok () := by
  cases u
  exact h

/-- What one rank contributes to a successful build. -/
def RankOk [NeZero N] (c : Call N M) (res : Resources n) (r : Fin n) (q : Request N) (b : Provider)
    (parts : RouteParts N M) : Prop :=
  c.resolve = .ok (q, b) ∧ c.route q (res.route r) = .ok parts ∧
    c.prepare q parts res.usizeMax (res.prepareSetup r) (res.prepareWarm r) = .ok () ∧
    res.initialLayouts r = none ∧ res.transitionLayouts r = none ∧
    res.initialVec r = none ∧ res.routeVec r = none ∧
    ∀ slot kind gate, transitionKindAt parts slot = some kind →
      gate ∈ transitionGates kind → res.transitionFault r slot gate = none

/-- The headers and the descriptors of all ranks agree. -/
def CallsAgree [NeZero n] (calls : Fin n → Call N M) (res : Resources n) : Prop :=
  HeaderAgrees calls ∧ (∀ s, res.descriptor s) ∧
    ∀ s, ((calls s).resolve.map fun q => (descriptor (calls s) q.1 q.2).words) =
      (calls 0).resolve.map fun q => (descriptor (calls 0) q.1 q.2).words

/-- **A build succeeds on one rank exactly when every rank contributes a success, the calls agree,
and every active transition gate is fault-free.** The result carries the request, route, stored
descriptor and provider. -/
theorem buildCore_ok_iff [NeZero n] [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (r : Fin n) (q : Request N) (parts : RouteParts N M) (d : DescriptorFields) (b : Provider) :
    buildCore calls res r = .ok (q, parts, d, b) ↔ CallsAgree calls res ∧
      TransitionsClear calls res ∧
      (∀ s, ∃ q b parts, RankOk (calls s) res s q b parts) ∧
      ∃ b', RankOk (calls r) res r q b' parts ∧ d = descriptor (calls r) q b' ∧ b = b' := by
  have step {α : Type} (c : Prop) [Decidable c] (x : Except Error α) (v : α) :
      (if ¬ c then (Except.error .otherPreflight : Except Error α) else x) = .ok v ↔
        c ∧ x = .ok v := by
    by_cases h : c <;> simp [h]
  unfold buildCore
  simp only [step, bind_ok, agreeResult_ok]
  constructor
  · rintro ⟨h1, hrest⟩
    obtain ⟨⟨qR, bR⟩, hrest⟩ := hrest
    obtain ⟨hresPair, hrest⟩ := hrest
    obtain ⟨hresAll, hresR⟩ := hresPair
    obtain ⟨hdesc, hrest⟩ := hrest
    obtain ⟨hwords, hrest⟩ := hrest
    obtain ⟨partsR, hrest⟩ := hrest
    obtain ⟨hroutPair, hrest⟩ := hrest
    obtain ⟨hroutAll, hroutR⟩ := hroutPair
    obtain ⟨hp139, hrest⟩ := hrest
    obtain ⟨uR, hrest⟩ := hrest
    obtain ⟨hprepPair, hrest⟩ := hrest
    obtain ⟨hprepAll, hprepR⟩ := hprepPair
    obtain ⟨a3, hrest⟩ := hrest
    obtain ⟨hinitL, hrest⟩ := hrest
    obtain ⟨a4, hrest⟩ := hrest
    obtain ⟨hinitV, hrest⟩ := hrest
    obtain ⟨a5, hrest⟩ := hrest
    obtain ⟨htr0, hrest⟩ := hrest
    obtain ⟨a6, hrest⟩ := hrest
    obtain ⟨htransL, hrest⟩ := hrest
    obtain ⟨a7, hrest⟩ := hrest
    obtain ⟨hrouteV, hrest⟩ := hrest
    obtain ⟨a8, hrest⟩ := hrest
    obtain ⟨htr1, eq⟩ := hrest
    have hinitL' := agreeFault_eq_none hinitL
    have hinitV' := agreeFault_eq_none hinitV
    have htransL' := agreeFault_eq_none htransL
    have hrouteV' := agreeFault_eq_none hrouteV
    have htr0' := checkGates_ok_of_unit htr0
    have htr1' := checkGates_ok_of_unit htr1
    have hclear : TransitionsClear calls res :=
      (checkTransitionEvents_ok_iff calls res r).mp ⟨htr0', htr1'⟩
    simp only [Except.ok.injEq, Prod.mk.injEq] at eq
    obtain ⟨hqR, hpartsR, hdescEq, hbR⟩ := eq
    have rank_of (s : Fin n) (q : Request N) (b : Provider) (parts : RouteParts N M)
        (hresolve : (calls s).resolve = .ok (q, b))
        (hroute : (calls s).route q (res.route s) = .ok parts)
        (hprep : (calls s).prepare q parts res.usizeMax (res.prepareSetup s)
          (res.prepareWarm s) = .ok ()) :
        RankOk (calls s) res s q b parts := by
      refine ⟨hresolve, hroute, hprep, hinitL' s, htransL' s, hinitV' s, hrouteV' s, ?_⟩
      intro slot kind gate hkind hgate
      apply hclear s slot kind gate
      · simp [routeKindAt, routePartsAt_eq_some hresolve hroute, hkind]
      · exact hgate
    have mkRank (s : Fin n) : ∃ q b parts, RankOk (calls s) res s q b parts := by
      obtain ⟨uS, hrestP⟩ := hprepAll s
      obtain ⟨⟨qS, bS⟩, hresolveS, hrestP⟩ := hrestP
      obtain ⟨partsS, hrouteS, hprepS⟩ := hrestP
      exact ⟨qS, bS, partsS, rank_of s qS bS partsS hresolveS hrouteS (ok_unit_eq hprepS)⟩
    obtain ⟨⟨qH, bH⟩, hresolveH, hrouteH⟩ := hroutR
    have hp := Prod.mk.inj (Except.ok.inj (hresR.symm.trans hresolveH))
    have hqH : qR = qH := hp.1
    have hbH : bR = bH := hp.2
    rw [← hqH] at hrouteH
    rw [hqR, hpartsR] at hrouteH
    have hresRq : (calls r).resolve = .ok (q, b) := by
      rw [hqR, hbR] at hresR; exact hresR
    have hrouteRq : (calls r).route q (res.route r) = .ok parts := hrouteH
    obtain ⟨⟨qP, bP⟩, hresolveP, hrestP⟩ := hprepR
    obtain ⟨partsP, hrouteP, hprepP⟩ := hrestP
    have hprepP' := ok_unit_eq hprepP
    have hp2 := Prod.mk.inj (Except.ok.inj (hresR.symm.trans hresolveP))
    have hqP : qR = qP := hp2.1
    have hpartsP_eq : partsP = parts := by
      have h := hrouteP
      rw [← hqP, hqR] at h
      exact (Except.ok.inj (hrouteH.symm.trans h)).symm
    have hprepRq : (calls r).prepare q parts res.usizeMax (res.prepareSetup r)
        (res.prepareWarm r) = .ok () := by
      have h := hprepP'
      rw [← hqP, hpartsP_eq, hqR] at h
      exact h
    have hrkR : RankOk (calls r) res r q b parts := by
      refine ⟨hresRq, hrouteRq, hprepRq, hinitL' r, htransL' r, hinitV' r, hrouteV' r, ?_⟩
      intro slot kind gate hkind hgate
      apply hclear r slot kind gate
      · simp [routeKindAt, routePartsAt_eq_some hresRq hrouteRq, hkind]
      · exact hgate
    refine ⟨⟨h1, hdesc, hwords⟩, hclear, mkRank, b, hrkR, ?_, rfl⟩
    rw [← hqR, ← hbR]
    exact hdescEq.symm
  · rintro ⟨⟨h1, hdesc, hwords⟩, hclear, all, b', hrkR, hdescEq, hbEq⟩
    obtain ⟨hresR, hrouteR, hprepR, hlR, htlR, hivR, hrvR, hclR⟩ := hrkR
    have hprepHeader : HeaderAgreesOp calls 139 :=
      (headerAgreesOp_congr calls (by norm_num) (by norm_num)).mp h1
    have htr := (checkTransitionEvents_ok_iff calls res r).mpr hclear
    have hinitAll : ∀ s, res.initialLayouts s = none := fun s => by
      obtain ⟨q, b, parts, hres, hroute, hprep, hl, htl, hiv, hrv, hcl⟩ := all s
      exact hl
    have htransAll : ∀ s, res.transitionLayouts s = none := fun s => by
      obtain ⟨q, b, parts, hres, hroute, hprep, hl, htl, hiv, hrv, hcl⟩ := all s
      exact htl
    have hinitVAll : ∀ s, res.initialVec s = none := fun s => by
      obtain ⟨q, b, parts, hres, hroute, hprep, hl, htl, hiv, hrv, hcl⟩ := all s
      exact hiv
    have hrouteVAll : ∀ s, res.routeVec s = none := fun s => by
      obtain ⟨q, b, parts, hres, hroute, hprep, hl, htl, hiv, hrv, hcl⟩ := all s
      exact hrv
    have final : (Except.ok (q, parts, descriptor (calls r) q b', b') :
        Except Error (Request N × RouteParts N M × DescriptorFields × Provider)) =
        Except.ok (q, parts, d, b) := by
      rw [← hdescEq, ← hbEq]
    refine ⟨h1, ⟨(q, b'), ⟨?_, hresR⟩, hdesc, hwords, parts, ⟨?_, ?_⟩, hprepHeader,
      ⟨(), ⟨?_, ?_⟩, ⟨(), ?_, ⟨(), ?_, ⟨(), ?_, ⟨(), ?_, ⟨(), ?_, ⟨(), ?_, final⟩⟩⟩⟩⟩⟩⟩⟩⟩
    · intro s
      obtain ⟨q, b, parts, hres, hroute, hprep, hl, htl, hiv, hrv, hcl⟩ := all s
      exact ⟨(q, b), hres⟩
    · intro s
      obtain ⟨q, b, parts, hres, hroute, hprep, hl, htl, hiv, hrv, hcl⟩ := all s
      exact ⟨parts, (q, b), hres, hroute⟩
    · exact ⟨(q, b'), hresR, hrouteR⟩
    · intro s
      obtain ⟨q, b, parts, hres, hroute, hprep, hl, htl, hiv, hrv, hcl⟩ := all s
      exact ⟨(), (q, b), hres, parts, hroute, hprep⟩
    · exact ⟨(q, b'), hresR, parts, hrouteR, hprepR⟩
    · exact (agreeFault_ok res.initialLayouts r).mpr hinitAll
    · exact (agreeFault_ok res.initialVec r).mpr hinitVAll
    · exact htr.1
    · exact (agreeFault_ok res.transitionLayouts r).mpr htransAll
    · exact (agreeFault_ok res.routeVec r).mpr hrouteVAll
    · exact htr.2

/-- All ranks succeed together. -/
theorem buildCore_uniform [NeZero n] [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (r s : Fin n) (h : ∃ v, buildCore calls res r = .ok v) :
    ∃ v, buildCore calls res s = .ok v := by
  obtain ⟨⟨q, parts, d, b⟩, h⟩ := h
  obtain ⟨agree, clear, all, -⟩ := (buildCore_ok_iff calls res r q parts d b).mp h
  obtain ⟨qs, bs, ps, ok⟩ := all s
  exact ⟨(qs, ps, descriptor (calls s) qs bs, bs),
    (buildCore_ok_iff calls res s qs ps (descriptor (calls s) qs bs) bs).mpr
      ⟨agree, clear, all, bs, ok, rfl, rfl⟩⟩

/-! ## A built plan is valid -/

lemma r2rPrepareValidate_none (usizeMax : ℕ) (L : List ((ℕ × ℕ × ℕ) × Option R2rKind))
    (h : r2rPrepareValidate usizeMax L = none) :
    ∀ s ∈ L, opAccepts usizeMax s.2 s.1.2.1 = true := by
  induction L with
  | nil => simp
  | cons s rest ih =>
    obtain ⟨d, op⟩ := s
    unfold r2rPrepareValidate at h
    split_ifs at h with h1 h2
    intro t ht
    rcases List.mem_cons.mp ht with rfl | ht
    · simpa using h1
    · exact ih h t ht

lemma chained_shape [NeZero N] {pd : Bool} (stages : List (RouteStage N M)) (cur : StageLayout N M)
    (ch : Chained cur stages) (valid : ∀ s ∈ stages, StageValid pd s) :
    ∀ s ∈ stages, s.output.shape = cur.shape := by
  induction stages generalizing cur with
  | nil => simp
  | cons s rest ih =>
    obtain ⟨rfl, ch⟩ := ch
    have h := (valid s (by simp)).shape
    intro t ht
    rcases List.mem_cons.mp ht with rfl | ht
    · exact h
    · exact (ih s.output ch (fun u hu => valid u (by simp [hu])) t ht).trans h

/-- The fold line of a stage on any rank is the global extent of its axis. -/
lemma stageFold_line (P : Pencil N M) (c : Fin M → ℕ) (a : Fin N) (E : ℕ) (loc : ∀ t, P.dec t ≠ a) :
    (stageFold (P.layout c) a E).2.1 = P.globalShape a := by
  have lo : (P.layout c).lo a = 0 := Pencil.box_lo_of_notMem P c a loc
  have hi : (P.layout c).hi a = P.globalShape a := Pencil.box_hi_of_notMem P c a loc
  simp [stageFold, foldDims, Array.Transpose.LayoutAndLocal.Layout.memExt,
    Array.Transpose.LayoutAndLocal.Layout.ext, lo, hi]

lemma Call.prepare_ok_iff (c : Call N M) (q : Request N) (parts : RouteParts N M)
    (usizeMax : ℕ) (setup warm : Option Error) :
    c.prepare q parts usizeMax setup warm = .ok () ↔
      setup = none ∧
      r2rPrepareValidate usizeMax (parts.stages.map fun s =>
        (stageFold ((onGrid c.input s.output).layout c.coord) s.axis c.extra.prod,
          stageKind q.transform s.axis)) = none ∧ warm = none := by
  unfold Call.prepare
  cases setup with
  | some e => simp
  | none =>
    cases h : r2rPrepareValidate usizeMax (parts.stages.map fun s =>
      (stageFold ((onGrid c.input s.output).layout c.coord) s.axis c.extra.prod,
        stageKind q.transform s.axis)) with
    | some f => simp
    | none => cases warm <;> simp

/-- The length check of `build_core` (`check_stage_lengths`) covers every listed axis. -/
lemma prepare_lens [NeZero N] (c : Call N M) (q : Request N) (parts : RouteParts N M) (usizeMax : ℕ)
    (routeFault setup warm : Option Error) (geometry : geometryError (layoutOf c.input) = none)
    (nd : q.listed.Nodup) (full : q.full = c.input.globalShape)
    (route : c.route q routeFault = .ok parts) (ok : c.prepare q parts usizeMax setup warm = .ok ())
    (kind : Fin N → R2rKind) (norm : R2rNorm) (ht : q.transform = .r2r kind norm) :
    ∀ a ∈ q.listed, (kind a).ValidLen (q.full a) := by
  obtain ⟨-, hMN, -, can⟩ := geometryError_none _ geometry
  obtain ⟨-, -, ne, route⟩ := (route_ok ..).mp route
  have ho : orientationOf q.transform = none := by rw [ht]; rfl
  obtain ⟨parts', run, hax, ch, valid, -⟩ := unifiedBuildRoute_sameType hMN (layoutOf c.input) can
    q.listed ne (q.full (q.listed.getLast ne)) c.permuteDims
  rw [ho, run] at route
  obtain rfl := Option.some.inj route
  have none : r2rPrepareValidate usizeMax (parts'.stages.map fun s =>
      (stageFold ((onGrid c.input s.output).layout c.coord) s.axis c.extra.prod,
        stageKind q.transform s.axis)) = none :=
    ((Call.prepare_ok_iff c q parts' usizeMax setup warm).mp ok).2.1
  intro a ha
  have : a ∈ parts'.stages.map RouteStage.axis := by
    rw [hax]; exact (transverse_perm_none _ nd).mem_iff.mpr ha
  obtain ⟨s, hs, rfl⟩ := List.mem_map.mp this
  have acc := r2rPrepareValidate_none _ _ none _ (List.mem_map.mpr ⟨s, hs, rfl⟩)
  have v := valid s hs
  have eq : onGrid c.input s.output =
      ⟨s.output.shape, c.input.parts, c.input.parts_pos, s.output.decomp, v.injective,
        s.output.perm⟩ :=
    dite_eq_left v.injective
  have line : (stageFold ((onGrid c.input s.output).layout c.coord) s.axis c.extra.prod).2.1 =
      q.full s.axis := by
    rw [stageFold_line _ _ _ _ (by rw [eq]; exact v.isLocal), eq, full]
    exact congrFun (chained_shape _ _ ch valid s hs) s.axis
  simp only [line, stageKind, ht, opAccepts] at acc
  exact ((checkedLogicalDftLen_isSome_iff _ _ _).mp acc).1

lemma resolveRequest_full (global : Coord N) (axes : List ℤ) (shape : Option (List ℕ))
    (family : Family) (q : Request N) (ok : resolveRequest global axes shape family = .ok q)
    {kind norm} (ht : q.transform = .r2r kind norm) : q.full = global ∧ q.listed.Nodup := by
  cases family with
  | r2rn kinds norm =>
    simp only [resolveRequest, map_ok] at ok
    obtain ⟨l, hl, rfl⟩ := ok
    refine ⟨rfl, ?_⟩
    unfold R2rRequest.r2rRequestValidate at hl
    split_ifs at hl
    split at hl
    · cases hl
    · rename_i hr
      split_ifs at hl
      obtain rfl := Except.ok.inj hl
      exact resolveAxes_nodup _ _ _ hr
  | fftn | dhtn =>
    simp only [resolveRequest, map_ok] at ok
    obtain ⟨_, -, rfl⟩ := ok
    cases ht
  | rfftn | irfftn =>
    simp only [resolveRequest, bind_ok] at ok
    obtain ⟨_, -, ok⟩ := ok
    exfalso
    repeat' split at ok
    all_goals first | (cases ok; done) | (cases ok; cases ht)

/-- **Every rank's built plan is valid.** `route_exists` and the storage theorems then
apply to it. -/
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
          (p.full (p.axes.getLast p.nonempty)) c.permuteDims = some parts := by
  obtain ⟨-, -, -, b', hrk, -, hbEq⟩ := (buildCore_ok_iff calls res r q parts d b).mp built
  obtain ⟨resolve, route, prepare, -, -, -, -, -⟩ := hrk
  rw [← hbEq] at resolve
  obtain ⟨q', hq, e, -, hb⟩ : ∃ q', resolveRequest (calls r).input.globalShape (calls r).axes
      (calls r).shape (calls r).family = .ok q' ∧ ∃ e, (calls r).engine = .ok e ∧
        ((classifyEngine e).map fun b => (q', b)) = .ok (q, b) := by
    simpa only [Call.resolve, bind_ok] using resolve
  obtain rfl : q' = q := by
    obtain ⟨_, -, h⟩ := (map_ok _ _ _).mp hb; exact (Prod.mk.inj h).1
  obtain ⟨geometry, -, ne, run⟩ := (route_ok ..).mp route
  obtain ⟨hM, hMN, pos, can⟩ := geometryError_none _ geometry
  obtain ⟨nd, pos', valid, fwd⟩ := resolveRequest_valid _ _ _ _ (calls r).extra q' pos hq ne
    fun kind norm ht => by
      obtain ⟨full, nd⟩ := resolveRequest_full _ _ _ _ _ hq ht
      exact prepare_lens (calls r) q' parts res.usizeMax (res.route r) (res.prepareSetup r)
        (res.prepareWarm r) geometry nd full route prepare kind norm ht
  exact ⟨nd, ne, ⟨hM, hMN, (calls r).input.parts_pos, can, fwd.symm, pos', _, _, _, valid⟩, valid,
    (geometryError_eq_inputError topo _).symm.trans geometry, run⟩

/-! ## The converse and the rejections -/

lemma foldlM_length (axes : List ℤ) (acc out : List (Fin N))
    (h : axes.foldlM (fun acc a => match resolveAxis N a with
      | none => none
      | some idx => if idx ∈ acc then none else some (acc ++ [idx])) acc = some out) :
    out.length = acc.length + axes.length := by
  induction axes generalizing acc with
  | nil => simp at h; simp [h]
  | cons a rest ih =>
    simp only [List.foldlM_cons, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨next, h1, h2⟩ := h
    split at h1
    · cases h1
    split_ifs at h1
    obtain rfl := Option.some.inj h1
    rw [ih _ h2]; simp; omega

lemma resolveAxes_ne_nil (hN : 0 < N) (axes : List ℤ) (l : List (Fin N))
    (h : resolveAxes N axes = some l) : l ≠ [] := by
  unfold resolveAxes at h
  split_ifs at h with he
  · obtain rfl := Option.some.inj h
    exact fun h0 => by have := congrArg List.length h0; simp at this; omega
  · intro h0
    have := foldlM_length _ _ _ h
    rw [h0] at this
    cases axes <;> simp_all

lemma listed_ne_nil (hN : 0 < N) (global : Coord N) (axes : List ℤ) (shape : Option (List ℕ))
    (family : Family) (q : Request N) (ok : resolveRequest global axes shape family = .ok q) :
    q.listed ≠ [] := by
  have base (s l) (h : resolveAxesNoShape N axes s = .ok l) : l ≠ [] :=
    resolveAxes_ne_nil hN axes l (resolveAxesNoShape_ok h).2
  cases family with
  | fftn | dhtn =>
    simp only [resolveRequest, map_ok] at ok
    obtain ⟨l, hl, rfl⟩ := ok
    exact base _ _ hl
  | rfftn | irfftn =>
    simp only [resolveRequest, bind_ok] at ok
    obtain ⟨l, hl, ok⟩ := ok
    have := base _ _ hl
    repeat' split at ok
    all_goals first | (cases ok; done) | (cases ok; exact this)
  | r2rn kinds norm =>
    simp only [resolveRequest, map_ok] at ok
    obtain ⟨l, hl, rfl⟩ := ok
    unfold R2rRequest.r2rRequestValidate at hl
    split_ifs at hl
    split at hl
    · cases hl
    · rename_i hr
      split_ifs at hl
      obtain rfl := Except.ok.inj hl
      exact resolveAxes_ne_nil hN _ _ hr

/-- `build_route` cannot fail after the geometry checks, except by an allocation. -/
theorem route_total [NeZero N] (c : Call N M) (q : Request N) (ne : q.listed ≠ [])
    (geometry : geometryError (layoutOf c.input) = none) : ∃ parts, c.route q none = .ok parts := by
  obtain ⟨-, hMN, -, can⟩ := geometryError_none _ geometry
  have : ∃ parts, unifiedBuildRoute (layoutOf c.input) q.listed ne (orientationOf q.transform)
      (q.full (q.listed.getLast ne)) c.permuteDims = some parts := by
    cases orientationOf q.transform with
    | none =>
      obtain ⟨parts, h, -⟩ := unifiedBuildRoute_sameType hMN (layoutOf c.input) can q.listed ne
        (q.full (q.listed.getLast ne)) c.permuteDims
      exact ⟨parts, h⟩
    | some o =>
      cases o with
      | r2c =>
        obtain ⟨parts, _, _, _, h, -⟩ :=
          DistributedFftRoute.UnifiedBuildRoute.r2c_real_complex_layout_eq hMN
            (layoutOf c.input) can q.listed ne (q.full (q.listed.getLast ne)) c.permuteDims
        exact ⟨parts, h⟩
      | c2r =>
        obtain ⟨parts, _, h, -⟩ := DistributedFftRoute.UnifiedBuildRoute.c2r_real_layout_eq
          hMN (layoutOf c.input) can q.listed ne (q.full (q.listed.getLast ne)) c.permuteDims
        exact ⟨parts, h⟩
  obtain ⟨parts, h⟩ := this
  exact ⟨parts, (route_ok ..).mpr ⟨geometry, rfl, ne, h⟩⟩

/-- **The converse.** Agreeing calls with accepted requests, engines and geometries build a plan
when no allocation, preparation or layout agreement fails and every active transition gate is
fault-free. -/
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
    ∃ v, buildCore calls res r = .ok v := by
  have each (s) : ∃ q b parts, RankOk (calls s) res s q b parts := by
    obtain ⟨q, b, resolve, prepared⟩ := requests s
    obtain ⟨q', hq, e, -, hb⟩ : ∃ q', resolveRequest (calls s).input.globalShape (calls s).axes
        (calls s).shape (calls s).family = .ok q' ∧ ∃ e, (calls s).engine = .ok e ∧
          ((classifyEngine e).map fun b => (q', b)) = .ok (q, b) := by
      simpa only [Call.resolve, bind_ok] using resolve
    obtain rfl : q' = q := by
      obtain ⟨_, -, h⟩ := (map_ok _ _ _).mp hb; exact (Prod.mk.inj h).1
    obtain ⟨parts, h⟩ := route_total (calls s) q' (listed_ne_nil (NeZero.pos N) _ _ _ _ _ hq)
      ((geometryError_eq_inputError topo _).trans (geometry s))
    obtain ⟨hl, htl, hiv, hrv⟩ := layouts s
    have route : (calls s).route q' (res.route s) = .ok parts := by rw [routed s]; exact h
    exact ⟨q', b, parts, resolve, route, prepared parts h, hl, htl, hiv, hrv,
      fun slot kind gate hkind hgate => clear s slot kind gate
        (by rw [routeKindAt_eq_of (routePartsAt_eq_some resolve route)]; exact hkind) hgate⟩
  obtain ⟨q, b, parts, ok⟩ := each r
  exact ⟨(q, parts, descriptor (calls r) q b, b),
    (buildCore_ok_iff calls res r q parts (descriptor (calls r) q b) b).mpr
      ⟨agree, clear, each, b, ok, rfl, rfl⟩⟩

/-! ### What each rank reports

The stages fail in this order. A rank whose own step failed keeps its error, a peer reports the
shared failure, and a mismatch is shared by all ranks. -/

/-- The error of a rank after a failed `agree_result`. -/
def reported {α : Type} : Except Error α → Error
  | .error e => e
  | .ok _ => .otherPreflight

/-- `build_route` of rank `s` on its own resolved request. -/
def rankRoute [NeZero N] (calls : Fin n → Call N M) (res : Resources n) (s : Fin n) :
    Except Error (RouteParts N M) :=
  (calls s).resolve.bind fun q => (calls s).route q.1 (res.route s)

/-- The local preparation of rank `s` on its own route. -/
noncomputable def rankPrepare [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (s : Fin n) : Except Error Unit :=
  (calls s).resolve.bind fun q => ((calls s).route q.1 (res.route s)).bind fun parts =>
    (calls s).prepare q.1 parts res.usizeMax (res.prepareSetup s) (res.prepareWarm s)

theorem buildCore_header_error [NeZero n] [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (r : Fin n) (mixed : ¬ HeaderAgrees calls) :
    buildCore calls res r = .error .otherPreflight := by
  unfold buildCore; exact ite_eq_left mixed

/-- A request or an engine that some rank rejects. -/
theorem buildCore_request_error [NeZero n] [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (r : Fin n) (header : HeaderAgrees calls) (bad : ∃ s e, (calls s).resolve = .error e) :
    buildCore calls res r = .error (reported (calls r).resolve) := by
  unfold buildCore
  rw [ite_eq_right (not_not.mpr header), agreeResult_error bad]
  simp only [Except.bind]
  cases (calls r).resolve <;> rfl

theorem buildCore_descriptor_error [NeZero n] [NeZero N] (calls : Fin n → Call N M)
    (res : Resources n) (r : Fin n) (header : HeaderAgrees calls)
    (requests : ∀ s, ∃ a, (calls s).resolve = .ok a)
    (bad : ¬ CallsAgree calls res) : buildCore calls res r = .error .otherPreflight := by
  obtain ⟨a, ha⟩ := requests r
  unfold buildCore
  rw [ite_eq_right (not_not.mpr header), agreeResult_all requests r, ha]
  simp only [Except.bind]
  by_cases ready : ∀ s, res.descriptor s
  · rw [ite_eq_right (not_not.mpr ready), ite_eq_left fun same => bad ⟨header, ready, same⟩]
  · exact ite_eq_left ready

/-- A geometry that some rank rejects, or a failed allocation of its route. -/
theorem buildCore_route_error [NeZero n] [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (r : Fin n) (agree : CallsAgree calls res) (requests : ∀ s, ∃ a, (calls s).resolve = .ok a)
    (bad : ∃ s e, rankRoute calls res s = .error e) :
    buildCore calls res r = .error (reported (rankRoute calls res r)) := by
  obtain ⟨a, ha⟩ := requests r
  have fail := agreeResult_error bad r
  change agreeResult (fun s => (calls s).resolve.bind fun q => (calls s).route q.1
    (res.route s)) r = _ at fail
  unfold buildCore
  rw [ite_eq_right (not_not.mpr agree.1), agreeResult_all requests r, ha]
  change (if _ then _ else if _ then _ else _) = _
  rw [ite_eq_right (not_not.mpr agree.2.1), ite_eq_right (not_not.mpr agree.2.2), fail]
  cases rankRoute calls res r <;> rfl

/-- With agreeing calls, a rejected geometry is reported as the specification's `inputError`. -/
theorem buildCore_input_error [NeZero n] [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (topo : ℕ) (r : Fin n) (agree : CallsAgree calls res)
    (requests : ∀ s, ∃ a, (calls s).resolve = .ok a) (e : Error)
    (bad : inputError (specLayout topo (calls r).input) = some e) :
    buildCore calls res r = .error e := by
  obtain ⟨⟨q, b⟩, hq⟩ := requests r
  have here : rankRoute calls res r = .error e := by
    rw [rankRoute, hq]
    show (calls r).route q (res.route r) = _
    unfold Call.route; rw [geometryError_eq_inputError topo, bad]
  rw [buildCore_route_error calls res r agree requests ⟨r, e, here⟩, here]; rfl

/-- A failed local preparation, such as an R2R length that the kind does not accept. -/
theorem buildCore_prepare_error [NeZero n] [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (r : Fin n) (agree : CallsAgree calls res) (requests : ∀ s, ∃ a, (calls s).resolve = .ok a)
    (routes : ∀ s, ∃ parts, rankRoute calls res s = .ok parts)
    (bad : ∃ s e, rankPrepare calls res s = .error e) :
    buildCore calls res r = .error (reported (rankPrepare calls res r)) := by
  obtain ⟨a, ha⟩ := requests r
  obtain ⟨parts, hp⟩ := routes r
  have route := agreeResult_all routes r
  have fail := agreeResult_error bad r
  rw [hp] at route
  change agreeResult (fun s => (calls s).resolve.bind fun q => (calls s).route q.1
    (res.route s)) r = _ at route
  change agreeResult (fun s => (calls s).resolve.bind fun q =>
    ((calls s).route q.1 (res.route s)).bind fun parts =>
      (calls s).prepare q.1 parts res.usizeMax (res.prepareSetup s) (res.prepareWarm s)) r = _ at fail
  simp only [Except.bind] at route fail
  have hprepHeader : HeaderAgreesOp calls 139 :=
    (headerAgreesOp_congr calls (by norm_num) (by norm_num)).mp agree.1
  unfold buildCore
  rw [ite_eq_right (not_not.mpr agree.1), agreeResult_all requests r, ha]
  simp only [Except.bind]
  rw [ite_eq_right (not_not.mpr agree.2.1), ite_eq_right (not_not.mpr agree.2.2), route]
  dsimp only
  rw [ite_eq_right (not_not.mpr hprepHeader)]
  simp only [fail]
  rfl

lemma agreeFault_getD {n : ℕ} {fault : Fin n → Option Error} (bad : ∃ s e, fault s = some e)
    (r : Fin n) : agreeFault fault r = .error ((fault r).getD .otherPreflight) := by
  rw [agreeFault_error bad r]
  cases fault r <;> rfl

/-- With agreed calls, routes and preparations, `buildCore` continues with the layout-column,
transition-vector and transition agreements in program order. -/
lemma buildCore_after_prepare [NeZero n] [NeZero N] (calls : Fin n → Call N M)
    (res : Resources n) (r : Fin n) (agree : CallsAgree calls res)
    (requests : ∀ s, ∃ a, (calls s).resolve = .ok a)
    (routes : ∀ s, ∃ parts, rankRoute calls res s = .ok parts)
    (prepared : ∀ s, ∃ u, rankPrepare calls res s = .ok u) :
    ∃ v, buildCore calls res r = (agreeFault res.initialLayouts r).bind fun _ =>
      (agreeFault res.initialVec r).bind fun _ =>
        (checkGates calls res r (transitionEvents 0 1)).bind fun _ =>
          (agreeFault res.transitionLayouts r).bind fun _ =>
            (agreeFault res.routeVec r).bind fun _ =>
              (checkGates calls res r (transitionEvents 1 (maxTransitionSlots calls res - 1))).bind
                fun _ => .ok v := by
  obtain ⟨a, ha⟩ := requests r
  obtain ⟨parts, hp⟩ := routes r
  obtain ⟨u, hu⟩ := prepared r
  have route := agreeResult_all routes r
  have prep := agreeResult_all prepared r
  rw [hp] at route
  rw [hu] at prep
  change agreeResult (fun s => (calls s).resolve.bind fun q => (calls s).route q.1
    (res.route s)) r = _ at route
  change agreeResult (fun s => (calls s).resolve.bind fun q =>
    ((calls s).route q.1 (res.route s)).bind fun parts =>
      (calls s).prepare q.1 parts res.usizeMax (res.prepareSetup s) (res.prepareWarm s)) r = _ at prep
  simp only [Except.bind] at route prep
  have hprepHeader : HeaderAgreesOp calls 139 :=
    (headerAgreesOp_congr calls (by norm_num) (by norm_num)).mp agree.1
  refine ⟨(a.1, parts, descriptor (calls r) a.1 a.2, a.2), ?_⟩
  unfold buildCore
  rw [ite_eq_right (not_not.mpr agree.1), agreeResult_all requests r, ha]
  simp only [Except.bind]
  rw [ite_eq_right (not_not.mpr agree.2.1), ite_eq_right (not_not.mpr agree.2.2), route]
  dsimp only
  rw [ite_eq_right (not_not.mpr hprepHeader)]
  simp only [prep]

/-- A failed initial layout-column agreement. -/
theorem buildCore_initialLayouts_error [NeZero n] [NeZero N] (calls : Fin n → Call N M)
    (res : Resources n) (r : Fin n) (agree : CallsAgree calls res)
    (requests : ∀ s, ∃ a, (calls s).resolve = .ok a)
    (routes : ∀ s, ∃ parts, rankRoute calls res s = .ok parts)
    (prepared : ∀ s, ∃ u, rankPrepare calls res s = .ok u)
    (bad : ∃ s e, res.initialLayouts s = some e) :
    buildCore calls res r = .error ((res.initialLayouts r).getD .otherPreflight) := by
  obtain ⟨v, hv⟩ := buildCore_after_prepare calls res r agree requests routes prepared
  rw [hv, agreeFault_getD bad r]
  rfl

/-- A failed initial transition-vector agreement after the initial layout columns. -/
theorem buildCore_initialVec_error [NeZero n] [NeZero N] (calls : Fin n → Call N M)
    (res : Resources n) (r : Fin n) (agree : CallsAgree calls res)
    (requests : ∀ s, ∃ a, (calls s).resolve = .ok a)
    (routes : ∀ s, ∃ parts, rankRoute calls res s = .ok parts)
    (prepared : ∀ s, ∃ u, rankPrepare calls res s = .ok u)
    (initialLayouts : ∀ s, res.initialLayouts s = none)
    (bad : ∃ s e, res.initialVec s = some e) :
    buildCore calls res r = .error ((res.initialVec r).getD .otherPreflight) := by
  obtain ⟨v, hv⟩ := buildCore_after_prepare calls res r agree requests routes prepared
  rw [hv, (agreeFault_ok _ r).mpr initialLayouts, agreeFault_getD bad r]
  rfl

lemma checkGate_ok_of_clear [NeZero N] {calls : Fin n → Call N M} {res : Resources n}
    (r : Fin n) {slot : ℕ} {gate : TransitionGate} (h : GateClear calls res slot gate) :
    checkGate calls res r slot gate = .ok () :=
  (checkGate_ok_iff calls res r slot gate).mpr fun s hs => by
    obtain ⟨kind, hk, hg⟩ := gateActiveAt_eq_true_iff.mp hs
    exact h s kind hk hg

/-- A failure of gate `gate` at slot `slot` on some rank fails the agreement of that gate. -/
lemma checkGate_error [NeZero N] {calls : Fin n → Call N M} {res : Resources n} {slot : ℕ}
    {gate : TransitionGate} (bad : ∃ s e, gateLocal calls res s slot gate = .error e)
    (r : Fin n) :
    checkGate calls res r slot gate = .error (reported (gateLocal calls res r slot gate)) := by
  have hany : (List.finRange n).any
      (fun s => gateActiveAt (routeKindAt calls res s slot) gate) = true := by
    obtain ⟨s, e, hs⟩ := bad
    refine List.any_eq_true.mpr ⟨s, List.mem_finRange s, ?_⟩
    by_contra h
    unfold gateLocal at hs
    rw [ite_eq_right h] at hs
    cases hs
  unfold checkGate
  rw [ite_eq_left hany, agreeResult_error bad r]
  cases gateLocal calls res r slot gate <;> rfl

lemma gateOrder_pairwise :
    gateOrder.Pairwise fun a b => gateOrder.idxOf a < gateOrder.idxOf b := by
  decide

lemma transitionEvents_pairwise (start count : ℕ) :
    (transitionEvents start count).Pairwise Before := by
  unfold transitionEvents
  refine List.pairwise_flatMap.mpr ⟨fun i _ => ?_, ?_⟩
  · exact List.pairwise_map.mpr (gateOrder_pairwise.imp fun h => Or.inr ⟨rfl, h⟩)
  · refine List.pairwise_lt_range.imp fun {i j} hij => ?_
    intro x hx y hy
    obtain ⟨g, -, rfl⟩ := List.mem_map.mp hx
    obtain ⟨g', -, rfl⟩ := List.mem_map.mp hy
    exact Or.inl (show start + i < start + j by omega)

/-- Ordered transition agreement events stop at the first failing one: only the events before it
must pass. -/
lemma checkGates_error_of_first [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (r : Fin n) {events : List (ℕ × TransitionGate)} {p : ℕ × TransitionGate} {e : Error}
    (sorted : events.Pairwise Before) (hmem : p ∈ events)
    (bad : checkGate calls res r p.1 p.2 = .error e)
    (good : ∀ q ∈ events, Before q p → checkGate calls res r q.1 q.2 = .ok ()) :
    checkGates calls res r events = .error e := by
  induction events with
  | nil => simp at hmem
  | cons q rest ih =>
    obtain ⟨hq, hrest⟩ := List.pairwise_cons.mp sorted
    obtain ⟨qs, qg⟩ := q
    by_cases hpq : (qs, qg) = p
    · subst hpq
      simp only [checkGates]
      rw [show checkGate calls res r qs qg = .error e from bad]
    · have hp : p ∈ rest := (List.mem_cons.mp hmem).resolve_left (Ne.symm hpq)
      have hok : checkGate calls res r qs qg = .ok () :=
        good (qs, qg) List.mem_cons_self (hq p hp)
      simp only [checkGates, hok]
      exact ih hrest hp fun q' hq' hb => good q' (List.mem_cons_of_mem _ hq') hb

lemma checkGates_ok_of_clear [NeZero N] {calls : Fin n → Call N M} {res : Resources n}
    (r : Fin n) {events : List (ℕ × TransitionGate)}
    (h : ∀ p ∈ events, GateClear calls res p.1 p.2) : checkGates calls res r events = .ok () :=
  (checkGates_ok_iff calls res r events).mpr fun p hp => checkGate_ok_of_clear r (h p hp)

/-- A failed agreement of the layout columns of the transitions after the first one. -/
theorem buildCore_transitionLayouts_error [NeZero n] [NeZero N] (calls : Fin n → Call N M)
    (res : Resources n) (r : Fin n) (agree : CallsAgree calls res)
    (requests : ∀ s, ∃ a, (calls s).resolve = .ok a)
    (routes : ∀ s, ∃ parts, rankRoute calls res s = .ok parts)
    (prepared : ∀ s, ∃ u, rankPrepare calls res s = .ok u)
    (initial : ∀ s, res.initialLayouts s = none ∧ res.initialVec s = none)
    (first : ∀ gate, GateClear calls res 0 gate)
    (bad : ∃ s e, res.transitionLayouts s = some e) :
    buildCore calls res r = .error ((res.transitionLayouts r).getD .otherPreflight) := by
  obtain ⟨v, hv⟩ := buildCore_after_prepare calls res r agree requests routes prepared
  have first' : checkGates calls res r (transitionEvents 0 1) = .ok () :=
    checkGates_ok_of_clear r fun p hp => by
      obtain ⟨slot, gate⟩ := p
      obtain ⟨-, h1, -⟩ := mem_transitionEvents.mp hp
      obtain rfl : slot = 0 := by omega
      exact first gate
  rw [hv, (agreeFault_ok _ r).mpr fun s => (initial s).1,
    (agreeFault_ok _ r).mpr fun s => (initial s).2, first', agreeFault_getD bad r]
  rfl

/-- A failed agreement of the vectors of the transitions after the first one. -/
theorem buildCore_routeVec_error [NeZero n] [NeZero N] (calls : Fin n → Call N M)
    (res : Resources n) (r : Fin n) (agree : CallsAgree calls res)
    (requests : ∀ s, ∃ a, (calls s).resolve = .ok a)
    (routes : ∀ s, ∃ parts, rankRoute calls res s = .ok parts)
    (prepared : ∀ s, ∃ u, rankPrepare calls res s = .ok u)
    (initial : ∀ s, res.initialLayouts s = none ∧ res.initialVec s = none)
    (first : ∀ gate, GateClear calls res 0 gate)
    (columns : ∀ s, res.transitionLayouts s = none)
    (bad : ∃ s e, res.routeVec s = some e) :
    buildCore calls res r = .error ((res.routeVec r).getD .otherPreflight) := by
  obtain ⟨v, hv⟩ := buildCore_after_prepare calls res r agree requests routes prepared
  have first' : checkGates calls res r (transitionEvents 0 1) = .ok () :=
    checkGates_ok_of_clear r fun p hp => by
      obtain ⟨slot, gate⟩ := p
      obtain ⟨-, h1, -⟩ := mem_transitionEvents.mp hp
      obtain rfl : slot = 0 := by omega
      exact first gate
  rw [hv, (agreeFault_ok _ r).mpr fun s => (initial s).1,
    (agreeFault_ok _ r).mpr fun s => (initial s).2, first', (agreeFault_ok _ r).mpr columns,
    agreeFault_getD bad r]
  rfl

lemma checkGate_event_mem [NeZero n] [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (r : Fin n) {slot : ℕ} {gate : TransitionGate} {e : Error}
    (bad : checkGate calls res r slot gate = .error e) :
    (slot = 0 ∧ (slot, gate) ∈ transitionEvents 0 1) ∨
      (slot ≠ 0 ∧ (slot, gate) ∈
        transitionEvents 1 (maxTransitionSlots calls res - 1)) := by
  unfold checkGate at bad
  by_cases h : (List.finRange n).any
      (fun s => gateActiveAt (routeKindAt calls res s slot) gate) = true
  · rw [ite_eq_left h] at bad
    obtain ⟨s, hs, hact⟩ := List.any_eq_true.mp h
    rw [gateActiveAt_eq_true_iff] at hact
    obtain ⟨kind, hkind, hgate⟩ := hact
    obtain ⟨parts, hp, hk⟩ : ∃ parts, routePartsAt calls res s = some parts ∧
        transitionKindAt parts slot = some kind := by
      unfold routeKindAt at hkind
      cases h' : routePartsAt calls res s with
      | none => simp [h'] at hkind
      | some parts => simp [h'] at hkind; exact ⟨parts, rfl, hkind⟩
    have hle := stages_length_le_maxTransitionSlots hp
    have hlt := transitionKindAt_slot_lt hk
    have hg := gate_mem_gateOrder hgate
    by_cases hs0 : slot = 0
    · left
      refine ⟨hs0, mem_transitionEvents.mpr ⟨by omega, by omega, hg⟩⟩
    · right
      refine ⟨hs0, mem_transitionEvents.mpr ⟨by omega, by omega, hg⟩⟩
  · rw [ite_eq_right h] at bad
    cases bad

/-- A failure at the first failing active transition agreement gate `(slot, gate)`: the layout,
vector and gate agreements before it in program order pass, a rank whose own gate failed keeps its
error and its peers report the shared failure. Later gates and inactive gates are unconstrained. -/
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
    buildCore calls res r = .error (reported (gateLocal calls res r slot gate)) := by
  have hbad := checkGate_error bad r
  have good (events : List (ℕ × TransitionGate)) :
      ∀ q ∈ events, Before q (slot, gate) → checkGate calls res r q.1 q.2 = .ok () :=
    fun q _ hb => checkGate_ok_of_clear r (before q.1 q.2 hb)
  obtain ⟨v, hv⟩ := buildCore_after_prepare calls res r agree requests routes prepared
  rw [hv, (agreeFault_ok _ r).mpr fun s => (initial s).1,
    (agreeFault_ok _ r).mpr fun s => (initial s).2]
  rcases checkGate_event_mem calls res r hbad with ⟨-, hmem⟩ | ⟨hs0, hmem⟩
  · rw [checkGates_error_of_first calls res r (transitionEvents_pairwise 0 1) hmem hbad
      (good _)]
    rfl
  · have first : checkGates calls res r (transitionEvents 0 1) = .ok () :=
      checkGates_ok_of_clear r fun p hp => before p.1 p.2 (Or.inl (by
        have := (mem_transitionEvents.mp hp).2.1
        show p.1 < slot
        omega))
    rw [first, (agreeFault_ok _ r).mpr fun s => (later hs0 s).1,
      (agreeFault_ok _ r).mpr fun s => (later hs0 s).2,
      checkGates_error_of_first calls res r (transitionEvents_pairwise _ _) hmem hbad (good _)]
    rfl

/-! ## The stored descriptor is never empty (F9(b)) -/

/-- `build_descriptor` writes `2N + M + |extra| + 13` words (`descriptor_len`): the shape, the
grid, the extra rank and extents, the scalar width, one word per axis and eleven trailing
words. -/
theorem descriptor_words_length (c : Call N M) (q : Request N) (b : Provider) :
    (descriptor c q b).words.length = 2 * N + M + c.extra.length + 13 := by
  have hb : (backendWords b).length = 3 := by cases b <;> rfl
  simp only [descriptor, DescriptorFields.words, List.length_append, List.length_ofFn,
    List.length_cons, hb, List.length_nil]
  omega

/-- **F9(b).** The descriptor every successful `build_core` stores, and `begin_run` later agrees
on, has `2N + M + |extra| + 13 ≥ 13` words, so `fusedDescriptorAndPreflight`'s `0 < len` holds
for it without an empty-descriptor branch. -/
theorem buildCore_descriptor_length [NeZero n] [NeZero N] (calls : Fin n → Call N M)
    (res : Resources n) (r : Fin n) {q : Request N} {parts : RouteParts N M}
    {d : DescriptorFields} {b : Provider} (h : buildCore calls res r = .ok (q, parts, d, b)) :
    d.words.length = 2 * N + M + (calls r).extra.length + 13 ∧ 0 < d.words.length := by
  obtain ⟨-, -, -, b', -, hd, rfl⟩ := (buildCore_ok_iff calls res r q parts d b).1 h
  subst hd
  rw [descriptor_words_length]
  omega

end PencilSpec.Algorithm.Fft.PlanBuild
