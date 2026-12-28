import PencilSpec.Algorithm.Fft.PlanBuild

/-! Named calls of the plan constructors: one that succeeds and one for each way to be rejected. -/
namespace PencilSpec.Algorithm.Fft.PlanWitness

open PencilSpec.Algorithm.Array.TransposeDistributed (Pencil)
open PencilSpec.Spec.Fft.Dft PencilSpec.Spec.Fft.FftApi PencilSpec.Spec.Fft.DistributedFft
open DistributedFftRoute.StorageRoute
open DistributedFftRoute.StageFold (stageFold)
open DistributedFftRoute.UnifiedBuildRoute (RouteParts unifiedBuildRoute)
open DistributedFftRoute.RouteExecution (orientationOf)
open R2rRequest (PrepareFailure r2rPrepareValidate)
open PlanRequest PlanBuild

/-! ## Requests -/

/-- Every family accepts a request. -/
theorem request_accepted :
    (resolveRequest ![4, 3] [] none (.fftn .ortho)).map (·.listed) = .ok [0, 1] ∧
    (resolveRequest ![4, 3] [-1] none (.rfftn .backward)).map (·.listed) = .ok [1] ∧
    (resolveRequest ![4, 3] [0, 1] (some [4, 5]) (.irfftn .backward)).map (·.full 1) = .ok 5 ∧
    (resolveRequest ![4, 3] [1, 0] none (.r2rn [.dctI] .none)).map (·.listed) = .ok [1, 0] ∧
    (resolveRequest ![4, 3] [0] none (.dhtn .inverse)).map (·.listed) = .ok [0] := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> decide

/-- One request for each error of `resolve_request` and the R2R/DHT request resolution. -/
theorem request_rejected :
    resolveRequest ![4, 3] [2] none (.fftn .ortho) = .error .invalidAxes ∧
    resolveRequest ![4, 3] [1, -1] none (.fftn .ortho) = .error .invalidAxes ∧
    resolveRequest ![4, 3] [] (some [4, 3]) (.rfftn .ortho) = .error .unsupported ∧
    resolveRequest ![4, 3] [] none (.irfftn .ortho) = .error .invalidShape ∧
    resolveRequest ![4, 3] [] (some [4, 0]) (.irfftn .ortho) = .error .invalidShape ∧
    resolveRequest ![4, 3] [] (some [4, 6]) (.irfftn .ortho) = .error .unsupported ∧
    resolveRequest ![4, 3] [] none (.r2rn [.dctI, .dctI, .dctI] .none) = .error .invalidKinds := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> rfl

/-- One layout for each error of `build_route_ordered`. -/
theorem geometry_rejected :
    geometryError (N := 1) (M := 1) ⟨![4], ![0], Equiv.refl _⟩ = some .invalidDimensions ∧
    geometryError (N := 2) (M := 1) ⟨![4, 0], ![1], Equiv.refl _⟩ = some .zeroGlobalExtent ∧
    geometryError (N := 2) (M := 1) ⟨![4, 3], ![0], Equiv.refl _⟩ = some .invalidInputLayout ∧
    geometryError (N := 2) (M := 1) ⟨![4, 3], ![1], Equiv.swap 0 1⟩ = some .invalidInputLayout := by
  decide

/-! ## Collective builds on two ranks -/

/-- A complex plan on the input of `storageRoute_witness`. -/
def call (r : Fin 2) : Call 2 1 where
  input := witnessPencil
  coord _ := r
  extra := [2]
  axes := []
  shape := none
  family := .fftn .ortho
  method := .pointToPoint
  permuteDims := true
  scalarWidth := 8
  complexValues := false
  engine := .ok serialEngine

def ample : Resources 2 :=
  ⟨2 ^ 64, fun _ => true, fun _ => none, fun _ => none, fun _ => none,
    fun _ => none, fun _ => none, fun _ => none, fun _ => none, fun _ _ _ => none⟩

/-- Rank 0 makes the call above, rank 1 the call `other`. -/
def against (other : Call 2 1) : Fin 2 → Call 2 1 := ![call 0, other]

theorem header_of_extra (calls : Fin 2 → Call 2 1)
    (same : ∀ s, (calls s).extra.length = (calls 0).extra.length) : HeaderAgrees calls :=
  (headerAgrees_iff calls).mpr fun s => by rw [same s]

theorem call_agrees (res : Resources 2) (ready : ∀ s, res.descriptor s) : CallsAgree call res :=
  ⟨header_of_extra _ fun _ => rfl, ready, fun _ => rfl⟩

lemma onGrid_one (P : Pencil 2 1) (l : DistributedFftRoute.StageRoute.StageLayout 2 1) :
    onGrid P l = ⟨l.shape, P.parts, P.parts_pos, l.decomp, fun _ _ _ => Subsingleton.elim _ _,
      l.perm⟩ := dite_eq_left _

/-- The checks of `Call.prepare`, without the noncomputable `onGrid`. -/
def stageCheck (c : Call 2 1) (q : Request 2) (parts : RouteParts 2 1) : Option PrepareFailure :=
  r2rPrepareValidate (2 ^ 64) (parts.stages.map fun s =>
    (stageFold (Pencil.layout ⟨s.output.shape, c.input.parts, c.input.parts_pos, s.output.decomp,
      fun _ _ _ => Subsingleton.elim _ _, s.output.perm⟩ c.coord) s.axis c.extra.prod,
        stageKind q.transform s.axis))

lemma prepare_eq (c : Call 2 1) (q : Request 2) (parts : RouteParts 2 1)
    (setup warm : Option Error) :
    c.prepare q parts (2 ^ 64) setup warm = match setup with
      | some e => .error e
      | none => match stageCheck c q parts with
        | some f => .error f.toError
        | none => match warm with
          | some e => .error e
          | none => .ok () := by
  have same : r2rPrepareValidate (2 ^ 64) (parts.stages.map fun s =>
      (stageFold ((onGrid c.input s.output).layout c.coord) s.axis c.extra.prod,
        stageKind q.transform s.axis)) = stageCheck c q parts := by
    simp only [onGrid_one]; rfl
  unfold Call.prepare; rw [same]
  cases setup <;> cases stageCheck c q parts <;> cases warm <;> rfl

lemma rankPrepare_eq {calls : Fin 2 → Call 2 1} {res : Resources 2} {s : Fin 2} {q : Request 2}
    {b : Provider} {parts : RouteParts 2 1} (resolve : (calls s).resolve = .ok (q, b))
    (route : (calls s).route q (res.route s) = .ok parts) :
    rankPrepare calls res s =
      (calls s).prepare q parts res.usizeMax (res.prepareSetup s) (res.prepareWarm s) := by
  unfold rankPrepare
  rw [resolve]
  simp only [Except.bind, route]

/-- The request of `call`. -/
def request : Request 2 := ⟨[0, 1], .c2c .ortho, ![4, 3]⟩

theorem geometry (s : Fin 2) : geometryError (layoutOf (call s).input) = none := by
  show geometryError (layoutOf witnessPencil) = none; decide

theorem call_resolve (s : Fin 2) :
    (call s).resolve = .ok (request, .cpu) := rfl

theorem call_routes (res : Resources 2) (routed : ∀ s, res.route s = none) (s : Fin 2) :
    ∃ parts, rankRoute call res s = .ok parts := by
  unfold rankRoute; rw [call_resolve, routed s]
  exact route_total (call s) request (by decide) (geometry s)

theorem call_check (s : Fin 2) (parts) (route : (call s).route request none = .ok parts) :
    stageCheck (call s) request parts = none := by
  obtain ⟨-, -, ne, run⟩ := (route_ok ..).mp route
  have all : ∀ s : Fin 2, (unifiedBuildRoute (layoutOf (call s).input) request.listed (by decide)
      (orientationOf request.transform) (request.full (request.listed.getLast (by decide)))
      (call s).permuteDims).all (fun parts =>
        (stageCheck (call s) request parts).isNone) = true := by
    decide
  have := all s
  rw [run] at this
  exact Option.isNone_iff_eq_none.mp this

/-- Both ranks build the plan. -/
theorem build_accepted (r : Fin 2) : ∃ v, buildCore call ample r = .ok v :=
  buildCore_succeeds call ample 0 (call_agrees _ fun _ => rfl)
    (fun s => ⟨_, _, call_resolve s, fun parts h => by
      show (call s).prepare request parts (2 ^ 64) none none = _
      rw [prepare_eq, call_check s parts h]⟩)
    (fun s => (geometryError_eq_inputError 0 _).symm.trans (geometry s)) (fun _ => rfl)
    (fun _ => ⟨rfl, rfl, rfl, rfl⟩) (fun _ _ _ => rfl) r

theorem header_rejected (r : Fin 2) :
    buildCore (against { call 1 with extra := [2, 1] }) ample r = .error .otherPreflight :=
  buildCore_header_error _ _ _ fun h => absurd ((headerAgrees_iff _).mp h 1) (by decide)

/-- Rank 1 lists an axis that does not exist: it reports so, and rank 0 the shared failure. -/
theorem axes_rejected :
    buildCore (against { call 1 with axes := [5] }) ample 1 = .error .invalidAxes ∧
      buildCore (against { call 1 with axes := [5] }) ample 0 = .error .otherPreflight := by
  constructor <;>
    exact buildCore_request_error _ _ _ (header_of_extra _ (by decide)) ⟨1, .invalidAxes, rfl⟩

/-- The engine errors: a failed setup, a broken engine and two thread pools. -/
theorem engine_rejected :
    buildCore (against { call 1 with engine := .error .otherPreflight }) ample 1 =
        .error .otherPreflight ∧
      buildCore (against { call 1 with engine := .ok ⟨1, .cpu, true⟩ }) ample 1 =
        .error .otherPreflight ∧
      buildCore (against { call 1 with engine := .ok ⟨2, .fftw true 2 (by decide), false⟩ }) ample
        1 = .error .unsupported := by
  refine ⟨?_, ?_, ?_⟩
  · exact buildCore_request_error _ _ _ (header_of_extra _ (by decide)) ⟨1, .otherPreflight, rfl⟩
  · exact buildCore_request_error _ _ _ (header_of_extra _ (by decide)) ⟨1, .otherPreflight, rfl⟩
  · exact buildCore_request_error _ _ _ (header_of_extra _ (by decide)) ⟨1, .unsupported, rfl⟩

/-- Ranks that ask for different normalizations, or a descriptor that a rank cannot build. -/
theorem descriptor_rejected (r : Fin 2) :
    buildCore (against { call 1 with family := .fftn .forward }) ample r = .error .otherPreflight ∧
      buildCore call { ample with descriptor := ![true, false] } r = .error .otherPreflight := by
  constructor
  · refine buildCore_descriptor_error _ _ _ (header_of_extra _ (by decide)) (fun s => ?_)
      fun h => ?_
    · fin_cases s <;> exact ⟨_, rfl⟩
    · exact absurd (Except.ok.inj (h.2.2 1)) (by decide)
  · exact buildCore_descriptor_error _ _ _ (header_of_extra _ fun _ => rfl)
      (fun s => ⟨_, call_resolve s⟩) fun h => absurd (h.2.1 1) (by decide)

/-- The first axis is distributed instead of the last one. -/
theorem layout_rejected (r : Fin 2) :
    buildCore (fun s => { call s with input := { witnessPencil with
      dec := fun _ => 0, dec_inj := fun _ _ _ => Subsingleton.elim _ _ } }) ample r =
        .error .invalidInputLayout :=
  buildCore_input_error _ _ 0 r ⟨header_of_extra _ fun _ => rfl, fun _ => rfl, fun _ => rfl⟩
    (fun _ => ⟨_, rfl⟩) _ ((geometryError_eq_inputError 0 _).symm.trans (by revert r; decide))

theorem call_prepared (s : Fin 2) (res : Resources 2) (plain : res.route s = none)
    (large : res.usizeMax = 2 ^ 64) : rankPrepare call res s =
      match res.prepareSetup s with
      | some e => .error e
      | none => match res.prepareWarm s with
        | some e => .error e
        | none => .ok () := by
  obtain ⟨parts, run⟩ := route_total (call s) request (by decide) (geometry s)
  rw [rankPrepare_eq (call_resolve s) (by rw [plain]; exact run), large, prepare_eq,
      call_check s parts run]

/-- An allocation of the route, a preparation fault or a layout fault fails on rank 1 only. -/
theorem resource_rejected :
    buildCore call { ample with route := ![none, some .otherPreflight] } 0 =
        .error .otherPreflight ∧
      buildCore call { ample with prepareWarm := ![none, some .stage] } 1 = .error .stage ∧
      buildCore call { ample with prepareWarm := ![none, some .stage] } 0 = .error .otherPreflight ∧
      buildCore call { ample with prepareSetup := ![none, some .otherPreflight] } 1 =
        .error .otherPreflight := by
  have requests (s : Fin 2) : ∃ a, (call s).resolve = .ok a := ⟨_, call_resolve s⟩
  have hrouteW : ∀ s, ({ ample with prepareWarm := ![none, some .stage] } : Resources 2).route s =
      none := fun _ => rfl
  have hrouteS : ∀ s, ({ ample with prepareSetup := ![none, some .otherPreflight] } :
      Resources 2).route s = none := fun _ => rfl
  have routesW := call_routes { ample with prepareWarm := ![none, some .stage] } hrouteW
  have routesS := call_routes { ample with prepareSetup := ![none, some .otherPreflight] } hrouteS
  refine ⟨?_, ?_, ?_, ?_⟩
  · obtain ⟨parts, h⟩ := call_routes ample (fun _ => rfl) 0
    refine (buildCore_route_error call _ 0 (call_agrees _ fun _ => rfl) requests
      ⟨1, .otherPreflight, rfl⟩).trans ?_
    exact congrArg (fun x => Except.error (reported x)) h
  · refine (buildCore_prepare_error call _ 1 (call_agrees _ fun _ => rfl) requests routesW
      ⟨1, .stage, by rw [call_prepared 1 _ rfl rfl]; rfl⟩).trans ?_
    rw [call_prepared 1 _ rfl rfl]; rfl
  · refine (buildCore_prepare_error call _ 0 (call_agrees _ fun _ => rfl) requests routesW
      ⟨1, .stage, by rw [call_prepared 1 _ rfl rfl]; rfl⟩).trans ?_
    rw [call_prepared 0 _ rfl rfl]; rfl
  · refine (buildCore_prepare_error call _ 1 (call_agrees _ fun _ => rfl) requests routesS
      ⟨1, .otherPreflight, by rw [call_prepared 1 _ rfl rfl]; rfl⟩).trans ?_
    rw [call_prepared 1 _ rfl rfl]; rfl

/-- DCT-I needs two points. -/
def dctCall (r : Fin 2) : Call 2 1 where
  input := { witnessPencil with globalShape := ![1, 3] }
  coord _ := r
  extra := []
  axes := [0]
  shape := none
  family := .r2rn [.dctI] .none
  method := .pointToPoint
  permuteDims := true
  scalarWidth := 8
  complexValues := false
  engine := .ok serialEngine

def dctRequest : Request 2 :=
  ⟨[0], .r2r (fun a => (DistributedFftRoute.RouteExecution.bindKinds [0] [.dctI] a).getD .dctI)
      .none,
    ![1, 3]⟩

theorem dct_geometry (s : Fin 2) : geometryError (layoutOf (dctCall s).input) = none := by
  revert s; decide

lemma dct_stage_invalid (s : Fin 2) (parts : RouteParts 2 1)
    (run : (dctCall s).route dctRequest none = .ok parts) :
    stageCheck (dctCall s) dctRequest parts = some .invalidShape := by
  obtain ⟨-, -, ne, run⟩ := (route_ok ..).mp run
  have all : ∀ s : Fin 2, (unifiedBuildRoute (layoutOf (dctCall s).input) dctRequest.listed
      (by decide) (orientationOf dctRequest.transform)
      (dctRequest.full (dctRequest.listed.getLast (by decide))) (dctCall s).permuteDims).all
        (fun parts => stageCheck (dctCall s) dctRequest parts == some .invalidShape) = true := by
    decide
  have := all s
  rw [run] at this
  exact eq_of_beq this

lemma dct_prepare_eq (s : Fin 2) (res : Resources 2) (routed : res.route s = none)
    (large : res.usizeMax = 2 ^ 64) :
    rankPrepare dctCall res s =
      match res.prepareSetup s with
      | some e => .error e
      | none => .error .invalidShape := by
  obtain ⟨parts, run⟩ := route_total (dctCall s) dctRequest (by decide) (dct_geometry s)
  have resolve : (dctCall s).resolve = .ok (dctRequest, .cpu) := rfl
  rw [rankPrepare_eq (calls := dctCall) (res := res) resolve (by rw [routed]; exact run),
    large, prepare_eq]
  cases res.prepareSetup s with
  | some e => rfl
  | none =>
    simp only [dct_stage_invalid s parts run, PrepareFailure.toError]

theorem length_rejected (r : Fin 2) : buildCore dctCall ample r = .error .invalidShape := by
  have total (s : Fin 2) := route_total (dctCall s) dctRequest (by decide) (dct_geometry s)
  have fail (s : Fin 2) : rankPrepare dctCall ample s = .error .invalidShape := by
    have h := dct_prepare_eq s ample rfl rfl
    simpa [ample] using h
  refine (buildCore_prepare_error dctCall ample r ⟨header_of_extra _ fun _ => rfl, fun _ => rfl,
    fun _ => rfl⟩ (fun _ => ⟨_, rfl⟩) total ⟨0, _, fail 0⟩).trans ?_
  rw [fail r]; rfl

namespace F14Witness

/-- A DCT-I of length one fails validation. The `.invalidAxes` pre-validation fault is the
`Fold::new` overflow report and wins over the length error; a warm-up fault loses to it. -/
theorem prepare_fault_precedence :
    buildCore dctCall { ample with prepareSetup := ![some .invalidAxes, none] } 0 =
        .error .invalidAxes ∧
      buildCore dctCall { ample with prepareSetup := ![some .invalidAxes, none] } 1 =
        .error .invalidShape ∧
      buildCore dctCall { ample with prepareWarm := ![some .stage, none] } 0 =
        .error .invalidShape ∧
      buildCore dctCall { ample with prepareWarm := ![some .stage, none] } 1 =
        .error .invalidShape := by
  have reqs : ∀ s, ∃ a, (dctCall s).resolve = .ok a := fun _ => ⟨_, rfl⟩
  have routes (res : Resources 2) (hroute : ∀ s, res.route s = none) :
      ∀ s, ∃ parts, rankRoute dctCall res s = .ok parts := by
    intro s
    obtain ⟨parts, run⟩ := route_total (dctCall s) dctRequest (by decide) (dct_geometry s)
    refine ⟨parts, ?_⟩
    unfold rankRoute
    rw [show (dctCall s).resolve = .ok (dctRequest, .cpu) from rfl]
    simpa [Except.bind, hroute s] using run
  have agree : ∀ res : Resources 2, (∀ s, res.descriptor s) → CallsAgree dctCall res :=
    fun res ready => ⟨header_of_extra _ fun _ => rfl, ready, fun _ => rfl⟩
  let resSetup : Resources 2 := { ample with prepareSetup := ![some .invalidAxes, none] }
  let resWarm : Resources 2 := { ample with prepareWarm := ![some .stage, none] }
  have hSetup0 : rankPrepare dctCall resSetup 0 = .error .invalidAxes := by
    have h := dct_prepare_eq 0 resSetup rfl rfl
    simpa [resSetup] using h
  have hSetup1 : rankPrepare dctCall resSetup 1 = .error .invalidShape := by
    have h := dct_prepare_eq 1 resSetup rfl rfl
    simpa [resSetup] using h
  have hWarm0 : rankPrepare dctCall resWarm 0 = .error .invalidShape := by
    have h := dct_prepare_eq 0 resWarm rfl rfl
    simpa [resWarm, ample] using h
  have hWarm1 : rankPrepare dctCall resWarm 1 = .error .invalidShape := by
    have h := dct_prepare_eq 1 resWarm rfl rfl
    simpa [resWarm, ample] using h
  refine ⟨?_, ?_, ?_, ?_⟩
  · refine (buildCore_prepare_error dctCall resSetup 0 (agree _ fun _ => rfl) reqs
      (routes _ fun _ => rfl) ⟨0, .invalidAxes, hSetup0⟩).trans ?_
    rw [hSetup0]; rfl
  · refine (buildCore_prepare_error dctCall resSetup 1 (agree _ fun _ => rfl) reqs
      (routes _ fun _ => rfl) ⟨0, .invalidAxes, hSetup0⟩).trans ?_
    rw [hSetup1]; rfl
  · refine (buildCore_prepare_error dctCall resWarm 0 (agree _ fun _ => rfl) reqs
      (routes _ fun _ => rfl) ⟨0, .invalidShape, hWarm0⟩).trans ?_
    rw [hWarm0]; rfl
  · refine (buildCore_prepare_error dctCall resWarm 1 (agree _ fun _ => rfl) reqs
      (routes _ fun _ => rfl) ⟨0, .invalidShape, hWarm0⟩).trans ?_
    rw [hWarm1]; rfl

end F14Witness

namespace F15Witness

/-- Rank 0 has a reverse workspace-requirements fault; its own error survives, rank 1 reports the
shared failure. -/
def reverseRes : Resources 2 :=
  { ample with transitionFault := fun r slot gate =>
      if r = 0 ∧ slot = 1 ∧ gate = .backwardRequirements then some .stage else none }

lemma call_route_kind (s : Fin 2) (parts : RouteParts 2 1)
    (run : (call s).route request none = .ok parts) :
    transitionKindAt parts 1 = some .distributed := by
  obtain ⟨-, -, ne, run⟩ := (route_ok ..).mp run
  have h : ∀ s : Fin 2, (((unifiedBuildRoute (layoutOf (call s).input) request.listed
      (by decide) (orientationOf request.transform)
      (request.full (request.listed.getLast (by decide))) (call s).permuteDims).map fun p =>
        decide (transitionKindAt p 1 = some .distributed)) = some true) := by decide
  have hs := h s
  rw [run] at hs
  simp only [Option.map_some, Option.some.injEq, decide_eq_true_eq] at hs
  exact hs

lemma call_routeKindAt (res : Resources 2) (plain : ∀ s, res.route s = none)
    (s : Fin 2) : routeKindAt call res s 1 = some .distributed := by
  obtain ⟨parts, run⟩ := route_total (call s) request (by decide) (geometry s)
  rw [routeKindAt_eq_of (routePartsAt_eq_some (call_resolve s)
    (by rw [plain s]; exact run)) 1]
  exact call_route_kind s parts run

lemma reverseRes_fault_only (s : Fin 2) (slot : ℕ) (gate : TransitionGate)
    (hne : (slot, gate) ≠ (1, .backwardRequirements)) :
    reverseRes.transitionFault s slot gate = none := by
  change (if s = 0 ∧ slot = 1 ∧ gate = .backwardRequirements then
    (some Error.stage : Option Error) else none) = none
  split_ifs with h
  · exfalso
    apply hne
    rw [h.2.1, h.2.2]
  · rfl

lemma reverseRes_active (s : Fin 2) :
    gateActiveAt (routeKindAt call reverseRes s 1) .backwardRequirements = true := by
  rw [call_routeKindAt reverseRes (fun _ => rfl) s]
  simp [gateActiveAt, transitionGates]

lemma reverseRes_gateLocal (s : Fin 2) :
    gateLocal call reverseRes s 1 .backwardRequirements =
      if s = 0 then (Except.error Error.stage : Except Error Unit) else Except.ok () := by
  unfold gateLocal
  rw [reverseRes_active s]
  simp only [↓reduceIte]
  by_cases hs : s = 0 <;> simp [reverseRes, hs]

lemma reverseRes_bad (r : Fin 2) :
    checkGate call reverseRes r 1 .backwardRequirements =
      .error (if r = 0 then .stage else .otherPreflight) := by
  unfold checkGate
  have hany : (List.finRange 2).any
      (fun s => gateActiveAt (routeKindAt call reverseRes s 1) .backwardRequirements) = true := by
    exact List.any_eq_true.mpr ⟨0, List.mem_finRange 0, reverseRes_active 0⟩
  rw [ite_eq_left hany]
  have bad : ∃ s e, gateLocal call reverseRes s 1 .backwardRequirements = .error e :=
    ⟨0, .stage, by rw [reverseRes_gateLocal 0]; rfl⟩
  rw [agreeResult_error bad r]
  by_cases hr : r = 0 <;> simp [reverseRes_gateLocal, hr]

/-- A successful build returns the request, route, stored descriptor and provider. -/
theorem built_result_carries_descriptor (r : Fin 2) :
    ∃ q parts d b, buildCore call ample r = .ok (q, parts, d, b) ∧
      d = descriptor (call r) q b := by
  obtain ⟨⟨q, parts, d, b⟩, h⟩ := build_accepted r
  obtain ⟨-, -, -, b', -, hdesc, hb⟩ :=
    (PencilSpec.Algorithm.Fft.PlanBuild.buildCore_ok_iff call ample r q parts d b).mp h
  refine ⟨q, parts, d, b, h, ?_⟩
  rw [hb]
  exact hdesc

/-- A failure at the reverse workspace-requirements gate: rank 0 keeps its own error, rank 1
reports the shared failure. -/
theorem reverse_requirements_rejected :
    buildCore call reverseRes 0 = .error .stage ∧
      buildCore call reverseRes 1 = .error .otherPreflight := by
  have reqs : ∀ s, ∃ a, (call s).resolve = .ok a := fun s => ⟨_, call_resolve s⟩
  have routes : ∀ s, ∃ parts, rankRoute call reverseRes s = .ok parts :=
    call_routes reverseRes (fun _ => rfl)
  have prepared : ∀ s, ∃ u, rankPrepare call reverseRes s = .ok u := by
    intro s
    refine ⟨(), ?_⟩
    have h := call_prepared s reverseRes rfl rfl
    simpa [reverseRes, ample] using h
  have layouts : ∀ s, reverseRes.initialLayouts s = none ∧
      reverseRes.transitionLayouts s = none ∧
      reverseRes.initialVec s = none ∧ reverseRes.routeVec s = none :=
    fun _ => ⟨rfl, rfl, rfl, rfl⟩
  have agree : CallsAgree call reverseRes := call_agrees _ fun _ => rfl
  have onlyBad : ∀ s slot' gate', (slot', gate') ≠ (1, .backwardRequirements) →
      reverseRes.transitionFault s slot' gate' = none := reverseRes_fault_only
  constructor
  · refine buildCore_transition_error call reverseRes 0 agree reqs routes prepared layouts
      1 .backwardRequirements .stage onlyBad ?_
    rw [reverseRes_bad 0]; rfl
  · refine buildCore_transition_error call reverseRes 1 agree reqs routes prepared layouts
      1 .backwardRequirements .otherPreflight onlyBad ?_
    rw [reverseRes_bad 1]; rfl

end F15Witness

end PencilSpec.Algorithm.Fft.PlanWitness
