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

/-- One request for each error of `resolve_request` and `r2r_request`. -/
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

def ample : Resources 2 := ⟨2 ^ 64, fun _ => true, fun _ => none, fun _ => none, fun _ => none⟩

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

lemma prepare_eq (c : Call 2 1) (q : Request 2) (parts : RouteParts 2 1) (fault : Option Error) :
    c.prepare q parts (2 ^ 64) fault = match stageCheck c q parts with
      | some f => .error f.toError
      | none => match fault with
        | some e => .error e
        | none => .ok () := by
  have same : r2rPrepareValidate (2 ^ 64) (parts.stages.map fun s =>
      (stageFold ((onGrid c.input s.output).layout c.coord) s.axis c.extra.prod,
        stageKind q.transform s.axis)) = stageCheck c q parts := by
    simp only [onGrid_one]; rfl
  unfold Call.prepare; rw [same]
  cases stageCheck c q parts <;> cases fault <;> rfl

lemma rankPrepare_eq {calls : Fin 2 → Call 2 1} {res : Resources 2} {s : Fin 2} {q : Request 2}
    {b : Provider} {parts : RouteParts 2 1} (resolve : (calls s).resolve = .ok (q, b))
    (route : (calls s).route q (res.route s) = .ok parts) :
    rankPrepare calls res s = (calls s).prepare q parts res.usizeMax (res.prepare s) := by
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
      show (call s).prepare request parts (2 ^ 64) none = _
      rw [prepare_eq, call_check s parts h]⟩)
    (fun s => (geometryError_eq_inputError 0 _).symm.trans (geometry s)) (fun _ => rfl)
    (fun _ => rfl) r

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
    (large : res.usizeMax = 2 ^ 64) : rankPrepare call res s = match res.prepare s with
      | some e => .error e
      | none => .ok () := by
  obtain ⟨parts, run⟩ := route_total (call s) request (by decide) (geometry s)
  rw [rankPrepare_eq (call_resolve s) (by rw [plain]; exact run), large, prepare_eq,
      call_check s parts run]

/-- An allocation of the route, the warm-up or a transpose fails on rank 1 only. -/
theorem resource_rejected :
    buildCore call { ample with route := ![none, some .otherPreflight] } 0 =
        .error .otherPreflight ∧
      buildCore call { ample with prepare := ![none, some .stage] } 1 = .error .stage ∧
      buildCore call { ample with prepare := ![none, some .stage] } 0 = .error .otherPreflight ∧
      buildCore call { ample with transitions := ![none, some .otherPreflight] } 0 =
        .error .otherPreflight := by
  have requests (s : Fin 2) : ∃ a, (call s).resolve = .ok a := ⟨_, call_resolve s⟩
  have routes := call_routes { ample with prepare := ![none, some .stage] } fun _ => rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · obtain ⟨parts, h⟩ := call_routes ample (fun _ => rfl) 0
    refine (buildCore_route_error call _ 0 (call_agrees _ fun _ => rfl) requests
      ⟨1, .otherPreflight, rfl⟩).trans ?_
    exact congrArg (fun x => Except.error (reported x)) h
  · refine (buildCore_prepare_error call _ 1 (call_agrees _ fun _ => rfl) requests routes
      ⟨1, .stage, call_prepared 1 _ rfl rfl⟩).trans ?_
    rw [call_prepared 1 _ rfl rfl]; rfl
  · refine (buildCore_prepare_error call _ 0 (call_agrees _ fun _ => rfl) requests routes
      ⟨1, .stage, call_prepared 1 _ rfl rfl⟩).trans ?_
    rw [call_prepared 0 _ rfl rfl]; rfl
  · exact buildCore_transition_error call _ 0 (call_agrees _ fun _ => rfl) requests
      (call_routes _ fun _ => rfl) (fun s => ⟨(), call_prepared s _ rfl rfl⟩)
          ⟨1, .otherPreflight, rfl⟩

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

theorem length_rejected (r : Fin 2) : buildCore dctCall ample r = .error .invalidShape := by
  have geo (s : Fin 2) : geometryError (layoutOf (dctCall s).input) = none := by revert s; decide
  have total (s : Fin 2) := route_total (dctCall s) dctRequest (by decide) (geo s)
  have fail (s : Fin 2) : rankPrepare dctCall ample s = .error .invalidShape := by
    obtain ⟨parts, run⟩ := total s
    have resolve : (dctCall s).resolve = .ok (dctRequest, .cpu) := rfl
    rw [rankPrepare_eq (calls := dctCall) (res := ample) resolve run]
    change (dctCall s).prepare dctRequest parts (2 ^ 64) none = _
    obtain ⟨-, -, ne, run⟩ := (route_ok ..).mp run
    have all : ∀ s : Fin 2, (unifiedBuildRoute (layoutOf (dctCall s).input) dctRequest.listed
        (by decide) (orientationOf dctRequest.transform)
        (dctRequest.full (dctRequest.listed.getLast (by decide))) (dctCall s).permuteDims).all
          (fun parts => stageCheck (dctCall s) dctRequest parts == some .invalidShape) = true := by
      decide
    have := all s
    rw [run] at this
    rw [prepare_eq, eq_of_beq this]; rfl
  refine (buildCore_prepare_error dctCall ample r ⟨header_of_extra _ fun _ => rfl, fun _ => rfl,
    fun _ => rfl⟩ (fun _ => ⟨_, rfl⟩) total ⟨0, _, fail 0⟩).trans ?_
  rw [fail r]; rfl

end PencilSpec.Algorithm.Fft.PlanWitness
