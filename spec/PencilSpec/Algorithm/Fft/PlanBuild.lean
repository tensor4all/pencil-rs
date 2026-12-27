import PencilSpec.Algorithm.Fft.PlanRequest
import PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry

/-! `build_core`: the collective plan constructor over all ranks. -/
namespace PencilSpec.Algorithm.Fft.PlanBuild

open PencilSpec.Algorithm.Array.TransposeDistributed (Pencil)
open PencilSpec.Spec.Fft.Dft PencilSpec.Spec.Fft.FftApi PencilSpec.Spec.Fft.DistributedFft
open DistributedFftRoute.StageRoute (StageLayout RouteStage StageValid Chained)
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

/-- `agree_result`: a rank keeps its own error, and its peers report the shared failure. -/
noncomputable def agreeResult {α : Type} (results : Fin n → Except Error α) (r : Fin n) :
    Except Error α := by
  classical exact
  if ∀ q, ∃ a, results q = .ok a then results r
  else match results r with
    | .error e => .error e
    | .ok _ => .error .otherPreflight

/-- What the model does not compute: whether a rank can build its descriptor, the allocations of its
route, the boundary preparation and warm-up of the local backend, and the construction of the
transposes. A failing step may carry any error. Rust agrees each transpose in turn; `transitions`
holds what the ranks have at the first of these agreements that fails. -/
structure Resources (n : ℕ) where
  usizeMax : ℕ
  descriptor : Fin n → Bool
  route : Fin n → Option Error
  prepare : Fin n → Option Error
  transitions : Fin n → Option Error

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

/-- `prepare_stages` and `R2rStages::prepare` on one rank. -/
noncomputable def Call.prepare (c : Call N M) (q : Request N) (parts : RouteParts N M)
    (usizeMax : ℕ) (fault : Option Error) : Except Error Unit :=
  match r2rPrepareValidate usizeMax (parts.stages.map fun s =>
      (stageFold ((onGrid c.input s.output).layout c.coord) s.axis c.extra.prod,
        stageKind q.transform s.axis)) with
  | some f => .error f.toError
  | none => match fault with
    | some e => .error e
    | none => .ok ()

/-- `agree_plan_header` with `OPERATION_PLAN`. The second header has the same words under
`OPERATION_PREPARE`, so it agrees whenever this one does. -/
def HeaderAgrees [NeZero n] (calls : Fin n → Call N M) : Prop :=
  Agreed fun s => ![6, 138, countWord N, countWord M,
    countWord (2 * N + M + (calls s).extra.length + 13)]

lemma headerAgrees_iff [NeZero n] (calls : Fin n → Call N M) : HeaderAgrees calls ↔
    ∀ s, countWord (2 * N + M + (calls s).extra.length + 13) =
      countWord (2 * N + M + (calls 0).extra.length + 13) := by
  refine (agreed_iff _ fun s i => ?_).trans (forall_congr' fun s =>
      ⟨fun h => congrFun h 4, fun h => ?_⟩)
  · fin_cases i <;> first | exact countWord_lt _ | norm_num
  · simp only [h]

/-- `build_core` as seen by rank `r`. -/
noncomputable def buildCore [NeZero n] [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (r : Fin n) : Except Error (Request N × RouteParts N M) := by
  classical exact
  if ¬ HeaderAgrees calls then .error .otherPreflight
  else (agreeResult (fun s => (calls s).resolve) r).bind fun q =>
    if ¬ ∀ s, res.descriptor s then .error .otherPreflight
    else if ¬ ∀ s, ((calls s).resolve.map fun q => (descriptor (calls s) q.1 q.2).words) =
        (calls 0).resolve.map fun q => (descriptor (calls 0) q.1 q.2).words then
      .error .otherPreflight
    else (agreeResult (fun s => (calls s).resolve.bind fun q =>
        (calls s).route q.1 (res.route s)) r).bind fun parts =>
      (agreeResult (fun s => (calls s).resolve.bind fun q =>
          ((calls s).route q.1 (res.route s)).bind fun parts =>
            (calls s).prepare q.1 parts res.usizeMax (res.prepare s)) r).bind fun _ =>
        (agreeResult (fun s => match res.transitions s with
          | some e => .error e
          | none => .ok ()) r).map fun _ => (q.1, parts)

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

/-- What one rank contributes to a successful build. -/
def RankOk [NeZero N] (c : Call N M) (res : Resources n) (r : Fin n) (q : Request N) (b : Provider)
    (parts : RouteParts N M) : Prop :=
  c.resolve = .ok (q, b) ∧ c.route q (res.route r) = .ok parts ∧
    c.prepare q parts res.usizeMax (res.prepare r) = .ok () ∧ res.transitions r = none

/-- The headers and the descriptors of all ranks agree. -/
def CallsAgree [NeZero n] (calls : Fin n → Call N M) (res : Resources n) : Prop :=
  HeaderAgrees calls ∧ (∀ s, res.descriptor s) ∧
    ∀ s, ((calls s).resolve.map fun q => (descriptor (calls s) q.1 q.2).words) =
      (calls 0).resolve.map fun q => (descriptor (calls 0) q.1 q.2).words

/-- **A build succeeds on one rank exactly when every rank contributes a success and the calls
agree.** So no rank keeps a plan that a peer rejected. -/
theorem buildCore_ok_iff [NeZero n] [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (r : Fin n) (q : Request N) (parts : RouteParts N M) :
    buildCore calls res r = .ok (q, parts) ↔ CallsAgree calls res ∧
      (∀ s, ∃ q b parts, RankOk (calls s) res s q b parts) ∧
      ∃ b, RankOk (calls r) res r q b parts := by
  have step (c : Prop) [Decidable c] (x : Except Error (Request N × RouteParts N M)) (v) :
      (if ¬ c then .error .otherPreflight else x) = .ok v ↔ c ∧ x = .ok v := by
    by_cases h : c <;> simp [h]
  have moved (s : Fin n) : (match res.transitions s with
      | some e => Except.error e
      | none => .ok ()) = .ok () ↔ res.transitions s = none := by
    cases res.transitions s <;> simp
  unfold buildCore
  simp only [step, bind_ok, map_ok, agreeResult_ok]
  constructor
  · rintro ⟨h1, ⟨q0, b0⟩, ⟨a1, e1⟩, h2, h3, parts0, ⟨a2, ⟨_, e1', e2⟩⟩, ⟨⟩,
      ⟨a3, ⟨_, e1'', _, e2', e3⟩⟩, ⟨⟩, ⟨a4, e4⟩, eq⟩
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj eq
    refine ⟨⟨h1, h2, h3⟩, fun s => ?_, b0, e1, ?_, ?_, (moved r).mp e4⟩
    · obtain ⟨⟨qs, bs⟩, es⟩ := a1 s
      obtain ⟨ps, _, es', hp⟩ := a2 s
      obtain ⟨⟨⟩, _, es'', _, hp', hr⟩ := a3 s
      obtain ⟨⟨⟩, ht⟩ := a4 s
      obtain rfl := Except.ok.inj (es.symm.trans es')
      obtain rfl := Except.ok.inj (es.symm.trans es'')
      obtain rfl := Except.ok.inj (hp.symm.trans hp')
      exact ⟨qs, bs, ps, es, hp, hr, (moved s).mp ht⟩
    · obtain rfl := Except.ok.inj (e1.symm.trans e1'); exact e2
    · obtain rfl := Except.ok.inj (e1.symm.trans e1')
      obtain rfl := Except.ok.inj (e1.symm.trans e1'')
      obtain rfl := Except.ok.inj (e2.symm.trans e2'); exact e3
  · rintro ⟨⟨h1, h2, h3⟩, all, b, e1, e2, e3, e4⟩
    refine ⟨h1, (q, b), ⟨fun s => ?_, e1⟩, h2, h3, parts, ⟨fun s => ?_, _, e1, e2⟩, (),
      ⟨fun s => ?_, _, e1, _, e2, e3⟩, (), ⟨fun s => ?_, (moved r).mpr e4⟩, rfl⟩ <;>
      obtain ⟨qs, bs, ps, s1, s2, s3, s4⟩ := all s
    · exact ⟨_, s1⟩
    · exact ⟨_, _, s1, s2⟩
    · exact ⟨_, _, s1, _, s2, s3⟩
    · exact ⟨_, (moved s).mpr s4⟩

/-- All ranks succeed together. -/
theorem buildCore_uniform [NeZero n] [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (r s : Fin n) (h : ∃ v, buildCore calls res r = .ok v) :
    ∃ v, buildCore calls res s = .ok v := by
  obtain ⟨⟨q, parts⟩, h⟩ := h
  obtain ⟨agree, all, -⟩ := (buildCore_ok_iff calls res r q parts).mp h
  obtain ⟨qs, bs, ps, ok⟩ := all s
  exact ⟨(qs, ps), (buildCore_ok_iff calls res s qs ps).mpr ⟨agree, all, bs, ok⟩⟩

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

/-- The length check of `R2rStages::prepare` covers every listed axis. -/
lemma prepare_lens [NeZero N] (c : Call N M) (q : Request N) (parts : RouteParts N M) (usizeMax : ℕ)
    (fault : Option Error) (geometry : geometryError (layoutOf c.input) = none)
    (nd : q.listed.Nodup) (full : q.full = c.input.globalShape)
    (route : c.route q fault = .ok parts) (ok : c.prepare q parts usizeMax fault' = .ok ())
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
        stageKind q.transform s.axis)) = none := by
    unfold Call.prepare at ok
    split at ok
    · cases ok
    · assumption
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
    (r : Fin n) (q : Request N) (parts : RouteParts N M) (topo : ℕ)
    (built : buildCore calls res r = .ok (q, parts)) :
    ∃ (nd : q.listed.Nodup) (ne : q.listed ≠ []),
      let c := calls r
      let p := q.plan nd ne c.extra
      ValidPlan p (specLayout topo c.input) ∧
        ValidRequest p c.axes c.shape c.family.kinds ∧
        inputError (specLayout topo c.input) = none ∧
        unifiedBuildRoute (layoutOf c.input) p.axes p.nonempty (orientationOf p.transform)
          (p.full (p.axes.getLast p.nonempty)) c.permuteDims = some parts := by
  obtain ⟨-, -, b, resolve, route, prepare, -⟩ := (buildCore_ok_iff calls res r q parts).mp built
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
      exact prepare_lens (calls r) q' parts _ _ geometry nd full route prepare kind norm ht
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
when no allocation, preparation or transition fails. -/
theorem buildCore_succeeds [NeZero n] [NeZero N] (calls : Fin n → Call N M) (res : Resources n)
    (topo : ℕ) (agree : CallsAgree calls res)
    (requests : ∀ s, ∃ q b, (calls s).resolve = .ok (q, b) ∧
      ∀ parts, (calls s).route q none = .ok parts →
      (calls s).prepare q parts res.usizeMax (res.prepare s) = .ok ())
    (geometry : ∀ s, inputError (specLayout topo (calls s).input) = none)
    (routed : ∀ s, res.route s = none) (moved : ∀ s, res.transitions s = none) (r : Fin n) :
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
    exact ⟨q', b, parts, resolve, by rw [routed s]; exact h, prepared parts h, moved s⟩
  obtain ⟨q, b, parts, ok⟩ := each r
  exact ⟨(q, parts), (buildCore_ok_iff calls res r q parts).mpr ⟨agree, each, b, ok⟩⟩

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
    (calls s).prepare q.1 parts res.usizeMax (res.prepare s)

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
      (calls s).prepare q.1 parts res.usizeMax (res.prepare s)) r = _ at fail
  unfold buildCore
  rw [ite_eq_right (not_not.mpr agree.1), agreeResult_all requests r, ha]
  change (if _ then _ else if _ then _ else _) = _
  rw [ite_eq_right (not_not.mpr agree.2.1), ite_eq_right (not_not.mpr agree.2.2), route, fail]
  cases rankPrepare calls res r <;> rfl

/-- A transpose that some rank cannot construct. -/
theorem buildCore_transition_error [NeZero n] [NeZero N] (calls : Fin n → Call N M)
    (res : Resources n) (r : Fin n) (agree : CallsAgree calls res)
    (requests : ∀ s, ∃ a, (calls s).resolve = .ok a)
    (routes : ∀ s, ∃ parts, rankRoute calls res s = .ok parts)
    (prepared : ∀ s, ∃ u, rankPrepare calls res s = .ok u)
    (bad : ∃ s e, res.transitions s = some e) :
    buildCore calls res r = .error ((res.transitions r).getD .otherPreflight) := by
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
      (calls s).prepare q.1 parts res.usizeMax (res.prepare s)) r = _ at prep
  have fail := agreeResult_error (results := fun s => match res.transitions s with
    | some e => Except.error e
    | none => .ok ()) (by obtain ⟨s, e, h⟩ := bad; exact ⟨s, e, by simp only [h]⟩) r
  unfold buildCore
  rw [ite_eq_right (not_not.mpr agree.1), agreeResult_all requests r, ha]
  change (if _ then _ else if _ then _ else _) = _
  rw [ite_eq_right (not_not.mpr agree.2.1), ite_eq_right (not_not.mpr agree.2.2), route, prep]
  change Except.map _ (agreeResult _ r) = _
  rw [fail]
  cases res.transitions r <;> rfl

end PencilSpec.Algorithm.Fft.PlanBuild
