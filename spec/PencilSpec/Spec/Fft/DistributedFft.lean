import PencilSpec.Spec.Array.Distribution
import PencilSpec.Spec.Array.ArrayOps
import PencilSpec.Spec.Fft.Dft
import PencilSpec.Spec.Fft.R2cNd
import PencilSpec.Spec.Fft.FftApi

/-! Exact transforms, distributed value preservation, planning errors and the C2R acceptance
boundary. `DistributedFftExecution` specifies the observable state of calls. -/
namespace PencilSpec.Spec.Fft.DistributedFft

open PencilSpec.Spec.Array

open PencilSpec.Spec.Array.Distribution PencilSpec.Spec.Fft.Dft PencilSpec.Spec.Fft.FftApi
open PencilSpec.Spec.Fft.R2cNd PencilSpec.Spec.Array.ArrayOps

variable {N M n m : ℕ} {α : Type}

inductive ApiDir where
  | forward | inverse
  deriving DecidableEq

def ApiDir.flip : ApiDir → ApiDir
  | .forward => .inverse
  | .inverse => .forward

inductive MathDir where
  | forward | backward
  deriving DecidableEq

inductive Transform (N : ℕ) where
  | c2c (norm : FftNorm)
  | r2c (axis : Fin N) (norm : FftNorm)
  | c2r (axis : Fin N) (norm : FftNorm)
  | r2r (kind : Fin N → R2rKind) (norm : R2rNorm)
  | dht (norm : R2rNorm)

def Transform.direction (t : Transform N) (d : ApiDir) : MathDir :=
  match t, d with
  | .c2r .., .forward => .backward
  | .c2r .., .inverse => .forward
  | _, .forward => .forward
  | _, .inverse => .backward

def Transform.realAxis : Transform N → Option (Fin N)
  | .r2c a _ | .c2r a _ => some a
  | _ => none

abbrev Coord (N : ℕ) := Fin N → ℕ
abbrev Field (N : ℕ) := Coord N → ℂ

/-- `full` always uses the logical real length, never the stored half extent. -/
structure Plan (N : ℕ) where
  full : Coord N
  axes : List (Fin N)
  distinct : axes.Nodup
  nonempty : axes ≠ []
  transform : Transform N
  extra : List ℕ

def Plan.endpoint (p : Plan N) (dir : ApiDir) : Coord N :=
  match p.transform.realAxis, p.transform.direction dir with
  | some a, .backward => Function.update p.full a (halfSpectrumLen (p.full a))
  | _, _ => p.full

theorem fft_scale_product (norm : FftNorm) (xs : List ℕ) :
    norm.forwardScale xs.prod = (xs.map norm.forwardScale).prod ∧
    norm.backwardScale xs.prod = (xs.map norm.backwardScale).prod := by
  induction xs with
  | nil => cases norm <;> simp [FftNorm.forwardScale, FftNorm.backwardScale]
  | cons a as ih =>
    rw [List.prod_cons, List.map_cons, List.map_cons, List.prod_cons, List.prod_cons, ← ih.1, ← ih.2]
    cases norm <;> simp [FftNorm.forwardScale, FftNorm.backwardScale, mul_comm]

theorem r2r_scale_product (norm : R2rNorm) (xs : List ℕ) :
    norm.scale xs.prod = (xs.map norm.scale).prod := by
  induction xs with
  | nil => cases norm <;> simp [R2rNorm.scale]
  | cons a as ih =>
    rw [List.prod_cons, List.map_cons, List.prod_cons, ← ih]
    cases norm <;> simp [R2rNorm.scale, mul_comm]

def effectiveKind (d : ApiDir) (k : R2rKind) :=
  match d with | .forward => k | .inverse => k.backwardKind

def Plan.factor (p : Plan N) (axis : Fin N) : ℕ :=
  match p.transform with
  | .r2r kind _ => (kind axis).normalizationFactor (p.full axis)
  | _ => p.full axis

noncomputable def Plan.scale (p : Plan N) (dir : ApiDir) : ℝ :=
  let total := (p.axes.map p.factor).prod
  match p.transform with
  | .r2r _ norm | .dht norm => norm.scale total
  | .c2c norm | .r2c _ norm | .c2r _ norm =>
    match p.transform.direction dir with
    | .forward => norm.forwardScale total
    | .backward => norm.backwardScale total

theorem scale_by_axis (p : Plan N) (d : ApiDir) :
    p.scale d = (p.axes.map fun a => match p.transform with
      | .r2r _ norm | .dht norm => norm.scale (p.factor a)
      | .c2c norm | .r2c _ norm | .c2r _ norm => match p.transform.direction d with
        | .forward => norm.forwardScale (p.factor a)
        | .backward => norm.backwardScale (p.factor a)).prod := by
  unfold Plan.scale
  cases ht : p.transform <;> cases d <;>
    simp only [Transform.direction, (fft_scale_product _ _).1, (fft_scale_product _ _).2,
      r2r_scale_product, List.map_map, Function.comp_def]

noncomputable def fourierKernel (d : MathDir) (shape : Coord N) (a : Fin N) (j k : ℕ) : ℂ :=
  match d with
  | .forward => dftKernel (shape a) j k
  | .backward => starRingEnd ℂ (dftKernel (shape a) j k)

/-- A half-spectrum line is computed before any complex transverse stage. -/
noncomputable def r2cNd (p : Plan N) (a : Fin N) (x : Coord N → ℝ) : Field N :=
  applyAxisList p.full p.axes.dropLast (fourierKernel .forward p.full) fun g =>
    r2c (p.full a) (fun j => x (Function.update g a j)) (g a)

noncomputable def transverseInverse (p : Plan N) (x : Field N) : Field N :=
  applyAxisList p.full p.axes.dropLast (fourierKernel .backward p.full) x

/-- Do not project onto the real line until after the transverse inverse. -/
noncomputable def c2rNd (p : Plan N) (a : Fin N) (x : Field N) (g : Coord N) : ℝ :=
  c2r (p.full a) (fun k => transverseInverse p x (Function.update g a k)) (g a)

/-- Real endpoints are embedded in ℂ. Real-to-real kernels also act on the imaginary part of a
complex input. The DHT coefficient is `cos + sin`. -/
noncomputable def globalTransform (p : Plan N) (d : ApiDir) (x : Field N) (g : Coord N) : ℂ :=
  let direction := p.transform.direction d
  (p.scale d : ℂ) * match p.transform with
    | .c2c _ => applyAxisList p.full p.axes (fourierKernel direction p.full) x g
    | .r2c a _ | .c2r a _ => match direction with
      | .forward => r2cNd p a (fun i => (x i).re) g
      | .backward => (c2rNd p a x g : ℂ)
    | .r2r kind _ => applyAxisList p.full p.axes
        (fun a j k => ↑(r2rCoeff (effectiveKind d (kind a)) (p.full a) j k)) x g
    | .dht _ => applyAxisList p.full p.axes (fun a j k =>
        let z := dftKernel (p.full a) j k
        ((z.re - z.im : ℝ) : ℂ)) x g

/-! ## Requests and legal distributed routes -/

/-- Rust preflight error mapping: `unsupported` is `MpiFftError::Unsupported` (`run.validate`,
engine admissibility, or plan `r2rError`), static in-place gates fail at Rust typecheck,
`workspaceMismatch` is `FftError::WorkspaceMismatch`, `invalidCarrierState` is
`MpiFftError::InvalidCarrierState` (`.active dir` matches state and active layout), and
`otherPreflight` covers `PreparationFailed`, `CollectiveDescriptorMismatch`, `BrokenEngine`,
peer `CollectivePreconditionFailed`, layout/extra/buffer-length, and array errors. -/
inductive Error where
  | invalidDimensions | zeroGlobalExtent | invalidInputLayout | invalidAxes | invalidShape
  | invalidKinds | unsupported | workspaceMismatch | invalidCarrierState | invalidSpectrum
  | stage | peerPanicked | otherPreflight
  deriving DecidableEq

def Canonical (input : Layout N M) : Prop :=
  input.perm = Equiv.refl _ ∧ ∀ t, (input.dist.decomp t).val = N - M + t.val

/-- Classify shape errors after axis resolution. A valid explicit shape for a standalone C2R plan
must restore the real length in the last position. -/
def c2rShapeError (input : Coord N) (axes : List (Fin N)) (request : Option (List ℕ)) :
    Option Error :=
  match request, axes.getLast? with
  | some lengths, some a =>
    let real := lengths.getLast?.getD 0
    if lengths.length ≠ axes.length ∨ real = 0 then some .invalidShape
    else if lengths.dropLast ≠ axes.dropLast.map input ∨ halfSpectrumLen real ≠ input a
      then some .unsupported else none
  | _, _ => some .invalidShape

def ValidRequest (p : Plan N) (listed : List ℤ) (shape : Option (List ℕ))
    (kinds : List R2rKind) : Prop :=
  resolveAxes N listed = some p.axes ∧ match p.transform with
    | .r2c a _ => RfftnRequestValid N (p.endpoint .forward) listed shape a (p.endpoint .inverse)
    | .c2r a _ => IrfftnRequestValid N (p.endpoint .forward) listed shape a (p.endpoint .inverse)
    | .r2r kind _ => shape = none ∧ (kinds.length = 1 ∨ kinds.length = p.axes.length) ∧
      (∀ i : Fin p.axes.length, kinds[if kinds.length = 1 then 0 else i.val]? = some (kind p.axes[i])) ∧
      ∀ a ∈ p.axes, (kind a).ValidLen (p.full a)
    | .c2c _ | .dht _ => shape = none

def ValidTransform (p : Plan N) : Prop :=
  (∀ a, 0 < p.full a) ∧ (∃ listed shape kinds, ValidRequest p listed shape kinds)

def ValidPlan (p : Plan N) (input : Layout N M) : Prop :=
  0 < M ∧ M < N ∧ (∀ t, 0 < input.dist.grid t) ∧ Canonical input ∧
  input.dist.globalShape = p.endpoint .forward ∧ ValidTransform p

/-- A stage transforms one full local line. A route can change distribution between stages, but
cannot split the axis currently being transformed. -/
structure Stage (N M : ℕ) where
  axis : Fin N
  layout : Layout N M

def StageOrder (p : Plan N) (axes : List (Fin N)) : Prop :=
  axes.Perm p.axes ∧ match p.transform with
    | .r2c a _ => axes.head? = some a
    | .c2r a _ => axes.getLast? = some a
    | _ => True

def ValidRoute (p : Plan N) (input output : Layout N M) (stages : List (Stage N M)) : Prop :=
  ValidPlan p input ∧ output.dist.globalShape = p.endpoint .inverse ∧
  output.topoId = input.topoId ∧ output.dist.grid = input.dist.grid ∧
  StageOrder p (stages.map Stage.axis) ∧
  (∀ stage ∈ stages, stage.layout.topoId = input.topoId ∧
    stage.layout.dist.grid = input.dist.grid ∧
    (∀ t, stage.layout.dist.decomp t ≠ stage.axis) ∧
    stage.layout.dist.globalShape = (match p.transform with
      | .r2c .. => p.endpoint .inverse
      | _ => p.endpoint .forward)) ∧
  ∃ last, stages.getLast? = some last ∧ last.layout.dist.decomp = output.dist.decomp ∧
    last.layout.perm = output.perm

/-- A local slot exists only for an owned point. `extra` stays identical at both endpoints,
independent of the number of redistribution stages. -/
structure Storage (P : PencilDist N M) (extra : List ℕ) where
  len : (Fin M → ℕ) → ℕ
  layout : ∀ c, LocalStorageLayout (Point P c extra) (len c) extra.prod
  buf : ∀ c, Fin (len c * extra.prod) → ℂ

def Represents {P : PencilDist N M} {extra : List ℕ} (data : Storage P extra)
    (global : Fin extra.prod → Field N) : Prop :=
  ∀ c (i : Point P c extra), data.buf c ((data.layout c).slot i) =
    global (extraEquiv extra ⟨i.val.2, i.property.2⟩) i.val.1

/-- Every logical field can be placed in a fixed choice of legal slot maps, including on empty
ranks. No particular storage order is needed here. -/
theorem storage_exists (P : PencilDist N M) (extra : List ℕ) (x : Fin extra.prod → Field N) :
    ∃ data : Storage P extra, Represents data x := by
  classical
  let encode (c : Fin M → ℕ) (g : Spatial P c) : ∀ i, Fin (P.globalShape i) :=
    fun i => ⟨g.val i, g.property.2.1 i⟩
  have inj (c) : Function.Injective (encode c) := by
    intro g h eq
    exact Subtype.ext (funext fun i => congrArg Fin.val (congrFun eq i))
  let spatialFinite (c) : Fintype (Spatial P c) := Fintype.ofInjective _ (inj c)
  choose layout _ using fun c => factoredLayout_exists (Fintype.equivFin (Spatial P c)) extra
  let value (c) (i : Point P c extra) := x (extraEquiv extra ⟨i.val.2, i.property.2⟩) i.val.1
  refine ⟨⟨fun c => Fintype.card (Spatial P c), layout,
    fun c j => value c ((layout c).slot.symm j)⟩, ?_⟩
  intro c i
  change value c ((layout c).slot.symm ((layout c).slot i)) = value c i
  rw [Equiv.symm_apply_apply]

def DistributedFftPreservesGlobal (p : Plan N) (input output : Layout N M)
    (stages : List (Stage N M)) (d : ApiDir)
    (src : Storage (if d = .forward then input.dist else output.dist) p.extra)
    (dst : Storage (if d = .forward then output.dist else input.dist) p.extra) : Prop :=
  ValidRoute p input output stages ∧ ∃ x, Represents src x ∧
    (p.transform.realAxis ≠ none → p.transform.direction d = .forward →
      ∀ e g, (∀ a, g a < p.full a) → (x e g).im = 0) ∧
    Represents dst (fun e => globalTransform p d (x e))

/-! ## Planning, options and the C2R validation boundary -/

noncomputable def inputError (input : Layout N M) : Option Error := by
  classical
  exact if M = 0 ∨ N ≤ M then some .invalidDimensions
    else if ∃ a, input.dist.globalShape a = 0 then some .zeroGlobalExtent
    else if ¬ Canonical input then some .invalidInputLayout else none

local macro "r2rErrorBody%" axes:term:max shape:term:max kinds:term:max
    ok:term:max : term =>
  `(if ($shape).isSome then some Error.unsupported
    else if ($kinds).length ≠ 1 ∧ ($kinds).length ≠ ($axes).length then some Error.invalidKinds
    else if ∀ pair ∈ ($axes).zip (if ($kinds).length = 1 then
      List.replicate ($axes).length (($kinds).headD .dctI) else $kinds), $ok pair
      then none else some Error.invalidShape)

noncomputable def r2rError (full : Coord N) (axes : List (Fin N)) (shape : Option (List ℕ))
    (kinds : List R2rKind) : Option Error := by
  classical exact r2rErrorBody% axes shape kinds (fun pair => pair.2.ValidLen (full pair.1))

/-- `R2rStages::prepare` also rejects a logical DFT length that does not fit `usize`. -/
noncomputable def r2rErrorBounded (usizeMax : ℕ) (full : Coord N) (axes : List (Fin N))
    (shape : Option (List ℕ)) (kinds : List R2rKind) : Option Error := by
  classical exact r2rErrorBody% axes shape kinds (fun pair =>
    pair.2.ValidLen (full pair.1) ∧ pair.2.normalizationFactor (full pair.1) ≤ usizeMax)

theorem r2rErrorBounded_eq_r2rError_of_representable (usizeMax : ℕ) (full : Coord N)
    (axes : List (Fin N)) (shape : Option (List ℕ)) (kinds : List R2rKind)
    (hrep : ∀ pair ∈ axes.zip (if kinds.length = 1 then
      List.replicate axes.length (kinds.head?.getD .dctI) else kinds),
      pair.2.normalizationFactor (full pair.1) ≤ usizeMax) :
    r2rErrorBounded usizeMax full axes shape kinds = r2rError full axes shape kinds := by
  classical
  have hvalid : (∀ a b, (a, b) ∈ axes.zip (if kinds.length = 1 then
      List.replicate axes.length (kinds.head?.getD .dctI) else kinds) →
      b.ValidLen (full a) ∧ b.normalizationFactor (full a) ≤ usizeMax) ↔
    (∀ a b, (a, b) ∈ axes.zip (if kinds.length = 1 then
      List.replicate axes.length (kinds.head?.getD .dctI) else kinds) → b.ValidLen (full a)) :=
    ⟨fun h a b hp => (h a b hp).1, fun h a b hp => ⟨h a b hp, hrep (a, b) hp⟩⟩
  unfold r2rErrorBounded r2rError; simp [hvalid]

inductive Provider where
  | cpu
  | fftw (measure : Bool) (threads : ℕ) (positive : 0 < threads)
  deriving DecidableEq

structure Engine where
  cpuThreads : ℕ
  provider : Provider
  broken : Bool
  deriving DecidableEq

def serialEngine : Engine := ⟨1, .cpu, false⟩

def EngineAdmissible (engine : Engine) : Prop :=
  0 < engine.cpuThreads ∧ engine.broken = false ∧
    match engine.provider with
    | .cpu => True
    | .fftw _ threads _ => 1 < threads → engine.cpuThreads = 1

instance (engine : Engine) : Decidable (EngineAdmissible engine) := by
  unfold EngineAdmissible
  cases engine.provider <;> infer_instance

def EngineAgreement [NeZero n] (engines : Fin n → Engine) : Prop :=
  (∀ r, EngineAdmissible (engines r)) ∧
    ∀ r, (engines r).provider = (engines 0).provider

def executionEngineError (backend : Provider) (engine : Engine) : Option Error :=
  if engine.broken then some .otherPreflight
  else if ¬ EngineAdmissible engine then some .unsupported
  else if engine.provider ≠ backend then some .unsupported
  else none

inductive Method where
  | pointToPoint | allToAllv
  deriving DecidableEq

def overlapUnsupported (inPlace overlap : Bool) (method : Method) : Bool :=
  overlap && (inPlace || method != .pointToPoint)

def OverlapContract (inPlace overlap : Bool) (method : Method) (error : Option Error) : Prop :=
  error = if overlapUnsupported inPlace overlap method then some .unsupported else none

/-- Rank-local observations, not a reduction. Successful runs with or without instrumentation and
overlap have the same required values. -/
def TimingContract (timing success : Bool) (localTimes : Fin n → ℕ)
    (report : Fin n → Option ℕ) (actual expected : α) : Prop :=
  (success = true → actual = expected) ∧
  ∀ r, report r = if timing && success then some (localTimes r) else none

/-- Exact finite statistics of one endpoint plane. `finite` records the runtime checks on
components, tolerances and reduction results separately. -/
structure Plane where
  finite : Bool
  maxIm : ℝ
  normRe : ℝ
  normIm : ℝ

def SpectrumAccepted (realLen batches : ℕ) (absTol relTol : ℝ)
    (planes : Fin batches → ℕ → Plane) : Prop :=
  ∀ b k, IsConstrainedEndpoint realLen k →
    let stats := planes b k
    stats.finite = true ∧ SpectrumPlaneAccepted absTol relTol stats.maxIm stats.normRe stats.normIm

/-- Logical values on the complex side of the boundary, after the normalized transverse inverse
stages but before the real-axis projection. -/
noncomputable def boundaryValues (p : Plan N) (norm : FftNorm) (x : Field N) (g : Coord N) : ℂ :=
  ↑(norm.backwardScale (p.axes.dropLast.map p.full).prod) * transverseInverse p x g

/-- The flags refer to the post-transverse values and their reductions. Only DC and a present even
Nyquist plane are inspected in each extra batch. -/
def BoundaryStatistics (p : Plan N) (a : Fin N) (norm : FftNorm)
    (input : Fin p.extra.prod → Field N) (planes : Fin p.extra.prod → ℕ → Plane) : Prop :=
  ∀ b k, IsConstrainedEndpoint (p.full a) k → (planes b k).finite = true →
    ∃ points : Finset (Coord N),
      (∀ g, g ∈ points ↔ g a = k ∧ ∀ i, g i < p.full i) ∧
      let z := boundaryValues p norm (input b)
      let stats := planes b k
      (∀ g ∈ points, |(z g).im| ≤ stats.maxIm) ∧
      (∃ g ∈ points, |(z g).im| = stats.maxIm) ∧
      stats.normRe = Real.sqrt (∑ g ∈ points, (z g).re ^ 2) ∧
      stats.normIm = Real.sqrt (∑ g ∈ points, (z g).im ^ 2)

end PencilSpec.Spec.Fft.DistributedFft
