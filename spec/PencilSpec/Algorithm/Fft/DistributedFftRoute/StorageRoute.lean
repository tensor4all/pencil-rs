import PencilSpec.Algorithm.Fft.DistributedFftRoute.StorageRun
import PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteRefinement

/-! The planned route, run on rank-local buffers, computes `globalTransform`. -/
namespace PencilSpec.Algorithm.Fft.DistributedFftRoute.StorageRoute

open PencilSpec.Algorithm.Array
open PencilSpec.Algorithm.Array.TransposeDistributed (Pencil DecompChange)
open PencilSpec.Spec.Fft.Dft PencilSpec.Spec.Fft.FftApi PencilSpec.Spec.Fft.R2cNd
open PencilSpec.Spec.Fft.DistributedFft (Field Coord ApiDir Transform Plan ValidRequest Represents
  DistributedFftPreservesGlobal ValidRoute globalTransform)
open PencilSpec.Spec.Fft.TransformLaws.Inversion
open DistributedFftRoute.StageRoute DistributedFftRoute.StageTransitions
open DistributedFftRoute.UnifiedBuildRoute DistributedFftRoute.RouteExecution
open DistributedFftRoute.RouteRefinement DistributedFftRoute.StorageRun

variable {N M : ℕ} {a : Fin N} {P Q : Pencil N M}

/-! ## The actions of a route -/

open Classical in
/-- The pencil of a planner layout on the process grid of `P`. The planner emits only injective
decompositions; the other branch is never read. -/
noncomputable def onGrid (P : Pencil N M) (l : StageLayout N M) : Pencil N M :=
  if h : Function.Injective l.decomp then ⟨l.shape, P.parts, P.parts_pos, l.decomp, h, l.perm⟩ else P

/-- One stage with the layouts around it: a transition joins `source` and `before`, and the 1-D
transform joins `before` and `after`. They differ only for the real boundary. -/
structure Leg (N M : ℕ) where
  axis : Fin N
  source : StageLayout N M
  before : StageLayout N M
  after : StageLayout N M

noncomputable def forwardActions (P : Pencil N M) (op : Fin N → ExecStage N) (legs : List (Leg N M)) :
    List (RankOp N M) :=
  legs.flatMap fun l => [.move (onGrid P l.before), .stage (onGrid P l.after) (op l.axis)]

noncomputable def inverseActions (P : Pencil N M) (op : Fin N → ExecStage N) (legs : List (Leg N M)) :
    List (RankOp N M) :=
  legs.reverse.flatMap fun l => [.stage (onGrid P l.before) (op l.axis), .move (onGrid P l.source)]

/-- Consecutive legs share a layout. -/
def LegChain : StageLayout N M → List (Leg N M) → StageLayout N M → Prop
  | cur, [], last => cur = last
  | cur, l :: rest, last => l.source = cur ∧ LegChain l.after rest last

structure LegOk (P : Pencil N M) (full : Coord N) (fwd inv : Fin N → ExecStage N) (l : Leg N M) :
    Prop where
  move : Moves (onGrid P l.source) (onGrid P l.before)
  line : LineShape l.axis (onGrid P l.before) (onGrid P l.after)
  fwdAxis : (fwd l.axis).axis = l.axis
  invAxis : (inv l.axis).axis = l.axis
  fwdLens : ((onGrid P l.before).globalShape l.axis, (onGrid P l.after).globalShape l.axis) =
    lineLens (full l.axis) (fwd l.axis).op
  invLens : ((onGrid P l.after).globalShape l.axis, (onGrid P l.before).globalShape l.axis) =
    lineLens (full l.axis) (inv l.axis).op

variable {full : Coord N} {fwd inv : Fin N → ExecStage N}

private lemma forwardActions_ok (P : Pencil N M) (legs : List (Leg N M)) (cur last : StageLayout N M)
    (ch : LegChain cur legs last) (ok : ∀ l ∈ legs, LegOk P full fwd inv l) :
    ActionsOk full (onGrid P cur) (forwardActions P fwd legs) ∧
      finalPencil (onGrid P cur) (forwardActions P fwd legs) = onGrid P last ∧
      stagesOf (forwardActions P fwd legs) = (legs.map Leg.axis).map fwd := by
  induction legs generalizing cur with
  | nil => cases ch; exact ⟨trivial, rfl, rfl⟩
  | cons l rest ih =>
    obtain ⟨rfl, ch⟩ := ch
    have h := ok l (by simp)
    obtain ⟨i1, i2, i3⟩ := ih l.after ch fun l' hl => ok l' (by simp [hl])
    refine ⟨⟨h.move, ?_, ?_, i1⟩, i2, congrArg (_ :: ·) i3⟩
    · rw [h.fwdAxis]; exact h.line
    · rw [h.fwdAxis]; exact h.fwdLens

private lemma inverseActions_ok (P : Pencil N M) (legs : List (Leg N M)) (cur last : StageLayout N M)
    (ch : LegChain cur legs last) (ok : ∀ l ∈ legs, LegOk P full fwd inv l) :
    ActionsOk full (onGrid P last) (inverseActions P inv legs) ∧
      finalPencil (onGrid P last) (inverseActions P inv legs) = onGrid P cur ∧
      stagesOf (inverseActions P inv legs) = (legs.map Leg.axis).reverse.map inv := by
  induction legs generalizing cur with
  | nil => cases ch; exact ⟨trivial, rfl, rfl⟩
  | cons l rest ih =>
    obtain ⟨rfl, ch⟩ := ch
    have h := ok l (by simp)
    obtain ⟨i1, i2, i3⟩ := ih l.after ch fun l' hl => ok l' (by simp [hl])
    have split : inverseActions P inv (l :: rest) = inverseActions P inv rest ++
        [.stage (onGrid P l.before) (inv l.axis), .move (onGrid P l.source)] := by
      simp [inverseActions]
    rw [split]
    refine ⟨(actionsOk_append _ _ _ _).mpr ⟨i1, ?_⟩, ?_, ?_⟩
    · rw [i2]
      refine ⟨?_, ?_, h.move.symm, trivial⟩
      · rw [h.invAxis]; exact h.line.symm
      · rw [h.invAxis]; exact h.invLens
    · rw [finalPencil_append]; rfl
    · rw [stagesOf_append, i3]; simp [stagesOf]

/-! ## The legs of a planned route -/

/-- A stage of a same-shape line. -/
def lineLeg (s : RouteStage N M) : Leg N M := ⟨s.axis, s.source, s.output, s.output⟩

/-- `initial_target` replaces the first complex layout for R2C, and the real pencil follows the last
complex layout for C2R. -/
def legsOf (o : Option Orientation) (parts : RouteParts N M) : List (Leg N M) :=
  match o with
  | none => parts.stages.map lineLeg
  | some .r2c => match parts.stages with
    | [] => []
    | s :: rest => ⟨s.axis, s.source, parts.initialTarget, s.output⟩ :: rest.map lineLeg
  | some .c2r => parts.stages.dropLast.map lineLeg ++ parts.stages.getLast?.toList.map fun s =>
      ⟨s.axis, s.source, s.output, parts.realLayout.getD s.output⟩

private lemma onGrid_eq (P : Pencil N M) (l : StageLayout N M) (h : Function.Injective l.decomp) :
    onGrid P l = ⟨l.shape, P.parts, P.parts_pos, l.decomp, h, l.perm⟩ := dite_eq_left h

/-- One planned stage, with its output reshaped along the stage axis only. -/
private lemma legOk [NeZero N] {pd : Bool} (P : Pencil N M) {s : RouteStage N M} (h : StageValid pd s)
    (inj : Function.Injective s.source.decomp) (sh : Fin N → ℕ)
    (off : ∀ b ≠ s.axis, sh b = s.output.shape b)
    (f1 : (fwd s.axis).axis = s.axis) (f2 : (inv s.axis).axis = s.axis)
    (l1 : (s.output.shape s.axis, sh s.axis) = lineLens (full s.axis) (fwd s.axis).op)
    (l2 : (sh s.axis, s.output.shape s.axis) = lineLens (full s.axis) (inv s.axis).op) :
    LegOk P full fwd inv ⟨s.axis, s.source, s.output, s.output.reshape sh⟩ := by
  have e1 := onGrid_eq P s.source inj
  have e2 := onGrid_eq P s.output h.injective
  have e3 := onGrid_eq P (s.output.reshape sh) h.injective
  have real : Realizes s (onGrid P s.source) (onGrid P s.output) := by
    rw [e1, e2]; exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  refine ⟨?_, ?_, f1, f2, ?_, ?_⟩
  · cases hc : classify s with
    | identity => exact .inl (identity_transition h real hc)
    | «local» =>
      obtain ⟨-, hs, hd, -⟩ := (classify_spec h).2.1.mp hc
      exact .inr (.inl ⟨by rw [real.source_shape, real.output_shape, hs], real.parts,
        by rw [real.source_dec, real.output_dec, hd]⟩)
    | distributed => exact .inr (.inr (distributed_transition h real hc))
  · show LineShape s.axis (onGrid P s.output) (onGrid P (s.output.reshape sh))
    rw [e2, e3]
    exact ⟨rfl, rfl, rfl, fun b hb => (off b hb).symm, h.isLocal⟩
  · show ((onGrid P s.output).globalShape _, (onGrid P (s.output.reshape sh)).globalShape _) = _
    rw [e2, e3]; exact l1
  · show ((onGrid P (s.output.reshape sh)).globalShape _, (onGrid P s.output).globalShape _) = _
    rw [e2, e3]; exact l2

/-- The layout after a list of stages. -/
def lastOutput (cur : StageLayout N M) (stages : List (RouteStage N M)) : StageLayout N M :=
  stages.foldl (fun _ s => s.output) cur

/-- Stages that keep the shape: their legs are legal and end at the last output. -/
private lemma lineLegs_ok [NeZero N] {pd : Bool} (P : Pencil N M) (stages : List (RouteStage N M))
    (cur : StageLayout N M) (inj : Function.Injective cur.decomp) (ch : Chained cur stages)
    (valid : ∀ s ∈ stages, StageValid pd s)
    (ops : ∀ a ∈ stages.map RouteStage.axis, (fwd a).axis = a ∧ (inv a).axis = a ∧
      (cur.shape a, cur.shape a) = lineLens (full a) (fwd a).op ∧
      (cur.shape a, cur.shape a) = lineLens (full a) (inv a).op) :
    LegChain cur (stages.map lineLeg) (lastOutput cur stages) ∧
      (∀ l ∈ stages.map lineLeg, LegOk P full fwd inv l) ∧
      Function.Injective (lastOutput cur stages).decomp ∧
      (lastOutput cur stages).shape = cur.shape ∧ ∀ s ∈ stages, s.output.shape = cur.shape := by
  induction stages generalizing cur with
  | nil => exact ⟨rfl, by simp, inj, rfl, by simp⟩
  | cons s rest ih =>
    obtain ⟨rfl, ch⟩ := ch
    have h := valid s (by simp)
    obtain ⟨o1, o2, o3, o4⟩ := ops s.axis (by simp)
    obtain ⟨i1, i2, i3, i4, i5⟩ := ih s.output h.injective ch (fun t ht => valid t (by simp [ht]))
      fun b hb => by rw [h.shape]; exact ops b (by simp [List.mem_map.mp hb])
    refine ⟨⟨rfl, i1⟩, fun l hl => ?_, i3, i4.trans h.shape, fun t ht => ?_⟩
    · rcases List.mem_cons.mp hl with rfl | hl
      · exact legOk P h inj s.output.shape (fun _ _ => rfl) o1 o2 (h.shape ▸ o3) (h.shape ▸ o4)
      · exact i2 l hl
    · rcases List.mem_cons.mp ht with rfl | ht
      · exact h.shape
      · exact (i5 t ht).trans h.shape

private lemma chained_append (l₁ l₂ : List (RouteStage N M)) (cur : StageLayout N M) :
    Chained cur (l₁ ++ l₂) ↔ Chained cur l₁ ∧ Chained (lastOutput cur l₁) l₂ := by
  induction l₁ generalizing cur with
  | nil => simp [Chained, lastOutput]
  | cons s rest ih => simp [Chained, lastOutput, ih, and_assoc]

private lemma legChain_append (l₁ l₂ : List (Leg N M)) (cur mid last : StageLayout N M)
    (h₁ : LegChain cur l₁ mid) (h₂ : LegChain mid l₂ last) : LegChain cur (l₁ ++ l₂) last := by
  induction l₁ generalizing cur with
  | nil => cases h₁; exact h₂
  | cons l rest ih => exact ⟨h₁.1, ih _ h₁.2⟩

private lemma lastOutput_concat (l : List (RouteStage N M)) (s : RouteStage N M) (cur : StageLayout N M) :
    lastOutput cur (l ++ [s]) = s.output := by simp [lastOutput]

/-! ## The stages of a plan -/

private lemma stageFor_axis (p : Plan N) (bound : Fin N → Option R2rKind) (d : ApiDir) (a : Fin N) :
    (stageFor p bound d a).axis = a := by
  unfold stageFor; cases p.transform <;> simp only <;> split_ifs <;> rfl

/-- A stage reads the stored extent of its direction and writes that of the opposite one. -/
private lemma stageFor_lens (p : Plan N) (bound : Fin N → Option R2rKind) (d : ApiDir) (a : Fin N) :
    lineLens (p.full a) (stageFor p bound d a).op = (p.endpoint d a, p.endpoint d.flip a) := by
  unfold stageFor Plan.endpoint
  cases ht : p.transform <;> cases d <;>
    simp only [Transform.realAxis, Transform.direction, ApiDir.flip, lineLens] <;>
    split_ifs with h <;> simp_all [Function.update_of_ne]

/-- The planner's view of a pencil. -/
def layoutOf (P : Pencil N M) : StageLayout N M := ⟨P.globalShape, P.dec, P.perm⟩

private lemma onGrid_layoutOf (P : Pencil N M) : onGrid P (layoutOf P) = P := onGrid_eq P _ P.dec_inj

/-- What `build_route` gives to a run: legal legs in plan order, and stage layouts of `ValidRoute`. -/
structure RouteOk (p : Plan N) (bound : Fin N → Option R2rKind) (P : Pencil N M)
    (parts : RouteParts N M) (last : StageLayout N M) : Prop where
  chain : LegChain (layoutOf P) (legsOf (orientationOf p.transform) parts) last
  legs : ∀ l ∈ legsOf (orientationOf p.transform) parts,
    LegOk P p.full (stageFor p bound .forward) (stageFor p bound .inverse) l
  legAxes : (legsOf (orientationOf p.transform) parts).map Leg.axis = planRoute p
  axes : parts.stages.map RouteStage.axis = planRoute p
  injective : ∀ s ∈ parts.stages, Function.Injective s.output.decomp
  isLocal : ∀ s ∈ parts.stages, ∀ t, s.output.decomp t ≠ s.axis
  shape : ∀ s ∈ parts.stages, s.output.shape = match p.transform with
    | .r2c .. => p.endpoint .inverse
    | _ => p.endpoint .forward
  lastInjective : Function.Injective last.decomp
  lastShape : last.shape = p.endpoint .inverse
  lastStage : ∃ s, parts.stages.getLast? = some s ∧ s.output.decomp = last.decomp ∧
    s.output.perm = last.perm

private lemma getLast?_lastOutput (l : List (RouteStage N M)) (ne : l ≠ []) (cur : StageLayout N M) :
    ∃ s, l.getLast? = some s ∧ s.output = lastOutput cur l := by
  obtain ⟨init, s, rfl⟩ := List.eq_nil_or_concat' l |>.resolve_left ne
  exact ⟨s, by simp, (lastOutput_concat init s cur).symm⟩

private lemma planRoute_nodup (p : Plan N) : (planRoute p).Nodup := routeAxes_nodup _ _ _

private lemma planRoute_ne_nil (p : Plan N) : planRoute p ≠ [] := routeAxes_ne_nil _ _ _

/-- The stage operators match a stored extent that neither direction changes. -/
private lemma line_ops (p : Plan N) (bound : Fin N → Option R2rKind) (a : Fin N) (n : ℕ)
    (h1 : p.endpoint .forward a = n) (h2 : p.endpoint .inverse a = n) :
    (stageFor p bound .forward a).axis = a ∧ (stageFor p bound .inverse a).axis = a ∧
      (n, n) = lineLens (p.full a) (stageFor p bound .forward a).op ∧
      (n, n) = lineLens (p.full a) (stageFor p bound .inverse a).op :=
  ⟨stageFor_axis .., stageFor_axis .., by rw [stageFor_lens, h1, ApiDir.flip, h2],
    by rw [stageFor_lens, h2, ApiDir.flip, h1]⟩

private lemma lineLeg_axes (l : List (RouteStage N M)) : (l.map lineLeg).map Leg.axis = l.map RouteStage.axis := by
  simp [lineLeg]

private lemma routeOk_sameType [NeZero N] (p : Plan N) (bound : Fin N → Option R2rKind) (hMN : M < N)
    (P : Pencil N M) (can : Canonical (layoutOf P)) (hs : P.globalShape = p.endpoint .forward)
    (ho : orientationOf p.transform = none) (n : ℕ) (pd : Bool) :
    ∃ parts last, unifiedBuildRoute (layoutOf P) p.axes p.nonempty (orientationOf p.transform) n pd =
      some parts ∧ RouteOk p bound P parts last := by
  have hr : p.transform.realAxis = none := by
    cases ht : p.transform <;> simp_all [orientationOf, Transform.realAxis]
  obtain ⟨parts, run, hax, ch, valid, -⟩ :=
    unifiedBuildRoute_sameType hMN (layoutOf P) can p.axes p.nonempty n pd
  have axes : parts.stages.map RouteStage.axis = planRoute p := by
    rw [hax, planRoute, ho]; rfl
  obtain ⟨h1, h2, h3, h4, h5⟩ := lineLegs_ok (full := p.full) (fwd := stageFor p bound .forward)
    (inv := stageFor p bound .inverse) P parts.stages (layoutOf P) P.dec_inj ch valid fun a _ =>
      line_ops p bound a _ (congrFun hs a).symm (by rw [endpoint_none hr] at hs ⊢; exact (congrFun hs a).symm)
  obtain ⟨s, hs1, hs2⟩ := getLast?_lastOutput parts.stages
    (fun h => planRoute_ne_nil p (by rw [← axes, h]; rfl)) (layoutOf P)
  have legs : legsOf (orientationOf p.transform) parts = parts.stages.map lineLeg := by rw [ho]; rfl
  refine ⟨parts, lastOutput (layoutOf P) parts.stages, by simpa only [ho] using run,
    legs ▸ h1, legs ▸ h2, by rw [legs, lineLeg_axes, axes], axes, fun s hs => (valid s hs).injective,
    fun s hs => (valid s hs).isLocal, fun s h => ?_, h3, ?_, s, hs1, by rw [hs2], by rw [hs2]⟩
  · refine (h5 s h).trans (hs.trans ?_)
    cases ht : p.transform <;> simp_all [orientationOf]
  · rw [h4, endpoint_none hr, ← endpoint_none hr .forward]; exact hs

private lemma routeOk_r2c [NeZero N] (p : Plan N) (bound : Fin N → Option R2rKind) (hMN : M < N)
    (P : Pencil N M) (can : Canonical (layoutOf P)) (hs : P.globalShape = p.endpoint .forward)
    (r : Fin N) (norm : FftNorm) (ht : p.transform = .r2c r norm)
    (hr : r = p.axes.getLast p.nonempty) (n : ℕ) (pd : Bool) :
    ∃ parts last, unifiedBuildRoute (layoutOf P) p.axes p.nonempty (orientationOf p.transform) n pd =
      some parts ∧ RouteOk p bound P parts last := by
  have ho : orientationOf p.transform = some .r2c := by rw [ht]; rfl
  have real : p.transform.realAxis = some r := by rw [ht]; rfl
  have ef : p.endpoint .forward = p.full := endpoint_real (by rw [ht]; rfl)
  have ei : p.endpoint .inverse = Function.update p.full r (halfSpectrumLen (p.full r)) :=
    endpoint_half real (by rw [ht]; rfl)
  obtain ⟨parts, real0, complex0, rest, run, v0, src, ax, sh0, it, -, st, cax, cout, hax, ch, vr⟩ :=
    r2c_real_complex_layout_eq hMN (layoutOf P) can p.axes p.nonempty n pd
  rw [← hr] at ax cax cout vr
  have cs : Function.update (layoutOf P).shape r (halfSpectrumLen ((layoutOf P).shape r)) =
      p.endpoint .inverse := by rw [ei, show (layoutOf P).shape = p.full from hs.trans ef]
  rw [cs] at cout vr
  have shape0 : real0.output.shape = p.full := sh0.trans (hs.trans ef)
  have axes : (complex0 :: rest).map RouteStage.axis = planRoute p := by rw [hax, planRoute, ho]
  have nd : r ∉ rest.map RouteStage.axis := by
    have := planRoute_nodup p
    rw [← axes, List.map_cons, cax] at this
    exact (List.nodup_cons.mp this).1
  have cshape : complex0.output.shape = p.endpoint .inverse := by rw [cout]; rfl
  have cinj : Function.Injective complex0.output.decomp := by rw [cout]; exact v0.injective
  obtain ⟨h1, h2, h3, h4, h5⟩ := lineLegs_ok (full := p.full) (fwd := stageFor p bound .forward)
    (inv := stageFor p bound .inverse) P rest complex0.output cinj ch (fun s hs => (vr s hs).1)
    fun a ha => by
      have ne : a ≠ r := fun e => nd (e ▸ ha)
      exact line_ops p bound a _ (by rw [cshape, ei, ef, Function.update_of_ne ne]) (by rw [cshape])
  have legs : legsOf (orientationOf p.transform) parts =
      ⟨real0.axis, real0.source, real0.output, real0.output.reshape (p.endpoint .inverse)⟩ ::
        rest.map lineLeg := by
    rw [ho]; simp only [legsOf, st, it, src, cax, ax, cout]
  have ok0 : LegOk P p.full (stageFor p bound .forward) (stageFor p bound .inverse)
      ⟨real0.axis, real0.source, real0.output, real0.output.reshape (p.endpoint .inverse)⟩ :=
    legOk P v0 (src ▸ P.dec_inj) _
      (fun b hb => by rw [shape0, ei, Function.update_of_ne (ax ▸ hb)])
      (stageFor_axis ..) (stageFor_axis ..)
      (by rw [stageFor_lens, shape0, ← ef]; rfl) (by rw [stageFor_lens, shape0, ← ef]; rfl)
  have stages (s) (hs : s ∈ parts.stages) : s.output = complex0.output ∧ s.axis = complex0.axis ∨
      s ∈ rest := by
    rw [st] at hs; rcases List.mem_cons.mp hs with rfl | hs
    · exact .inl ⟨rfl, rfl⟩
    · exact .inr hs
  have cloc : ∀ t, complex0.output.decomp t ≠ complex0.axis := by
    rw [cout, cax, ← ax]; exact v0.isLocal
  obtain ⟨s, hs1, hs2⟩ := getLast?_lastOutput parts.stages (by simp [st]) (layoutOf P)
  have lo : lastOutput (layoutOf P) parts.stages = lastOutput complex0.output rest := by rw [st]; rfl
  refine ⟨parts, lastOutput complex0.output rest, by simpa only [ho] using run,
    ?_, fun l hl => ?_, ?_, ?_, fun s hs => ?_, fun s hs => ?_, fun s hs => ?_, h3,
    h4.trans cshape, s, hs1, by rw [hs2, lo], by rw [hs2, lo]⟩
  · rw [legs]; exact ⟨src, by rw [← cout]; exact h1⟩
  · rw [legs] at hl; rcases List.mem_cons.mp hl with rfl | hl
    · exact ok0
    · exact h2 l hl
  · rw [legs, List.map_cons, lineLeg_axes, ← axes, List.map_cons, cax, ← ax]
  · rw [← axes, st]; rfl
  · rcases stages s hs with ⟨e, -⟩ | h
    · rw [e]; exact cinj
    · exact (vr s h).1.injective
  · rcases stages s hs with ⟨e, e'⟩ | h
    · rw [e, e']; exact cloc
    · exact (vr s h).1.isLocal
  · rw [ht]; dsimp only
    rcases stages s hs with ⟨e, -⟩ | h
    · rw [e]; exact cshape
    · exact (vr s h).2

private lemma routeOk_c2r [NeZero N] (p : Plan N) (bound : Fin N → Option R2rKind) (hMN : M < N)
    (P : Pencil N M) (can : Canonical (layoutOf P)) (hs : P.globalShape = p.endpoint .forward)
    (r : Fin N) (norm : FftNorm) (ht : p.transform = .c2r r norm)
    (hr : r = p.axes.getLast p.nonempty) (pd : Bool) :
    ∃ parts last, unifiedBuildRoute (layoutOf P) p.axes p.nonempty (orientationOf p.transform)
      (p.full r) pd = some parts ∧ RouteOk p bound P parts last := by
  have ho : orientationOf p.transform = some .c2r := by rw [ht]; rfl
  have real : p.transform.realAxis = some r := by rw [ht]; rfl
  have ei : p.endpoint .inverse = p.full := endpoint_real (by rw [ht]; rfl)
  have ef : p.endpoint .forward = Function.update p.full r (halfSpectrumLen (p.full r)) :=
    endpoint_half real (by rw [ht]; rfl)
  obtain ⟨parts, last, run, hax, ch, valid, gl, lax, rl, -⟩ :=
    c2r_real_layout_eq hMN (layoutOf P) can p.axes p.nonempty (p.full r) pd
  rw [← hr] at lax rl
  have cs : Function.update (layoutOf P).shape r (p.full r) = p.endpoint .inverse := by
    rw [ei, show (layoutOf P).shape = p.endpoint .forward from hs, ef, Function.update_idem,
      Function.update_eq_self]
  rw [cs] at rl
  have axes : parts.stages.map RouteStage.axis = planRoute p := by rw [hax, planRoute, ho]
  obtain ⟨init, st⟩ := List.getLast?_eq_some_iff.mp gl
  rw [st] at ch
  obtain ⟨ch1, ch2⟩ := (chained_append _ _ _).mp ch
  have nd : r ∉ init.map RouteStage.axis := by
    have := planRoute_nodup p
    rw [← axes, st, List.map_append, List.nodup_append] at this
    exact fun h => this.2.2 r h last.axis (by simp) lax.symm
  have vi (s) (hs : s ∈ init) := valid s (by simp [st, hs])
  have vl := valid last (by simp [st])
  obtain ⟨h1, h2, h3, h4, h5⟩ := lineLegs_ok (full := p.full) (fwd := stageFor p bound .forward)
    (inv := stageFor p bound .inverse) P init (layoutOf P) P.dec_inj ch1 vi fun a ha => by
      have ne : a ≠ r := fun e => nd (e ▸ ha)
      exact line_ops p bound a _ (congrFun hs a).symm
        (by rw [show (layoutOf P).shape = _ from hs, ei, ef, Function.update_of_ne ne])
  have shl : last.output.shape = p.endpoint .forward := by
    rw [vl.shape, ch2.1, h4]; exact hs
  have legs : legsOf (orientationOf p.transform) parts = init.map lineLeg ++
      [⟨last.axis, last.source, last.output, last.output.reshape (p.endpoint .inverse)⟩] := by
    rw [ho]; simp [legsOf, st, rl]
  have okl : LegOk P p.full (stageFor p bound .forward) (stageFor p bound .inverse)
      ⟨last.axis, last.source, last.output, last.output.reshape (p.endpoint .inverse)⟩ :=
    legOk P vl (ch2.1 ▸ h3) _
      (fun b hb => by rw [shl, ei, ef, Function.update_of_ne (lax ▸ hb)])
      (stageFor_axis ..) (stageFor_axis ..)
      (by rw [stageFor_lens, shl]; rfl) (by rw [stageFor_lens, shl]; rfl)
  refine ⟨parts, last.output.reshape (p.endpoint .inverse), by simpa only [ho] using run,
    ?_, fun l hl => ?_, ?_, axes, fun s hs => (valid s hs).injective,
    fun s hs => (valid s hs).isLocal, fun s h => ?_, vl.injective, rfl, last, gl, rfl, rfl⟩
  · rw [legs]; exact legChain_append _ _ _ _ _ h1 ⟨ch2.1, rfl⟩
  · rw [legs] at hl; rcases List.mem_append.mp hl with hl | hl
    · exact h2 l hl
    · rw [List.mem_singleton.mp hl]; exact okl
  · rw [legs, List.map_append, lineLeg_axes, ← axes, st, List.map_append]; rfl
  · rw [ht]; dsimp only
    rw [st] at h; rcases List.mem_append.mp h with h | h
    · exact (h5 s h).trans hs
    · rw [List.mem_singleton.mp h]; exact shl

/-! ## The distributed transform on storage -/

/-- `forward_into` on every rank: buffers on `P` become buffers on the output pencil. -/
noncomputable def forwardInto (p : Plan N) (kinds : List R2rKind) (P : Pencil N M)
    (parts : RouteParts N M) (b : (Fin M → ℕ) → ℕ → ℂ) : (Fin M → ℕ) → ℕ → ℂ :=
  runActions p.full p.extra.prod P (forwardActions P (stageFor p (bindKinds p.axes kinds) .forward)
    (legsOf (orientationOf p.transform) parts)) b

/-- `inverse_into`: the same route from the output pencil `Q` back to `P`. -/
noncomputable def inverseInto (p : Plan N) (kinds : List R2rKind) (P Q : Pencil N M)
    (parts : RouteParts N M) (b : (Fin M → ℕ) → ℕ → ℂ) : (Fin M → ℕ) → ℕ → ℂ :=
  runActions p.full p.extra.prod Q (inverseActions P (stageFor p (bindKinds p.axes kinds) .inverse)
    (legsOf (orientationOf p.transform) parts)) b

/-- The pencil after the last stage. -/
noncomputable def outputPencil (p : Plan N) (P : Pencil N M) (parts : RouteParts N M) : Pencil N M :=
  onGrid P ((legsOf (orientationOf p.transform) parts).foldl (fun _ l => l.after) (layoutOf P))

private lemma legChain_last (legs : List (Leg N M)) (cur last : StageLayout N M)
    (h : LegChain cur legs last) : legs.foldl (fun _ l => l.after) cur = last := by
  induction legs generalizing cur with
  | nil => exact h
  | cons l rest ih => exact ih _ h.2

/-- The layout of the specification that a pencil of topology `topo` has. -/
def specLayout (topo : ℕ) (P : Pencil N M) : PencilSpec.Spec.Array.ArrayOps.Layout N M :=
  ⟨topo, P.toPencilDist, P.perm⟩

noncomputable def specStages (topo : ℕ) (P : Pencil N M) (parts : RouteParts N M) :
    List (PencilSpec.Spec.Fft.DistributedFft.Stage N M) :=
  parts.stages.map fun s => ⟨s.axis, specLayout topo (onGrid P s.output)⟩

/-- `build_route` accepts every valid plan on the canonical input pencil. -/
theorem route_exists [NeZero N] (p : Plan N) (listed : List ℤ) (shape : Option (List ℕ))
    (kinds : List R2rKind) (hreq : ValidRequest p listed shape kinds) (hMN : M < N)
    (P : Pencil N M) (can : Canonical (layoutOf P)) (hs : P.globalShape = p.endpoint .forward)
    (pd : Bool) : ∃ parts last, unifiedBuildRoute (layoutOf P) p.axes p.nonempty
      (orientationOf p.transform) (p.full (p.axes.getLast p.nonempty)) pd = some parts ∧
      RouteOk p (bindKinds p.axes kinds) P parts last := by
  cases ht : p.transform with
  | r2c r norm =>
    rw [← ht]
    exact routeOk_r2c p _ hMN P can hs r norm ht
      (realAxis_eq_getLast hreq r (by rw [ht]; rfl)) _ pd
  | c2r r norm =>
    have hr := realAxis_eq_getLast hreq r (by rw [ht]; rfl)
    rw [← ht, ← hr]
    exact routeOk_c2r p _ hMN P can hs r norm ht hr pd
  | _ =>
    rw [← ht]
    exact routeOk_sameType p _ hMN P can hs (by rw [ht]; rfl) _ pd

private lemma holds_extend (P : Pencil N M) (extra : List ℕ) (b : (Fin M → ℕ) → ℕ → ℂ)
    (x : Fin extra.prod → Field N) (h : Represents (storageOf P extra b) x) :
    ∃ y : ℕ → Field N, (∀ e : Fin extra.prod, y e = x e) ∧ Holds P extra.prod b y := by
  let y : ℕ → Field N := fun e => if h : e < extra.prod then x ⟨e, h⟩ else 0
  have hy (e : Fin extra.prod) : y e = x e := by simp [y]
  refine ⟨y, hy, (represents_iff P extra b y).mp ?_⟩
  simpa only [hy] using h

/-- **The planned route computes the transform on storage.** For a valid request on the canonical
input pencil, `build_route` succeeds with a legal route. The rank-local run in either direction takes
buffers that represent `x` to buffers that represent `globalTransform` of `x`. -/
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
          fun e => globalTransform p .inverse (x e) := by
  obtain ⟨parts, last, run, ok⟩ := route_exists p listed shape kinds hreq hMN P can hs pd
  obtain ⟨f1, f2, f3⟩ := forwardActions_ok P _ _ _ ok.chain ok.legs
  obtain ⟨i1, i2, i3⟩ := inverseActions_ok P _ _ _ ok.chain ok.legs
  rw [onGrid_layoutOf] at f1 f2 i2
  rw [ok.legAxes] at f3 i3
  have hQ : outputPencil p P parts = onGrid P last :=
    congrArg (onGrid P) (legChain_last _ _ _ ok.chain)
  have eQ := onGrid_eq P last ok.lastInjective
  have route : ValidRoute p (specLayout topo P) (specLayout topo (onGrid P last))
      (specStages topo P parts) := by
    refine ⟨⟨hM, hMN, P.parts_pos, can, hs, pos, listed, shape, kinds, hreq⟩, ?_, rfl, ?_, ?_, ?_, ?_⟩
    · rw [eQ]; exact ok.lastShape
    · rw [eQ]; rfl
    · rw [specStages, List.map_map]
      exact ok.axes ▸ planRoute_stageOrder hreq
    · intro stage hstage
      obtain ⟨s, h, rfl⟩ := List.mem_map.mp hstage
      dsimp only
      rw [onGrid_eq P s.output (ok.injective s h)]
      exact ⟨rfl, rfl, ok.isLocal s h, ok.shape s h⟩
    · obtain ⟨s, h, hd, hp⟩ := ok.lastStage
      refine ⟨_, by rw [specStages, List.getLast?_map, h]; rfl, ?_⟩
      dsimp only
      rw [onGrid_eq P s.output (ok.injective s (List.mem_of_getLast? h)), eQ]
      exact ⟨hd, hp⟩
  refine ⟨parts, run, ?_⟩
  rw [hQ]
  refine ⟨route, fun b x hb => ?_, fun b x hb => ?_⟩
  · obtain ⟨y, hy, hold⟩ := holds_extend P p.extra b x hb
    have := runActions_holds p.full p.extra.prod _ P f1 b y hold
    rw [f2, f3] at this
    have out := (represents_iff _ _ _ _).mpr this
    have eq (z) : executeStages p.full ((planRoute p).map
        (stageFor p (bindKinds p.axes kinds) .forward)) z = globalTransform p .forward z :=
      executeRoute_refines_distributedFft p listed shape kinds hreq .forward z
    simp only [hy, eq] at out
    exact out
  · obtain ⟨y, hy, hold⟩ := holds_extend _ p.extra b x hb
    have := runActions_holds p.full p.extra.prod _ _ i1 b y hold
    rw [i2, i3] at this
    have out := (represents_iff _ _ _ _).mpr this
    have eq (z) : executeStages p.full ((planRoute p).reverse.map
        (stageFor p (bindKinds p.axes kinds) .inverse)) z = globalTransform p .inverse z :=
      executeRoute_refines_distributedFft p listed shape kinds hreq .inverse z
    simp only [hy, eq] at out
    exact out

/-- The contract of the specification. The input of a real-to-half call must be real. -/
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
          (storageOf P p.extra (inverseInto p kinds P Q parts b)) := by
  obtain ⟨parts, run, route, fwd, inv⟩ :=
    storageRoute_represents p listed shape kinds pos hreq hM hMN P can hs pd topo
  exact ⟨parts, run, fun b x hb hx => ⟨route, x, hb, hx, fwd b x hb⟩,
    fun b x hb hx => ⟨route, x, hb, hx, inv b x hb⟩⟩

/-! ## Witness -/

/-- A `4 x 3` real plan on two ranks: axis 1 starts divided and is the real axis. -/
def witnessPlan : Plan 2 := ⟨![4, 3], [0, 1], by decide, by decide, .r2c 1 .backward, [2]⟩

def witnessPencil : Pencil 2 1 where
  globalShape := ![4, 3]
  parts _ := 2
  parts_pos _ := by decide
  dec _ := 1
  dec_inj _ _ _ := Subsingleton.elim _ _
  perm := Equiv.refl _

/-- A real transform on real storage: the run redistributes twice in each direction, and the inverse
run restores every stored value. -/
theorem storageRoute_witness (x : Fin 2 → Coord 2 → ℝ) :
    ∃ (parts : RouteParts 2 1) (b : (Fin 1 → ℕ) → ℕ → ℂ),
      parts.stages.map RouteStage.distributed = [true, true] ∧
      Represents (storageOf witnessPencil [2] b) (fun e g => (x e g : ℂ)) ∧
      Represents (storageOf witnessPencil [2] (inverseInto witnessPlan [] witnessPencil
        (outputPencil witnessPlan witnessPencil parts) parts
        (forwardInto witnessPlan [] witnessPencil parts b))) fun e g => (x e g : ℂ) := by
  have pos : ∀ a, 0 < witnessPlan.full a := by decide
  have hreq : ValidRequest witnessPlan [] none [] :=
    ⟨by decide, rfl, [0, 1], by decide, by decide, rfl, by decide, by decide⟩
  obtain ⟨parts, run, -, fwd, inv⟩ := storageRoute_represents witnessPlan [] none [] pos
    hreq (by decide) (by decide) witnessPencil ⟨rfl, by decide⟩ (by decide) true 0
  obtain ⟨b, hb⟩ := holds_exists witnessPencil 2 fun e g =>
    if h : e < 2 then ((x ⟨e, h⟩ g : ℝ) : ℂ) else 0
  have hb : Represents (storageOf witnessPencil [2] b) (fun e g => (x e g : ℂ)) := by
    refine cast (congrArg _ ?_) ((represents_iff witnessPencil [2] b _).mpr hb)
    funext e g
    exact dite_eq_left e.isLt
  refine ⟨parts, b, ?_, hb, fun c i => ?_⟩
  · have : (unifiedBuildRoute (layoutOf witnessPencil) witnessPlan.axes witnessPlan.nonempty
        (orientationOf witnessPlan.transform)
        (witnessPlan.full (witnessPlan.axes.getLast witnessPlan.nonempty)) true).map
          (fun q => q.stages.map RouteStage.distributed) = some [true, true] := by decide
    rw [run] at this
    exact Option.some.inj this
  · refine (inv _ _ (fwd b _ hb) c i).trans ?_
    have := globalTransform_round_trip witnessPlan ⟨pos, [], none, [], hreq⟩ .forward
      (fun g => (x (PencilSpec.Spec.Array.ArrayOps.extraEquiv [2] ⟨i.val.2, i.property.2⟩) g : ℂ))
      (fun _ _ => Complex.ofReal_im _) i.val.1 i.property.1.2.1
    exact this.trans (one_mul _)

end PencilSpec.Algorithm.Fft.DistributedFftRoute.StorageRoute
