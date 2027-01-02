import PencilSpec.Algorithm.Fft.DistributedFftRoute.StorageRoute
import PencilSpec.Algorithm.Fft.FftCollectionProtocol.Safety

/-! Protocol runs whose execution class and results come from the storage model of the route. -/
namespace PencilSpec.Algorithm.Fft.FftCollectionProtocol.Values

open PencilSpec.Algorithm.Array.TransposeDistributed (Pencil)
open PencilSpec.Spec.Fft.Dft PencilSpec.Spec.Fft.DistributedFft
  PencilSpec.Spec.Fft.DistributedFftExecution
open DistributedFftRoute.StageRoute (Canonical StageLayout RouteStage)
open DistributedFftRoute.UnifiedBuildRoute (RouteParts unifiedBuildRoute)
open DistributedFftRoute.RouteExecution DistributedFftRoute.StorageRun
  DistributedFftRoute.StorageRoute
open FftCollectionProtocol.RouteWalk FftCollectionProtocol.SingleRun
  FftCollectionProtocol.Collection FftCollectionProtocol.Safety

variable {N M n m : ℕ}

/-- A built plan and the process grid it runs on. -/
structure Built (N M n : ℕ) [NeZero N] where
  plan : Plan N
  listed : List ℤ
  shape : Option (List ℕ)
  kinds : List R2rKind
  positive : ∀ a, 0 < plan.full a
  request : ValidRequest plan listed shape kinds
  gridRank : 0 < M ∧ M < N
  input : Pencil N M
  canonical : Canonical (layoutOf input)
  inputShape : input.globalShape = plan.endpoint .forward
  permuteDims : Bool
  parts : RouteParts N M
  built : unifiedBuildRoute (layoutOf input) plan.axes plan.nonempty (orientationOf plan.transform)
    (plan.full (plan.axes.getLast plan.nonempty)) permuteDims = some parts
  /-- `MPI_Cart_coords`: one rank per grid coordinate. -/
  rank : Fin n ≃ {c // input.Valid c}

namespace Built
variable [NeZero N] (v : Built N M n)

/-- The pencil a call in direction `d` reads; it writes `pencil d.flip`. -/
noncomputable def pencil : ApiDir → Pencil N M
  | .forward => v.input
  | .inverse => outputPencil v.plan v.input v.parts

/-- The buffers of all ranks, by grid coordinate. -/
noncomputable def gather (b : Fin n → ℕ → ℂ) (c : Fin M → ℕ) : ℕ → ℂ := by
  classical exact if h : v.input.Valid c then b (v.rank.symm ⟨c, h⟩) else fun _ => 0

noncomputable def exec : ApiDir → ((Fin M → ℕ) → ℕ → ℂ) → (Fin M → ℕ) → ℕ → ℂ
  | .forward => forwardInto v.plan v.kinds v.input v.parts
  | .inverse => inverseInto v.plan v.kinds v.input (v.pencil .inverse) v.parts

/-- What each rank's output slice holds after a run on the inputs `b`; slots past its end are 0. -/
noncomputable def result (d : ApiDir) (b : Fin n → ℕ → ℂ) (r : Fin n) (k : ℕ) : ℂ :=
  if k < rankLen (v.pencil d.flip) (v.rank r).val * v.plan.extra.prod then
    v.exec d (v.gather b) (v.rank r).val k else 0

/-- The slice of rank `r` that stores the logical fields `x` on the input side of direction `d`. -/
noncomputable def slice (d : ApiDir) (r : Fin n) (x : Fin v.plan.extra.prod → Field N)
    (k : ℕ) : ℂ :=
  if h : k < rankLen (v.pencil d) (v.rank r).val * v.plan.extra.prod then
    let i := ((storageOf (v.pencil d) v.plan.extra fun _ _ => 0).layout (v.rank r).val).slot.symm
      ⟨k, h⟩
    x (PencilSpec.Spec.Array.ArrayOps.extraEquiv v.plan.extra ⟨i.val.2, i.property.2⟩) i.val.1
  else 0

/-- The stages that a call runs. -/
noncomputable def stages (d : ApiDir) : List (ExecStage N) :=
  (match d with | .forward => planRoute v.plan | .inverse => (planRoute v.plan).reverse).map
    (stageFor v.plan (bindKinds v.plan.axes v.kinds) d)

/-- The buffers `b` of all ranks store the logical fields `x` on the input side of direction `d`. -/
def Stored (d : ApiDir) (b : Fin n → ℕ → ℂ) (x : Fin v.plan.extra.prod → Field N) : Prop :=
  Represents (storageOf (v.pencil d) v.plan.extra (v.gather b)) x

end Built

def isR2c (s : ExecStage N) : Bool := match s.op with | .r2c => true | _ => false
def isC2r (s : ExecStage N) : Bool := match s.op with | .c2r => true | _ => false

/-- The execution class of a list of stages. -/
def kindOf (l : List (ExecStage N)) : Execution :=
  if l.any isR2c then .realToComplex else if l.any isC2r then .complexToReal else .sameType

private lemma stageFor_class (p : Plan N) (bound : Fin N → Option R2rKind) (d : ApiDir)
    (a : Fin N) :
    (isR2c (stageFor p bound d a) = true ↔
      p.transform.realAxis = some a ∧ p.transform.direction d = .forward) ∧
    (isC2r (stageFor p bound d a) = true ↔
      p.transform.realAxis = some a ∧ p.transform.direction d = .backward) := by
  unfold stageFor
  cases ht : p.transform <;> cases d <;>
    simp only [Transform.realAxis, Transform.direction] <;> (try split_ifs) <;>
    simp_all [isR2c, isC2r, eq_comm]

/-- `RunContract` reads a payload only through equalities, so it transfers to other payloads. -/
private lemma runContract_lift {α β : Type} {run : Run} {kind : Execution} {e : α}
    {out : RunOutcome} {x y : Member α} {ws next : Workspace}
    (h : RunContract run kind e out x y ws next)
    (passed : ∀ err, out ≠ .preflightErr err) (src dst dst' e' : β)
    (completed : out = .success → dst' = e') :
    RunContract run kind e' out ⟨src, dst, x.carrierOwner, x.carrier⟩
      ⟨src, dst', y.carrierOwner, y.carrier⟩ ws next := by
  obtain ⟨usable, h⟩ := h
  refine ⟨usable, ?_⟩
  cases out with
  | preflightErr err => exact absurd rfl (passed err)
  | success =>
    obtain ⟨h1, -, h3, h4, h5, -, h7, h8⟩ := h
    refine ⟨h1, rfl, h3, h4, h5, trivial, ?_, h8⟩
    rw [completed rfl, h7]; rfl
  | oopStageErr | oopOverlapPanic | ipExecErr | ipPanic =>
    obtain ⟨h1, -, h3, h4, h5, h6⟩ := h
    exact ⟨h1, rfl, h3, h4, h5, h6⟩

section
variable [NeZero N] (v : Built N M n)

private lemma pencil_parts (d : ApiDir) : (v.pencil d).parts = v.input.parts := by
  cases d
  · rfl
  · show (onGrid _ _).parts = _
    unfold onGrid; split_ifs <;> rfl

private lemma valid_iff (d : ApiDir) (c : Fin M → ℕ) : (v.pencil d).Valid c ↔ v.input.Valid c := by
  unfold Pencil.Valid; rw [pencil_parts]

private lemma gather_rank (b : Fin n → ℕ → ℂ) (r : Fin n) : v.gather b (v.rank r).val = b r := by
  unfold Built.gather
  rw [dite_eq_left (v.rank r).property]
  exact congrArg b (v.rank.symm_apply_apply r)

private lemma exec_represents (d : ApiDir) (b : (Fin M → ℕ) → ℕ → ℂ)
    (x : Fin v.plan.extra.prod → Field N)
    (h : Represents (storageOf (v.pencil d) v.plan.extra b) x) :
    Represents (storageOf (v.pencil d.flip) v.plan.extra (v.exec d b))
      fun e => globalTransform v.plan d (x e) := by
  obtain ⟨parts, run, -, fwd, inv⟩ := storageRoute_represents v.plan v.listed v.shape v.kinds
    v.positive v.request v.gridRank.1 v.gridRank.2 v.input v.canonical v.inputShape v.permuteDims 0
  obtain rfl : v.parts = parts := Option.some.inj (v.built.symm.trans run)
  cases d
  · exact fwd b x h
  · exact inv b x h

/-- The computed results store the transform of the stored inputs. -/
theorem result_stored (d : ApiDir) (b : Fin n → ℕ → ℂ) (x : Fin v.plan.extra.prod → Field N)
    (h : v.Stored d b x) :
    v.Stored d.flip (v.result d b) fun e => globalTransform v.plan d (x e) := by
  intro c i
  refine Eq.trans ?_ (exec_represents v d _ x h c i)
  have valid : v.input.Valid c := (valid_iff v d.flip c).mp
    ((Pencil.toPencilDist_owns_iff _ c i.val.1).mp i.property.1).1
  obtain ⟨r, hr⟩ := v.rank.surjective ⟨c, valid⟩
  obtain rfl : (v.rank r).val = c := congrArg Subtype.val hr
  show v.gather (v.result d b) _ _ = v.exec d (v.gather b) _ _
  rw [gather_rank]
  exact ite_eq_left (Fin.isLt _)

/-- The computed result of a rank is exactly its slice of the transformed fields. -/
theorem result_eq_slice (d : ApiDir) (b : Fin n → ℕ → ℂ) (x : Fin v.plan.extra.prod → Field N)
    (h : v.Stored d b x) (r : Fin n) :
    v.result d b r = v.slice d.flip r fun e => globalTransform v.plan d (x e) := by
  funext k
  unfold Built.result Built.slice
  split_ifs with hk
  · set slot := ((storageOf (v.pencil d.flip) v.plan.extra fun _ _ => 0).layout
      (v.rank r).val).slot
    set i := slot.symm ⟨k, hk⟩ with hi
    have := exec_represents v d _ x h (v.rank r).val i
    refine Eq.trans ?_ this
    show _ = v.exec d (v.gather b) (v.rank r).val _
    congr 1
    exact (congrArg Fin.val (Equiv.apply_symm_apply slot ⟨k, hk⟩)).symm
  · rfl

/-- Any buffers store some logical fields. -/
theorem stored_exists (d : ApiDir) (b : Fin n → ℕ → ℂ) : ∃ x, v.Stored d b x := by
  classical
  set P := v.pencil d
  let y : ℕ → Field N := fun e g => if h : ∃ c, P.Owns g c then
    v.gather b h.choose (e * (P.layout h.choose).localLen + (P.layout h.choose).off g) else 0
  refine ⟨fun e => y e, (represents_iff P v.plan.extra _ y).mpr fun c g e hg _ => ?_⟩
  have h : ∃ c, P.Owns g c := ⟨c, hg⟩
  have inside : ∀ a, g a < P.globalShape a := ((Pencil.toPencilDist_owns_iff P c g).mpr hg).2.1
  have same : h.choose = c := (Pencil.owns_existsUnique P g inside).unique h.choose_spec hg
  simp only [y, dite_eq_left h, same]

private lemma realAxis_mem {r : Fin N} (h : v.plan.transform.realAxis = some r) :
    r ∈ planRoute v.plan := by
  have := realAxis_eq_getLast v.request r h
  exact (planRoute_stageOrder v.request).1.mem_iff.mpr (this ▸ List.getLast_mem _)

private lemma any_stages (d : ApiDir) (f : ExecStage N → Bool) : (v.stages d).any f = true ↔
    ∃ a ∈ planRoute v.plan, f (stageFor v.plan (bindKinds v.plan.axes v.kinds) d a) = true := by
  cases d <;> simp [Built.stages]

/-- The stages of a call have the class that the specification gives to its plan and direction. -/
theorem kind_executionFor (d : ApiDir) : ExecutionFor v.plan d (kindOf (v.stages d)) := by
  have r2c : (v.stages d).any isR2c = true ↔
      v.plan.transform.realAxis.isSome ∧ v.plan.transform.direction d = .forward := by
    simp only [any_stages, (stageFor_class _ _ _ _).1, Option.isSome_iff_exists]
    exact ⟨fun ⟨a, _, h, hd⟩ => ⟨⟨a, h⟩, hd⟩, fun ⟨⟨a, h⟩, hd⟩ => ⟨a, realAxis_mem v h, h, hd⟩⟩
  have c2r : (v.stages d).any isC2r = true ↔
      v.plan.transform.realAxis.isSome ∧ v.plan.transform.direction d = .backward := by
    simp only [any_stages, (stageFor_class _ _ _ _).2, Option.isSome_iff_exists]
    exact ⟨fun ⟨a, _, h, hd⟩ => ⟨⟨a, h⟩, hd⟩, fun ⟨⟨a, h⟩, hd⟩ => ⟨a, realAxis_mem v h, h, hd⟩⟩
  unfold kindOf ExecutionFor
  simp only [r2c, c2r]
  cases ht : v.plan.transform <;> cases d <;> simp [Transform.realAxis, Transform.direction]

/-! ## Single runs -/

/-- The input slice of a call: `src`, or the carrier's own values in place. -/
def inputOf {α : Type} (run : Run) (x : Member α) : α := if run.inPlace then x.dst else x.src

/-- A job whose class and results come from the storage run on its own inputs. -/
noncomputable def withValues (j : Job n (ℕ → ℂ)) (x : Fin n → Member (ℕ → ℂ)) : Job n (ℕ → ℂ) :=
  { j with
    kind := kindOf (v.stages j.run.dir)
    expected := v.result j.run.dir fun r => inputOf j.run (x r) }

/-- Logical fields with the owner and state of one rank's carrier. -/
def lift {α β : Type} (src dst : β) (x : Member α) : Member β :=
  ⟨src, dst, x.carrierOwner, x.carrier⟩

/-- **A finished call is a `SingleRun` on every rank.** The fields `Xs` and `Xd` are stored by the
members before the call, and `Yd` by their destinations after it. -/
theorem invoke_singleRun [NeZero n] (j : Job n (ℕ → ℂ)) (x : Fin n → Member (ℕ → ℂ))
    (ws : Fin n → Ws) (obliged : Obliged j ws)
    {out failure y next} (ran : (withValues v j x).invoke x ws = .done out failure y next)
    (Xs Xd : Fin v.plan.extra.prod → Field N)
    (input : v.Stored j.run.dir (fun r => inputOf j.run (x r)) (if j.run.inPlace then Xd else Xs)) :
    ∃ Yd, v.Stored j.run.dir.flip (fun r => (y r).dst) Yd ∧
      ∀ r, SingleRun v.plan j.run out (lift Xs Xd (x r)) (lift Xs Yd (y r))
        (ws r).abs (next r).abs := by
  have c := passed_contract (j := withValues v j x) (x := x) (ws := ws) (by simp [ran]) obliged
  rw [ran] at c
  obtain ⟨notPanic, each, -⟩ := c
  have passed (err) : out ≠ .preflightErr err := by
    rcases done_shape ran with ⟨-, h | h⟩ | h <;> rw [h]
    · simp
    · unfold Job.failedOutcome; split <;> simp
    · simp
  have target : ∃ Yd, v.Stored j.run.dir.flip (fun r => (y r).dst) Yd ∧ (out = .success →
      Yd = fun e => globalTransform v.plan j.run.dir ((if j.run.inPlace then Xd else Xs) e)) := by
    by_cases ok : out = .success
    · subst ok
      refine ⟨_, ?_, fun _ => rfl⟩
      have eq : (fun r => (y r).dst) = v.result j.run.dir fun r => inputOf j.run (x r) := by
        funext r
        obtain ⟨-, -, -, -, -, -, -, h, -⟩ := each r
        rw [h]; rfl
      rw [eq]
      exact result_stored v _ _ _ input
    · obtain ⟨Yd, h⟩ := stored_exists v j.run.dir.flip fun r => (y r).dst
      exact ⟨Yd, h, fun h => absurd h ok⟩
  obtain ⟨Yd, stored, value⟩ := target
  refine ⟨Yd, stored, fun r => ⟨⟨v.positive, _, _, _, v.request⟩, _, kind_executionFor v _, ?_⟩⟩
  refine runContract_lift (each r) passed _ _ _ _ fun ok => (value ok).trans ?_
  funext e
  cases h : j.run.inPlace <;> simp [lift]

/-- A panic in place unwinds on one rank, whose carrier is poisoned. -/
theorem invoke_unwound_singleRun [NeZero n] (j : Job n (ℕ → ℂ)) (x : Fin n → Member (ℕ → ℂ))
    (ws : Fin n → Ws) (obliged : Obliged j ws)
    {o} (ran : (withValues v j x).invoke x ws = .unwound o)
    (Xs Xd : Fin v.plan.extra.prod → Field N) :
    SingleRun v.plan j.run .ipPanic (lift Xs Xd (x o))
      { lift Xs Xd (x o) with carrier := .poisoned } (ws o).abs (ws o).abs := by
  have c := passed_contract (j := withValues v j x) (x := x) (ws := ws) (by simp [ran]) obliged
  rw [ran] at c
  have c : RunContract j.run (withValues v j x).kind ((withValues v j x).expected o) .ipPanic (x o)
    { x o with carrier := .poisoned } (ws o).abs (ws o).abs := c
  exact ⟨⟨v.positive, _, _, _, v.request⟩, _, kind_executionFor v _,
    runContract_lift c (fun _ => by simp) _ _ _ _ (fun h => by simp at h)⟩

omit [NeZero N] in
/-- An engine that is rejected as `.unsupported` is not a `SingleRun`, which fixes the provider and
engine to the serial CPU defaults. `CheckedStandaloneCall` covers it. A broken engine reports
`.otherPreflight`, which `RunContract` accepts on every rank. -/
theorem singleRun_false_on_engine_rejection (p : Plan N) (run : Run) (kind : Execution)
    (x : Member (Fin p.extra.prod → Field N)) (ws : Workspace) (exec : ExecutionFor p run.dir kind)
    (passed : resourceError run (kind == .sameType) x ws = none) :
    ¬ SingleRun p run (.preflightErr .unsupported) x x ws ws := by
  rintro ⟨-, kind', exec', -, err, -⟩
  have same : kind' = kind := by
    unfold ExecutionFor at exec exec'
    cases ht : p.transform <;> rw [ht] at exec exec' <;> dsimp only at exec exec' <;>
      first | exact exec'.trans exec.symm | (split at exec <;> simp_all)
  subst same
  rw [runPreflightError_serial, passed, resource_unready (resource_static passed)] at err
  simp at err

/-! ## Collections -/

/-- A collection whose classes and results come from the storage runs on its initial batch. -/
noncomputable def setupWithValues [NeZero n] (s : Setup n m (ℕ → ℂ)) (B : CBatch n m (ℕ → ℂ)) :
    Setup n m (ℕ → ℂ) :=
  { s with
    kind := fun _ => kindOf (v.stages s.run.dir)
    expected := fun r i => v.result s.run.dir (fun q => inputOf s.run (B.member q i)) r }

/-- The member that runs next still has its initial values. -/
private lemma job_withValues [NeZero n] (s : Setup n m (ℕ → ℂ)) {B b : CBatch n m (ℕ → ℂ)}
    {k : Fin m}
    (same : ∀ r, b.member r k = B.member r k) :
    (setupWithValues v s B).job k = withValues v (s.job k) (b.column k) := by
  have : (fun q => inputOf s.run (B.member q k)) = fun q => inputOf s.run (b.column k q) :=
    funext fun q => by rw [CBatch.column, same q]
  simp only [setupWithValues, Setup.job, withValues, Setup.run] at this ⊢
  rw [this]; rfl

/-- **Every member that runs is a `SingleRun`**, whether it succeeds or fails. -/
theorem member_singleRun [NeZero n] (s : Setup n m (ℕ → ℂ)) (B b : CBatch n m (ℕ → ℂ)) (k : Fin m)
    (reach : (system (setupWithValues v s B)).Reachable (.executing B b k))
    {out failure y next}
    (ran : ((setupWithValues v s B).job k).invoke (b.column k) b.work = .done out failure y next)
    (Xs Xd : Fin v.plan.extra.prod → Field N)
    (input : v.Stored s.run.dir (fun r => inputOf s.run (B.member r k))
      (if s.run.inPlace then Xd else Xs)) :
    ∃ Yd, v.Stored s.run.dir.flip (fun r => (y r).dst) Yd ∧
      ∀ r, SingleRun v.plan s.run out (lift Xs Xd (B.member r k)) (lift Xs Yd (y r))
        (b.work r).abs (next r).abs := by
  obtain ⟨-, usable, -, work, -, after⟩ := reachable_inv _ reach
  have same (r) : b.member r k = B.member r k := after r k le_rfl
  rw [job_withValues v s same] at ran
  have input : v.Stored s.run.dir (fun r => inputOf s.run (b.member r k))
      (if s.run.inPlace then Xd else Xs) := by simpa only [same] using input
  obtain ⟨Yd, stored, single⟩ := invoke_singleRun v (s.job k) (b.column k) b.work
    (fun _ r => work ▸ usable r) ran Xs Xd input
  exact ⟨Yd, stored, fun r => by rw [← same r]; exact single r⟩

/-- **A collection in which every member succeeded** has the values of the specification, and its
destinations store the transforms of its inputs `X`. -/
theorem collection_values [NeZero n] (s : Setup n m (ℕ → ℂ)) (B b : CBatch n m (ℕ → ℂ))
    (reach : (system (setupWithValues v s B)).Reachable (.executing B b m))
    (X : Fin m → Fin v.plan.extra.prod → Field N)
    (input : ∀ i, v.Stored s.run.dir (fun r => inputOf s.run (B.member r i)) (X i)) :
    CollectionValues v.plan (setupWithValues v s B).spec X (v.slice s.run.dir.flip) ∧
      ∀ i, v.Stored s.run.dir.flip (fun r => (b.member r i).dst)
        fun e => globalTransform v.plan s.run.dir (X i e) := by
  obtain ⟨-, -, -, -, before, -⟩ := reachable_inv _ reach
  refine ⟨⟨⟨v.positive, _, _, _, v.request⟩, fun r i => ⟨kind_executionFor v _, ?_⟩⟩, fun i => ?_⟩
  · exact result_eq_slice v _ _ _ (input i) r
  · have : (fun r => (b.member r i).dst) =
        v.result s.run.dir fun q => inputOf s.run (B.member q i) :=
      funext fun r => by rw [before r i i.isLt]; rfl
    rw [this]
    exact result_stored v _ _ _ (input i)

end

/-! ## Witnesses -/

/-- `build_route` accepts every valid request on the canonical pencil, so a `Built` plan exists. -/
theorem built_exists [NeZero N] (p : Plan N) (listed : List ℤ) (shape : Option (List ℕ))
    (kinds : List R2rKind) (pos : ∀ a, 0 < p.full a) (hreq : ValidRequest p listed shape kinds)
    (hM : 0 < M ∧ M < N) (P : Pencil N M) (can : Canonical (layoutOf P))
    (hs : P.globalShape = p.endpoint .forward) (rank : Fin n ≃ {c // P.Valid c}) :
    ∃ v : Built N M n, v.plan = p ∧ v.input = P := by
  obtain ⟨parts, run, -⟩ :=
    storageRoute_represents p listed shape kinds pos hreq hM.1 hM.2 P can hs true 0
  exact ⟨⟨p, listed, shape, kinds, pos, hreq, hM, P, can, hs, true, parts, run, rank⟩, rfl, rfl⟩

/-- The real plan of `storageRoute_witness` on its two ranks. -/
theorem witness_built : ∃ v : Built 2 1 2, v.plan = witnessPlan ∧ v.input = witnessPencil :=
  built_exists witnessPlan [] none [] (by decide)
    ⟨by decide, rfl, [0, 1], by decide, by decide, rfl, by decide, by decide⟩ (by decide)
    witnessPencil ⟨rfl, by decide⟩ (by decide)
    { toFun := fun r => ⟨fun _ => r, fun _ => r.isLt⟩
      invFun := fun c => ⟨c.val 0, c.property 0⟩
      left_inv := fun _ => rfl
      right_inv := fun c => Subtype.ext (funext fun t => congrArg c.val (Subsingleton.elim 0 t)) }

/-- A default `[1,4]` pencil has axis 1 distributed and axis 0 local. The same-type direct
and reverse `has_init` witnesses use axes `[0]` and `[1]`, respectively. With axis `[1]`, an R2C
plan selects real staging in both directions, as in `uneven_staged_c2r_empty_boundary_checks`. -/
theorem witness_initial_routes :
    let p : StageLayout 2 1 := ⟨![1, 4], fun _ => 1, Equiv.refl _⟩
    let classify := fun (v : RouteParts 2 1) =>
      (v.stages.map RouteStage.distributed,
        decide (List.ofFn v.initialTarget.decomp = List.ofFn p.decomp ∧
          List.ofFn v.initialTarget.perm = List.ofFn p.perm))
    (unifiedBuildRoute p [0] (by decide) none 1 true).map classify = some ([false], true) ∧
    (unifiedBuildRoute p [1] (by decide) none 4 true).map classify = some ([true], false) ∧
    (unifiedBuildRoute p [1] (by decide) (some .r2c) 4 true).map classify = some ([true], false) := by
  decide

/-- The staged R2C witness has a distributed initial move and one direct inter-stage move;
`stage` lists the ranks' local stage errors. -/
def witnessJob (stage : Fin 2 → ℕ → Option ℕ) : Job 2 (ℕ → ℂ) where
  run := ⟨0, .forward, false, .allToAllv, false⟩
  kind := .sameType
  transitions := 1
  initial := some true
  directFinal := true
  structural _ := none
  faults := ⟨stage, fun _ => none, none, none, fun _ _ => 0⟩
  expected _ _ := 0
  backends _ := .cpu
  engines _ := serialEngine

def witnessWs : Fin 2 → Ws := fun _ => ⟨0, some true, none, 0⟩

/-- A clean run, and a run in which rank 0 fails its first stage: both are `SingleRun`s. -/
theorem singleRun_witness (x : Fin 2 → Member (ℕ → ℂ)) (own : ∀ r, (x r).carrierOwner = 0) :
    ∃ (v : Built 2 1 2) (Xs Xd : Fin v.plan.extra.prod → Field 2),
      v.Stored .forward (fun r => (x r).src) Xs ∧
      ∀ c ∈ [((fun _ _ => none), RunOutcome.success),
          ((fun r p => if r = 0 ∧ p = 1 then some 7 else none), .oopStageErr)],
        ∃ failure y next Yd,
          (withValues v (witnessJob c.1) x).invoke x witnessWs = .done c.2 failure y next ∧
          v.Stored .inverse (fun r => (y r).dst) Yd ∧
          ∀ r, SingleRun v.plan (witnessJob c.1).run c.2 (lift Xs Xd (x r)) (lift Xs Yd (y r))
            (witnessWs r).abs (next r).abs := by
  obtain ⟨v, hp, -⟩ := witness_built
  obtain ⟨Xs, hX⟩ := stored_exists v .forward fun r => (x r).src
  have kind : kindOf (v.stages .forward) = .realToComplex := by
    have := kind_executionFor v .forward
    rw [hp] at this
    exact this
  refine ⟨v, Xs, Xs, hX, fun c hc => ?_⟩
  have ran : ∃ failure y next,
      (withValues v (witnessJob c.1) x).invoke x witnessWs = .done c.2 failure y next := by
    have pre (stage) (r) : (withValues v (witnessJob stage) x).pre x witnessWs r = none := by
      simp [Job.pre, withValues, witnessJob, witnessWs, runPreflightError, resourceError,
        OwnershipContract, own, Ws.abs, Ws.poisoned, overlapUnsupported, executionEngineError,
        EngineAdmissible, serialEngine]
    have halt (stage) : (withValues v (witnessJob stage) x).halt =
        walk (witnessJob stage).faults false 0
          (route .realToComplex 1 true (initial := some true)) .start := by
      show walk _ _ 0 (route (kindOf (v.stages .forward)) 1 true (initial := some true)) .start = _
      rw [kind]; rfl
    have passes (stage) : (withValues v (witnessJob stage) x).invoke x witnessWs =
        (withValues v (witnessJob stage) x).publish x witnessWs
          (withValues v (witnessJob stage) x).halt := by
      unfold Job.invoke
      rw [ite_eq_right (by simp [withValues, witnessJob]), ite_eq_left (pre stage)]
      rfl
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hc
    rcases hc with rfl | rfl
    · exact ⟨_, _, _, by rw [passes, halt]; rfl⟩
    · exact ⟨_, _, _, by rw [passes, halt]; rfl⟩
  obtain ⟨failure, y, next, ran⟩ := ran
  obtain ⟨Yd, stored, single⟩ := invoke_singleRun v (witnessJob c.1) x witnessWs
    (fun h => by cases h) ran Xs Xs hX
  exact ⟨failure, y, next, Yd, ran, stored, single⟩

end PencilSpec.Algorithm.Fft.FftCollectionProtocol.Values
