import Mathlib.Analysis.Real.Sqrt
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Logic.Equiv.Fin.Basic
import PencilSpec.Spec.Distribution
import PencilSpec.Spec.Transpose
import PencilSpec.Spec.Collectives
import PencilSpec.Spec.Protocol

/-! Logical array operations on a rank. Storage sizes are mathematical naturals.
Resource failures and callback panics are outside the value contracts. -/
namespace PencilSpec.Spec.ArrayOps

open PencilSpec.Spec.Distribution
open scoped NNReal

variable {N M k len : ℕ} {α β : Type}

def ValidExtra (shape e : List ℕ) : Prop := List.Forall₂ (· < ·) e shape

abbrev Extra (shape : List ℕ) := {e // ValidExtra shape e}

def extraColMajor (shape e : List ℕ) : ℕ :=
  (e.zipWith Prod.mk shape).foldr (fun p acc => p.1 + p.2 * acc) 0

private def splitExtra (n : ℕ) (ns : List ℕ) : Extra (n :: ns) ≃ Extra ns × Fin n where
  toFun
    | ⟨i :: is, h⟩ => (⟨is, (List.forall₂_cons.mp h).2⟩, ⟨i, (List.forall₂_cons.mp h).1⟩)
    | ⟨[], h⟩ => by exfalso; cases h
  invFun p := ⟨p.2.val :: p.1.val, .cons p.2.isLt p.1.property⟩
  left_inv := by
    rintro ⟨_ | ⟨i, is⟩, h⟩
    · cases h
    · rfl
  right_inv _ := rfl

/-- The head axis is the low digit. A zero extent gives an empty domain, not
an extra scalar. The empty list of axes has one index, `[]`. -/
def extraEquiv : (shape : List ℕ) → Extra shape ≃ Fin shape.prod
  | [] => {
      toFun := fun _ => ⟨0, by simp⟩
      invFun := fun _ => ⟨[], .nil⟩
      left_inv := by rintro ⟨e, h⟩; cases h; rfl
      right_inv := by intro i; exact Subsingleton.elim (α := Fin 1) _ _ }
  | n :: ns => (splitExtra n ns).trans <|
      ((extraEquiv ns).prodCongr (Equiv.refl _)).trans <|
        finProdFinEquiv.trans (finCongr (by simp [Nat.mul_comm]))

theorem extraEquiv_val (shape : List ℕ) (e : Extra shape) :
    (extraEquiv shape e).val = extraColMajor shape e.val := by
  induction shape with
  | nil => rcases e with ⟨e, h⟩; cases h; rfl
  | cons n ns ih =>
    rcases e with ⟨e, h⟩
    cases h with
    | cons hi his =>
      rw [extraEquiv]
      change _ + n * (extraEquiv ns ⟨_, his⟩).val = _
      rw [ih]; rfl

abbrev Spatial (P : PencilDist N M) (c : Fin M → ℕ) := {g // P.Owns c g}

abbrev Point (P : PencilDist N M) (c : Fin M → ℕ) (shape : List ℕ) :=
  {p : (Fin N → ℕ) × List ℕ // P.Owns c p.1 ∧ ValidExtra shape p.2}

section Local
variable {P : PencilDist N M} {c : Fin M → ℕ} {shape : List ℕ}

def StorageFactorization (S : Spatial P c ≃ Fin len)
    (L : LocalStorageLayout (Point P c shape) len shape.prod) : Prop :=
  ∀ p, (L.slot p).val = extraColMajor shape p.val.2 * len + (S ⟨p.val.1, p.property.1⟩).val

/-- Realizability of the factorization, including empty spatial or extra domains. -/
theorem factoredLayout_exists (S : Spatial P c ≃ Fin len) (shape : List ℕ) :
    ∃ L : LocalStorageLayout (Point P c shape) len shape.prod, StorageFactorization S L := by
  let split : Point P c shape ≃ Extra shape × Spatial P c := {
    toFun p := (⟨p.val.2, p.property.2⟩, ⟨p.val.1, p.property.1⟩)
    invFun p := ⟨(p.2.val, p.1.val), p.2.property, p.1.property⟩
    left_inv _ := rfl
    right_inv _ := rfl }
  refine ⟨⟨split.trans (((extraEquiv shape).prodCongr S).trans
    (finProdFinEquiv.trans (finCongr (Nat.mul_comm _ _))))⟩, ?_⟩
  intro p
  change (S (split p).2).val + len * (extraEquiv shape (split p).1).val = _
  rw [extraEquiv_val, Nat.add_comm, Nat.mul_comm]; rfl

/-- `perm` maps physical axes to logical axes. On undistributed axes the
local interval is the entire global axis. The constraint on `S` is independent
of the extra shape, even when there are no payload slots. -/
def PublicSpatialLayoutContract (perm : Equiv.Perm (Fin N))
    (S : Spatial P c ≃ Fin len) : Prop :=
  ∃ lo size : Fin N → ℕ,
    (∀ t, lo (P.decomp t) = (P.axisPart t).lo (c t) ∧
      size (P.decomp t) = (P.axisPart t).len (c t)) ∧
    (∀ a, (∀ t, P.decomp t ≠ a) → lo a = 0 ∧ size a = P.globalShape a) ∧
    ∃ offset, PublicColMajorContract (List.ofFn (size ∘ perm)) offset ∧
      ∀ g, let coords := List.ofFn fun i => g.val (perm i) - lo (perm i)
           ValidExtra (List.ofFn (size ∘ perm)) coords ∧ (S g).val = offset coords

def LocalLookupContract (L : LocalStorageLayout (Point P c shape) len shape.prod)
    (buf : Fin (len * shape.prod) → α) (lookup : (Fin N → ℕ) → List ℕ → Option α) : Prop :=
  ∀ g e v, lookup g e = some v ↔
    ∃ h : P.Owns c g ∧ ValidExtra shape e, v = buf (L.slot ⟨(g, e), h⟩)

theorem localLookup_unique_owner {d : Fin M → ℕ} {len' : ℕ}
    {L : LocalStorageLayout (Point P c shape) len shape.prod}
    {L' : LocalStorageLayout (Point P d shape) len' shape.prod}
    {buf buf' lookup lookup'} (hc : LocalLookupContract (α := α) L buf lookup)
    (hd : LocalLookupContract (α := α) L' buf' lookup')
    {g e v w} (hv : lookup g e = some v) (hw : lookup' g e = some w) : c = d := by
  obtain ⟨h, _⟩ := (hc g e v).mp hv
  obtain ⟨h', _⟩ := (hd g e w).mp hw
  exact (P.unique_owner g h.1.2.1).unique h.1 h'.1

/-- `none` represents `AxisLengthMismatch`. Entries are in physical order,
but each tuple is in logical order. Axis values need not be distinct. -/
def LocalGridContract (S : Spatial P c ≃ Fin len) (axisLengths : Fin N → ℕ)
    (axes : Fin N → ℕ → α) (result : Option (Fin len → Fin N → α)) : Prop :=
  (result = none ↔ axisLengths ≠ P.globalShape) ∧
  ∀ entries, result = some entries → ∀ i a, entries i a = axes a ((S.symm i).val a)

def ExternalViewLenContract (localLen : ℕ) (extraShape : List ℕ) (actualLen : ℕ)
    (success : Bool) : Prop := success = true ↔ actualLen = localLen * extraShape.prod

/-- Lookup slots and grid entries share one spatial order, even for empty payloads. -/
structure PublicLocalAccess (perm : Equiv.Perm (Fin N)) (S : Spatial P c ≃ Fin len)
    (L : LocalStorageLayout (Point P c shape) len shape.prod)
    (buf : Fin (len * shape.prod) → α) (lookup : (Fin N → ℕ) → List ℕ → Option α)
    (axisLengths : Fin N → ℕ) (axes : Fin N → ℕ → β)
    (grid : Option (Fin len → Fin N → β)) : Prop where
  spatial : PublicSpatialLayoutContract perm S
  slots : StorageFactorization S L
  reads : LocalLookupContract L buf lookup
  entries : LocalGridContract S axisLengths axes grid

def MutableViewWrite (L : LocalStorageLayout (Point P c shape) len shape.prod)
    (p : Point P c shape) (before after : Fin (len * shape.prod) → α) (v : α) : Prop :=
  after = Function.update before (L.slot p) v

theorem mutableView_readback {L : LocalStorageLayout (Point P c shape) len shape.prod}
    {p before after v lookup} (write : MutableViewWrite (α := α) L p before after v)
    (read : LocalLookupContract L after lookup) : lookup p.val.1 p.val.2 = some v := by
  apply (read _ _ _).mpr
  refine ⟨p.property, ?_⟩
  rw [write]
  exact (Function.update_self (L.slot p) v before).symm

end Local

/-! ## Multiple layouts in one allocation -/

structure Layout (N M : ℕ) where
  topoId : ℕ
  dist : PencilDist N M
  perm : Equiv.Perm (Fin N)

def SameLayout (a b : Layout N M) : Prop :=
  a.topoId = b.topoId ∧ a.dist.globalShape = b.dist.globalShape ∧
  a.dist.grid = b.dist.grid ∧ a.dist.decomp = b.dist.decomp ∧ a.perm = b.perm

structure ManyRegistry (N M k : ℕ) where
  nonempty : 0 < k
  layouts : Fin k → Layout N M
  shared : ∀ i j, (layouts i).topoId = (layouts j).topoId ∧
    (layouts i).dist.globalShape = (layouts j).dist.globalShape ∧
    (layouts i).dist.grid = (layouts j).dist.grid
  distinct : Function.Injective fun i => ((layouts i).dist.decomp, (layouts i).perm)
  coord : Fin M → ℕ
  valid : ∀ i, (layouts i).dist.ValidCoord coord
  localLen : Fin k → ℕ
  spatial : ∀ i, Spatial (layouts i).dist coord ≃ Fin (localLen i)
  extraShape : List ℕ
  capacity : ℕ
  fits : Finset.univ.sup (fun i => localLen i * extraShape.prod) ≤ capacity

inductive ManyState (k : ℕ) where
  | valid (active : Fin k)
  | writing (target : Fin k)
  | poisoned

inductive WriteKind where
  | activeViewMut | commitInPlaceWrite | overwriteWith

inductive ManyOutcome where
  | ok | preflightError | errorOrUnwind

section Many
variable (R : ManyRegistry N M k)

def ManyRegistry.activeLen (i : Fin k) := R.localLen i * R.extraShape.prod

def ManyRegistry.storageLen := Finset.univ.sup R.activeLen

theorem ManyRegistry.activeLen_le (i : Fin k) : R.activeLen i ≤ R.storageLen :=
  Finset.le_sup (f := R.activeLen) (Finset.mem_univ i)

abbrev Buffer (α : Type) := Fin R.storageLen → α
abbrev Many (α : Type) := ManyState k × Buffer R α

inductive ManyOp (α : Type) where
  | findLayoutFail
  | view | activePencil | intoParts | intoStorage
  | beginInPlaceWrite (target : Fin k)
  | write (kind : WriteKind) (target : Fin k) (written : Fin (R.activeLen target) → α)
  | abortOrUnwindInPlaceWrite
  | overwriteWithErrOrUnwind (target : Fin k)

/-- A complete prefix is supplied by the writer, not inferred from capacity. -/
def Written (i : Fin k) (values : Fin (R.activeLen i) → α) (before after : Buffer R α) : Prop :=
  ∀ j, after j = if h : j.val < R.activeLen i then values ⟨j.val, h⟩ else before j

def Available : ManyState k → Prop
  | .writing _ => False
  | _ => True

def CanWrite (i : Fin k) (s : ManyState k) : WriteKind → Prop
  | .activeViewMut => s = .valid i
  | .commitInPlaceWrite => s = .writing i
  | .overwriteWith => Available s

/-- Consuming observations describe access at the call boundary, not reuse of
an object after a move. A failed write need not roll back modified elements. -/
inductive ManyStep : ManyOp R α → ManyOutcome → Many R α → Many R α → Prop where
  | findLayoutFail {s b} (h : Available s) :
      ManyStep .findLayoutFail .preflightError (s, b) (s, b)
  | view {a b} : ManyStep .view .ok (.valid a, b) (.valid a, b)
  | activePencil {a b} : ManyStep .activePencil .ok (.valid a, b) (.valid a, b)
  | intoParts {a b} : ManyStep .intoParts .ok (.valid a, b) (.valid a, b)
  | intoStorage {s b} (h : Available s) : ManyStep .intoStorage .ok (s, b) (s, b)
  | beginWrite {a i b} : ManyStep (.beginInPlaceWrite i) .ok (.valid a, b) (.writing i, b)
  | write {kind i values s b b'} (h : CanWrite i s kind) (hw : Written R i values b b') :
      ManyStep (.write kind i values) .ok (s, b) (.valid i, b')
  | abort {i b b'} : ManyStep .abortOrUnwindInPlaceWrite .errorOrUnwind
      (.writing i, b) (.poisoned, b')
  | failedOverwrite {s i b b'} (h : Available s)
      (tail : ∀ j, R.activeLen i ≤ j.val → b' j = b j) :
      ManyStep (.overwriteWithErrOrUnwind i) .errorOrUnwind (s, b) (.poisoned, b')

def manySystem : Protocol.System (Many R α) where
  init s := ∃ a, s.1 = .valid a
  next s t := ∃ op out, ManyStep R op out s t

theorem many_poisoned_recoverable_by_overwrite (b : Buffer R α) (i : Fin k)
    (values : Fin (R.activeLen i) → α) :
    ∃ b', ManyStep R (.write .overwriteWith i values) .ok (.poisoned, b) (.valid i, b') := by
  exact ⟨fun j => if h : j.val < R.activeLen i then values ⟨j.val, h⟩ else b j,
    .write trivial (fun _ => rfl)⟩

theorem many_poisoned_rejects_commit (b : Buffer R α) (i : Fin k)
    (values : Fin (R.activeLen i) → α) (out t) :
    ¬ ManyStep R (.write .commitInPlaceWrite i values) out (.poisoned, b) t := by
  intro step
  cases step with | write h _ => cases h

theorem many_poisoned_rejects_view (b : Buffer R α) (out t) :
    ¬ ManyStep R .view out (.poisoned, b) t := by intro step; cases step

theorem many_write_preserves_tail {kind i values out} {s t : Many R α}
    (step : ManyStep R (.write kind i values) out s t) (j : Fin R.storageLen)
    (hj : R.activeLen i ≤ j.val) : t.2 j = s.2 j := by
  cases step with
  | write _ hw => exact (hw j).trans (dite_eq_right (not_lt.mpr hj))

theorem many_poisoned_cannot_begin (b b' : Buffer R α) (i : Fin k) :
    ¬ (manySystem R).Allowed (.poisoned, b) (.writing i, b') := by
  rintro (⟨_, _, h⟩ | h) <;> cases h

end Many

/-! ## Pointwise evaluation and validation order -/

def BroadcastCompatible (input output : List ℕ) : Prop :=
  List.Forall₂ (fun i o => i = o ∨ i = 1) input output

def broadcastIndex (input e : List ℕ) : List ℕ :=
  input.zipWith (fun n i => if n = 1 then 0 else i) e

theorem broadcastIndex_valid {input output e : List ℕ}
    (h : BroadcastCompatible input output) (he : ValidExtra output e) :
    ValidExtra input (broadcastIndex input e) := by
  induction h generalizing e with
  | nil => cases he; exact .nil
  | cons h _ ih =>
    cases he with
    | cons hi hs =>
      apply List.Forall₂.cons _ (ih hs)
      dsimp only
      rcases h with rfl | rfl <;> split <;> omega

structure Operand (N M : ℕ) where
  layout : Layout N M
  extra : List ℕ

inductive PointwiseError where
  | emptyInputs
  | layout (index : Option ℕ)
  | rank (index : Option ℕ) (expected actual : ℕ)
  | extent (index : Option ℕ) (axis input output : ℕ)

inductive Order where
  | layoutsFirst
  | perInput (base : ℕ)

inductive PointwiseApi where
  | two | three | many

/-- In place, `k` counts only RHS operands. With two RHS operands the
three-input API starts at index one, whereas the slice API starts at zero. -/
inductive PublicPointwiseOrder : PointwiseApi → Bool → ℕ → Order → Prop where
  | two : PublicPointwiseOrder .two false 2 .layoutsFirst
  | twoInPlace : PublicPointwiseOrder .two true 1 .layoutsFirst
  | three : PublicPointwiseOrder .three false 3 (.perInput 0)
  | threeInPlace : PublicPointwiseOrder .three true 2 (.perInput 1)
  | many {inPlace k} : PublicPointwiseOrder .many inPlace k (.perInput 0)

private def extentError (index : Option ℕ) (input output : List ℕ) : Option PointwiseError :=
  if input.length ≠ output.length then some (.rank index output.length input.length)
  else (input.zip output).zipIdx.findSome? fun ((i, o), axis) =>
    if i = o ∨ i = 1 then none else some (.extent index axis i o)

/-- Outside allocation failure, the first failing check determines the error. -/
noncomputable def validationError (order : Order) (inputs : Fin k → Operand N M)
    (output : Operand N M) : Option PointwiseError := by
  classical
  let layoutError := fun index i =>
    if SameLayout (inputs i).layout output.layout then none else some (PointwiseError.layout index)
  let dims := fun index i => extentError index (inputs i).extra output.extra
  let indices := List.finRange k
  exact if k = 0 then some .emptyInputs else match order with
    | .layoutsFirst => (indices.findSome? (layoutError none)).or (indices.findSome? (dims none))
    | .perInput base => indices.findSome? fun i =>
        let index := some (base + i.val)
        (layoutError index i).or (dims index i)

def InPlaceLeft (left output : Operand N M) : Prop :=
  SameLayout left.layout output.layout ∧ left.extra = output.extra

/-- `read` and the destination use logical coordinates. On success only the
owned domain is observable. The callback sees the old left value in place. -/
def PointwiseContract {A : Fin k → Type} (api : PointwiseApi) (order : Order)
    (inputs : Fin k → Operand N M)
    (output : Operand N M) (left : Option (Operand N M)) (c : Fin M → ℕ)
    (read : ∀ i, (Fin N → ℕ) → List ℕ → A i)
    (f : Option β → ((i : Fin k) → A i) → β)
    (before after : (Fin N → ℕ) → List ℕ → β) (error : Option PointwiseError) : Prop :=
  PublicPointwiseOrder api left.isSome k order ∧
  (∀ l, left = some l → InPlaceLeft l output) ∧
  error = validationError order inputs output ∧
  match error with
  | some _ => after = before
  | none => 0 < k ∧
      (∀ i, SameLayout (inputs i).layout output.layout ∧
        BroadcastCompatible (inputs i).extra output.extra) ∧
      ∀ g, output.layout.dist.Owns c g → ∀ e, ValidExtra output.extra e →
        after g e = f (left.map fun _ => before g e)
          (fun i => read i g (broadcastIndex (inputs i).extra e))

/-! ## Collective norms and mapped reductions -/

structure NormEdgeInput where
  hasNaN : Bool
  hasInfAbs : Bool
  allZeroOrEmpty : Bool

inductive NormEdge where
  | nan | posInf | zero | finitePos

/-- Flags are global. `hasInfAbs` includes infinite complex magnitudes, even
when both components are finite. A NaN component takes precedence. -/
def normEdge (x : NormEdgeInput) : NormEdge :=
  if x.hasNaN then .nan else if x.hasInfAbs then .posInf
  else if x.allZeroOrEmpty then .zero else .finitePos

open Collectives

noncomputable def normSq (sq : α → ℝ≥0) (shards : List (List α)) : ℝ≥0 :=
  foldShards (· + ·) 0 (shards.map (List.map sq))

noncomputable def finiteNorm (sq : α → ℝ≥0) (shards : List (List α)) : ℝ :=
  Real.sqrt (normSq sq shards)

theorem finiteNorm_partition_invariant (sq : α → ℝ≥0) {rs ss : List (List α)}
    (h : rs.flatten.Perm ss.flatten) : finiteNorm sq rs = finiteNorm sq ss := by
  unfold finiteNorm normSq
  rw [monoid_partition_invariant (· + ·) 0 add_assoc add_comm add_zero
    (by simpa only [List.map_flatten] using h.map sq :
      (rs.map (List.map sq)).flatten.Perm (ss.map (List.map sq)).flatten)]

private theorem normSq_sum (sq : α → ℝ≥0) (rs : List (List α)) :
    normSq sq rs = (rs.flatten.map sq).sum := by
  rw [normSq, foldShards_eq_foldMonoid _ _ add_assoc add_zero, ← List.map_flatten,
    foldMonoid, List.sum_eq_foldl]

theorem normSq_scale (sq : α → ℝ≥0) (scale : α → α) (c : ℝ)
    (h : ∀ x, sq (scale x) = (Real.toNNReal |c|) ^ 2 * sq x) (rs : List (List α)) :
    normSq sq (rs.map (List.map scale)) = (Real.toNNReal |c|) ^ 2 * normSq sq rs := by
  rw [normSq_sum, normSq_sum, ← List.map_flatten, List.map_map]
  simp only [Function.comp_def, h, List.sum_map_mul_left]

theorem finiteNorm_scale (sq : α → ℝ≥0) (scale : α → α) (c : ℝ)
    (h : ∀ x, sq (scale x) = (Real.toNNReal |c|) ^ 2 * sq x) (rs : List (List α)) :
    finiteNorm sq (rs.map (List.map scale)) = |c| * finiteNorm sq rs := by
  rw [finiteNorm, finiteNorm, normSq_scale sq scale c h, NNReal.coe_mul, NNReal.coe_pow,
    Real.coe_toNNReal _ (abs_nonneg c), Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (abs_nonneg c)]

noncomputable def realSquare (x : ℝ) : ℝ≥0 := ⟨x ^ 2, sq_nonneg x⟩

theorem realNorm_homogeneous (c : ℝ) (rs : List (List ℝ)) :
    finiteNorm realSquare (rs.map (List.map (c * ·))) = |c| * finiteNorm realSquare rs := by
  apply finiteNorm_scale
  intro x
  apply NNReal.eq
  rw [NNReal.coe_mul, NNReal.coe_pow, Real.coe_toNNReal _ (abs_nonneg c), sq_abs]
  exact mul_pow c x 2

/-- This models a uniform preflight outcome under successful allocation.
Rank-local failures such as `AllocationFailed` on one rank and
`CollectivePreconditionFailed` on its peers are outside this contract. -/
def CollectiveResult {Err : Type} (preflight : Except Err Unit) (answer : β)
    (result : Fin k → Except Err β) : Prop :=
  ∀ r, result r = preflight.map (fun _ => answer)

theorem collective_uniform {Err : Type} {preflight : Except Err Unit} {answer : β}
    {result : Fin k → Except Err β} (h : CollectiveResult preflight answer result) (r s : Fin k) :
    result r = result s := (h r).trans (h s).symm

/-- `norm_by` uses the same semantic contract as `l2_norm` after mapping.
Scaled accumulation and MPI MAX/SUM approximate this exact finite value. -/
def NormContract {Err : Type} (preflight : Except Err Unit) (flags : NormEdgeInput)
    (sq : α → ℝ≥0) (shards : List (List α))
    (result : Fin shards.length → Except Err (NormEdge × Option ℝ)) : Prop :=
  let edge := normEdge flags
  let value := match edge with
    | .zero => some 0
    | .finitePos => some (finiteNorm sq shards)
    | _ => none
  (preflight = .ok () → flags.hasNaN = false → flags.hasInfAbs = false →
    (flags.allZeroOrEmpty = true ↔ normSq sq shards = 0)) ∧
  CollectiveResult preflight (edge, value) result

/-- In contrast to a norm, `map_reduce` folds local partials in rank order.
The neutral value starts each shard and the final fold, even for empty ranks. -/
def MapReduceContract {Err : Type} (preflight : Except Err Unit) (f : α → β)
    (op : β → β → β) (neutral : β) (shards : List (List α))
    (result : Fin shards.length → Except Err β) : Prop :=
  CollectiveResult preflight (foldShards op neutral (shards.map (List.map f))) result

/-! ## Asymmetric collective results -/

def AsymmetricCollectiveResult {k : Nat} {Err beta : Type}
    (agreed : Fin k → Except Err Unit) (answer : beta)
    (result : Fin k → Except Err beta) : Prop :=
  (∀ r s, (agreed r).isOk = (agreed s).isOk) ∧
  ∀ r, result r = (agreed r).map (fun _ => answer)

def AsymmetricNormContract {Err alpha : Type}
    (flags : NormEdgeInput) (sq : alpha → NNReal) (shards : List (List alpha))
    (agreed : Fin shards.length → Except Err Unit)
    (result : Fin shards.length → Except Err (NormEdge × Option Real)) : Prop :=
  let edge := normEdge flags
  let value := match edge with
    | .zero => some 0
    | .finitePos => some (finiteNorm sq shards)
    | _ => none
  ((∀ r, agreed r = .ok ()) → flags.hasNaN = false → flags.hasInfAbs = false →
    (flags.allZeroOrEmpty = true ↔ normSq sq shards = 0)) ∧
  AsymmetricCollectiveResult agreed (edge, value) result

def AsymmetricMapReduceContract {Err alpha beta : Type}
    (f : alpha → beta) (op : beta → beta → beta) (neutral : beta) (shards : List (List alpha))
    (agreed : Fin shards.length → Except Err Unit)
    (result : Fin shards.length → Except Err beta) : Prop :=
  AsymmetricCollectiveResult agreed
    (foldShards op neutral (shards.map (List.map f))) result

theorem asymmetricCollective_uniform_ok {k : Nat} {Err beta : Type}
    {agreed : Fin k → Except Err Unit} {answer : beta}
    {result : Fin k → Except Err beta}
    (h : AsymmetricCollectiveResult agreed answer result) :
    (∀ r s, (result r).isOk = (result s).isOk) ∧
      (∀ r, (agreed r).isOk = true → result r = .ok answer) := by
  constructor
  · intro r s
    have hsame := h.1 r s
    rw [h.2 r, h.2 s]
    cases hr : agreed r <;> cases hs : agreed s <;>
      simp [Except.isOk, Except.toBool, Except.map, hr, hs] at hsame ⊢
  · intro r hok
    rw [h.2 r]
    cases hres : agreed r with
    | error e => simp [Except.isOk, Except.toBool, hres] at hok
    | ok u => rfl

end PencilSpec.Spec.ArrayOps
