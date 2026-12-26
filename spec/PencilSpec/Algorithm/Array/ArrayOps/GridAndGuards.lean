import PencilSpec.Spec.Array.ArrayOps
import PencilSpec.Algorithm.Array.RegionWalk.Core

/-! Refinement of local grid iteration and of `ManyPencilArray` construction and write guards. -/
namespace PencilSpec.Algorithm.Array.ArrayOps.GridAndGuards

open PencilSpec.Spec.Array.ArrayOps ArrayLayout

variable {α β : Type} {N M k : ℕ}

/-! ## Local grid iteration in physical memory order -/

section Grid
open Transpose.LayoutAndLocal TransposeDistributed RegionWalk.Core

def validateAxisLengths (shape : Fin N → ℕ) (axes : Fin N → List α) : Bool :=
  decide (∀ a, (axes a).length = shape a)

def advanceMemoryIndices (shape cur : Fin N → ℕ) :=
  (advanceOuter N shape (fun _ => 0) ⟨cur, 0⟩).counter

def memIdxAt (shape : Fin N → ℕ) := finColDecode N shape

private theorem carry (shape cur : Fin N → ℕ) (bound : ∀ i, cur i < shape i)
    (last : finColOff N shape cur + 1 = ∏ i, shape i) :
    advanceMemoryIndices shape cur = fun _ => 0 := by
  induction N with
  | zero => funext i; exact Fin.elim0 i
  | succ n ih =>
    let d := fun i : Fin n => shape i.succ
    let c := fun i : Fin n => cur i.succ
    have hb : ∀ i, c i < d i := fun i => bound i.succ
    have lt := finColOff_lt n d c hb
    have h := Nat.mul_le_mul_left (shape 0) lt
    rw [Nat.mul_succ] at h
    rw [finColOff, Fin.prod_univ_succ] at last
    change cur 0 + shape 0 * finColOff n d c + 1 = shape 0 * ∏ i, d i at last
    have b := bound 0
    have h0 : cur 0 + 1 = shape 0 := by omega
    have ht : finColOff n d c + 1 = ∏ i, d i := by
      apply Nat.eq_of_mul_eq_mul_left (Nat.zero_lt_of_lt b)
      rw [Nat.mul_succ]; omega
    have wrapped := ih d c hb ht
    simp only [advanceMemoryIndices, advanceOuter, h0, lt_self_iff_false, ↓reduceIte,
      mul_zero, Nat.sub_zero]
    funext i
    refine Fin.cases rfl (fun j => ?_) i
    exact congrFun wrapped j

theorem advanceMemoryIndices_wraps (shape : Fin N → ℕ) (pos : ∀ i, 0 < shape i)
    (k : ℕ) (last : k + 1 = ∏ i, shape i) :
    advanceMemoryIndices shape (memIdxAt shape k) = fun _ => 0 := by
  have hk : k < ∏ i, shape i := by omega
  exact carry shape _ (finColDecode_lt N shape pos k hk)
    (by rw [memIdxAt, finColOff_finColDecode _ _ pos _ hk]; exact last)

structure LocalGridIterState (N : ℕ) where
  memIdx : Fin N → ℕ
  remaining : ℕ

def iterStep (L : Transpose.LayoutAndLocal.Layout N) (axisCoord : Fin N → ℕ → α) (s : LocalGridIterState N) :
    Option ((Fin N → α) × LocalGridIterState N) :=
  if s.remaining = 0 then none else
    let left := s.remaining - 1
    let idx := if left = 0 then s.memIdx else advanceMemoryIndices L.memExt s.memIdx
    some (fun a => axisCoord a (L.lo a + s.memIdx (L.perm.symm a)), ⟨idx, left⟩)

def stateAt (L : Transpose.LayoutAndLocal.Layout N) (axisCoord : Fin N → ℕ → α) : ℕ → LocalGridIterState N
  | 0 => ⟨fun _ => 0, L.localLen⟩
  | k + 1 =>
    let s := stateAt L axisCoord k
    match iterStep L axisCoord s with
    | none => s
    | some (_, next) => next

variable (L : Transpose.LayoutAndLocal.Layout N) (axisCoord : Fin N → ℕ → α)

private theorem stateAt_spec (i : ℕ) (hi : i < L.localLen) :
    let s := stateAt L axisCoord i
    s.remaining = L.localLen - i ∧ (∀ a, s.memIdx a < L.memExt a) ∧
    finColOff N L.memExt s.memIdx = i := by
  induction i with
  | zero => exact ⟨rfl, fun a => L.ext_pos hi (L.perm a), finColOff_zero _ _⟩
  | succ i ih =>
    obtain ⟨hr, hb, hoff⟩ := ih (by omega)
    have hn : finColOff N L.memExt (stateAt L axisCoord i).memIdx + 1 < ∏ a, L.memExt a := by
      rw [hoff, ← L.localLen_eq_memProd]; exact hi
    obtain ⟨hb', hoff', _⟩ := advanceOuter_spec N L.memExt (fun _ => 0)
      ⟨(stateAt L axisCoord i).memIdx, 0⟩ 0 hb hn (by simp)
    simp only [stateAt, iterStep, hr, show L.localLen - i ≠ 0 by omega,
      show L.localLen - i - 1 ≠ 0 by omega, ↓reduceIte]
    exact ⟨by omega, hb', hoff'.trans (congrArg Nat.succ hoff)⟩

theorem iterStep_spec (i : ℕ) (hi : i < L.localLen) :
    let s := stateAt L axisCoord i
    s.memIdx = memIdxAt L.memExt i ∧ (∀ a, s.memIdx a < L.memExt a) ∧
    finColMajor L.memExt s.memIdx = i ∧
    (∃ next, iterStep L axisCoord s = some
      (fun a => axisCoord a (L.lo a + s.memIdx (L.perm.symm a)), next)) ∧
    (i + 1 = L.localLen → stateAt L axisCoord L.localLen = ⟨s.memIdx, 0⟩ ∧
      iterStep L axisCoord (stateAt L axisCoord L.localLen) = none) := by
  obtain ⟨rem, hb, off⟩ := stateAt_spec L axisCoord i hi
  have positive : ∀ a, 0 < L.memExt a := fun a => Nat.zero_lt_of_lt (hb a)
  have hk : i < ∏ a, L.memExt a := by rwa [← L.localLen_eq_memProd]
  refine ⟨finColOff_inj _ _ _ _ hb (finColDecode_lt _ _ positive i hk)
    (off.trans (finColOff_finColDecode _ _ positive i hk).symm), hb,
    (finColOff_eq_finColMajor _ _ _).symm.trans off, ?_, ?_⟩
  · simp [iterStep, rem, show L.localLen - i ≠ 0 by omega]
  · intro last
    have one : (stateAt L axisCoord i).remaining = 1 := by omega
    rw [← last, stateAt]
    simp [iterStep, one]

private theorem fin_list (d v : Fin N → ℕ) :
    finColOff N d v = colMajorOffset (List.ofFn d) (List.ofFn v) := by
  induction N with
  | zero => rfl
  | succ n ih => simp only [finColOff, List.ofFn_succ, colMajorOffset, ih]

variable (P : Pencil N M) (c : Fin M → ℕ) (hc : P.Valid c)

private def spatialSlot (g : Spatial P.toPencilDist c) : Fin (P.layout c).localLen :=
  ⟨(P.layout c).off g.val, (P.layout c).off_lt_localLen _ ((P.toPencilDist_owns_iff c _).mp g.property).2⟩

include hc in
private theorem spatial_bijective : Function.Bijective (spatialSlot P c) := by
  constructor
  · intro g h eq
    exact Subtype.ext ((P.layout c).off_injOn ((P.toPencilDist_owns_iff c _).mp g.property).2
      ((P.toPencilDist_owns_iff c _).mp h.property).2 (congrArg Fin.val eq))
  · intro i
    obtain ⟨g, box, eq⟩ := (P.layout c).off_exists
      ((P.layout c).ext_pos (Nat.zero_lt_of_lt i.isLt)) i.val i.isLt
    exact ⟨⟨g, (P.toPencilDist_owns_iff c g).mpr ⟨hc, box⟩⟩, Fin.ext eq⟩

noncomputable def spatialOrder (valid : P.Valid c) :=
  Equiv.ofBijective (spatialSlot P c) (spatial_bijective P c valid)

include hc in
theorem axisLengthMismatch (axes : Fin N → List α)
    (bad : validateAxisLengths P.globalShape axes = false) :
    LocalGridContract (spatialOrder P c hc) (fun a => (axes a).length)
      (fun a j => (axes a)[j]?) none := by
  have mismatch : (fun a => (axes a).length) ≠ P.toPencilDist.globalShape := by
    intro same
    exact (of_decide_eq_false bad) (fun a => congrFun same a)
  exact ⟨⟨fun _ => mismatch, fun _ => rfl⟩, by simp⟩

include hc in
theorem localGridIter_refines_spec (axes : Fin N → List α)
    (ok : validateAxisLengths P.globalShape axes = true) :
    let layout := P.layout c
    let values := fun a j => (axes a)[j]?
    let entries := fun i : Fin layout.localLen =>
      fun a => values a (layout.lo a + (stateAt layout values i.val).memIdx (layout.perm.symm a))
    PublicSpatialLayoutContract P.perm (spatialOrder P c hc) ∧
      LocalGridContract (spatialOrder P c hc) (fun a => (axes a).length) values (some entries) := by
  intro layout values entries
  have inBox (g : Spatial P.toPencilDist c) : layout.inBox g.val :=
    ((P.toPencilDist_owns_iff c _).mp g.property).2
  constructor
  · refine ⟨layout.lo, layout.ext, ?_, ?_, colMajorOffset (List.ofFn layout.memExt),
      colMajorOffset_public _, ?_⟩
    · intro t
      refine ⟨P.box_lo_dec c t, ?_⟩
      change (P.box c).hi (P.dec t) - (P.box c).lo (P.dec t) = _
      rw [P.box_hi_dec, P.box_lo_dec]; rfl
    · intro a undecomp
      refine ⟨P.box_lo_of_notMem c a undecomp, ?_⟩
      change (P.box c).hi a - (P.box c).lo a = _
      rw [P.box_hi_of_notMem c a undecomp, P.box_lo_of_notMem c a undecomp, Nat.sub_zero]; rfl
    · intro g
      change ValidExtra (List.ofFn layout.memExt) (List.ofFn (layout.memIdx g.val)) ∧
        layout.off g.val = colMajorOffset _ _
      constructor
      · apply List.forall₂_iff_get.mpr
        refine ⟨by simp, ?_⟩
        intro i hi hd
        have iN : i < N := by simpa using hi
        have b := inBox g (layout.perm ⟨i, iN⟩)
        simp only [List.get_ofFn]
        change layout.memIdx g.val ⟨i, iN⟩ < layout.memExt ⟨i, iN⟩
        simp only [Transpose.LayoutAndLocal.Layout.memIdx, Transpose.LayoutAndLocal.Layout.memExt, Transpose.LayoutAndLocal.Layout.ext]; omega
      · rw [layout.off_eq_finColMajor_mem, ← finColOff_eq_finColMajor, fin_list]; rfl
  · have lengths : (fun a => (axes a).length) = P.globalShape := funext (of_decide_eq_true ok)
    refine ⟨iff_of_false (by simp) (fun h => h lengths), ?_⟩
    intro returned eq i a; cases eq
    let g := (spatialOrder P c hc).symm i
    have off : layout.off g.val = i.val := congrArg Fin.val ((spatialOrder P c hc).apply_symm_apply i)
    have counter := (iterStep_spec layout values i.val i.isLt).1
    rw [← off, layout.off_eq_finColMajor_mem, ← finColOff_eq_finColMajor] at counter
    have bounds : ∀ j, layout.memIdx g.val j < layout.memExt j := by
      intro j; have b := inBox g (layout.perm j)
      simp only [Transpose.LayoutAndLocal.Layout.memIdx, Transpose.LayoutAndLocal.Layout.memExt, Transpose.LayoutAndLocal.Layout.ext]; omega
    have idx := finColDecode_finColOff N layout.memExt (layout.memIdx g.val) bounds
    change values a _ = values a (g.val a)
    apply congrArg (values a)
    rw [← off, layout.off_eq_finColMajor_mem, ← finColOff_eq_finColMajor, counter]
    unfold memIdxAt
    rw [idx, Transpose.LayoutAndLocal.Layout.memIdx, Equiv.apply_symm_apply, Nat.add_sub_of_le (inBox g a).1]

/-- Cycle `0 ↦ 1 ↦ 2 ↦ 0`; axis zero has duplicate coordinate values. -/
theorem grid_cycle :
    let cycle := (Equiv.swap (0 : Fin 3) 1).trans (Equiv.swap 0 2)
    let layout : Transpose.LayoutAndLocal.Layout 3 := ⟨fun _ => 0, fun _ => 2, cycle⟩
    let values := fun (a : Fin 3) (j : ℕ) => if a = 0 then 9 else j
    cycle.symm ≠ cycle ∧ values 0 0 = values 0 1 ∧
    ∃ item next, iterStep layout values (stateAt layout values 1) = some (item, next) ∧
      item 0 = 9 ∧ item 1 = 1 ∧ item 2 = 0 := by
  intro cycle layout values
  refine ⟨fun h => absurd (congrArg (fun e => e 0) h) (by decide), rfl, ?_⟩
  exact ⟨_, _, rfl, rfl, rfl, rfl⟩

end Grid

/-! ## ManyPencilArray construction and write guards -/

inductive RegistryError where
  | incompatible | invalidActive | size | wrongLength
  deriving DecidableEq

/-- Unlike the validated `ManyRegistry`, constructor input may be empty or contain incompatible
pencils. The bounds and local lengths come from pencils. -/
structure RegistryInput (N M k : ℕ) where
  layouts : Fin k → Layout N M
  localLen : Fin k → ℕ
  extra : List ℕ

noncomputable def validateRegistryRust (r : RegistryInput N M k) (active cap len : ℕ) :
    Except RegistryError ℕ := by
  classical
  let shared := ∀ i j, (r.layouts i).topoId = (r.layouts j).topoId ∧
    (r.layouts i).dist.globalShape = (r.layouts j).dist.globalShape
  let distinct := Function.Injective fun i => ((r.layouts i).dist.decomp, (r.layouts i).perm)
  let required := Finset.univ.sup r.localLen * r.extra.prod
  exact if k = 0 then .error .incompatible
    else if k ≤ active then .error .invalidActive
    else if ¬ shared then .error .incompatible
    else if ¬ distinct then .error .incompatible
    else if cap < required then .error .size
    else if len ≠ required then .error .wrongLength
    else .ok required

theorem validateRegistryRust_exact_len (r : RegistryInput N M k) (active cap len required : ℕ)
    (ok : validateRegistryRust r active cap len = .ok required) :
    active < k ∧ required ≤ cap ∧ len = required ∧
    len = Finset.univ.sup (fun i => r.localLen i * r.extra.prod) ∧
    ∀ i, r.localLen i * r.extra.prod ≤ len := by
  unfold validateRegistryRust at ok
  dsimp only at ok
  split_ifs at ok
  rename_i hk ha _ _ fits exactLen
  cases ok
  have hlen := not_not.mp exactLen
  have bound : ∀ i, r.localLen i * r.extra.prod ≤ len := fun i => by
    rw [hlen]; exact Nat.mul_le_mul_right _ (Finset.le_sup (f := r.localLen) (Finset.mem_univ i))
  refine ⟨by omega, le_of_not_gt fits, hlen, le_antisymm ?_ (Finset.sup_le fun i _ => bound i), bound⟩
  obtain ⟨i, hi, h⟩ := Finset.univ.exists_mem_eq_sup ⟨⟨active, by omega⟩, Finset.mem_univ _⟩ r.localLen
  rw [hlen, h]; exact Finset.le_sup (f := fun i => r.localLen i * r.extra.prod) hi

noncomputable def fromVecPreserving (r : RegistryInput N M k) (active cap : ℕ) (xs : List α) :=
  (validateRegistryRust r active cap xs.length, xs)

theorem fromVecPreserving_error (r : RegistryInput N M k) (active cap : ℕ) (xs : List α)
    {e} (error : validateRegistryRust r active cap xs.length = .error e) :
    fromVecPreserving r active cap xs = (.error e, xs) := by simp [fromVecPreserving, error]

inductive RustLayoutState (k : ℕ) where
  | valid (active : Fin k)
  | poisoned

structure RustManyState (k storageLen : ℕ) (α : Type) where
  raw : RustLayoutState k
  activeGuard : Option (Fin k × (Fin storageLen → α))
  buf : Fin storageLen → α

section Guards
open PencilSpec.Spec.Protocol
variable (R : ManyRegistry N M k)

abbrev Concrete (α : Type) := RustManyState k R.storageLen α

def projectRaw : RustLayoutState k → ManyState k
  | .valid i => .valid i
  | .poisoned => .poisoned

def absManyState (s : Concrete R α) : Many R α :=
  match s.activeGuard with
  | some (target, snapshot) => (.writing target, snapshot)
  | none => (projectRaw s.raw, s.buf)

def Tail (i : Fin k) (before after : Buffer R α) : Prop :=
  ∀ j, R.activeLen i ≤ j.val → after j = before j

def takeActive (i : Fin k) (b : Buffer R α) (j : Fin (R.activeLen i)) :=
  b (j.castLE (R.activeLen_le i))

private theorem written_of_tail {i : Fin k} {b b' : Buffer R α} (h : Tail R i b b') :
    Written R i (takeActive R i b') b b' := by
  intro j; split
  · rfl
  · exact h j (by omega)

/-- A failed FFT stage can still publish its layout. This is a distinct event, not a way to
satisfy a caller's request for a specific set of values. -/
inductive GuardLabel (α : Type) where
  | internal
  | call (event : ManyOp R α × ManyOutcome)
  | activateOnStageError (target : Fin k)

def projectLabel (after : Concrete R α) : GuardLabel R α → Option (ManyOp R α × ManyOutcome)
  | .internal => none
  | .call event => some event
  | .activateOnStageError i => some (.write .overwriteWith i (takeActive R i after.buf), .ok)

/-- `internal` labels a guard-internal storage write. -/
inductive RustManyStep : GuardLabel R α → Concrete R α → Concrete R α → Prop where
  | activeViewMut {i b b'} (h : Tail R i b b') :
      RustManyStep (.call (.write .activeViewMut i (takeActive R i b'), .ok))
        ⟨.valid i, none, b⟩ ⟨.valid i, none, b'⟩
  | findLayoutFail {raw b} : RustManyStep (.call (.findLayoutFail, .preflightError))
      ⟨raw, none, b⟩ ⟨raw, none, b⟩
  | overwrite {raw i b b' values} (complete : takeActive R i b' = values)
      (h : Tail R i b b') : RustManyStep (.call (.write .overwriteWith i values, .ok))
        ⟨raw, none, b⟩ ⟨.valid i, none, b'⟩
  | activate {raw i b b'} (h : Tail R i b b') : RustManyStep (.activateOnStageError i)
        ⟨raw, none, b⟩ ⟨.valid i, none, b'⟩
  | writerFailure {raw i b b'} (h : Tail R i b b') :
      RustManyStep (.call (.overwriteWithErrOrUnwind i, .errorOrUnwind))
        ⟨raw, none, b⟩ ⟨.poisoned, none, b'⟩
  | beginWrite {a i b} : RustManyStep (.call (.beginInPlaceWrite i, .ok))
      ⟨.valid a, none, b⟩ ⟨.poisoned, some (i, b), b⟩
  | storageMut {i snapshot b b'} (within : Tail R i b b') :
      RustManyStep .internal ⟨.poisoned, some (i, snapshot), b⟩ ⟨.poisoned, some (i, snapshot), b'⟩
  | guardCommit {i snapshot b} (idx : ℕ) (valid : idx < k) (target : (⟨idx, valid⟩ : Fin k) = i) :
      RustManyStep (.call (.write .commitInPlaceWrite i (takeActive R i b), .ok))
        ⟨.poisoned, some (i, snapshot), b⟩ ⟨.valid ⟨idx, valid⟩, none, b⟩
  | invalidCommit {i snapshot b} (idx : ℕ) (invalid : k ≤ idx) :
      RustManyStep (.call (.abortOrUnwindInPlaceWrite, .errorOrUnwind))
        ⟨.poisoned, some (i, snapshot), b⟩ ⟨.poisoned, none, b⟩
  | guardDrop {i snapshot b} : RustManyStep (.call (.abortOrUnwindInPlaceWrite, .errorOrUnwind))
      ⟨.poisoned, some (i, snapshot), b⟩ ⟨.poisoned, none, b⟩

def rustMany : System (Concrete R α) where
  init s := ∃ a b, s = ⟨.valid a, none, b⟩
  next s t := ∃ label, RustManyStep R label s t

def GuardInvariant (s : Concrete R α) : Prop :=
  ∀ i snapshot, s.activeGuard = some (i, snapshot) → s.raw = .poisoned ∧ Tail R i snapshot s.buf

theorem rustMany_invariant {s : Concrete R α} (h : (rustMany R).Reachable s) : GuardInvariant R s := by
  refine (rustMany R).invariant (I := GuardInvariant R) ?_ ?_ h
  · rintro _ ⟨_, _, rfl⟩; simp [GuardInvariant]
  · rintro a b inv ⟨_, step⟩
    cases step <;> simp [GuardInvariant]
    · exact fun _ _ => rfl
    · rename_i within
      intro j hj
      exact (within j hj).trans ((inv _ _ rfl).2 j hj)

theorem rustMany_labelled {s t : Concrete R α} {label}
    (reach : (rustMany R).Reachable s) (step : RustManyStep R label s t) :
    match projectLabel R t label with
    | none => absManyState R s = absManyState R t
    | some (op, out) => ManyStep R op out (absManyState R s) (absManyState R t) := by
  have inv := rustMany_invariant R reach
  cases step with
  | activeViewMut h => exact ManyStep.write rfl (written_of_tail R h)
  | findLayoutFail => exact ManyStep.findLayoutFail (by cases ‹RustLayoutState k› <;> trivial)
  | overwrite complete h =>
    cases complete
    exact ManyStep.write (by cases ‹RustLayoutState k› <;> trivial) (written_of_tail R h)
  | activate h => exact ManyStep.write (by cases ‹RustLayoutState k› <;> trivial) (written_of_tail R h)
  | writerFailure h => exact ManyStep.failedOverwrite (by cases ‹RustLayoutState k› <;> trivial) h
  | beginWrite => exact ManyStep.beginWrite
  | storageMut => rfl
  | guardCommit _ _ target =>
    cases target
    exact ManyStep.write rfl (written_of_tail R (inv _ _ rfl).2)
  | invalidCommit | guardDrop => exact ManyStep.abort

theorem rustMany_refines_spec : (rustMany R (α := α)).Refines (manySystem R) (absManyState R) where
  initial := by rintro _ ⟨a, _, rfl⟩; exact ⟨a, rfl⟩
  simulate := by
    rintro s t reach ⟨label, step⟩
    have h := rustMany_labelled R reach step
    cases eq : projectLabel R t label with
    | none => rw [eq] at h; exact Or.inr h
    | some ev => rw [eq] at h; exact Or.inl ⟨ev.1, ev.2, h⟩

theorem unrestricted_storage_breaks_tail {i : Fin k} (j : Fin R.storageLen)
    (tail : R.activeLen i ≤ j.val) :
    let before := fun _ : Fin R.storageLen => 0
    let after := Function.update before j 1
    ¬ ManyStep R (.write .commitInPlaceWrite i (takeActive R i after)) .ok
      (.writing i, before) (.valid i, after) := fun h => by
  simpa using many_write_preserves_tail R h j tail

theorem guard_witness (i : Fin k) (b : Buffer R α) :
    let start : Concrete R α := ⟨.valid i, none, b⟩
    let guard : Concrete R α := ⟨.poisoned, some (i, b), b⟩
    let failed : Concrete R α := ⟨.poisoned, none, b⟩
    (rustMany R).init start ∧ (rustMany R).next start guard ∧
      RustManyStep R (.call (.abortOrUnwindInPlaceWrite, .errorOrUnwind)) guard failed ∧
      (rustMany R).next failed start :=
  ⟨⟨i, b, rfl⟩, ⟨_, .beginWrite⟩, .invalidCommit k le_rfl, ⟨_, .overwrite rfl fun _ _ => rfl⟩⟩

theorem complete_overwrite {raw : RustLayoutState k} {i : Fin k} {before after : Buffer R α}
    {values : Fin (R.activeLen i) → α}
    (step : RustManyStep R (.call (.write .overwriteWith i values, .ok))
      ⟨raw, none, before⟩ ⟨.valid i, none, after⟩) : takeActive R i after = values := by
  cases step with | overwrite complete _ => exact complete

/-- Splitting the singleton axis leaves rank zero empty. Splitting the other axis instead gives it
one element and hence a real inactive tail. -/
private def samplePencil (axis : Fin 2) : TransposeDistributed.Pencil 2 1 where
  globalShape a := a.val + 1
  parts _ := 2
  parts_pos _ := by decide
  dec _ := axis
  dec_inj := fun _ _ _ => Subsingleton.elim _ _
  perm := Equiv.refl _

noncomputable def tailRegistry : ManyRegistry 2 1 2 where
  nonempty := by decide
  layouts i := ⟨0, (samplePencil i).toPencilDist, Equiv.refl _⟩
  shared _ _ := ⟨rfl, rfl, rfl⟩
  distinct := by intro i j eq; exact congrFun (congrArg Prod.fst eq) 0
  coord _ := 0
  valid _ _ := Nat.zero_lt_succ 1
  localLen i := ((samplePencil i).layout (fun _ => 0)).localLen
  spatial i := spatialOrder (samplePencil i) _ (fun _ => Nat.zero_lt_succ 1)
  extraShape := []
  capacity := 1
  fits := Finset.sup_le fun i _ => by
    rcases show i = 0 ∨ i = 1 by omega with rfl | rfl <;>
      (simp only [Transpose.LayoutAndLocal.Layout.localLen, Fin.prod_univ_two, List.prod_nil, mul_one]; decide)

private theorem tailRegistry_activeLen :
    tailRegistry.activeLen 0 = 0 ∧ tailRegistry.activeLen 1 = 1 := by
  constructor <;>
    (simp only [ManyRegistry.activeLen, tailRegistry, Transpose.LayoutAndLocal.Layout.localLen,
      Fin.prod_univ_two, List.prod_nil, mul_one]; decide)

theorem stage_error_not_complete :
    let b := fun _ : Fin tailRegistry.storageLen => 0
    let s : Concrete tailRegistry ℕ := ⟨.valid 0, none, b⟩
    let t : Concrete tailRegistry ℕ := ⟨.valid 1, none, b⟩
    RustManyStep tailRegistry (.activateOnStageError 1) s t ∧
    ¬ RustManyStep tailRegistry (.call (.write .overwriteWith 1 (fun _ => 1), .ok)) s t :=
  ⟨.activate fun _ _ => rfl, fun step =>
    Nat.zero_ne_one (congrFun (complete_overwrite tailRegistry step)
      ⟨0, by rw [tailRegistry_activeLen.2]; decide⟩)⟩

theorem reachable_bad_tail :
    ∃ j : Fin tailRegistry.storageLen,
      let before := fun _ : Fin tailRegistry.storageLen => 0
      let after := Function.update before j 1
      (rustMany tailRegistry).Reachable ⟨.poisoned, some (0, before), before⟩ ∧
      ¬ RustManyStep tailRegistry .internal ⟨.poisoned, some (0, before), before⟩
        ⟨.poisoned, some (0, before), after⟩ ∧
      ¬ ManyStep tailRegistry (.write .commitInPlaceWrite 0 (takeActive tailRegistry 0 after)) .ok
        (.writing 0, before) (.valid 0, after) := by
  obtain ⟨h0, h1⟩ := tailRegistry_activeLen
  let j : Fin tailRegistry.storageLen :=
    ⟨0, by have := tailRegistry.activeLen_le 1; rw [h1] at this; exact this⟩
  have hj : tailRegistry.activeLen 0 ≤ j.val := by rw [h0]
  obtain ⟨start, step, _⟩ := guard_witness tailRegistry 0 (fun _ => 0)
  exact ⟨j, (rustMany tailRegistry).advance ((rustMany tailRegistry).initial start) step,
    fun | .storageMut within => by simpa using within j hj,
    unrestricted_storage_breaks_tail _ j hj⟩

end Guards

end PencilSpec.Algorithm.Array.ArrayOps.GridAndGuards
