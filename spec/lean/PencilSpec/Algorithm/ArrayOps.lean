import PencilSpec.Spec.ArrayOps
import PencilSpec.Spec.Protocol
import PencilSpec.Spec.Transpose
import PencilSpec.Spec.Collectives
import PencilSpec.Spec.Distribution
import PencilSpec.Algorithm.ArrayLayout
import PencilSpec.Algorithm.RegionWalk
import PencilSpec.Algorithm.Transpose
import PencilSpec.Algorithm.TransposeDistributed
import PencilSpec.Algorithm.Preflight

/-! Refinement of local array operations. All products below assume the
corresponding checked Rust arithmetic and allocations have succeeded. -/
namespace PencilSpec.Algorithm.ArrayOps

open PencilSpec.Spec.ArrayOps PencilSpec.Spec.Distribution ArrayLayout

variable {α β : Type} {N M k : ℕ}

/-! ## Pointwise planning and mixed-radix addressing -/

def extraStrides (dims : List ℕ) := (dims.scanl (· * ·) 1).dropLast

@[simp] theorem extraStrides_length (dims : List ℕ) : (extraStrides dims).length = dims.length := by
  simp [extraStrides]

theorem extraStrides_get (dims : List ℕ) (i : ℕ) (hi : i < dims.length) :
    (extraStrides dims)[i]'(by simpa using hi) = (dims.take i).prod := by
  simp only [extraStrides, List.getElem_dropLast, List.getElem_scanl, List.prod_eq_foldl]

private theorem strides_cons (d : ℕ) (ds : List ℕ) :
    extraStrides (d :: ds) = 1 :: (extraStrides ds).map (d * ·) := by
  apply List.ext_getElem
  · simp
  intro i h h'
  have hi : i < (d :: ds).length := by simpa using h
  rw [extraStrides_get _ _ hi]
  cases i with
  | zero => rfl
  | succ i =>
    have ht : i < ds.length := Nat.lt_of_succ_lt_succ hi
    rw [List.getElem_cons_succ, List.getElem_map, extraStrides_get _ _ ht, List.take_succ_cons,
      List.prod_cons]

private theorem decode_length (dims : List ℕ) (n : ℕ) :
    (colMajorDecode dims n).length = dims.length := by
  induction dims generalizing n <;> simp_all [colMajorDecode]

theorem decode_digit (dims : List ℕ) (n a : ℕ) (ha : a < dims.length) :
    (n / (extraStrides dims)[a]'(by simpa using ha)) % dims[a] =
      (colMajorDecode dims n)[a]'(by simpa [decode_length] using ha) := by
  induction dims generalizing n a with
  | nil => cases ha
  | cons d ds ih =>
    simp only [strides_cons, colMajorDecode]
    cases a with
    | zero => simp
    | succ a =>
      rw [List.getElem_cons_succ, List.getElem_map, ← Nat.div_div_eq_div_mul]
      exact ih _ _ (Nat.lt_of_succ_lt_succ ha)

/-- Rust's `broadcast_linear` loop, with lengths checked before any indexing. -/
def broadcastLinearRust (out : ℕ) (outputDims dims inStrides outStrides : List ℕ)
    (hd : dims.length = outputDims.length) (hi : inStrides.length = dims.length)
    (ho : outStrides.length = outputDims.length) : ℕ :=
  ∑ a : Fin outputDims.length,
    (if dims[a.val]'(by rw [hd]; exact a.isLt) = 1 then 0
     else (out / outStrides[a.val]'(by rw [ho]; exact a.isLt)) % outputDims[a.val]) *
      inStrides[a.val]'(by rw [hi, hd]; exact a.isLt)

private theorem stride_sum (dims coords : List ℕ) (h : coords.length = dims.length) :
    (∑ a : Fin dims.length, coords[a.val]'(by rw [h]; exact a.isLt) *
      (extraStrides dims)[a.val]'(by simp)) = colMajorOffset dims coords := by
  induction dims generalizing coords with
  | nil => cases coords <;> simp_all [colMajorOffset]
  | cons d ds ih =>
    cases coords with
    | nil => simp at h
    | cons i is =>
      have ht := Nat.succ.inj h
      simp only [List.length_cons, Fin.sum_univ_succ, colMajorOffset, strides_cons,
        Fin.val_zero, List.getElem_cons_zero, mul_one, Fin.val_succ,
        List.getElem_cons_succ, List.getElem_map]
      rw [← ih is ht, Finset.mul_sum]
      congr 1
      apply Finset.sum_congr rfl
      intro a _; ac_rfl

abbrev broadcastCoord := broadcastIndex

def broadcastSlot (input output : List ℕ) (h : input.length = output.length) (n : ℕ) : ℕ :=
  broadcastLinearRust n output input (extraStrides input) (extraStrides output)
    h (extraStrides_length _) (extraStrides_length _)

theorem broadcastLinearRust_eq_colMajorOffset {input output : List ℕ}
    (h : BroadcastCompatible input output) {n : ℕ} (hn : n < output.prod) :
    broadcastSlot input output h.length_eq n =
      colMajorOffset input (broadcastCoord input (colMajorDecode output n)) ∧
    broadcastSlot input output h.length_eq n < input.prod := by
  have bounds := broadcastIndex_valid h (colMajorDecode_inBounds output n hn)
  suffices eq : broadcastSlot input output h.length_eq n =
      colMajorOffset input (broadcastCoord input (colMajorDecode output n)) from
    ⟨eq, eq.symm ▸ colMajorOffset_lt_prod _ _ bounds⟩
  rw [← stride_sum _ _ bounds.length_eq, broadcastSlot, broadcastLinearRust]
  apply Fintype.sum_equiv (finCongr h.length_eq.symm)
  intro a
  simp only [broadcastIndex, List.getElem_zipWith, finCongr_apply,
    Fin.val_cast, decode_digit output n a.val a.isLt]

def validateExtents (index : Option ℕ) (input output : List ℕ) : Option PointwiseError :=
  if input.length ≠ output.length then some (.rank index output.length input.length)
  else (input.zip output).zipIdx.findSome? fun ((i, o), axis) =>
    if i = o ∨ i = 1 then none else some (.extent index axis i o)

theorem validateExtents_ok (idx input output) :
    validateExtents idx input output = none ↔ BroadcastCompatible input output := by
  rw [validateExtents, BroadcastCompatible, List.forall₂_iff_get]
  split
  · simp_all
  · rename_i length
    have he := not_not.mp length
    rw [List.findSome?_eq_none_iff, List.forall_mem_zipIdx]
    simp only [he, true_and, List.getElem_zip, List.get_eq_getElem, ite_eq_left_iff,
      reduceCtorEq, imp_false, not_not]
    constructor
    · intro h i hi ho; exact h i (by simp [he, ho])
    · intro h i hi
      rw [List.length_zip, lt_min_iff] at hi
      exact h i hi.2 hi.2

noncomputable def validateTwoInputs (inputs : Fin 2 → Operand N M) (output : Operand N M) :
    Option PointwiseError := by
  classical
  exact if SameLayout (inputs 0).layout output.layout ∧ SameLayout (inputs 1).layout output.layout then
    (validateExtents none (inputs 0).extra output.extra).or
      (validateExtents none (inputs 1).extra output.extra)
  else some (.layout none)

noncomputable def validateIndexed (base : ℕ) (inputs : Fin k → Operand N M)
    (output : Operand N M) : Option PointwiseError := by
  classical
  exact if k = 0 then some .emptyInputs else
    (List.finRange k).findSome? fun i =>
      let index := some (base + i.val)
      if SameLayout (inputs i).layout output.layout then
        validateExtents index (inputs i).extra output.extra
      else some (.layout index)

theorem validateTwoInputs_refines_spec (inputs : Fin 2 → Operand N M) (output) :
    validateTwoInputs inputs output = validationError .layoutsFirst inputs output := by
  classical
  by_cases h : SameLayout (inputs 0).layout output.layout <;>
    by_cases g : SameLayout (inputs 1).layout output.layout <;>
    simp [validateTwoInputs, validationError, List.finRange_succ, List.findSome?, h, g]
  split <;> rename_i e <;>
    change validateExtents none (inputs 0).extra output.extra = _ at e <;> rw [e]
  · rfl
  · split <;> rename_i f <;>
      change validateExtents none (inputs 1).extra output.extra = _ at f <;> rw [f] <;> rfl

/-- In place, Rust passes the destination as its own left input. The public
contract counts only the RHS, which alone can broadcast. -/
theorem validateTwoInPlace_refines_spec (left right : Operand N M) :
    validateTwoInputs (fun i => if i = 0 then left else right) left =
      validationError .layoutsFirst (fun _ : Fin 1 => right) left := by
  have self : SameLayout left.layout left.layout := ⟨rfl, rfl, rfl, rfl, rfl⟩
  have valid : validateExtents none left.extra left.extra = none := by
    rw [validateExtents_ok, BroadcastCompatible, List.forall₂_iff_get]
    exact ⟨rfl, fun _ _ _ => .inl rfl⟩
  classical
  by_cases h : SameLayout right.layout left.layout <;>
    simp [validateTwoInputs, validationError, self, valid, List.finRange_succ, h]
  rfl

theorem validateIndexed_refines_spec (base : ℕ) (inputs : Fin k → Operand N M) (output) :
    validateIndexed base inputs output = validationError (.perInput base) inputs output := by
  classical
  unfold validateIndexed validationError
  dsimp only
  split
  · rfl
  · congr 1
    funext i
    split <;> rfl

theorem validateIndexed_ok (base : ℕ) (inputs : Fin k → Operand N M) (output) :
    validateIndexed base inputs output = none ↔ 0 < k ∧ ∀ i,
      SameLayout (inputs i).layout output.layout ∧ BroadcastCompatible (inputs i).extra output.extra := by
  unfold validateIndexed
  split
  · simp_all
  · rename_i hk
    rw [List.findSome?_eq_none_iff, and_iff_right (Nat.pos_of_ne_zero hk)]
    simp only [List.mem_finRange, forall_true_left]
    apply forall_congr'
    intro i; split <;> simp_all [validateExtents_ok]

structure LoopPlan where
  outputStrides : List ℕ
  inputStrides : List ℕ
  spatialReturn : Bool
  extraCount : ℕ

/-- Stride construction precedes the spatial early return. A zero extra
extent skips stride construction, even on a nonempty spatial rank. -/
def prepareLoop (spatial : ℕ) (input output : List ℕ) : LoopPlan :=
  let strides := fun dims => if output.prod = 0 then [] else extraStrides dims
  ⟨strides output, strides input, spatial == 0, output.prod⟩

theorem empty_extra (spatial : ℕ) (input output : List ℕ) (hz : 0 ∈ output) :
    prepareLoop spatial input output = ⟨[], [], spatial == 0, 0⟩ ∧
    ∀ e, ¬ ValidExtra output e := by
  refine ⟨by simp [prepareLoop, List.prod_eq_zero hz], ?_⟩
  intro e h
  have hlt := colMajorOffset_lt_prod output e h
  rw [List.prod_eq_zero hz] at hlt; omega

theorem prepare_before_spatial_return (input output : List ℕ) (h : output.prod ≠ 0) :
    prepareLoop 0 input output = ⟨extraStrides output, extraStrides input, true, output.prod⟩ := by
  simp [prepareLoop, h]

theorem prepared_address (spatial : ℕ) {input output : List ℕ}
    (h : BroadcastCompatible input output) (n : ℕ) (hn : n < output.prod) :
    let plan := prepareLoop spatial input output
    ∃ (hi : plan.inputStrides.length = input.length)
      (ho : plan.outputStrides.length = output.length),
      broadcastLinearRust n output input plan.inputStrides plan.outputStrides h.length_eq hi ho =
        colMajorOffset input (broadcastCoord input (colMajorDecode output n)) := by
  simp only [prepareLoop, Nat.ne_of_gt (Nat.zero_lt_of_lt hn), ↓reduceIte]
  exact ⟨extraStrides_length _, extraStrides_length _,
    (broadcastLinearRust_eq_colMajorOffset h hn).1⟩

section Execution
variable (inputs : Fin k → Operand N M) (output : Operand N M) (spatial : ℕ)
    (src : Fin k → ℕ → α) (dst : ℕ → β)

/-- Physical value at loop indices `(n, j)`. The invalid-rank branch is never
used after a successful plan. `dst` is the buffer before the first callback. -/
def readRhs (n j : ℕ) (i : Fin k) : α :=
  let dims := (inputs i).extra
  if h : dims.length = output.extra.length then
    src i (broadcastSlot dims output.extra h n * spatial + j)
  else src i 0

noncomputable def execPointwiseMany (inPlace : Bool) (f : Option β → (Fin k → α) → β) :
    Option PointwiseError × (ℕ → β) :=
  let error := validateIndexed 0 inputs output
  (error, if error.isSome || spatial == 0 || output.extra.prod == 0 then dst else fun slot =>
    if slot < output.extra.prod * spatial then
      f (if inPlace then some (dst slot) else none)
        (readRhs inputs output spatial src (slot / spatial) (slot % spatial))
    else dst slot)

noncomputable def execPointwiseManyOut (f : (Fin k → α) → β) :=
  execPointwiseMany inputs output spatial src dst false (fun _ => f)

noncomputable def execPointwiseManyInPlace (dst : ℕ → α) (f : α → (Fin k → α) → α) :=
  execPointwiseMany inputs output spatial src dst true (fun left => f (left.getD (dst 0)))

def observe (offset : (Fin N → ℕ) → ℕ) (dims : List ℕ) (buf : ℕ → α) g e :=
  buf (colMajorOffset dims e * spatial + offset g)

theorem execPointwiseMany_refines_spec (inPlace : Bool) (f : Option β → (Fin k → α) → β)
    (c : Fin M → ℕ) (offset : (Fin N → ℕ) → ℕ)
    (bounded : ∀ g, output.layout.dist.Owns c g → offset g < spatial) :
    let run := execPointwiseMany inputs output spatial src dst inPlace f
    PointwiseContract (A := fun _ => α) .many (.perInput 0) inputs output
      (if inPlace then some output else none) c
      (fun i => observe spatial offset (inputs i).extra (src i)) f
      (observe spatial offset output.extra dst) (observe spatial offset output.extra run.2) run.1 := by
  intro run
  refine ⟨.many, ?_, validateIndexed_refines_spec 0 _ _, ?_⟩
  · intro left he
    split at he
    · cases he; exact ⟨⟨rfl, rfl, rfl, rfl, rfl⟩, rfl⟩
    · contradiction
  · dsimp only [run, execPointwiseMany]
    cases err : validateIndexed 0 inputs output with
    | some e => simp
    | none =>
      obtain ⟨positive, good⟩ := (validateIndexed_ok _ _ _).mp err
      refine ⟨positive, good, ?_⟩
      intro g hg e he
      have hj := bounded g hg
      have hn := colMajorOffset_lt_prod _ _ he
      have size : 0 < spatial := Nat.zero_lt_of_lt hj
      have count : 0 < output.extra.prod := Nat.zero_lt_of_lt hn
      have slot : colMajorOffset output.extra e * spatial + offset g < output.extra.prod * spatial := by
        have := Nat.mul_le_mul_right spatial hn
        rw [Nat.succ_mul] at this; omega
      simp only [observe, Option.isSome_none, beq_iff_eq, Bool.or_eq_true, Bool.false_eq_true,
        Nat.ne_of_gt size, Nat.ne_of_gt count, or_self, ↓reduceIte, slot]
      congr 1
      · cases inPlace <;> rfl
      · funext i
        have compat := (good i).2
        have eq := (broadcastLinearRust_eq_colMajorOffset compat hn).1
        rw [colMajorDecode_offset _ _ he] at eq
        rw [Nat.add_comm (_ * spatial), Nat.add_mul_div_right _ _ size, Nat.div_eq_of_lt hj,
          Nat.zero_add, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hj]
        simp only [readRhs, compat.length_eq, ↓reduceDIte, eq, broadcastCoord]

theorem empty_no_writes (inPlace : Bool) (f : Option β → (Fin k → α) → β)
    (empty : spatial = 0 ∨ 0 ∈ output.extra) :
    (execPointwiseMany inputs output spatial src dst inPlace f).2 = dst := by
  rcases empty with h | h
  · simp [execPointwiseMany, h]
  · simp [execPointwiseMany, List.prod_eq_zero h]

theorem empty_inputs (inputs : Fin 0 → Operand N M) (src : Fin 0 → ℕ → α) (dst : ℕ → α)
    (f : (Fin 0 → α) → α) (g : α → (Fin 0 → α) → α) :
    execPointwiseManyOut inputs output spatial src dst f = (some .emptyInputs, dst) ∧
    execPointwiseManyInPlace inputs output spatial src dst g = (some .emptyInputs, dst) := by
  simp [execPointwiseManyOut, execPointwiseManyInPlace, execPointwiseMany, validateIndexed]

end Execution

/-! ## Local grid iteration in physical memory order -/

section Grid
open Transpose TransposeDistributed RegionWalk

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

def iterStep (L : Transpose.Layout N) (axisCoord : Fin N → ℕ → α) (s : LocalGridIterState N) :
    Option ((Fin N → α) × LocalGridIterState N) :=
  if s.remaining = 0 then none else
    let left := s.remaining - 1
    let idx := if left = 0 then s.memIdx else advanceMemoryIndices L.memExt s.memIdx
    some (fun a => axisCoord a (L.lo a + s.memIdx (L.perm.symm a)), ⟨idx, left⟩)

def stateAt (L : Transpose.Layout N) (axisCoord : Fin N → ℕ → α) : ℕ → LocalGridIterState N
  | 0 => ⟨fun _ => 0, L.localLen⟩
  | k + 1 =>
    let s := stateAt L axisCoord k
    match iterStep L axisCoord s with
    | none => s
    | some (_, next) => next

variable (L : Transpose.Layout N) (axisCoord : Fin N → ℕ → α)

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
        simp only [Transpose.Layout.memIdx, Transpose.Layout.memExt, Transpose.Layout.ext]; omega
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
      simp only [Transpose.Layout.memIdx, Transpose.Layout.memExt, Transpose.Layout.ext]; omega
    have idx := finColDecode_finColOff N layout.memExt (layout.memIdx g.val) bounds
    change values a _ = values a (g.val a)
    apply congrArg (values a)
    rw [← off, layout.off_eq_finColMajor_mem, ← finColOff_eq_finColMajor, counter]
    unfold memIdxAt
    rw [idx, Transpose.Layout.memIdx, Equiv.apply_symm_apply, Nat.add_sub_of_le (inBox g a).1]

/-- Cycle `0 ↦ 1 ↦ 2 ↦ 0`; axis zero has duplicate coordinate values. -/
theorem grid_cycle :
    let cycle := (Equiv.swap (0 : Fin 3) 1).trans (Equiv.swap 0 2)
    let layout : Transpose.Layout 3 := ⟨fun _ => 0, fun _ => 2, cycle⟩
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

/-- Unlike the validated `ManyRegistry`, constructor input may be empty or
contain incompatible pencils. The bounds and local lengths come from pencils. -/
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

/-- A failed FFT stage can still publish its layout. This is a distinct event,
not a way to satisfy a caller's request for a specific set of values. -/
inductive GuardLabel (α : Type) where
  | internal
  | call (event : ManyOp R α × ManyOutcome)
  | activateOnStageError (target : Fin k)

def projectLabel (after : Concrete R α) : GuardLabel R α → Option (ManyOp R α × ManyOutcome)
  | .internal => none
  | .call event => some event
  | .activateOnStageError i => some (.write .overwriteWith i (takeActive R i after.buf), .ok)

/-- `internal` labels a guard-internal storage write. The target is ghost data
chosen by the caller before borrowing the guard. The commit index is a raw
natural supplied at commit time. Only an in-range index must equal the target. -/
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
    | some event =>
      obtain ⟨op, out⟩ := event
      rw [eq] at h
      exact Or.inl ⟨op, out, h⟩

theorem unrestricted_storage_breaks_tail {i : Fin k} (j : Fin R.storageLen)
    (tail : R.activeLen i ≤ j.val) :
    let before := fun _ : Fin R.storageLen => 0
    let after := Function.update before j 1
    ¬ ManyStep R (.write .commitInPlaceWrite i (takeActive R i after)) .ok
      (.writing i, before) (.valid i, after) := by
  intro before after h
  have bad : after j = 0 := many_write_preserves_tail R h j tail
  simp [after] at bad

theorem guard_witness (i : Fin k) (b : Buffer R α) :
    let start : Concrete R α := ⟨.valid i, none, b⟩
    let guard : Concrete R α := ⟨.poisoned, some (i, b), b⟩
    let failed : Concrete R α := ⟨.poisoned, none, b⟩
    (rustMany R).init start ∧ (rustMany R).next start guard ∧
      RustManyStep R (.call (.abortOrUnwindInPlaceWrite, .errorOrUnwind)) guard failed ∧
      (rustMany R).next failed start := by
  exact ⟨⟨i, b, rfl⟩, ⟨_, .beginWrite⟩, .invalidCommit k le_rfl,
    ⟨_, .overwrite rfl (fun _ _ => rfl)⟩⟩

theorem complete_overwrite {raw : RustLayoutState k} {i : Fin k} {before after : Buffer R α}
    {values : Fin (R.activeLen i) → α}
    (step : RustManyStep R (.call (.write .overwriteWith i values, .ok))
      ⟨raw, none, before⟩ ⟨.valid i, none, after⟩) : takeActive R i after = values := by
  cases step with | overwrite complete _ => exact complete

/-- Splitting the singleton axis leaves rank zero empty. Splitting the other
axis instead gives it one element and hence a real inactive tail. -/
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
  fits := by
    apply Finset.sup_le
    intro i _
    simp only [Transpose.Layout.localLen, Fin.prod_univ_two, List.prod_nil, mul_one]
    rcases show i = 0 ∨ i = 1 by omega with rfl | rfl <;> decide

theorem stage_error_not_complete :
    let b := fun _ : Fin tailRegistry.storageLen => 0
    let s : Concrete tailRegistry ℕ := ⟨.valid 0, none, b⟩
    let t : Concrete tailRegistry ℕ := ⟨.valid 1, none, b⟩
    RustManyStep tailRegistry (.activateOnStageError 1) s t ∧
    ¬ RustManyStep tailRegistry (.call (.write .overwriteWith 1 (fun _ => 1), .ok)) s t := by
  intro b s t
  have positive : 0 < tailRegistry.activeLen 1 := by
    simp only [ManyRegistry.activeLen, tailRegistry, Transpose.Layout.localLen,
      Fin.prod_univ_two, List.prod_nil, mul_one]; decide
  refine ⟨.activate (fun _ _ => rfl), ?_⟩
  intro step
  exact Nat.zero_ne_one (congrFun (complete_overwrite tailRegistry step) ⟨0, positive⟩)

theorem reachable_bad_tail :
    ∃ j : Fin tailRegistry.storageLen,
      let before := fun _ : Fin tailRegistry.storageLen => 0
      let after := Function.update before j 1
      (rustMany tailRegistry).Reachable ⟨.poisoned, some (0, before), before⟩ ∧
      ¬ RustManyStep tailRegistry .internal ⟨.poisoned, some (0, before), before⟩
        ⟨.poisoned, some (0, before), after⟩ ∧
      ¬ ManyStep tailRegistry (.write .commitInPlaceWrite 0 (takeActive tailRegistry 0 after)) .ok
        (.writing 0, before) (.valid 0, after) := by
  have h0 : tailRegistry.activeLen 0 = 0 := by
    simp only [ManyRegistry.activeLen, tailRegistry, Transpose.Layout.localLen,
      Fin.prod_univ_two, List.prod_nil, mul_one]; decide
  have h1 : tailRegistry.activeLen 1 = 1 := by
    simp only [ManyRegistry.activeLen, tailRegistry, Transpose.Layout.localLen,
      Fin.prod_univ_two, List.prod_nil, mul_one]; decide
  have size := tailRegistry.activeLen_le 1
  rw [h1] at size
  let j : Fin tailRegistry.storageLen := ⟨0, size⟩
  have hj : tailRegistry.activeLen 0 ≤ j.val := by rw [h0]
  refine ⟨j, ?_, ?_, unrestricted_storage_breaks_tail _ j hj⟩
  · obtain ⟨start, step, _⟩ := guard_witness tailRegistry 0 (fun _ => 0)
    exact (rustMany tailRegistry).advance ((rustMany tailRegistry).initial start) step
  · intro step
    cases step with
    | storageMut within =>
      have bad := within j hj
      simp at bad

end Guards

/-! ## Scaled and streaming L2 reductions -/

open scoped NNReal
noncomputable section Norms

abbrev NonFiniteFlags := Fin 6 → Bool

def nanFlag (f : NonFiniteFlags) := f 0 || f 3
def infFlag (f : NonFiniteFlags) := f 1 || f 2 || f 4 || f 5

inductive NormMag where
  | finite (a : ℝ≥0) | posInf | nan
  deriving DecidableEq

structure NormScalar where
  flags : NonFiniteFlags
  mag : NormMag

/-- An infinite component dominates NaN in `hypot`, but the component flags
survive. Finite components may themselves produce an infinite magnitude. -/
def NormScalar.Valid (s : NormScalar) : Prop :=
  (infFlag s.flags = true → s.mag = .posInf) ∧
  (s.mag = .nan ↔ nanFlag s.flags = true ∧ infFlag s.flags = false)

def NormScalar.IsFinite (s : NormScalar) : Prop :=
  (∀ i, s.flags i = false) ∧ ∃ a, s.mag = .finite a

def NormMag.value : NormMag → ℝ≥0
  | .finite a => a
  | _ => 0

structure NormState where
  flags : NonFiniteFlags
  scale : NormMag
  ssq : ℝ≥0

def initialNorm : NormState := ⟨fun _ => false, .finite 0, 0⟩

def NormState.push (s : NormState) (v : NormScalar) : NormState :=
  let f := fun i => s.flags i || v.flags i
  match v.mag, s.scale with
  | .posInf, _ => ⟨f, .posInf, s.ssq⟩
  | .finite a, .finite b =>
    if a = 0 then { s with flags := f }
    else if b < a then ⟨f, .finite a, 1 + s.ssq * (b / a) ^ 2⟩
    else ⟨f, .finite b, s.ssq + (a / b) ^ 2⟩
  | _, _ => { s with flags := f }

def stream (xs : List NormScalar) := xs.foldl NormState.push initialNorm

def magnitudes (xs : List NormScalar) := xs.map fun v => v.mag.value

def peak (xs : List NormScalar) := (magnitudes xs).foldl max 0

def localScale (xs : List NormScalar) : NormMag :=
  if xs.any (fun v => decide (v.mag = .posInf)) then .posInf else .finite (peak xs)

theorem stream_summary (xs : List NormScalar) :
    (stream xs).scale = localScale xs ∧ ∀ i, (stream xs).flags i = xs.any (fun v => v.flags i) := by
  induction xs using List.reverseRecOn with
  | nil => exact ⟨rfl, fun _ => rfl⟩
  | append_singleton xs v ih =>
    have append : stream (xs ++ [v]) = (stream xs).push v := by simp [stream, List.foldl_append]
    rw [append]
    constructor
    · have mx : peak (xs ++ [v]) = max (peak xs) v.mag.value := by
        simp [peak, magnitudes, List.foldl_append]
      unfold NormState.push
      simp only [ih.1, localScale, mx, List.any_append, List.any_cons, List.any_nil,
        Bool.or_false]
      cases xs.any (fun v => decide (v.mag = .posInf)) <;> cases v.mag <;>
        simp [NormMag.value]
      split_ifs with hz hl
      · subst_vars; simp
      · rw [max_eq_right hl.le]
      · rw [max_eq_left (le_of_not_gt hl)]
    · intro i
      have flags (st : NormState) (x : NormScalar) :
          (st.push x).flags i = (st.flags i || x.flags i) := by
        unfold NormState.push; split <;> first | rfl | (split_ifs <;> rfl)
      rw [flags, ih.2]
      simp

private theorem rescale (a b : ℝ≥0) (hb : b ≠ 0) : b ^ 2 * (a / b) ^ 2 = a ^ 2 := by
  rw [← mul_pow, mul_div_cancel₀ _ hb]

theorem normState_push_finite_invariant (xs : List NormScalar)
    (finite : ∀ x ∈ xs, x.IsFinite) :
    (stream xs).scale = .finite (peak xs) ∧
    peak xs ^ 2 * (stream xs).ssq = ((magnitudes xs).map (· ^ 2)).sum := by
  induction xs using List.reverseRecOn with
  | nil => simp [stream, initialNorm, peak, magnitudes]
  | append_singleton xs v ih =>
    obtain ⟨hs, hsum⟩ := ih (fun x hx => finite x (List.mem_append_left _ hx))
    obtain ⟨a, ha⟩ := (finite v (by simp)).2
    have hm : magnitudes (xs ++ [v]) = magnitudes xs ++ [a] := by
      simp [magnitudes, ha, NormMag.value]
    have mx : peak (xs ++ [v]) = max (peak xs) a := by
      simp [peak, hm, List.foldl_append]
    have append : stream (xs ++ [v]) = (stream xs).push v := by simp [stream, List.foldl_append]
    rw [append, mx, hm, List.map_append, List.sum_append, ← hsum]
    simp only [NormState.push, ha, hs, List.map_cons, List.map_nil, List.sum_cons,
      List.sum_nil, add_zero]
    split_ifs with z inc
    · subst a; simp
    · rw [max_eq_right inc.le]
      refine ⟨rfl, ?_⟩
      dsimp only
      rw [mul_add, mul_one, mul_left_comm _ (stream xs).ssq, rescale _ _ z, add_comm, mul_comm]
    · have hp : peak xs ≠ 0 := ne_of_gt (lt_of_lt_of_le (pos_of_ne_zero z) (le_of_not_gt inc))
      rw [max_eq_left (le_of_not_gt inc)]
      exact ⟨rfl, by dsimp only; rw [mul_add, rescale _ _ hp]⟩

variable {ι : Type} (R : Finset ι) (shards : ι → List NormScalar)

def reduceFlags (flags : ι → NonFiniteFlags) : NonFiniteFlags :=
  fun i => decide (∃ r ∈ R, flags r i = true)

def reduceScale (scales : ι → NormMag) : NormMag :=
  if ∃ r ∈ R, scales r = .posInf then .posInf
  else .finite (R.sup fun r => (scales r).value)

def normEdge (flags : NonFiniteFlags) (scale : NormMag) (count : ℕ) : Option NormEdge :=
  if infFlag flags || decide (scale = .posInf) then some .posInf
  else if scale = .finite 0 ∨ count = 0 then some .zero else none

structure NormResult where
  edge : NormEdge
  calls : ℕ
  value : Option ℝ≥0

def finish (flags : NonFiniteFlags) (scale : NormMag) (count : ℕ)
    (scaledSum : ℝ≥0 → ℝ≥0) : NormResult :=
  if nanFlag flags then ⟨.nan, 1, none⟩ else
  match normEdge flags scale count with
  | some .zero => ⟨.zero, 2, some 0⟩
  | some edge => ⟨edge, 2, none⟩
  | none => ⟨.finitePos, 3, some (scale.value * NNReal.sqrt (scaledSum scale.value))⟩

def dataFlags := reduceFlags R (fun r i => (shards r).any fun v => v.flags i)

def dataScale := reduceScale R (fun r => localScale (shards r))

def scaledSum (scale : ℝ≥0) :=
  ∑ r ∈ R, ((magnitudes (shards r)).map fun a => (a / scale) ^ 2).sum

def streamedSum (scale : ℝ≥0) :=
  ∑ r ∈ R, (stream (shards r)).ssq * ((stream (shards r)).scale.value / scale) ^ 2

def normValuesReduce (count : ℕ) :=
  finish (dataFlags R shards) (dataScale R shards) count (scaledSum R shards)

def normStateFinish (count : ℕ) :=
  finish (reduceFlags R fun r => (stream (shards r)).flags)
    (reduceScale R fun r => (stream (shards r)).scale) count (streamedSum R shards)

theorem stream_reductions (count : ℕ) :
    normStateFinish R shards count =
      finish (dataFlags R shards) (dataScale R shards) count (streamedSum R shards) := by
  have flags (r) : (stream (shards r)).flags = fun i => (shards r).any fun v => v.flags i :=
    funext (stream_summary _).2
  simp only [normStateFinish, dataFlags, dataScale, flags, (stream_summary _).1]

private theorem reduced_flag (i : Fin 6) : dataFlags R shards i = true ↔
    ∃ r ∈ R, ∃ x ∈ shards r, x.flags i = true := by
  simp [dataFlags, reduceFlags]

private theorem scale_infinite : dataScale R shards = .posInf ↔
    ∃ r ∈ R, ∃ x ∈ shards r, x.mag = .posInf := by
  simp [dataScale, reduceScale, localScale]

private theorem infinite_flag (valid : ∀ r ∈ R, ∀ x ∈ shards r, x.Valid)
    (inf : infFlag (dataFlags R shards) = true) : dataScale R shards = .posInf := by
  apply (scale_infinite R shards).mpr
  simp only [infFlag, Bool.or_eq_true, reduced_flag] at inf
  rcases inf with ((⟨r, hr, x, hx, h⟩ | ⟨r, hr, x, hx, h⟩) | ⟨r, hr, x, hx, h⟩) | ⟨r, hr, x, hx, h⟩
  all_goals exact ⟨r, hr, x, hx, (valid r hr x hx).1 (by simp [infFlag, h])⟩

def reductionCalls : NormEdge → ℕ
  | .nan => 1
  | .posInf | .zero => 2
  | .finitePos => 3

private theorem peak_zero (xs : List NormScalar) :
    peak xs = 0 ↔ ∀ x ∈ xs, x.mag.value = 0 := by
  induction xs using List.reverseRecOn with
  | nil => simp [peak, magnitudes]
  | append_singleton xs v ih =>
    have mx : peak (xs ++ [v]) = max (peak xs) v.mag.value := by
      simp [peak, magnitudes, List.foldl_append]
    have hz (x y : ℝ≥0) : max x y = 0 ↔ x = 0 ∧ y = 0 := sup_eq_bot_iff
    rw [mx, hz, ih]
    simp [or_imp, forall_and]

private theorem scale_zero (noInf : dataScale R shards ≠ .posInf) :
    dataScale R shards = .finite 0 ↔ ∀ r ∈ R, ∀ x ∈ shards r, x.mag.value = 0 := by
  have h : ¬ ∃ r ∈ R, localScale (shards r) = .posInf := by
    intro h; exact noInf (ite_eq_left h)
  have eq (r) (hr : r ∈ R) : (localScale (shards r)).value = peak (shards r) := by
    unfold localScale; split
    · rename_i bad; exact (h ⟨r, hr, by simp [localScale, bad]⟩).elim
    · rfl
  rw [dataScale, reduceScale, ite_eq_right h, NormMag.finite.injEq, Finset.sup_eq_zero]
  exact forall_congr' fun r => forall_congr' fun hr => by rw [eq r hr, peak_zero]

private theorem empty_shards (h : (∑ r ∈ R, (shards r).length) = 0) :
    ∀ r ∈ R, ∀ x ∈ shards r, x.mag.value = 0 := by
  intro r hr
  have empty := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => Nat.zero_le (shards i).length)).mp h r hr
  simp [List.length_eq_zero_iff.mp empty]

def edgeInput : NormEdgeInput where
  hasNaN := decide (∃ r ∈ R, (shards r).any (fun x => nanFlag x.flags) = true)
  hasInfAbs := decide (∃ r ∈ R, (shards r).any (fun x => decide (x.mag = .posInf)) = true)
  allZeroOrEmpty := decide (∀ r ∈ R, ∀ x ∈ shards r, x.mag.value = 0)

private theorem finish_edge (valid : ∀ r ∈ R, ∀ x ∈ shards r, x.Valid)
    (sum : ℝ≥0 → ℝ≥0) :
    let count := ∑ r ∈ R, (shards r).length
    let answer := finish (dataFlags R shards) (dataScale R shards) count sum
    let expected := PencilSpec.Spec.ArrayOps.normEdge (edgeInput R shards)
    answer.edge = expected ∧ answer.calls = reductionCalls expected := by
  have nan : (edgeInput R shards).hasNaN = nanFlag (dataFlags R shards) := by
    apply Bool.eq_iff_iff.mpr
    simp [edgeInput, nanFlag, reduced_flag, and_or_left, exists_or]
  have inf : (edgeInput R shards).hasInfAbs = decide (dataScale R shards = .posInf) := by
    apply Bool.eq_iff_iff.mpr
    simp [edgeInput, scale_infinite]
  have hi := infinite_flag R shards valid
  dsimp only
  simp only [PencilSpec.Spec.ArrayOps.normEdge, nan, inf, finish, normEdge,
    Bool.or_eq_true, decide_eq_true_eq]
  have or_inf : infFlag (dataFlags R shards) = true ∨ dataScale R shards = .posInf ↔
      dataScale R shards = .posInf := or_iff_right_of_imp hi
  simp only [or_inf, edgeInput, decide_eq_true_eq]
  by_cases top : dataScale R shards = .posInf
  · simp [top]; split <;> exact ⟨rfl, rfl⟩
  · have empty := empty_shards R shards
    simp only [top, ↓reduceIte, scale_zero R shards top, or_iff_left_of_imp empty]
    split_ifs <;> exact ⟨rfl, rfl⟩

theorem normReduction_edge_precedence (valid : ∀ r ∈ R, ∀ x ∈ shards r, x.Valid)
    (count : ℕ) (hc : count = ∑ r ∈ R, (shards r).length) :
    let expected := PencilSpec.Spec.ArrayOps.normEdge (edgeInput R shards)
    ∀ answer ∈ [normValuesReduce R shards count, normStateFinish R shards count],
      answer.edge = expected ∧ answer.calls = reductionCalls expected := by
  subst count
  simp only [List.forall_mem_cons, stream_reductions]
  exact ⟨finish_edge R shards valid _, finish_edge R shards valid _, by simp⟩

def mixed : NormScalar := ⟨fun i => decide (i = 1 ∨ i = 3), .posInf⟩

theorem mixed_nan_witness :
    let rs : Finset (Fin 1) := Finset.univ
    let xs := fun _ : Fin 1 => [mixed]
    mixed.Valid ∧ normValuesReduce rs xs 1 = ⟨.nan, 1, none⟩ ∧
      normStateFinish rs xs 1 = ⟨.nan, 1, none⟩ := by
  intro rs xs
  have h : nanFlag (dataFlags rs xs) = true := by
    simp [nanFlag, reduced_flag, xs, mixed, rs]
  refine ⟨?_, ?_, ?_⟩
  · simp [NormScalar.Valid, mixed, nanFlag, infFlag]
  · simp [normValuesReduce, finish, h]
  · simp [stream_reductions, finish, h]

def exactL2Norm (values : ι → List ℝ≥0) :=
  NNReal.sqrt (∑ r ∈ R, ((values r).map (· ^ 2)).sum)

theorem hypot_overflow_witness :
    let x : NormScalar := ⟨fun _ => false, .posInf⟩
    let xs := fun _ : Fin 1 => [x]
    x.Valid ∧ normValuesReduce Finset.univ xs 1 = ⟨.posInf, 2, none⟩ ∧
      normStateFinish Finset.univ xs 1 = ⟨.posInf, 2, none⟩ := by
  intro x xs
  have h : dataScale Finset.univ xs = .posInf := (scale_infinite _ _).mpr
    ⟨0, Finset.mem_univ _, x, List.mem_cons_self, rfl⟩
  have flags (i) : dataFlags Finset.univ xs i = false := by
    simp [dataFlags, reduceFlags, xs, x]
  refine ⟨by simp [NormScalar.Valid, x, nanFlag, infFlag], ?_⟩
  rw [stream_reductions, normValuesReduce, h]
  simp only [finish, normEdge, nanFlag, infFlag, flags]
  exact ⟨rfl, rfl⟩

private theorem finite_summary (finite : ∀ r ∈ R, ∀ x ∈ shards r, x.IsFinite) :
    (∀ i, dataFlags R shards i = false) ∧ dataScale R shards ≠ .posInf := by
  constructor
  · intro i
    apply Bool.eq_false_iff.mpr
    intro h
    obtain ⟨r, hr, x, hx, yes⟩ := (reduced_flag R shards i).mp h
    rw [(finite r hr x hx).1] at yes; contradiction
  · intro h
    obtain ⟨r, hr, x, hx, yes⟩ := (scale_infinite R shards).mp h
    obtain ⟨_, mag⟩ := (finite r hr x hx).2
    rw [mag] at yes; contradiction

private theorem finish_exact (finite : ∀ r ∈ R, ∀ x ∈ shards r, x.IsFinite)
    (sum : ℝ≥0 → ℝ≥0) (correct : ∀ b, b ≠ 0 →
      b ^ 2 * sum b = ∑ r ∈ R, ((magnitudes (shards r)).map (· ^ 2)).sum)
    (count : ℕ) (hc : count = ∑ r ∈ R, (shards r).length) :
    (finish (dataFlags R shards) (dataScale R shards) count sum).value =
      some (exactL2Norm R (magnitudes ∘ shards)) := by
  obtain ⟨flags, top⟩ := finite_summary R shards finite
  have hz := scale_zero R shards top
  have isScale : ∃ b, dataScale R shards = .finite b := by
    unfold dataScale reduceScale at top ⊢; split <;> simp_all
  obtain ⟨b, eq⟩ := isScale
  have zero : b = 0 ↔ ∀ r ∈ R, ∀ x ∈ shards r, x.mag.value = 0 := by simpa [eq] using hz
  simp only [finish, nanFlag, flags, Bool.false_or, Bool.false_eq_true, ↓reduceIte,
    normEdge, infFlag, eq, reduceCtorEq, decide_false, NormMag.finite.injEq, NormMag.value]
  split_ifs with edge
  · have allZero := edge.elim zero.mp (fun countZero => empty_shards R shards (hc.symm.trans countZero))
    have zeros (r) (hr : r ∈ R) : ((magnitudes (shards r)).map (· ^ 2)).sum = 0 := by
      rw [List.sum_eq_zero_iff]
      simpa [magnitudes] using allZero r hr
    simp [exactL2Norm, Finset.sum_eq_zero zeros]; rfl
  · have nz : b ≠ 0 := fun h => edge (.inl h)
    simp only [exactL2Norm, Function.comp_apply, ← correct b nz, NNReal.sqrt_mul, NNReal.sqrt_sq]

theorem scaledL2Norm_eq_exact (finite : ∀ r ∈ R, ∀ x ∈ shards r, x.IsFinite)
    (count : ℕ) (hc : count = ∑ r ∈ R, (shards r).length) :
    (normValuesReduce R shards count).value = some (exactL2Norm R (magnitudes ∘ shards)) := by
  refine finish_exact R shards finite _ ?_ count hc
  intro b nz
  rw [scaledSum, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro r _
  rw [← List.sum_map_mul_left]
  simp only [rescale _ _ nz]

theorem normState_finish_eq_exact (finite : ∀ r ∈ R, ∀ x ∈ shards r, x.IsFinite)
    (count : ℕ) (hc : count = ∑ r ∈ R, (shards r).length) :
    (normStateFinish R shards count).value = some (exactL2Norm R (magnitudes ∘ shards)) := by
  rw [stream_reductions]
  refine finish_exact R shards finite _ ?_ count hc
  intro b nz
  rw [streamedSum, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro r hr
  obtain ⟨scale, eq⟩ := normState_push_finite_invariant _ (finite r hr)
  rw [scale, NormMag.value, mul_left_comm, rescale _ _ nz, mul_comm, eq]

theorem exactL2Norm_eq_finiteNorm :
    (exactL2Norm R (magnitudes ∘ shards) : ℝ) =
      finiteNorm (fun x => x.mag.value ^ 2) (R.toList.map shards) := by
  classical
  unfold exactL2Norm finiteNorm normSq
  rw [Real.coe_sqrt, PencilSpec.Spec.Collectives.foldShards_eq_foldMonoid _ _ add_assoc add_zero,
    PencilSpec.Spec.Collectives.foldMonoid, ← List.sum_eq_foldl, List.sum_flatten]
  have eq := List.sum_toFinset (fun r => ((magnitudes (shards r)).map (· ^ 2)).sum) R.nodup_toList
  rw [Finset.toList_toFinset] at eq
  simp only [Function.comp_apply]
  rw [eq]
  simp only [List.map_map, Function.comp_def, magnitudes]

end Norms
end PencilSpec.Algorithm.ArrayOps
