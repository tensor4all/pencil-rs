import PencilSpec.Spec.Array.ArrayOps
import PencilSpec.Algorithm.Array.TransposeDistributed

/-! Refinement of pointwise operations: broadcast addressing, validation order and the write loop. -/
namespace PencilSpec.Algorithm.Array.ArrayOps.Pointwise

open PencilSpec.Spec.Array.ArrayOps ArrayLayout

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

/-- In place, Rust passes the destination as its own left input. The public contract counts only
the RHS, which alone can broadcast. -/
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

/-- Stride construction precedes the spatial early return. A zero extra extent skips stride
construction, even on a nonempty spatial rank. -/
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

/-- Physical value at loop indices `(n, j)`. The invalid-rank branch is never used after a
successful plan. `dst` is the buffer before the first callback. -/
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

end PencilSpec.Algorithm.Array.ArrayOps.Pointwise
