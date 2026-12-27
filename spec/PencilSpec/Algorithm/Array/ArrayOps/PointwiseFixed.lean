import PencilSpec.Algorithm.Array.ArrayOps.Pointwise

/-! `pointwise2` and `pointwise3` of `pointwise.rs`, out of place and in place, with inputs of
different element types. -/
namespace PencilSpec.Algorithm.Array.ArrayOps.PointwiseFixed

open PencilSpec.Spec.Array.ArrayOps ArrayLayout
open PencilSpec.Algorithm.Array.ArrayOps.Pointwise

variable {N M k : ℕ} {β : Type}

/-! ## Validation

The extents of one input are checked by the specification's `extentError`. The order of the layout
and extent checks, and the input that an error names, are modeled here. -/

/-- `validate_two_inputs`: the left layout against the right and the output, then both extents. -/
noncomputable def twoError (left right output : Operand N M) : Option PointwiseError := by
  classical
  exact if ¬ SameLayout left.layout right.layout ∨ ¬ SameLayout left.layout output.layout then
    some (.layout none)
  else (extentError none left.extra output.extra).or (extentError none right.extra output.extra)

/-- `tag_input(index, ..)` around `OutputPlan::new` or `OutputPlan::input`: the layout, then the
extents of one input. -/
noncomputable def inputError (index : ℕ) (input output : Operand N M) : Option PointwiseError := by
  classical
  exact if ¬ SameLayout input.layout output.layout then some (.layout (some index))
  else extentError (some index) input.extra output.extra

lemma sameLayout_symm {a b : Layout N M} (h : SameLayout a b) : SameLayout b a :=
  ⟨h.1.symm, h.2.1.symm, h.2.2.1.symm, h.2.2.2.1.symm, h.2.2.2.2.symm⟩

lemma sameLayout_trans {a b c : Layout N M} (h : SameLayout a b) (g : SameLayout b c) :
    SameLayout a c :=
  ⟨h.1.trans g.1, h.2.1.trans g.2.1, h.2.2.1.trans g.2.2.1, h.2.2.2.1.trans g.2.2.2.1,
    h.2.2.2.2.trans g.2.2.2.2⟩

lemma twoError_eq (inputs : Fin 2 → Operand N M) (output : Operand N M) :
    twoError (inputs 0) (inputs 1) output = validateTwoInputs inputs output := by
  classical
  unfold twoError validateTwoInputs
  have same : (¬ SameLayout (inputs 0).layout (inputs 1).layout ∨
      ¬ SameLayout (inputs 0).layout output.layout) ↔
      ¬ (SameLayout (inputs 0).layout output.layout ∧
        SameLayout (inputs 1).layout output.layout) := by
    rw [← not_and_or, not_iff_not]
    exact ⟨fun h => ⟨h.2, sameLayout_trans (sameLayout_symm h.1) h.2⟩,
      fun h => ⟨sameLayout_trans h.1 (sameLayout_symm h.2), h.1⟩⟩
  by_cases h : SameLayout (inputs 0).layout output.layout ∧
      SameLayout (inputs 1).layout output.layout
  · rw [ite_eq_right (mt same.mp (not_not.mpr h)), ite_eq_left h]
  · rw [ite_eq_left (same.mpr h), ite_eq_right h]

/-- `pointwise2_views`. -/
theorem two_validation (inputs : Fin 2 → Operand N M) (output : Operand N M) :
    twoError (inputs 0) (inputs 1) output = validationError .layoutsFirst inputs output :=
  (twoError_eq inputs output).trans (validateTwoInputs_refines_spec inputs output)

/-- `pointwise2_in_place_views`: the output is its own left input. -/
theorem two_inPlace_validation (right : Fin 1 → Operand N M) (output : Operand N M) :
    twoError output (right 0) output = validationError .layoutsFirst right output := by
  have h := twoError_eq (fun i => if i = 0 then output else right 0) output
  have eq : (fun _ : Fin 1 => right 0) = right := funext fun i => by rw [Subsingleton.elim i 0]
  exact h.trans ((validateTwoInPlace_refines_spec output (right 0)).trans (by rw [eq]))

lemma findSome_three {γ : Type} (g : Fin 3 → Option γ) :
    (List.finRange 3).findSome? g = (g 0).or ((g 1).or (g 2)) := by
  have : List.finRange 3 = [0, 1, 2] := by decide
  rw [this]
  cases h0 : g 0 <;> cases h1 : g 1 <;> cases h2 : g 2 <;> simp [List.findSome?, h0, h1, h2]

lemma findSome_two {γ : Type} (g : Fin 2 → Option γ) :
    (List.finRange 2).findSome? g = (g 0).or (g 1) := by
  have : List.finRange 2 = [0, 1] := by decide
  rw [this]
  cases h0 : g 0 <;> cases h1 : g 1 <;> simp [List.findSome?, h0, h1]

lemma perInput_eq (base : ℕ) (inputs : Fin k → Operand N M) (output : Operand N M) (some_ : k ≠ 0) :
    validationError (.perInput base) inputs output =
      (List.finRange k).findSome? fun i => inputError (base + i.val) (inputs i) output := by
  classical
  unfold validationError
  dsimp only
  rw [ite_eq_right some_]
  congr 1
  funext i
  unfold inputError
  by_cases h : SameLayout (inputs i).layout output.layout
  · rw [ite_eq_left h, ite_eq_right (not_not.mpr h)]; rfl
  · rw [ite_eq_right h, ite_eq_left h]; rfl

/-- `pointwise3_views`: inputs 0, 1 and 2 in order. -/
theorem three_validation (inputs : Fin 3 → Operand N M) (output : Operand N M) :
    (inputError 0 (inputs 0) output).or
      ((inputError 1 (inputs 1) output).or (inputError 2 (inputs 2) output)) =
        validationError (.perInput 0) inputs output := by
  rw [perInput_eq 0 inputs output (by decide), findSome_three]; rfl

/-- `pointwise3_in_place_views`: the two right inputs have indices 1 and 2. -/
theorem three_inPlace_validation (inputs : Fin 2 → Operand N M) (output : Operand N M) :
    (inputError 1 (inputs 0) output).or (inputError 2 (inputs 1) output) =
      validationError (.perInput 1) inputs output := by
  rw [perInput_eq 1 inputs output (by decide), findSome_two]; rfl

/-- A passed validation leaves aligned inputs that broadcast. -/
lemma validation_none (order : Order) (inputs : Fin k → Operand N M) (output : Operand N M)
    (ok : validationError order inputs output = none) : 0 < k ∧ ∀ i,
      SameLayout (inputs i).layout output.layout ∧
        BroadcastCompatible (inputs i).extra output.extra := by
  classical
  cases order with
  | perInput base =>
    rw [← validateIndexed_refines_spec] at ok
    exact (validateIndexed_ok base inputs output).mp ok
  | layoutsFirst =>
    unfold validationError at ok
    dsimp only at ok
    split_ifs at ok with hk
    rw [Option.or_eq_none_iff, List.findSome?_eq_none_iff, List.findSome?_eq_none_iff] at ok
    refine ⟨Nat.pos_of_ne_zero hk, fun i => ⟨?_, ?_⟩⟩
    · by_contra bad
      have := ok.1 i (List.mem_finRange i)
      rw [ite_eq_right bad] at this; cases this
    · exact (validateExtents_ok none _ _).mp (ok.2 i (List.mem_finRange i))

/-! ## Execution -/

section Execution
variable {A : Fin k → Type} (inputs : Fin k → Operand N M) (output : Operand N M) (spatial : ℕ)
  (src : ∀ i, ℕ → A i) (dst : ℕ → β)

/-- The elements that `run_pointwise_fixed!` passes at extra position `n` and spatial slot `j`. -/
def readInputs (n j : ℕ) (i : Fin k) : A i :=
  if h : (inputs i).extra.length = output.extra.length then
    src i (broadcastSlot (inputs i).extra output.extra h n * spatial + j)
  else src i 0

/-- `run_pointwise_fixed!` after the validation: nothing is written on an error, on a rank without
local points or for an empty extra shape. In place, the callback first receives the old element. -/
def runFixed (error : Option PointwiseError) (inPlace : Bool) (f : Option β → (∀ i, A i) → β) :
    ℕ → β :=
  if error.isSome || spatial == 0 || output.extra.prod == 0 then dst
  else fun slot => if slot < output.extra.prod * spatial then
      f (if inPlace then some (dst slot) else none)
        (readInputs inputs output spatial src (slot / spatial) (slot % spatial))
    else dst slot

/-- What a view shows at a logical point. -/
def shown {γ : Type} (offset : (Fin N → ℕ) → ℕ) (dims : List ℕ) (buffer : ℕ → γ)
    (g : Fin N → ℕ) (e : List ℕ) : γ := buffer (colMajorOffset dims e * spatial + offset g)

/-- `PointwiseContract` for every fixed-size entry point whose validation is the specified one. -/
theorem runFixed_contract (api : PointwiseApi) (order : Order) (error : Option PointwiseError)
    (inPlace : Bool) (public_ : PublicPointwiseOrder api inPlace k order)
    (validated : error = validationError order inputs output) (f : Option β → (∀ i, A i) → β)
    (c : Fin M → ℕ) (offset : (Fin N → ℕ) → ℕ)
    (bounded : ∀ g, output.layout.dist.Owns c g → offset g < spatial) :
    PointwiseContract api order inputs output (if inPlace then some output else none) c
      (fun i => shown spatial offset (inputs i).extra (src i)) f
      (shown spatial offset output.extra dst)
      (shown spatial offset output.extra (runFixed inputs output spatial src dst error inPlace f))
      error := by
  refine ⟨by cases inPlace <;> exact public_, ?_, validated, ?_⟩
  · intro left he
    split at he
    · cases he; exact ⟨⟨rfl, rfl, rfl, rfl, rfl⟩, rfl⟩
    · contradiction
  · cases error with
    | some e => simp [runFixed]
    | none =>
      obtain ⟨positive, good⟩ := validation_none order inputs output validated.symm
      refine ⟨positive, good, ?_⟩
      intro g hg e he
      have hj := bounded g hg
      have hn := colMajorOffset_lt_prod _ _ he
      have size : 0 < spatial := Nat.zero_lt_of_lt hj
      have count : 0 < output.extra.prod := Nat.zero_lt_of_lt hn
      have slot : colMajorOffset output.extra e * spatial + offset g <
          output.extra.prod * spatial := by
        have := Nat.mul_le_mul_right spatial hn
        rw [Nat.succ_mul] at this; omega
      simp only [shown, runFixed, Option.isSome_none, beq_iff_eq, Bool.or_eq_true,
        Bool.false_eq_true, Nat.ne_of_gt size, Nat.ne_of_gt count, or_self, ↓reduceIte, slot]
      congr 1
      · cases inPlace <;> rfl
      · funext i
        have compat := (good i).2
        have eq := (broadcastLinearRust_eq_colMajorOffset compat hn).1
        rw [colMajorDecode_offset _ _ he] at eq
        rw [Nat.add_comm (_ * spatial), Nat.add_mul_div_right _ _ size, Nat.div_eq_of_lt hj,
          Nat.zero_add, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hj]
        simp only [readInputs, compat.length_eq, ↓reduceDIte, eq, broadcastCoord]

end Execution

/-! ## The entry points -/

section Entries
variable (spatial : ℕ) (dst : ℕ → β) (c : Fin M → ℕ) (offset : (Fin N → ℕ) → ℕ)

/-- **`PointwiseContract .two`** for `pointwise2_views`. -/
theorem pointwise2_contract {A : Fin 2 → Type} (inputs : Fin 2 → Operand N M)
    (output : Operand N M) (src : ∀ i, ℕ → A i) (f : (∀ i, A i) → β)
    (bounded : ∀ g, output.layout.dist.Owns c g → offset g < spatial) :
    let error := twoError (inputs 0) (inputs 1) output
    PointwiseContract .two .layoutsFirst inputs output none c
      (fun i => shown spatial offset (inputs i).extra (src i)) (fun _ => f)
      (shown spatial offset output.extra dst) (shown spatial offset output.extra
        (runFixed inputs output spatial src dst error false fun _ => f)) error :=
  runFixed_contract inputs output spatial src dst .two .layoutsFirst _ false .two
    (two_validation inputs output) (fun _ => f) c offset bounded

/-- **`PointwiseContract .two`** in place, for `pointwise2_in_place_views`. -/
theorem pointwise2_inPlace_contract {A : Fin 1 → Type} (right : Fin 1 → Operand N M)
    (output : Operand N M) (src : ∀ i, ℕ → A i) (f : β → (∀ i, A i) → β)
    (bounded : ∀ g, output.layout.dist.Owns c g → offset g < spatial) :
    let error := twoError output (right 0) output
    let call := fun (old : Option β) values => f (old.getD (dst 0)) values
    PointwiseContract .two .layoutsFirst right output (some output) c
      (fun i => shown spatial offset (right i).extra (src i)) call
      (shown spatial offset output.extra dst) (shown spatial offset output.extra
        (runFixed right output spatial src dst error true call)) error :=
  runFixed_contract right output spatial src dst .two .layoutsFirst _ true .twoInPlace
    (two_inPlace_validation right output) _ c offset bounded

/-- **`PointwiseContract .three`** for `pointwise3_views`. -/
theorem pointwise3_contract {A : Fin 3 → Type} (inputs : Fin 3 → Operand N M)
    (output : Operand N M) (src : ∀ i, ℕ → A i) (f : (∀ i, A i) → β)
    (bounded : ∀ g, output.layout.dist.Owns c g → offset g < spatial) :
    let error := (inputError 0 (inputs 0) output).or
      ((inputError 1 (inputs 1) output).or (inputError 2 (inputs 2) output))
    PointwiseContract .three (.perInput 0) inputs output none c
      (fun i => shown spatial offset (inputs i).extra (src i)) (fun _ => f)
      (shown spatial offset output.extra dst) (shown spatial offset output.extra
        (runFixed inputs output spatial src dst error false fun _ => f)) error :=
  runFixed_contract inputs output spatial src dst .three (.perInput 0) _ false .three
    (three_validation inputs output) (fun _ => f) c offset bounded

/-- **`PointwiseContract .three`** in place, for `pointwise3_in_place_views`. -/
theorem pointwise3_inPlace_contract {A : Fin 2 → Type} (inputs : Fin 2 → Operand N M)
    (output : Operand N M) (src : ∀ i, ℕ → A i) (f : β → (∀ i, A i) → β)
    (bounded : ∀ g, output.layout.dist.Owns c g → offset g < spatial) :
    let error := (inputError 1 (inputs 0) output).or (inputError 2 (inputs 1) output)
    let call := fun (old : Option β) values => f (old.getD (dst 0)) values
    PointwiseContract .three (.perInput 1) inputs output (some output) c
      (fun i => shown spatial offset (inputs i).extra (src i)) call
      (shown spatial offset output.extra dst) (shown spatial offset output.extra
        (runFixed inputs output spatial src dst error true call)) error :=
  runFixed_contract inputs output spatial src dst .three (.perInput 1) _ true .threeInPlace
    (three_inPlace_validation inputs output) _ c offset bounded

end Entries

end PencilSpec.Algorithm.Array.ArrayOps.PointwiseFixed
