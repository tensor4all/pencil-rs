import Mathlib.Tactic.FinCases
import PencilSpec.Spec.Collectives
import PencilSpec.Algorithm.Collectives
import PencilSpec.Algorithm.ArrayOps

/-!
# Floating-point `sum`, `min` and `max` resolution in `collectives.rs`

`Spec.Collectives` leaves floating-point sums out of its contract, so this module states
algorithmic properties of the Rust resolution step instead of refining a float-sum
specification. Values are exact reals with explicit `±Inf` and `NaN`; IEEE rounding and the
sign of zero are out of scope.

- Sum (`collectives.rs` `collective_sum`, `sum_component_f32`/`_f64`): each rank merges the six
  `Algorithm.ArrayOps.NonFiniteFlags` of its inputs (`re`: NaN, `+Inf`, `-Inf` at `0..2`; `im` at
  `3..5`), the flags are MAX-reduced (`reduceFlags`), and each component resolves with
  `sumComponentResolve`. With every flag clear Rust returns the reduced IEEE value unchanged,
  which may itself be infinite or NaN after a finite overflow; float sums never report the
  integer `IntegerOverflow` agreement.
- `min`/`max` (`local_extreme`, `finish_extreme`): each rank folds its non-NaN values from
  `+Inf`/`-Inf`, the partials are reduced, and `finishExtreme` resolves empty input and NaN.
-/

namespace PencilSpec.Algorithm.FloatCollectives

open PencilSpec.Algorithm.ArrayOps

/-! ## Sum -/

/-- One real sum component as Rust observes it. -/
inductive FloatSumVal where
  | finite (x : ℝ) | posInf | negInf | nan

/-- A complex sum: two independently resolved components. -/
structure ComplexSumVal where
  re : FloatSumVal
  im : FloatSumVal

/-- `sum_component_f32`/`_f64`: forced outcomes from the global flags, else the reduced value. -/
def sumComponentResolve (reduced : FloatSumVal) (nan posInf negInf : Bool) : FloatSumVal :=
  if nan || (posInf && negInf) then .nan
  else if posInf then .posInf
  else if negInf then .negInf
  else reduced

/-- The complex `collective_sum`: `re` reads flags `0..2`, `im` reads flags `3..5`. -/
def complexSumResolve (reduced : ComplexSumVal) (flags : NonFiniteFlags) : ComplexSumVal :=
  ⟨sumComponentResolve reduced.re (flags 0) (flags 1) (flags 2),
    sumComponentResolve reduced.im (flags 3) (flags 4) (flags 5)⟩

/-- A component flag forces the result: NaN, or any infinity. -/
def forced (nan posInf negInf : Bool) : Bool := nan || posInf || negInf

/-- The four outcomes of `sum_component_f32`/`_f64`, in Rust's precedence. -/
theorem sumComponentResolve_precedence (reduced : FloatSumVal) (nan posInf negInf : Bool) :
    ((nan = true ∨ (posInf = true ∧ negInf = true)) →
        sumComponentResolve reduced nan posInf negInf = .nan) ∧
    (nan = false ∧ posInf = true ∧ negInf = false →
        sumComponentResolve reduced nan posInf negInf = .posInf) ∧
    (nan = false ∧ posInf = false ∧ negInf = true →
        sumComponentResolve reduced nan posInf negInf = .negInf) ∧
    (nan = false ∧ posInf = false ∧ negInf = false →
        sumComponentResolve reduced nan posInf negInf = reduced) := by
  cases nan <;> cases posInf <;> cases negInf <;> simp [sumComponentResolve]

/-- A forced component ignores the reduced value. -/
theorem sumComponentResolve_forced (a b : FloatSumVal) (nan posInf negInf : Bool)
    (h : forced nan posInf negInf = true) :
    sumComponentResolve a nan posInf negInf = sumComponentResolve b nan posInf negInf := by
  cases nan <;> cases posInf <;> cases negInf <;> simp_all [forced, sumComponentResolve]

/-- The flags a rank computes from its local values (`values_nonfinite_flags` and
`SumAccumulator` / `FloatSumAcc::record_nonfinite_slow`). -/
def localFlags {α : Type} (flagOf : α → NonFiniteFlags) (xs : List α) : NonFiniteFlags :=
  fun i => xs.any fun v => flagOf v i

/-- MAX-reducing the per-rank flags gives the flags of all values, for any partition. -/
theorem reduceFlags_localFlags {α ι : Type} (flagOf : α → NonFiniteFlags) (R : Finset ι)
    (shards : ι → List α) (xs : List α) (hcover : ∀ x, x ∈ xs ↔ ∃ r ∈ R, x ∈ shards r) :
    reduceFlags R (fun r => localFlags flagOf (shards r)) = localFlags flagOf xs := by
  funext i
  rw [Bool.eq_iff_iff]
  simp only [reduceFlags, localFlags, decide_eq_true_eq, List.any_eq_true]
  constructor
  · rintro ⟨r, hr, x, hx, hf⟩
    exact ⟨x, (hcover x).2 ⟨r, hr, hx⟩, hf⟩
  · rintro ⟨x, hx, hf⟩
    obtain ⟨r, hr, hxr⟩ := (hcover x).1 hx
    exact ⟨r, hr, x, hxr, hf⟩

/-- Two rank partitions of the same values reduce to the same global flags. Every forced
component then has the same result whatever each partition's reduced IEEE value is, and the
`re` (`0..2`) and `im` (`3..5`) components are forced independently. -/
theorem sumFlags_and_forced_outcome_partition_invariant {α ι κ : Type}
    (flagOf : α → NonFiniteFlags) (R₁ : Finset ι) (s₁ : ι → List α) (R₂ : Finset κ)
    (s₂ : κ → List α) (hsame : ∀ x, (∃ r ∈ R₁, x ∈ s₁ r) ↔ (∃ r ∈ R₂, x ∈ s₂ r))
    (red₁ red₂ : ComplexSumVal) :
    reduceFlags R₁ (fun r => localFlags flagOf (s₁ r)) =
        reduceFlags R₂ (fun r => localFlags flagOf (s₂ r)) ∧
    (forced (reduceFlags R₁ (fun r => localFlags flagOf (s₁ r)) 0)
        (reduceFlags R₁ (fun r => localFlags flagOf (s₁ r)) 1)
        (reduceFlags R₁ (fun r => localFlags flagOf (s₁ r)) 2) = true →
      (complexSumResolve red₁ (reduceFlags R₁ fun r => localFlags flagOf (s₁ r))).re =
        (complexSumResolve red₂ (reduceFlags R₂ fun r => localFlags flagOf (s₂ r))).re) ∧
    (forced (reduceFlags R₁ (fun r => localFlags flagOf (s₁ r)) 3)
        (reduceFlags R₁ (fun r => localFlags flagOf (s₁ r)) 4)
        (reduceFlags R₁ (fun r => localFlags flagOf (s₁ r)) 5) = true →
      (complexSumResolve red₁ (reduceFlags R₁ fun r => localFlags flagOf (s₁ r))).im =
        (complexSumResolve red₂ (reduceFlags R₂ fun r => localFlags flagOf (s₂ r))).im) := by
  classical
  let xs : List α := R₁.toList.flatMap s₁
  have h₁ : ∀ x, x ∈ xs ↔ ∃ r ∈ R₁, x ∈ s₁ r := by
    intro x; simp [xs, List.mem_flatMap]
  have h₂ : ∀ x, x ∈ xs ↔ ∃ r ∈ R₂, x ∈ s₂ r := fun x => (h₁ x).trans (hsame x)
  have heq : reduceFlags R₁ (fun r => localFlags flagOf (s₁ r)) =
      reduceFlags R₂ (fun r => localFlags flagOf (s₂ r)) := by
    rw [reduceFlags_localFlags flagOf R₁ s₁ xs h₁, reduceFlags_localFlags flagOf R₂ s₂ xs h₂]
  refine ⟨heq, fun h => ?_, fun h => ?_⟩
  · simp only [complexSumResolve, ← heq]
    exact sumComponentResolve_forced _ _ _ _ _ h
  · simp only [complexSumResolve, ← heq]
    exact sumComponentResolve_forced _ _ _ _ _ h

/-- Witness: `+Inf` with a finite value forces `+Inf` in `re` for two different partitions and
reduced values, while the unforced `im` keeps each partition's reduced value. -/
theorem forced_outcome_witness :
    let flagOf : FloatSumVal → NonFiniteFlags := fun v i =>
      match v, i with
      | .posInf, 1 => true
      | _, _ => false
    let F₁ := reduceFlags ({0} : Finset ℕ) fun _ => localFlags flagOf [.posInf, .finite 1]
    let F₂ := reduceFlags ({0, 1} : Finset ℕ) fun r =>
      localFlags flagOf (if r = 0 then [.posInf] else [.finite 1])
    F₁ = F₂ ∧
      complexSumResolve ⟨.finite 3, .finite 0⟩ F₁ = ⟨.posInf, .finite 0⟩ ∧
      complexSumResolve ⟨.nan, .finite 2⟩ F₂ = ⟨.posInf, .finite 2⟩ := by
  refine ⟨?_, ?_, ?_⟩ <;>
    first
    | (funext i; fin_cases i <;> simp [reduceFlags, localFlags])
    | simp [complexSumResolve, sumComponentResolve, reduceFlags, localFlags]

/-! ## `min` and `max` -/

/-- A `min`/`max` input or result: an extended real or NaN. -/
inductive ExtFloat where
  | val (x : WithTop (WithBot ℝ)) | nan

/-- `finish_extreme`: empty input gives `None`, a global NaN flag gives NaN. -/
def finishExtreme (globalCount : ℕ) (hasNan : Bool) (reduced : WithTop (WithBot ℝ)) :
    Option ExtFloat :=
  if globalCount = 0 then none else if hasNan then some .nan else some (.val reduced)

theorem finishExtreme_empty_iff (globalCount : ℕ) (hasNan : Bool)
    (reduced : WithTop (WithBot ℝ)) :
    finishExtreme globalCount hasNan reduced = none ↔ globalCount = 0 := by
  unfold finishExtreme; split_ifs <;> simp_all

theorem finishExtreme_nan_iff (globalCount : ℕ) (hasNan : Bool)
    (reduced : WithTop (WithBot ℝ)) :
    finishExtreme globalCount hasNan reduced = some .nan ↔
      globalCount ≠ 0 ∧ hasNan = true := by
  unfold finishExtreme; split_ifs <;> simp_all

/-- `local_extreme` folding one value: NaN is skipped. -/
def minStep (acc : WithTop (WithBot ℝ)) : ExtFloat → WithTop (WithBot ℝ)
  | .val x => min acc x
  | .nan => acc

def maxStep (acc : WithTop (WithBot ℝ)) : ExtFloat → WithTop (WithBot ℝ)
  | .val x => max acc x
  | .nan => acc

/-- A rank's partial minimum, starting from `+Inf` (also the partial of an empty rank). -/
def localMin (xs : List ExtFloat) : WithTop (WithBot ℝ) := xs.foldl minStep ⊤

/-- A rank's partial maximum, starting from `-Inf`. -/
def localMax (xs : List ExtFloat) : WithTop (WithBot ℝ) := xs.foldl maxStep ⊥

private theorem le_foldl_minStep (y acc : WithTop (WithBot ℝ)) (xs : List ExtFloat) :
    y ≤ xs.foldl minStep acc ↔ y ≤ acc ∧ ∀ x, ExtFloat.val x ∈ xs → y ≤ x := by
  induction xs generalizing acc with
  | nil => simp
  | cons v xs ih =>
    rw [List.foldl_cons, ih]
    cases v with
    | val x =>
      simp only [minStep, le_min_iff, List.mem_cons, ExtFloat.val.injEq]
      constructor
      · rintro ⟨⟨ha, hx⟩, hr⟩
        exact ⟨ha, fun z hz => hz.elim (fun e => e ▸ hx) (hr z)⟩
      · rintro ⟨ha, hr⟩
        exact ⟨⟨ha, hr x (Or.inl rfl)⟩, fun z hz => hr z (Or.inr hz)⟩
    | nan => simp [minStep]

private theorem foldl_maxStep_le (y acc : WithTop (WithBot ℝ)) (xs : List ExtFloat) :
    xs.foldl maxStep acc ≤ y ↔ acc ≤ y ∧ ∀ x, ExtFloat.val x ∈ xs → x ≤ y := by
  induction xs generalizing acc with
  | nil => simp
  | cons v xs ih =>
    rw [List.foldl_cons, ih]
    cases v with
    | val x =>
      simp only [maxStep, max_le_iff, List.mem_cons, ExtFloat.val.injEq]
      constructor
      · rintro ⟨⟨ha, hx⟩, hr⟩
        exact ⟨ha, fun z hz => hz.elim (fun e => e ▸ hx) (hr z)⟩
      · rintro ⟨ha, hr⟩
        exact ⟨⟨ha, hr x (Or.inl rfl)⟩, fun z hz => hr z (Or.inr hz)⟩
    | nan => simp [maxStep]

private theorem foldl_minStep_mem (acc : WithTop (WithBot ℝ)) (xs : List ExtFloat) :
    xs.foldl minStep acc = acc ∨ ExtFloat.val (xs.foldl minStep acc) ∈ xs := by
  induction xs generalizing acc with
  | nil => simp
  | cons v xs ih =>
    rw [List.foldl_cons]
    rcases ih (minStep acc v) with h | h
    · rw [h]
      cases v with
      | val x =>
        rcases min_choice acc x with e | e <;> simp [minStep, e]
      | nan => simp [minStep]
    · exact Or.inr (List.mem_cons_of_mem _ h)

private theorem foldl_maxStep_mem (acc : WithTop (WithBot ℝ)) (xs : List ExtFloat) :
    xs.foldl maxStep acc = acc ∨ ExtFloat.val (xs.foldl maxStep acc) ∈ xs := by
  induction xs generalizing acc with
  | nil => simp
  | cons v xs ih =>
    rw [List.foldl_cons]
    rcases ih (maxStep acc v) with h | h
    · rw [h]
      cases v with
      | val x =>
        rcases max_choice acc x with e | e <;> simp [maxStep, e]
      | nan => simp [maxStep]
    · exact Or.inr (List.mem_cons_of_mem _ h)

private theorem le_localMin_iff (y : WithTop (WithBot ℝ)) (xs : List ExtFloat) :
    y ≤ localMin xs ↔ ∀ x, ExtFloat.val x ∈ xs → y ≤ x := by
  unfold localMin; rw [le_foldl_minStep]; simp

private theorem localMax_le_iff (y : WithTop (WithBot ℝ)) (xs : List ExtFloat) :
    localMax xs ≤ y ↔ ∀ x, ExtFloat.val x ∈ xs → x ≤ y := by
  unfold localMax; rw [foldl_maxStep_le]; simp

/-- On nonempty NaN-free input the partial minimum is attained and below every value. -/
theorem localMin_exact (xs : List ExtFloat) (hne : xs ≠ []) (hnan : ExtFloat.nan ∉ xs) :
    ExtFloat.val (localMin xs) ∈ xs ∧ ∀ x, ExtFloat.val x ∈ xs → localMin xs ≤ x := by
  unfold localMin
  refine ⟨?_, ((le_foldl_minStep _ ⊤ xs).1 le_rfl).2⟩
  rcases foldl_minStep_mem ⊤ xs with h | h
  · obtain ⟨v, hv⟩ := List.exists_mem_of_ne_nil xs hne
    cases v with
    | nan => exact absurd hv hnan
    | val x =>
      have hle := ((le_foldl_minStep _ ⊤ xs).1 le_rfl).2 x hv
      have hx : x = ⊤ := top_le_iff.1 (by rwa [h] at hle)
      simpa [h, hx] using hv
  · exact h

theorem localMax_exact (xs : List ExtFloat) (hne : xs ≠ []) (hnan : ExtFloat.nan ∉ xs) :
    ExtFloat.val (localMax xs) ∈ xs ∧ ∀ x, ExtFloat.val x ∈ xs → x ≤ localMax xs := by
  unfold localMax
  refine ⟨?_, ((foldl_maxStep_le _ ⊥ xs).1 le_rfl).2⟩
  rcases foldl_maxStep_mem ⊥ xs with h | h
  · obtain ⟨v, hv⟩ := List.exists_mem_of_ne_nil xs hne
    cases v with
    | nan => exact absurd hv hnan
    | val x =>
      have hle := ((foldl_maxStep_le _ ⊥ xs).1 le_rfl).2 x hv
      have hx : x = ⊥ := le_bot_iff.1 (by rwa [h] at hle)
      simpa [h, hx] using hv
  · exact h

open Classical in
/-- The global NaN flag: some rank holds a NaN. -/
noncomputable def hasNan {ι : Type} (R : Finset ι) (shards : ι → List ExtFloat) : Bool :=
  decide (∃ r ∈ R, ExtFloat.nan ∈ shards r)

/-- For nonempty NaN-free input, `min` and `max` return the global extremum of the values for
every rank partition, including ranks that hold no values, and that extremum is attained and
bounds every value. -/
theorem finishExtreme_finite_partition_invariant {ι : Type} (R : Finset ι)
    (shards : ι → List ExtFloat) (xs : List ExtFloat)
    (hcover : ∀ x, x ∈ xs ↔ ∃ r ∈ R, x ∈ shards r) (hne : xs ≠ []) (hnan : ExtFloat.nan ∉ xs)
    (globalCount : ℕ) (hcount : globalCount ≠ 0) :
    finishExtreme globalCount (hasNan R shards) (R.inf fun r => localMin (shards r)) =
        some (.val (localMin xs)) ∧
    finishExtreme globalCount (hasNan R shards) (R.sup fun r => localMax (shards r)) =
        some (.val (localMax xs)) ∧
    (ExtFloat.val (localMin xs) ∈ xs ∧ ∀ x, ExtFloat.val x ∈ xs → localMin xs ≤ x) ∧
    (ExtFloat.val (localMax xs) ∈ xs ∧ ∀ x, ExtFloat.val x ∈ xs → x ≤ localMax xs) := by
  have hfalse : hasNan R shards = false := by
    simp only [hasNan, decide_eq_false_iff_not, not_exists, not_and]
    intro r hr h
    exact hnan ((hcover _).2 ⟨r, hr, h⟩)
  have hvals : ∀ x, ExtFloat.val x ∈ xs ↔ ∃ r ∈ R, ExtFloat.val x ∈ shards r :=
    fun x => hcover _
  have hmin : (R.inf fun r => localMin (shards r)) = localMin xs := by
    have key : ∀ y, y ≤ (R.inf fun r => localMin (shards r)) ↔ y ≤ localMin xs := by
      intro y
      simp only [Finset.le_inf_iff, le_localMin_iff, hvals]
      constructor
      · rintro h x ⟨r, hr, hx⟩; exact h r hr x hx
      · intro h r hr x hx; exact h x ⟨r, hr, hx⟩
    exact le_antisymm ((key _).1 le_rfl) ((key _).2 le_rfl)
  have hmax : (R.sup fun r => localMax (shards r)) = localMax xs := by
    have key : ∀ y, (R.sup fun r => localMax (shards r)) ≤ y ↔ localMax xs ≤ y := by
      intro y
      simp only [Finset.sup_le_iff, localMax_le_iff, hvals]
      constructor
      · rintro h x ⟨r, hr, hx⟩; exact h r hr x hx
      · intro h r hr x hx; exact h x ⟨r, hr, hx⟩
    exact le_antisymm ((key _).2 le_rfl) ((key _).1 le_rfl)
  refine ⟨?_, ?_, localMin_exact xs hne hnan, localMax_exact xs hne hnan⟩ <;>
    simp [finishExtreme, hcount, hfalse, hmin, hmax]

/-- Witness for the hypotheses above: one value on rank `0` and an empty rank `1`. -/
theorem finishExtreme_partition_witness :
    let xs := [ExtFloat.val 1]
    let shards : ℕ → List ExtFloat := fun r => if r = 0 then xs else []
    (∀ x, x ∈ xs ↔ ∃ r ∈ ({0, 1} : Finset ℕ), x ∈ shards r) ∧ xs ≠ [] ∧
      ExtFloat.nan ∉ xs ∧ shards 1 = [] := by
  refine ⟨fun x => ?_, by simp, by simp, by simp⟩
  constructor
  · intro hx; exact ⟨0, by simp, by simpa using hx⟩
  · rintro ⟨r, -, hr⟩
    by_cases h : r = 0 <;> simp_all

end PencilSpec.Algorithm.FloatCollectives
