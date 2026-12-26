import PencilSpec.Algorithm.Array.ArrayOps.GridAndGuards

/-! Refinement of the scaled and streaming L2 reductions. -/
namespace PencilSpec.Algorithm.Array.ArrayOps.Norms

open PencilSpec.Spec.Array.ArrayOps ArrayLayout

variable {α β : Type} {N M k : ℕ}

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

/-- An infinite component dominates NaN in `hypot`, but the component flags survive. Finite
components may themselves produce an infinite magnitude. -/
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

private theorem stream_append (xs : List NormScalar) (v : NormScalar) :
    stream (xs ++ [v]) = (stream xs).push v := by simp [stream, List.foldl_append]

private theorem peak_append (xs : List NormScalar) (v : NormScalar) :
    peak (xs ++ [v]) = max (peak xs) v.mag.value := by simp [peak, magnitudes, List.foldl_append]

theorem stream_summary (xs : List NormScalar) :
    (stream xs).scale = localScale xs ∧ ∀ i, (stream xs).flags i = xs.any (fun v => v.flags i) := by
  induction xs using List.reverseRecOn with
  | nil => exact ⟨rfl, fun _ => rfl⟩
  | append_singleton xs v ih =>
    rw [stream_append]
    refine ⟨?_, fun i => ?_⟩
    · simp only [NormState.push, ih.1, localScale, peak_append, List.any_append, List.any_cons,
        List.any_nil, Bool.or_false]
      cases xs.any (fun v => decide (v.mag = .posInf)) <;> cases v.mag <;> simp [NormMag.value]
      split_ifs with hz hl
      · subst hz; simp
      · exact congrArg _ (max_eq_right hl.le).symm
      · exact congrArg _ (max_eq_left (le_of_not_gt hl)).symm
    · have hf : ((stream xs).push v).flags i = ((stream xs).flags i || v.flags i) := by
        unfold NormState.push; split <;> first | rfl | (split_ifs <;> rfl)
      simp [hf, ih.2]

private theorem rescale (a b : ℝ≥0) (hb : b ≠ 0) : b ^ 2 * (a / b) ^ 2 = a ^ 2 := by
  rw [← mul_pow, mul_div_cancel₀ _ hb]

theorem normState_push_finite_invariant (xs : List NormScalar)
    (finite : ∀ x ∈ xs, x.IsFinite) :
    (stream xs).scale = .finite (peak xs) ∧
    peak xs ^ 2 * (stream xs).ssq = ((magnitudes xs).map (· ^ 2)).sum := by
  induction xs using List.reverseRecOn with
  | nil => simp [stream, initialNorm, peak, magnitudes]
  | append_singleton xs v ih =>
    obtain ⟨hs, hsum⟩ := ih fun x hx => finite x (List.mem_append_left _ hx)
    obtain ⟨a, ha⟩ := (finite v (by simp)).2
    rw [stream_append, peak_append, magnitudes, List.map_append, List.map_append, List.sum_append,
      ← magnitudes, ← hsum]
    simp only [NormState.push, ha, hs, NormMag.value, List.map_singleton, List.sum_singleton]
    split_ifs with z inc
    · subst a; simp
    · rw [max_eq_right inc.le]
      exact ⟨rfl, by dsimp only; rw [mul_add, mul_one, mul_left_comm _ (stream xs).ssq,
        rescale _ _ z, add_comm, mul_comm]⟩
    · rw [max_eq_left (le_of_not_gt inc)]
      exact ⟨rfl, by dsimp only; rw [mul_add, rescale _ _
        (ne_of_gt ((pos_of_ne_zero z).trans_le (le_of_not_gt inc)))]⟩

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
    have hz (x y : ℝ≥0) : max x y = 0 ↔ x = 0 ∧ y = 0 := sup_eq_bot_iff
    rw [peak_append, hz, ih]; simp [or_imp, forall_and]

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
    let expected := PencilSpec.Spec.Array.ArrayOps.normEdge (edgeInput R shards)
    answer.edge = expected ∧ answer.calls = reductionCalls expected := by
  have nan : (edgeInput R shards).hasNaN = nanFlag (dataFlags R shards) := by
    apply Bool.eq_iff_iff.mpr
    simp [edgeInput, nanFlag, reduced_flag, and_or_left, exists_or]
  have inf : (edgeInput R shards).hasInfAbs = decide (dataScale R shards = .posInf) := by
    apply Bool.eq_iff_iff.mpr
    simp [edgeInput, scale_infinite]
  have hi := infinite_flag R shards valid
  dsimp only
  simp only [PencilSpec.Spec.Array.ArrayOps.normEdge, nan, inf, finish, normEdge,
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
    let expected := PencilSpec.Spec.Array.ArrayOps.normEdge (edgeInput R shards)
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
    (normValuesReduce R shards count).value = some (exactL2Norm R (magnitudes ∘ shards)) :=
  finish_exact R shards finite _ (fun b nz => by
    rw [scaledSum, Finset.mul_sum]
    exact Finset.sum_congr rfl fun r _ => by rw [← List.sum_map_mul_left]; simp [rescale _ _ nz])
    count hc

theorem normState_finish_eq_exact (finite : ∀ r ∈ R, ∀ x ∈ shards r, x.IsFinite)
    (count : ℕ) (hc : count = ∑ r ∈ R, (shards r).length) :
    (normStateFinish R shards count).value = some (exactL2Norm R (magnitudes ∘ shards)) := by
  rw [stream_reductions]
  refine finish_exact R shards finite _ (fun b nz => ?_) count hc
  rw [streamedSum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun r hr => ?_
  obtain ⟨scale, eq⟩ := normState_push_finite_invariant _ (finite r hr)
  rw [scale, NormMag.value, mul_left_comm, rescale _ _ nz, mul_comm, eq]

theorem exactL2Norm_eq_finiteNorm :
    (exactL2Norm R (magnitudes ∘ shards) : ℝ) =
      finiteNorm (fun x => x.mag.value ^ 2) (R.toList.map shards) := by
  classical
  unfold exactL2Norm finiteNorm normSq
  rw [Real.coe_sqrt, PencilSpec.Spec.Array.Collectives.foldShards_eq_foldMonoid _ _ add_assoc add_zero,
    PencilSpec.Spec.Array.Collectives.foldMonoid, ← List.sum_eq_foldl, List.sum_flatten]
  have eq := List.sum_toFinset (fun r => ((magnitudes (shards r)).map (· ^ 2)).sum) R.nodup_toList
  rw [Finset.toList_toFinset] at eq
  simp only [Function.comp_apply]
  rw [eq]
  simp only [List.map_map, Function.comp_def, magnitudes]

end Norms

end PencilSpec.Algorithm.Array.ArrayOps.Norms
