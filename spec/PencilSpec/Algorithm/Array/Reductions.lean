import PencilSpec.Algorithm.Array.LayoutPreflight
import PencilSpec.Algorithm.Array.ArrayOps.Norms

/-! Collective norms with the preflight that their ranks run. -/
namespace PencilSpec.Algorithm.Array.Reductions

open Finset
open PencilSpec.Spec.Array.ArrayOps PencilSpec.Spec.Array.Collectives
open PencilSpec.Algorithm.Array.LayoutPreflight PencilSpec.Algorithm.Array.Preflight
open PencilSpec.Algorithm.Array.ArrayOps.Norms
open scoped NNReal

/-- What the preflight leaves on each rank. -/
def agreed {k : ℕ} [NeZero k] (calls : Fin k → Call) (m : Machine k) (r : Fin k) :
    Except Error Unit := (prepareLayout calls m r).map fun _ => ()

lemma isOk_map {ε α β : Type} (x : Except ε α) (f : α → β) : (x.map f).isOk = x.isOk := by
  cases x <;> rfl

lemma agreed_uniform {k : ℕ} [NeZero k] (calls : Fin k → Call) (m : Machine k)
    (bounded : ∀ r, (calls r).Bounded) (r s : Fin k) :
    (agreed calls m r).isOk = (agreed calls m s).isOk := by
  simp only [agreed, isOk_map]
  rcases collectivePreflight_all_ok_or_all_err (prepareLayout_contract calls m bounded) with
    h | h <;> rw [h r, h s]

/-- All ranks leave `prepare_layout` with the same result: after the descriptors agree, their counts
are equal. A permutation has one entry per spatial axis. -/
theorem prepareLayout_same {k : ℕ} [NeZero k] (calls : Fin k → Call) (m : Machine k)
    (bounded : ∀ r, (calls r).Bounded)
    (square : ∀ r, (calls r).perm.length = (calls r).shape.length) (r s : Fin k) :
    prepareLayout calls m r = prepareLayout calls m s := by
  obtain ⟨h1, h2, h3, h4⟩ := prepareLayout_contract calls m bounded
  by_cases header : CollectiveAgree univ (fun r => (calls r).header m.usizeMax) true
  swap
  · rw [h1 header r, h1 header s]
  by_cases ready : ∀ r, (calls r).ready m.usizeMax (m.allocates r) = true
  swap
  · have := h2 header ⟨fun h => (by cases h), fun h => absurd (fun s => h s (mem_univ s)) ready⟩
    rw [this r, this s]
  have good : CollectiveAllValid univ (fun r => (calls r).ready m.usizeMax (m.allocates r)) true :=
    ⟨fun _ s _ => ready s, fun _ => rfl⟩
  by_cases same : CollectiveAgree univ (fun r => (calls r).payload) true
  swap
  · rw [h3 header good same r, h3 header good same s]
  have count (r s : Fin k) : (calls r).count m.usizeMax = (calls s).count m.usizeMax := by
    have words := halves_injective (same.mp rfl r (mem_univ r) s (mem_univ s))
    obtain ⟨shape, extra⟩ := Call.words_fix (square r) (square s) words
    unfold Call.count; rw [shape, extra]
  obtain ⟨ok, bad⟩ := h4 header good same
  cases h : (calls 0).count m.usizeMax with
  | ok v =>
    have all (r : Fin k) : (calls r).count m.usizeMax = .ok v := (count r 0).trans h
    have := ok ⟨fun _ s _ => by simp only [all s]; rfl, fun _ => rfl⟩
    rw [this r, this s]; exact (all r).trans (all s).symm
  | error e =>
    have all (r : Fin k) : (calls r).count m.usizeMax = .error e := (count r 0).trans h
    have := bad ⟨fun h => (by cases h), fun h => by
      have := h 0 (mem_univ 0); simp only [all 0] at this; cases this⟩
    rw [this r, this s]; simp only [all r, all s]

/-- A successful preflight returns the rank's own checked count. -/
lemma prepareLayout_count {k : ℕ} [NeZero k] (calls : Fin k → Call) (m : Machine k) (r : Fin k)
    (count : ℕ) (ok : prepareLayout calls m r = .ok count) :
    count = (calls r).extra.prod * (calls r).shape.prod := by
  unfold prepareLayout at ok
  cases h : agreeDescriptor (fun s => (calls s).header m.usizeMax)
      (fun s => (calls s).ready m.usizeMax (m.allocates s)) (fun s => (calls s).payload) r with
  | error => rw [h] at ok; cases ok
  | ok =>
    rw [h] at ok
    simp only [Except.bind] at ok
    have own : (calls r).count m.usizeMax = .ok count := by
      unfold agree at ok
      split_ifs at ok
      · exact ok
      · split at ok <;> cases ok
    unfold Call.count at own
    split_ifs at own
    exact (Except.ok.inj own).symm

section Norm

variable (shards : List (List NormScalar)) [NeZero shards.length]
  (calls : Fin shards.length → Call) (m : Machine shards.length)

/-- `l2_norm`: flags and the largest magnitude, then the scaled squares. -/
noncomputable def l2Norm (r : Fin shards.length) : Except Error (NormEdge × Option ℝ) :=
  (prepareLayout calls m r).map fun count =>
    let answer := normValuesReduce univ shards.get count
    (answer.edge, answer.value.map (↑))

/-- `norm_by`: one streaming pass. `shards` holds the mapped values. -/
noncomputable def normBy (r : Fin shards.length) : Except Error (NormEdge × Option ℝ) :=
  (prepareLayout calls m r).map fun count =>
    let answer := normStateFinish univ shards.get count
    (answer.edge, answer.value.map (↑))

private lemma finish_value (flags : NonFiniteFlags) (scale : NormMag) (count : ℕ)
    (sum : ℝ≥0 → ℝ≥0) :
    ((finish flags scale count sum).edge = .nan → (finish flags scale count sum).value = none) ∧
    ((finish flags scale count sum).edge = .posInf → (finish flags scale count sum).value = none) ∧
    ((finish flags scale count sum).edge = .zero →
      (finish flags scale count sum).value = some 0) := by
  unfold finish ArrayOps.Norms.normEdge
  split_ifs
  · simp; rfl
  · simp; rfl
  · simp; rfl
  · simp

omit [NeZero shards.length] in
/-- Zero flags mean a zero sum of squares. -/
lemma zero_iff : (edgeInput univ shards.get).allZeroOrEmpty = true ↔
    normSq (fun x : NormScalar => x.mag.value ^ 2) shards = 0 := by
  rw [normSq, foldShards_eq_foldMonoid _ _ add_assoc add_zero, ← List.map_flatten, foldMonoid,
    ← List.sum_eq_foldl, List.sum_eq_zero_iff]
  simp only [edgeInput, decide_eq_true_eq, List.mem_map, List.mem_flatten, mem_univ, true_imp_iff]
  constructor
  · rintro h _ ⟨x, ⟨xs, hxs, hx⟩, rfl⟩
    obtain ⟨r, rfl⟩ := List.mem_iff_get.mp hxs
    simp [h r x hx]
  · intro h r x hx
    simpa using h _ ⟨x, ⟨_, List.get_mem _ r, hx⟩, rfl⟩

omit [NeZero shards.length] in
/-- Both reductions give the edge and the value of the specification. -/
theorem norm_answer (valid : ∀ xs ∈ shards, ∀ x ∈ xs, x.Valid) (count : ℕ)
    (total : count = ∑ r, (shards.get r).length) :
    ∀ answer ∈ [normValuesReduce univ shards.get count, normStateFinish univ shards.get count],
      answer.edge = normEdge (edgeInput univ shards.get) ∧
      answer.value.map ((↑) : ℝ≥0 → ℝ) = match normEdge (edgeInput univ shards.get) with
        | .zero => some 0
        | .finitePos => some (finiteNorm (fun x : NormScalar => x.mag.value ^ 2) shards)
        | _ => none := by
  subst total
  intro answer mem
  have valid' : ∀ r ∈ (univ : Finset (Fin shards.length)), ∀ x ∈ shards.get r, x.Valid :=
    fun r _ x hx => valid _ (List.get_mem _ _) x hx
  have edge := (normReduction_edge_precedence univ shards.get valid' _ rfl _ mem).1
  refine ⟨edge, ?_⟩
  have shape : ((univ : Finset (Fin shards.length)).toList.map shards.get).Perm shards := by
    have h : (univ : Finset (Fin shards.length)).toList.Perm (List.finRange _) :=
      List.perm_of_nodup_nodup_toFinset_eq (nodup_toList _) (List.nodup_finRange _) (by ext; simp)
    have e : (List.finRange shards.length).map shards.get = shards := by
      rw [← List.ofFn_eq_map]; exact List.ofFn_get shards
    exact (h.map shards.get).trans (.of_eq e)
  have norm : (exactL2Norm univ (magnitudes ∘ shards.get) : ℝ) =
      finiteNorm (fun x => x.mag.value ^ 2) shards := by
    rw [exactL2Norm_eq_finiteNorm]
    exact finiteNorm_partition_invariant _ shape.flatten
  have vals : (answer.edge = .nan → answer.value = none) ∧
      (answer.edge = .posInf → answer.value = none) ∧
      (answer.edge = .zero → answer.value = some 0) := by
    simp only [List.mem_cons, List.not_mem_nil, or_false] at mem
    rcases mem with rfl | rfl <;> exact finish_value ..
  rw [← edge]
  cases he : answer.edge with
  | nan => rw [vals.1 he]; rfl
  | posInf => rw [vals.2.1 he]; rfl
  | zero => rw [vals.2.2 he]; exact congrArg some NNReal.coe_zero
  | finitePos =>
    have finite : ∀ r ∈ (univ : Finset (Fin shards.length)), ∀ x ∈ shards.get r, x.IsFinite := by
      intro r hr x hx
      rw [he, Spec.Array.ArrayOps.normEdge] at edge
      split_ifs at edge with h1 h2
      simp only [edgeInput, List.any_eq_true, decide_eq_true_eq, not_exists, not_and] at h1 h2
      have nan : nanFlag x.flags = false := Bool.eq_false_iff.mpr (h1 r hr x hx)
      have top : x.mag ≠ .posInf := h2 r hr x hx
      have inf : infFlag x.flags = false :=
        Bool.eq_false_iff.mpr fun h => top ((valid' r hr x hx).1 h)
      refine ⟨fun i => ?_, ?_⟩
      · simp only [nanFlag, infFlag, Bool.or_eq_false_iff] at nan inf
        fin_cases i <;> simp_all
      · cases hm : x.mag with
        | finite a => exact ⟨a, rfl⟩
        | posInf => exact absurd hm top
        | nan => exact absurd ((valid' r hr x hx).2.mp hm).1 (by simp [nan])
    have : answer.value = some (exactL2Norm univ (magnitudes ∘ shards.get)) := by
      simp only [List.mem_cons, List.not_mem_nil, or_false] at mem
      rcases mem with rfl | rfl
      · exact scaledL2Norm_eq_exact univ shards.get finite _ rfl
      · exact normState_finish_eq_exact univ shards.get finite _ rfl
    rw [this]
    exact congrArg some norm

/-- **`AsymmetricNormContract` for `l2_norm` and `norm_by`.** `total` says that the shards partition
the global array. -/
theorem norm_contract (valid : ∀ xs ∈ shards, ∀ x ∈ xs, x.Valid)
    (bounded : ∀ r, (calls r).Bounded)
    (total : ∀ r, (calls r).extra.prod * (calls r).shape.prod = ∑ s, (shards.get s).length) :
    ∀ result ∈ [l2Norm shards calls m, normBy shards calls m],
      AsymmetricNormContract (edgeInput univ shards.get) (fun x => x.mag.value ^ 2) shards
        (agreed calls m) result := by
  intro result mem
  refine ⟨fun _ _ _ => zero_iff shards, agreed_uniform calls m bounded, fun r => ?_⟩
  unfold agreed
  cases ok : prepareLayout calls m r with
  | error e =>
    simp only [List.mem_cons, List.not_mem_nil, or_false] at mem
    rcases mem with rfl | rfl <;> simp only [l2Norm, normBy, ok] <;> rfl
  | ok count =>
    have answers := norm_answer shards valid count
      ((prepareLayout_count calls m r count ok).trans (total r))
    simp only [List.mem_cons, List.not_mem_nil, or_false] at mem
    rcases mem with rfl | rfl
    · obtain ⟨edge, value⟩ := answers (normValuesReduce univ shards.get count) (by simp)
      simp only [l2Norm, ok]
      exact congrArg Except.ok (Prod.ext edge value)
    · obtain ⟨edge, value⟩ := answers (normStateFinish univ shards.get count) (by simp)
      simp only [normBy, ok]
      exact congrArg Except.ok (Prod.ext edge value)

/-- **`NormContract`**: all ranks leave this preflight with the same result, so the uniform form
holds too. -/
theorem norm_contract_uniform (valid : ∀ xs ∈ shards, ∀ x ∈ xs, x.Valid)
    (bounded : ∀ r, (calls r).Bounded)
    (square : ∀ r, (calls r).perm.length = (calls r).shape.length)
    (total : ∀ r, (calls r).extra.prod * (calls r).shape.prod = ∑ s, (shards.get s).length) :
    ∀ result ∈ [l2Norm shards calls m, normBy shards calls m],
      NormContract (agreed calls m 0) (edgeInput univ shards.get) (fun x => x.mag.value ^ 2) shards
        result := by
  have uniform (r) : agreed calls m r = agreed calls m 0 := by
    unfold agreed; rw [prepareLayout_same calls m bounded square r 0]
  intro result mem
  obtain ⟨zero, -, each⟩ := norm_contract shards calls m valid bounded total result mem
  exact ⟨fun ok => zero fun r => (uniform r).trans ok, fun r => by rw [each r, uniform r]⟩

end Norm

end PencilSpec.Algorithm.Array.Reductions
