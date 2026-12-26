import PencilSpecTests.Fixtures

namespace PencilSpecTests.ArrayOps

open PencilSpec.Spec.Array.Distribution
open PencilSpec.Spec.Array.Remap
open PencilSpec.Spec.Array.Transpose
open PencilSpec.Spec.Array.Collectives
open PencilSpec.Spec.Array.ArrayOps
open PencilSpec.Spec.Array.ArrayConstruction
open PencilSpec.Spec.Fft.FftApi
open PencilSpecTests.Fixtures

section ArrayOps

theorem extra_digits :
    (extraEquiv [2, 3] ⟨[1, 2], .cons (by decide) (.cons (by decide) .nil)⟩).val = 5 ∧
    extraColMajor [2, 3] [0, 1] ≠ 1 ∧ ¬ ValidExtra [0] [0] := by
  rw [extraEquiv_val]
  exact ⟨rfl, by decide, fun h => Nat.not_lt_zero _ (List.forall₂_cons.mp h).1⟩

private def originRank : Fin 1 → ℕ := fun _ => 0

private def squarePoint (x y : Fin 2) : Spatial square originRank :=
  ⟨fun a => if a = 0 then x.val else y.val, fun _ => Nat.zero_lt_succ 1,
    fun _ => by dsimp only; split <;> exact Fin.isLt _, fun _ => ⟨Nat.zero_le _, x.isLt⟩⟩

private def physical : Spatial square originRank ≃ Fin 4 :=
  let axes : Spatial square originRank ≃ Fin 2 × Fin 2 := {
    toFun g := (⟨g.val 1, g.property.2.1 1⟩, ⟨g.val 0, g.property.2.1 0⟩)
    invFun p := squarePoint p.2 p.1
    left_inv g := by ext i; fin_cases i <;> rfl
    right_inv _ := rfl }
  axes.trans finProdFinEquiv

theorem spatial_order : PublicSpatialLayoutContract (Equiv.refl _) physical := by
  refine ⟨fun _ => 0, fun _ => 2, fun _ => ⟨rfl, rfl⟩, fun _ _ => ⟨rfl, rfl⟩,
    extraColMajor [2, 2], fun _ _ => rfl, fun g => ?_⟩
  refine ⟨.cons (g.property.2.1 0) (.cons (g.property.2.1 1) .nil), ?_⟩
  change g.val 0 + 2 * g.val 1 = extraColMajor [2, 2] [g.val 0, g.val 1]
  simp [extraColMajor]

theorem wrong_spatial_order : ¬ PublicSpatialLayoutContract (Equiv.swap 0 1) physical := by
  rintro ⟨lo, size, decomp, free, offset, hoff, h⟩
  have hlo : lo 0 = 0 := (decomp 0).1
  have hs : size 1 = 2 := (free 1 (fun _ => by exact Fin.zero_ne_one)).2
  obtain ⟨valid, heq⟩ := h (squarePoint 1 0)
  rw [hoff _ valid] at heq
  have one : (physical (squarePoint 1 0)).val = 1 := rfl
  rw [one] at heq
  simp [List.ofFn_succ, squarePoint, hlo, hs] at heq

theorem grid_duplicate_values :
    LocalGridContract physical (fun _ => 2) (fun _ _ => 7) (some fun _ _ => 7) ∧
    ¬ LocalGridContract physical (fun _ => 1) (fun _ _ => 7) (some fun _ _ => 7) := by
  constructor
  · exact ⟨iff_of_false (by simp) (fun h => h rfl), by intro _ h; cases h; intros; rfl⟩
  · intro h
    have := h.1.mpr (fun heq => by have := congrFun heq 0; exact absurd this (by decide))
    contradiction

theorem lookup_owned_and_remote :
    ∃ L : LocalStorageLayout (Point square originRank []) 4 [].prod,
      StorageFactorization physical L ∧
      (∃ lookup, LocalLookupContract L (fun _ => 7) lookup ∧
        lookup (squarePoint 0 1).val [] = some 7) ∧
      ¬ LocalLookupContract L (fun _ => 7) (fun _ _ => some 7) := by
  classical
  obtain ⟨L, hL⟩ := factoredLayout_exists physical []
  refine ⟨L, hL, ⟨fun g e => if square.Owns originRank g ∧ ValidExtra [] e then some 7 else none,
    ?_, ite_eq_left ⟨(squarePoint 0 1).property, .nil⟩⟩, ?_⟩
  · intro g e v
    dsimp only
    split <;> simp_all [eq_comm]
  · intro h
    obtain ⟨bad, _⟩ := (h (fun _ => 2) [] 7).mp rfl
    exact (Nat.lt_irrefl 2) (bad.1.2.1 0)

theorem remote_valid_point :
    let other : Fin 1 → ℕ := fun _ => 1
    ∀ (L : LocalStorageLayout (Point square other []) 0 [].prod) (buf : Fin (0 * [].prod) → ℕ),
      ¬ LocalLookupContract L buf (fun _ _ => some 7) := by
  intro other L buf h
  obtain ⟨bad, _⟩ := (h (squarePoint 0 0).val [] 7).mp rfl
  exact absurd (bad.1.2.2 0).1 (by decide)

theorem external_view : ExternalViewLenContract 2 [3] 6 true ∧
    ¬ ExternalViewLenContract 2 [3] 7 true :=
  ⟨⟨fun _ => rfl, fun _ => rfl⟩, fun h => absurd (h.mp rfl) (by decide)⟩

theorem shared_order : ∃ L lookup,
    PublicLocalAccess (shape := []) (Equiv.refl _) physical L (fun _ => 7) lookup
      (fun _ => 2) (fun _ _ => 7) (some fun _ _ => 7) ∧
    ¬ PublicLocalAccess (Equiv.swap 0 1) physical L (fun _ => 7) lookup
      (fun _ => 2) (fun _ _ => 7) (some fun _ _ => 7) := by
  obtain ⟨L, slots, ⟨lookup, reads, _⟩, _⟩ := lookup_owned_and_remote
  exact ⟨L, lookup, ⟨spatial_order, slots, reads, grid_duplicate_values.1⟩,
    fun bad => wrong_spatial_order bad.spatial⟩

theorem wrong_grid_order :
    let swapped := physical.trans (Equiv.swap 1 2)
    let entries := fun i => (swapped.symm i).val
    LocalGridContract swapped (fun _ => 2) (fun _ j => j) (some entries) ∧
    ∃ L lookup, StorageFactorization (shape := []) physical L ∧
      LocalLookupContract L (fun _ => 7) lookup ∧
      ¬ PublicLocalAccess (Equiv.refl _) physical L (fun _ => 7) lookup
        (fun _ => 2) (fun _ j => j) (some entries) := by
  intro swapped entries
  obtain ⟨L, slots, ⟨lookup, reads, _⟩, _⟩ := lookup_owned_and_remote
  refine ⟨⟨iff_of_false (by simp) (fun h => h rfl), by intro _ h; cases h; intros; rfl⟩,
    L, lookup, slots, reads, ?_⟩
  intro bad
  have impossible : 0 = 1 := bad.entries.2 entries rfl 1 0
  contradiction

theorem view_write_slot :
    let p : Point square originRank [] := ⟨((squarePoint 0 1).val, []),
      (squarePoint 0 1).property, .nil⟩
    ∃ L : LocalStorageLayout (Point square originRank []) 4 [].prod,
      MutableViewWrite L p (fun _ => 0) (fun j => if j.val = 2 then 9 else 0) 9 ∧
      ¬ MutableViewWrite L p (fun _ => 0) (fun _ => 0) 9 := by
  intro p
  obtain ⟨L, slots⟩ := factoredLayout_exists physical []
  have hs : L.slot p = (⟨2, by decide⟩ : Fin (4 * [].prod)) := Fin.ext (slots p)
  refine ⟨L, ?_, ?_⟩
  · rw [MutableViewWrite, hs]
    funext j; fin_cases j <;> rfl
  · intro h
    have bad := congrFun h (L.slot p)
    rw [Function.update_self] at bad
    contradiction

variable {N M k : ℕ} (R : ManyRegistry N M k) (i : Fin k) (b : Buffer R ℕ)

theorem overwrite_after_poison :
    ∃ b', ManyStep R (.write .overwriteWith i (fun _ => 7)) .ok (.poisoned, b) (.valid i, b') ∧
      ∀ j, j.val < R.activeLen i → b' j = 7 := by
  obtain ⟨b', step⟩ := many_poisoned_recoverable_by_overwrite R b i (fun _ => 7)
  refine ⟨b', step, ?_⟩
  cases step with
  | write _ hw => intro j hj; rw [hw j, dite_eq_left hj]

theorem write_lifecycle :
    (manySystem R (α := ℕ)).Reachable (.poisoned, b) ∧
    ¬ (manySystem R).Allowed (.poisoned, b) (.writing ⟨0, R.nonempty⟩, b) := by
  let a : Fin k := ⟨0, R.nonempty⟩
  have start : (manySystem R).Reachable (.valid a, b) := (manySystem R).initial ⟨a, rfl⟩
  have guard : (manySystem R).Reachable (.writing a, b) :=
    (manySystem R).advance start ⟨_, _, .beginWrite⟩
  exact ⟨(manySystem R).advance guard ⟨_, _, .abort⟩, many_poisoned_cannot_begin R b b a⟩

theorem cannot_commit_poison : ¬ ManyStep R (.write .commitInPlaceWrite i (fun _ => 7))
    .ok (.poisoned, b) (.valid i, b) := many_poisoned_rejects_commit R b i _ _ _

theorem poison_access (out t) :
    ManyStep R .intoStorage .ok (.poisoned, b) (.poisoned, b) ∧
    ¬ ManyStep R .intoParts out (.poisoned, b) t ∧
    ¬ ManyStep R .activePencil out (.poisoned, b) t := by
  refine ⟨.intoStorage trivial, ?_, ?_⟩ <;> intro step <;> cases step

theorem writing_excludes_access (t : Many R ℕ) :
    ¬ ManyStep R .intoStorage .ok (.writing i, b) t ∧
    ¬ ManyStep R .findLayoutFail .preflightError (.writing i, b) t ∧
    ¬ ManyStep R (.overwriteWithErrOrUnwind i) .errorOrUnwind (.writing i, b) t := by
  refine ⟨?_, ?_, ?_⟩ <;> intro step <;> cases step <;> assumption

theorem layout_failure (a : Fin k) :
    ManyStep R .findLayoutFail .preflightError (.valid a, b) (.valid a, b) ∧
    ∀ t, ManyStep R .findLayoutFail .preflightError (.valid a, b) t → t = (.valid a, b) := by
  refine ⟨.findLayoutFail trivial, ?_⟩
  intro t step; cases step; rfl

theorem corrupted_tail (j : Fin R.storageLen) (hj : R.activeLen i ≤ j.val) :
    ¬ ManyStep R (.write .overwriteWith i (fun _ => 1)) .ok
      (.poisoned, fun _ => 0) (.valid i, fun _ => 1) := by
  intro step
  exact Nat.one_ne_zero (many_write_preserves_tail R step j hj)

/-- A second, balanced layout owns only the first row on rank zero. -/
private def half : PencilDist 2 1 where
  globalShape _ := 2
  grid _ := 2
  decomp _ := 1
  decomp_inj := fun _ _ _ => Subsingleton.elim _ _
  axisPart _ := remFirstPartition1D 2 2 (by decide)

private def firstRow : Spatial half originRank ≃ Fin 2 where
  toFun g := ⟨g.val 0, g.property.2.1 0⟩
  invFun x := ⟨fun a => if a = 0 then x.val else 0, fun _ => Nat.zero_lt_succ 1,
    fun _ => by dsimp only; split; exact x.isLt; exact Nat.zero_lt_succ 1,
    fun _ => ⟨Nat.zero_le _, Nat.zero_lt_succ 0⟩⟩
  left_inv g := by
    have hy : g.val 1 < 1 := (g.property.2.2 0).2
    ext a; fin_cases a
    · rfl
    · exact (Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ hy)).symm
  right_inv _ := rfl

private def registry : ManyRegistry 2 1 2 where
  nonempty := by decide
  layouts i := ⟨0, if i = 0 then square else half, Equiv.refl _⟩
  shared i j := by fin_cases i <;> fin_cases j <;> exact ⟨rfl, rfl, rfl⟩
  distinct := by
    intro i j h
    have heq := congrFun (congrArg Prod.fst h) 0
    fin_cases i <;> fin_cases j <;> first | rfl | exact absurd heq (by decide)
  coord := originRank
  valid i := by fin_cases i <;> exact fun _ => Nat.zero_lt_succ 1
  localLen i := if i = 0 then 4 else 2
  spatial i := by
    by_cases h : i = 0
    · simpa only [h, ↓reduceIte] using physical
    · simpa only [h, ↓reduceIte] using firstRow
  extraShape := []
  capacity := 8
  fits := by apply Finset.sup_le; intro i _; fin_cases i <;> decide

theorem concrete_tail :
    ¬ ManyStep registry (.write .overwriteWith 1 (fun _ => 1)) .ok
      (.poisoned, fun _ => 0) (.valid 1, fun _ => 1) := by
  have h : 4 ≤ registry.storageLen := registry.activeLen_le 0
  exact corrupted_tail registry 1 ⟨2, by omega⟩ (le_refl 2)

theorem failed_overwrite_tail :
    let failed := fun after => ManyStep registry (.overwriteWithErrOrUnwind 1) .errorOrUnwind
      (.valid 0, fun _ => 0) (.poisoned, after)
    failed (fun j => if j.val < 2 then 1 else 0) ∧ ¬ failed (fun _ => 1) := by
  intro failed
  have h : 4 ≤ registry.storageLen := registry.activeLen_le 0
  constructor
  · refine .failedOverwrite trivial ?_
    intro j hj; exact ite_eq_right (not_lt.mpr hj)
  · intro step
    cases step with
    | failedOverwrite _ tail => exact Nat.one_ne_zero (tail ⟨2, by omega⟩ (le_refl 2))

private def operand (id : ℕ) (shape : List ℕ) : Operand 2 1 :=
  ⟨⟨id, square, Equiv.refl _⟩, shape⟩

theorem broadcast_empty : BroadcastCompatible [1] [0] ∧ ¬ BroadcastCompatible [0] [1] := by
  exact ⟨.cons (.inr rfl) .nil, fun h => absurd (List.forall₂_cons.mp h).1 (by decide)⟩

theorem left_cannot_broadcast : ¬ InPlaceLeft (operand 0 [1]) (operand 0 [2]) := by
  intro h; exact absurd h.2 (by decide)

private def mismatches (i : Fin 2) := if i = 0 then operand 0 [3] else operand 1 [2]

theorem pointwise_priority :
    validationError .layoutsFirst mismatches (operand 0 [2]) = some (.layout none) ∧
    validationError (.perInput 1) mismatches (operand 0 [2]) = some (.extent (some 1) 0 3 2) ∧
    validationError (.perInput 0) mismatches (operand 0 [2]) ≠ none := by
  simp [validationError, List.finRange_succ, List.findSome?, mismatches, SameLayout, operand]
  exact ⟨rfl, (by intro h; cases h)⟩

theorem indexed_rhs : PublicPointwiseOrder .three true 2 (.perInput 1) ∧
    ¬ PublicPointwiseOrder .three true 2 (.perInput 0) ∧
    PublicPointwiseOrder .many true 2 (.perInput 0) ∧
    validationError (.perInput 0) (k := 0) Fin.elim0 (operand 0 []) = some .emptyInputs :=
  ⟨.threeInPlace, (by intro h; cases h), .many, rfl⟩

theorem pointwise_values :
    PointwiseContract (A := fun _ : Fin 1 => ℕ) .many (.perInput 0) (fun _ => operand 0 [1])
      (operand 0 [2]) none originRank (fun _ _ e => e.headD 9) (fun _ xs => xs 0 + 1)
      (fun _ _ => 5) (fun _ _ => 1) none := by
  refine ⟨.many, by simp, ?_, by decide, fun _ => ⟨?_, .cons (.inr rfl) .nil⟩, ?_⟩
  · simp [validationError, List.finRange_succ, SameLayout, operand]
    rfl
  · exact ⟨rfl, rfl, rfl, rfl, rfl⟩
  · intro g _ e he
    cases he with | cons _ _ => rfl

private def inPlaceSum (v : ℕ) : Prop :=
  PointwiseContract (A := fun _ : Fin 1 => ℕ) .two .layoutsFirst (fun _ => operand 0 [])
    (operand 0 []) (some (operand 0 [])) originRank (fun _ _ _ => 3)
    (fun old xs => old.getD 0 + xs 0) (fun _ _ => 5) (fun _ _ => v) none

theorem old_left_value : inPlaceSum 8 ∧ ¬ inPlaceSum 3 := by
  constructor
  · refine ⟨.twoInPlace, ?_, ?_, by decide, fun _ => ⟨?_, .nil⟩, fun _ _ _ _ => rfl⟩
    · intro l h; cases h; exact ⟨⟨rfl, rfl, rfl, rfl, rfl⟩, rfl⟩
    · simp [validationError, List.finRange_succ, SameLayout, operand]; rfl
    · exact ⟨rfl, rfl, rfl, rfl, rfl⟩
  · intro h
    have bad : 3 = 8 := h.2.2.2.2.2 _ (squarePoint 0 0).property [] .nil
    contradiction

theorem invalid_layout_preserves_output :
    ¬ PointwiseContract (A := fun _ : Fin 1 => ℕ) .many (.perInput 0) (fun _ => operand 1 [2])
      (operand 0 [2]) none originRank (fun _ _ _ => 1) (fun _ xs => xs 0)
      (fun _ _ => 5) (fun _ _ => 1) (some (.layout (some 0))) := by
  intro h
  have heq : (fun _ : Fin 2 → ℕ => fun _ : List ℕ => 1) = (fun _ _ => 5) := h.2.2.2
  exact absurd (congrFun (congrFun heq (fun _ => 0)) []) (by decide)

theorem norm_precedence : normEdge ⟨true, true, false⟩ = .nan ∧
    normEdge ⟨true, true, false⟩ ≠ .posInf ∧ normEdge ⟨false, true, false⟩ = .posInf ∧
    normEdge ⟨false, false, true⟩ = .zero ∧ normEdge ⟨false, false, false⟩ = .finitePos :=
  ⟨rfl, (by intro h; cases h), rfl, rfl, rfl⟩

theorem norm_preflight :
    NormContract (.error 3) ⟨false, false, true⟩ (fun _ : ℕ => 0) [[], []]
      (fun _ => .error 3) ∧
    ¬ NormContract (.error 3) ⟨false, false, true⟩ (fun _ : ℕ => 0) [[], []]
      (fun _ => .ok (.zero, some 0)) := by
  exact ⟨⟨by simp, fun _ => rfl⟩, fun h => by cases h.2 0⟩

theorem finite_norm :
    let valid := fun zero edge (value : ℝ) =>
      NormContract (Err := Unit) (.ok ()) ⟨false, false, zero⟩ realSquare [[2], []]
        (fun _ => .ok (edge, some value))
    valid false .finitePos 2 ∧ ¬ valid false .finitePos 4 ∧ ¬ valid true .zero 0 := by
  intro valid
  have h : normSq realSquare [[2], []] = realSquare 2 := by
    simp [normSq, foldShards, foldMonoid]
  have hn : finiteNorm realSquare [[2], []] = 2 := by
    rw [finiteNorm, h]; exact Real.sqrt_sq (by norm_num)
  have nz : normSq realSquare [[2], []] ≠ 0 := by
    intro hz; simp [finiteNorm, hz] at hn
  refine ⟨⟨fun _ _ _ => by simp [nz], fun _ => ?_⟩, ?_, ?_⟩
  · simp [normEdge, hn]; rfl
  · intro bad
    have heq := bad.2 0
    norm_num [normEdge, hn, Except.map] at heq
  · intro bad
    exact nz ((bad.1 rfl rfl rfl).mp rfl)

theorem rank_ordered_map :
    MapReduceContract (Err := Unit) (.ok ()) (fun x => [x]) (· ++ ·) [] [[1], [2]]
      (fun _ => .ok [1, 2]) ∧
    ¬ MapReduceContract (Err := Unit) (.ok ()) (fun x => [x]) (· ++ ·) [] [[1], [2]]
      (fun _ => .ok [2, 1]) := by
  exact ⟨fun _ => rfl, fun h => by cases h 0⟩

end ArrayOps

end PencilSpecTests.ArrayOps
