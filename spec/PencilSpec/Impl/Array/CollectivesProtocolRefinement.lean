import Aeneas
import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Array.Collectives
import PencilSpec.Algorithm.Array.FloatCollectives
import PencilSpec.Impl.ArrayControlKernel
import PencilSpec.Impl.PreflightKernel
import PencilSpec.Impl.ScalarKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Array.ArrayControlKernelRefinement
import PencilSpec.Impl.Array.CheckedSumRefinement
import PencilSpec.Impl.Array.CollectiveDecisionRefinement
import PencilSpec.Impl.Array.HeaderGateRefinement

/-!
# Collective reductions and float-sum resolution composed under `MpiSemantics`

Refines the reduction and float-collective definitions of `Algorithm.Array.Collectives.Reduction`
and `Algorithm.Array.FloatCollectives` (`global_sum`, `global_min`, `global_max`, `all`, `any`,
`mapped_extreme_layout`, `resolve_complex_sum` in `collectives.rs`):
- `complexSumResolve_final`: `resolve_complex_sum` calls `resolve_sum_nonfinite` on flags `0..2`
  (`re`) and `3..5` (`im`), refining `FloatCollectives.complexSumResolve`.
- `hasNan_final`: `ExtremeState::push` folds per-element flags with `merge_nonfinite_flags`,
  `collective_flags` runs `MPI_Allreduce(MAX, u32, 6)` yielding `FloatCollectives.hasNan`, and
  `extreme_outcome` resolves `FloatCollectives.finishExtreme`.
- `globalAny_final` / `globalAll_final`: `by_truth_layout` maps each rank's local Boolean through
  `truth_word`, runs `MPI_Allreduce(MAX/MIN, i32, 1)`, and decodes through `truth_from_word`,
  refining `Collectives.Reduction.globalAny` and `Collectives.Reduction.globalAll`.
- `extreme_final` / `globalMin_final` / `globalMax_final`: `mapped_extreme_layout` /
  `ExtremeState` folds local extrema and zero non-finite flags, runs `MPI_Allreduce(MIN/MAX)` and
  `MPI_Allreduce(MAX, u32, 6)`, and resolves emptiness with `extreme_outcome`, refining
  `Collectives.Reduction.{extreme, globalMin, globalMax}`.
- `rankResult_final` / `twoStage_final`: integer `global_sum` (`i32` / `i64`) composes local
  `checked_sum_*`, `agree_sum_result`'s gate and overflow `MPI_Allreduce(MAX, i32, 1)`,
  `prepare_integer_collective_sum`'s reservation gate, `MPI_Allgather` into the received partials
  buffer, and the post-gather `checked_sum_*` fold (returning `none` / `IntegerOverflow` on
  post-gather overflow with no further MPI calls).
-/

namespace PencilSpec.Impl.Array.CollectivesProtocolRefinement

open Aeneas Aeneas.Std Result
open Finset
open PencilSpec.Algorithm
open PencilSpec.Algorithm.Array.Collectives.Reduction
open PencilSpec.Algorithm.Array.FloatCollectives
open PencilSpec.Impl.ArrayControlKernel
open PencilSpec.Impl.PreflightKernel
open PencilSpec.Impl.ScalarKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.Array.ArrayControlKernelRefinement
open PencilSpec.Impl.Array.CheckedSumRefinement
open PencilSpec.Impl.Array.CollectiveDecisionRefinement
open PencilSpec.Impl.Array.HeaderGateRefinement

variable {k : ℕ} [NeZero k]

abbrev Flags := Std.Array Std.U32 6#usize

/-- `[0u32; 6]`, the initial non-finite flag buffer of `ExtremeState::new`. -/
def zeroFlags : Flags := Array.make 6#usize [0#u32, 0#u32, 0#u32, 0#u32, 0#u32, 0#u32] (by simp)

/-- The six `u32` flag words as `ℤ` lanes for `MpiSemantics`. -/
def wireFlags (f : Flags) : List ℤ := f.val.map fun x => (x.val : ℤ)

private lemma wireFlags_length (f : Flags) : (wireFlags f).length = 6 := by
  simp [wireFlags, f.property]

private lemma wireFlags_getD (f : Flags) (i : ℕ) :
    (wireFlags f).getD i 0 = ((f.val[i]!).val : ℤ) := by
  unfold wireFlags
  rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem!_eq_getElem?_getD]
  cases f.val[i]? <;> rfl

private lemma fold_merge_nonfinite_flags (fs : List Flags) :
    ∃ out : Flags, fs.foldlM merge_nonfinite_flags zeroFlags = ok out ∧
      ∀ i : Fin 6, decide ((out.val[i.val]!).val ≠ 0) =
        fs.any fun f => decide ((f.val[i.val]!).val ≠ 0) := by
  suffices h : ∀ (acc : Flags) (rest : List Flags),
      ∃ out : Flags, rest.foldlM merge_nonfinite_flags acc = ok out ∧
        ∀ i : Fin 6, decide ((out.val[i.val]!).val ≠ 0) =
          (decide ((acc.val[i.val]!).val ≠ 0) ||
            rest.any fun f => decide ((f.val[i.val]!).val ≠ 0)) by
    obtain ⟨out, hok, hbits⟩ := h zeroFlags fs
    refine ⟨out, hok, fun i => ?_⟩
    have hz : ((zeroFlags.val[i.val]!).val) = 0 := by
      fin_cases i <;> rfl
    have hb := hbits i
    rw [hz] at hb
    simpa using hb
  intro acc rest
  induction rest generalizing acc with
  | nil => exact ⟨acc, rfl, fun i => by simp⟩
  | cons f rest ih =>
    obtain ⟨_, _, _, _, _, m, hm, hto, -⟩ := merge_nonfinite_flags_monoid acc f zeroFlags
    obtain ⟨out, hok, hbits⟩ := ih m
    refine ⟨out, by simp [List.foldlM_cons, hm, hok], fun i => ?_⟩
    have hm' : decide ((m.val[i.val]!).val ≠ 0) =
        (decide ((acc.val[i.val]!).val ≠ 0) || decide ((f.val[i.val]!).val ≠ 0)) := by
      have := congrFun hto i
      simpa [toFlags] using this
    rw [hbits i, hm', List.any_cons, Bool.or_assoc]

/-! ## `FloatCollectives.complexSumResolve` -/

/-- **`FloatCollectives.complexSumResolve`** (`global_sum` -> `resolve_complex_sum` ->
`resolve_sum_component` -> `resolve_sum_nonfinite`): applying `resolve_sum_nonfinite` to
`(flags[0], flags[1], flags[2])` for the real component and `(flags[3], flags[4], flags[5])` for
the imaginary component produces `complexSumResolve` on every reduced complex value and flag
array. -/
theorem complexSumResolve_final (flags : Flags) :
    ∃ oRe oIm,
      resolve_sum_nonfinite (flags.val[0]!) (flags.val[1]!) (flags.val[2]!) = ok oRe ∧
      resolve_sum_nonfinite (flags.val[3]!) (flags.val[4]!) (flags.val[5]!) = ok oIm ∧
      ∀ reduced : ComplexSumVal,
        (⟨applyOutcome oRe reduced.re, applyOutcome oIm reduced.im⟩ : ComplexSumVal) =
          complexSumResolve reduced (wordFlags flags) := by
  obtain ⟨oRe, hRe, hReSpec⟩ :=
    resolve_sum_nonfinite_refines_floatCollectives (flags.val[0]!) (flags.val[1]!) (flags.val[2]!)
  obtain ⟨oIm, hIm, hImSpec⟩ :=
    resolve_sum_nonfinite_refines_floatCollectives (flags.val[3]!) (flags.val[4]!) (flags.val[5]!)
  refine ⟨oRe, oIm, hRe, hIm, fun reduced => ?_⟩
  simp only [complexSumResolve, wordFlags]
  exact congrArg₂ ComplexSumVal.mk (hReSpec reduced.re) (hImSpec reduced.im)

/-! ## `FloatCollectives.hasNan` -/

private lemma any_nan_of_forall₂ {fs : List Flags} {xs : List ExtFloat}
    (h : List.Forall₂ (fun f v => ((f.val[0]!).val ≠ 0) ↔ v = .nan) fs xs) :
    ((fs.any fun f => decide ((f.val[0]!).val ≠ 0)) = true) ↔ ExtFloat.nan ∈ xs := by
  induction h with
  | nil => simp
  | cons h1 _ ih =>
    simp only [List.any_cons, Bool.or_eq_true, decide_eq_true_eq, List.mem_cons, h1, ih]
    constructor <;> rintro (h | h)
    · exact Or.inl h.symm
    · exact Or.inr h
    · exact Or.inl h.symm
    · exact Or.inr h

private lemma allreduceMax_flag0 (sem : MpiSemantics k) (localFlags : Fin k → Flags)
    (r : Fin k) (reduced : Flags)
    (hred : wireFlags reduced = sem.allreduceMax (fun s => wireFlags (localFlags s)) r) :
    decide ((reduced.val[0]!).val ≠ 0) =
      decide (∃ s : Fin k, ((localFlags s).val[0]!).val ≠ 0) := by
  rw [sem.allreduceMax_lanes 6 _ (fun s => wireFlags_length (localFlags s))] at hred
  have hget := congrArg (fun l => l.getD 0 0) hred
  simp only [wireFlags_getD] at hget
  rw [List.getD_eq_getElem?_getD, List.getElem?_ofFn, dite_eq_left (by decide : 0 < 6),
    Option.getD_some, Fin.val_mk] at hget
  have hlane : (reduced.val[0]!).val =
      univ.sup' univ_nonempty (fun s => ((localFlags s).val[0]!).val) := by
    rw [sup'_cast (fun s => ((localFlags s).val[0]!).val)] at hget
    exact Int.ofNat.inj hget
  rw [hlane, decide_eq_decide]
  constructor
  · intro hne
    by_contra hnone
    push Not at hnone
    have hzero : univ.sup' univ_nonempty (fun s => ((localFlags s).val[0]!).val) = 0 :=
      Nat.le_zero.mp (Finset.sup'_le univ_nonempty _ fun s _ => Nat.le_zero.mpr (hnone s))
    exact hne hzero
  · rintro ⟨s, hs⟩
    have hle : ((localFlags s).val[0]!).val ≤
        univ.sup' univ_nonempty (fun t => ((localFlags t).val[0]!).val) :=
      Finset.le_sup' (fun t => ((localFlags t).val[0]!).val) (mem_univ s)
    omega

/-- **`FloatCollectives.hasNan`** (`global_min` -> `mapped_extreme_layout` ->
`ExtremeState::{push, finish}` -> `merge_nonfinite_flags`, `collective_flags`, `extreme_outcome`):
folding each rank's element flags with `merge_nonfinite_flags` and reducing across ranks via
`MPI_Allreduce(MAX, u32, 6)` sets word 0 iff `hasNan univ shards` holds, and `extreme_outcome`
resolves `finishExtreme` with that flag. -/
theorem hasNan_final (sem : MpiSemantics k)
    (shards : Fin k → List ExtFloat) (rawFlags : Fin k → List Flags)
    (hmatch : ∀ s, List.Forall₂ (fun f v => ((f.val[0]!).val ≠ 0) ↔ v = .nan)
      (rawFlags s) (shards s))
    (globalCount : Std.Usize) (r : Fin k) :
    ∃ localFlags : Fin k → Flags,
      (∀ s, (rawFlags s).foldlM merge_nonfinite_flags zeroFlags = ok (localFlags s)) ∧
      ∀ reduced : Flags,
        wireFlags reduced = sem.allreduceMax (fun s => wireFlags (localFlags s)) r →
        decide ((reduced.val[0]!).val ≠ 0) = hasNan univ shards ∧
        ∃ o, extreme_outcome globalCount (reduced.val[0]!) = ok o ∧
          ∀ reducedVal,
            applyExtreme o reducedVal =
              finishExtreme globalCount.val (hasNan univ shards) reducedVal := by
  choose localFlags hfold hbits using fun s => fold_merge_nonfinite_flags (rawFlags s)
  have hloc : ∀ s, (((localFlags s).val[0]!).val ≠ 0) ↔ ExtFloat.nan ∈ shards s := fun s => by
    have h0 : decide (((localFlags s).val[0]!).val ≠ 0) =
        (rawFlags s).any fun f => decide ((f.val[0]!).val ≠ 0) := hbits s 0
    have hdec : (((localFlags s).val[0]!).val ≠ 0) ↔
        decide (((localFlags s).val[0]!).val ≠ 0) = true := decide_eq_true_iff.symm
    rw [hdec, h0]
    exact any_nan_of_forall₂ (hmatch s)
  refine ⟨localFlags, hfold, fun reduced hred => ?_⟩
  have hnan : decide ((reduced.val[0]!).val ≠ 0) = hasNan univ shards := by
    rw [allreduceMax_flag0 sem localFlags r reduced hred]
    unfold hasNan
    simp only [mem_univ, true_and, decide_eq_decide, hloc]
  obtain ⟨o, ho, happ⟩ := finishExtreme_final globalCount (reduced.val[0]!)
  exact ⟨hnan, o, ho, fun reducedVal => by rw [happ reducedVal, hnan]⟩

/-! ## `Collectives.Reduction.globalAny` and `globalAll` -/

private lemma truth_word_spec (b : Bool) :
    ∃ w : Std.I32, truth_word b = ok w ∧ w.val = (b.toNat : ℤ) := by
  cases b
  · exact ⟨0#i32, rfl, rfl⟩
  · exact ⟨1#i32, rfl, rfl⟩

private lemma truth_from_word_spec (w : Std.I32) :
    truth_from_word w = ok (decide (w.val ≠ 0)) := by
  unfold truth_from_word
  by_cases h : w.val = 0
  · have hw : w = 0#i32 := IScalar.eq_of_val_eq (j := 0#i32) (by simpa using h)
    simp [hw]
  · have hw : w ≠ 0#i32 := fun e => h (by simp [e])
    simp [hw, h]

private lemma allreduceMax_single (sem : MpiSemantics k) (f : Fin k → ℤ) (r : Fin k) (v : ℤ)
    (h : [v] = sem.allreduceMax (fun s => [f s]) r) :
    v = univ.sup' univ_nonempty f := by
  rw [sem.allreduceMax_lanes 1 _ (fun _ => rfl)] at h
  have hget := congrArg (fun l => l.getD 0 0) h
  simpa using hget

private lemma allreduceMin_single (sem : MpiSemantics k) (f : Fin k → ℤ) (r : Fin k) (v : ℤ)
    (h : [v] = sem.allreduceMin (fun s => [f s]) r) :
    v = univ.inf' univ_nonempty f := by
  rw [sem.allreduceMin_lanes 1 _ (fun _ => rfl)] at h
  have hget := congrArg (fun l => l.getD 0 0) h
  simpa using hget

/-- **`Collectives.Reduction.globalAny`** (`any` -> `by_truth_layout` -> `truth_word`,
`MPI_Allreduce(MAX, i32, 1)`, `truth_from_word`): mapping each rank's local disjunction through
`truth_word`, reducing by `MPI_Allreduce(MAX, i32, 1)`, and decoding through `truth_from_word`
computes `globalAny (List.ofFn shards)`. -/
theorem globalAny_final (sem : MpiSemantics k) (shards : Fin k → List Bool) (r : Fin k) :
    ∃ words : Fin k → Std.I32,
      (∀ s, truth_word ((shards s).any id) = ok (words s)) ∧
      ∀ reduced : Std.I32,
        [reduced.val] = sem.allreduceMax (fun s => [(words s).val]) r →
        truth_from_word reduced = ok (globalAny (List.ofFn shards)) := by
  choose words hword hval using fun s => truth_word_spec ((shards s).any id)
  refine ⟨words, hword, fun reduced hred => ?_⟩
  have hget := allreduceMax_single sem (fun s => (words s).val) r reduced.val hred
  have hfun : (fun s : Fin k => (words s).val) = fun s => (((shards s).any id).toNat : ℤ) :=
    funext hval
  rw [hfun, sup'_cast] at hget
  rw [truth_from_word_spec]
  congr 1
  rw [hget]
  unfold globalAny
  apply Bool.eq_iff_iff.mpr
  rw [decide_eq_true_eq, Nat.cast_ne_zero, List.any_eq_true]
  constructor
  · intro hne
    by_contra hnone
    push Not at hnone
    have hzero : univ.sup' univ_nonempty (fun s => ((shards s).any id).toNat) = 0 :=
      Nat.le_zero.mp (Finset.sup'_le univ_nonempty _ fun s _ => by
        have hs : (shards s).any id = false :=
          Bool.eq_false_iff.mpr (hnone (shards s) (List.mem_ofFn.mpr ⟨s, rfl⟩))
        simp [hs])
    exact hne hzero
  · rintro ⟨xs, hxs, hs⟩
    obtain ⟨s, rfl⟩ := List.mem_ofFn.mp hxs
    have hle : 1 ≤ univ.sup' univ_nonempty (fun t => ((shards t).any id).toNat) := by
      have h1 : ((shards s).any id).toNat = 1 := by simp [hs]
      rw [← h1]
      exact Finset.le_sup' (fun t => ((shards t).any id).toNat) (mem_univ s)
    omega

/-- **`Collectives.Reduction.globalAll`** (`all` -> `by_truth_layout` -> `truth_word`,
`MPI_Allreduce(MIN, i32, 1)`, `truth_from_word`): mapping each rank's local conjunction through
`truth_word`, reducing by `MPI_Allreduce(MIN, i32, 1)`, and decoding through `truth_from_word`
computes `globalAll (List.ofFn shards)`. -/
theorem globalAll_final (sem : MpiSemantics k) (shards : Fin k → List Bool) (r : Fin k) :
    ∃ words : Fin k → Std.I32,
      (∀ s, truth_word ((shards s).all id) = ok (words s)) ∧
      ∀ reduced : Std.I32,
        [reduced.val] = sem.allreduceMin (fun s => [(words s).val]) r →
        truth_from_word reduced = ok (globalAll (List.ofFn shards)) := by
  choose words hword hval using fun s => truth_word_spec ((shards s).all id)
  refine ⟨words, hword, fun reduced hred => ?_⟩
  have hget := allreduceMin_single sem (fun s => (words s).val) r reduced.val hred
  have hfun : (fun s : Fin k => (words s).val) = fun s => (((shards s).all id).toNat : ℤ) :=
    funext hval
  rw [hfun, inf'_cast] at hget
  rw [truth_from_word_spec]
  congr 1
  rw [hget]
  unfold globalAll
  apply Bool.eq_iff_iff.mpr
  rw [decide_eq_true_eq, Nat.cast_ne_zero, List.all_eq_true]
  constructor
  · intro hne xs hxs
    obtain ⟨s, rfl⟩ := List.mem_ofFn.mp hxs
    by_contra hf
    have hs : (shards s).all id = false := Bool.eq_false_iff.mpr hf
    have hle : univ.inf' univ_nonempty (fun t => ((shards t).all id).toNat) ≤ 0 := by
      have h0 : ((shards s).all id).toNat = 0 := by simp [hs]
      rw [← h0]
      exact Finset.inf'_le (fun t => ((shards t).all id).toNat) (mem_univ s)
    omega
  · intro hall
    have hge : 1 ≤ univ.inf' univ_nonempty (fun t => ((shards t).all id).toNat) :=
      Finset.le_inf' univ_nonempty _ fun s _ => by
        have hs : (shards s).all id = true := hall (shards s) (List.mem_ofFn.mpr ⟨s, rfl⟩)
        simp [hs]
    omega

/-! ## `Collectives.Reduction.extreme`, `globalMin`, `globalMax` -/

/-- What `ExtremeState::finish` returns for each `ExtremeOutcome` on an ordered scalar `α`. -/
def applyOrderedExtreme {α : Type} (nanVal : α) : ExtremeOutcome → α → Option α
  | .Empty, _ => none
  | .Nan, _ => some nanVal
  | .UseReduced, reduced => some reduced

private lemma foldl_min_of_ident {α : Type} [LinearOrder α] (ident : α)
    (hident : ∀ a : α, min a ident = a) (acc : α) (xs : List α) :
    xs.foldl min acc = min acc (xs.foldl min ident) := by
  induction xs generalizing acc with
  | nil => simp [hident]
  | cons x xs ih =>
    simp only [List.foldl_cons]
    rw [ih (min acc x), ih (min ident x)]
    have hix : min ident x = x := by rw [min_comm, hident]
    rw [hix, min_assoc]

private lemma foldl_max_of_ident {α : Type} [LinearOrder α] (ident : α)
    (hident : ∀ a : α, max a ident = a) (acc : α) (xs : List α) :
    xs.foldl max acc = max acc (xs.foldl max ident) := by
  induction xs generalizing acc with
  | nil => simp [hident]
  | cons x xs ih =>
    simp only [List.foldl_cons]
    rw [ih (max acc x), ih (max ident x)]
    have hix : max ident x = x := by rw [max_comm, hident]
    rw [hix, max_assoc]

private lemma foldl_min_eq_inf' {α : Type} [LinearOrder α] (ident : α)
    (hident : ∀ a : α, min a ident = a) (f : Fin k → α) :
    (List.ofFn f).foldl min ident = univ.inf' univ_nonempty f := by
  have hle : ∀ y : α, y ≤ (List.ofFn f).foldl min ident ↔ y ≤ univ.inf' univ_nonempty f := by
    intro y
    rw [Finset.le_inf'_iff]
    have hfold : ∀ (acc : α) (xs : List α), y ≤ xs.foldl min acc ↔ y ≤ acc ∧ ∀ x ∈ xs, y ≤ x := by
      intro acc xs
      induction xs generalizing acc with
      | nil => simp
      | cons x xs ih =>
        simp only [List.foldl_cons, ih, le_min_iff, List.mem_cons, forall_eq_or_imp, and_assoc]
    rw [hfold]
    have hyid : ∀ x, y ≤ x → y ≤ ident := fun x hx => le_trans hx (by
      have := hident x; exact min_eq_left_iff.mp this)
    constructor
    · rintro ⟨_, hall⟩ s _
      exact hall (f s) (List.mem_ofFn.mpr ⟨s, rfl⟩)
    · intro hall
      refine ⟨hyid (f 0) (hall 0 (mem_univ 0)), fun x hx => ?_⟩
      obtain ⟨s, rfl⟩ := List.mem_ofFn.mp hx
      exact hall s (mem_univ s)
  exact le_antisymm ((hle _).1 le_rfl) ((hle _).2 le_rfl)

private lemma foldl_max_eq_sup' {α : Type} [LinearOrder α] (ident : α)
    (hident : ∀ a : α, max a ident = a) (f : Fin k → α) :
    (List.ofFn f).foldl max ident = univ.sup' univ_nonempty f := by
  have hle : ∀ y : α, (List.ofFn f).foldl max ident ≤ y ↔ univ.sup' univ_nonempty f ≤ y := by
    intro y
    rw [Finset.sup'_le_iff]
    have hfold : ∀ (acc : α) (xs : List α), xs.foldl max acc ≤ y ↔ acc ≤ y ∧ ∀ x ∈ xs, x ≤ y := by
      intro acc xs
      induction xs generalizing acc with
      | nil => simp
      | cons x xs ih =>
        simp only [List.foldl_cons, ih, max_le_iff, List.mem_cons, forall_eq_or_imp, and_assoc]
    rw [hfold]
    have hyid : ∀ x, x ≤ y → ident ≤ y := fun x hx => le_trans (by
      have := hident x; exact max_eq_left_iff.mp this) hx
    constructor
    · rintro ⟨_, hall⟩ s _
      exact hall (f s) (List.mem_ofFn.mpr ⟨s, rfl⟩)
    · intro hall
      refine ⟨hyid (f 0) (hall 0 (mem_univ 0)), fun x hx => ?_⟩
      obtain ⟨s, rfl⟩ := List.mem_ofFn.mp hx
      exact hall s (mem_univ s)
  exact le_antisymm ((hle _).2 le_rfl) ((hle _).1 le_rfl)

private lemma mono_inf' {α : Type} [LinearOrder α] (toInt : α → ℤ)
    (hmono : ∀ a b, a ≤ b ↔ toInt a ≤ toInt b) (f : Fin k → α) :
    toInt (univ.inf' univ_nonempty f) = univ.inf' univ_nonempty (fun s => toInt (f s)) := by
  apply le_antisymm
  · exact Finset.le_inf' univ_nonempty _ fun s _ => (hmono _ _).1 (Finset.inf'_le f (mem_univ s))
  · obtain ⟨s, -, hs⟩ := Finset.exists_mem_eq_inf' univ_nonempty (fun s => toInt (f s))
    rw [hs]
    exact (hmono _ _).1 (Finset.le_inf' univ_nonempty _ fun t _ =>
      (hmono _ _).2 (hs ▸ Finset.inf'_le (fun u => toInt (f u)) (mem_univ t)))

private lemma mono_sup' {α : Type} [LinearOrder α] (toInt : α → ℤ)
    (hmono : ∀ a b, a ≤ b ↔ toInt a ≤ toInt b) (f : Fin k → α) :
    toInt (univ.sup' univ_nonempty f) = univ.sup' univ_nonempty (fun s => toInt (f s)) := by
  apply le_antisymm
  · obtain ⟨s, -, hs⟩ := Finset.exists_mem_eq_sup' univ_nonempty (fun s => toInt (f s))
    rw [hs]
    exact (hmono _ _).1 (Finset.sup'_le univ_nonempty _ fun t _ =>
      (hmono _ _).2 (hs ▸ Finset.le_sup' (fun u => toInt (f u)) (mem_univ t)))
  · exact Finset.sup'_le univ_nonempty _ fun s _ => (hmono _ _).1 (Finset.le_sup' f (mem_univ s))

private lemma mono_inj {α : Type} [LinearOrder α] (toInt : α → ℤ)
    (hmono : ∀ a b, a ≤ b ↔ toInt a ≤ toInt b) {a b : α} (h : toInt a = toInt b) : a = b :=
  le_antisymm ((hmono a b).2 (le_of_eq h)) ((hmono b a).2 (le_of_eq h.symm))

omit [NeZero k] in
private lemma blocks_foldl_eq_ofFn {α : Type} (op : α → α → α) (ident : α) (blocks : Fin k → List α) :
    (List.ofFn blocks).foldl (fun acc block => op acc (block.foldl op ident)) ident =
      (List.ofFn fun s => (blocks s).foldl op ident).foldl op ident := by
  have hmap : List.ofFn (fun s => (blocks s).foldl op ident) =
      (List.ofFn blocks).map (fun block => block.foldl op ident) := by
    simp [List.map_ofFn, Function.comp_def]
  rw [hmap, List.foldl_map]

/-- **`Collectives.Reduction.extreme`** (`mapped_extreme_layout` -> `ExtremeState::{push, finish}` ->
`OrderedScalar::collective_extreme`, `merge_nonfinite_flags`, `collective_flags`, `extreme_outcome`):
on NaN-free ordered scalars embedded monotonically in `ℤ` (integers `i32`/`i64`), folding each
rank's block from its identity (`i32::MAX`/`i64::MAX` for min, `i32::MIN`/`i64::MIN` for max),
reducing via `MPI_Allreduce(MIN/MAX)` and `MPI_Allreduce(MAX, u32, 6)`, and resolving emptiness
via `extreme_outcome` computes `Collectives.Reduction.extreme`. -/
theorem extreme_final {α : Type} [LinearOrder α] (sem : MpiSemantics k) (minimum : Bool)
    (toInt : α → ℤ) (hmono : ∀ a b, a ≤ b ↔ toInt a ≤ toInt b)
    (ident : α) (hident : ∀ a : α, (if minimum then min a ident else max a ident) = a)
    (blocks : Fin k → List α) (rawFlags : Fin k → List Flags)
    (hnoNan : ∀ s, ∀ f ∈ rawFlags s, (f.val[0]!).val = 0)
    (globalCount : Std.Usize) (hcnt : globalCount.val = (List.ofFn blocks).flatten.length)
    (nanVal : α) (r : Fin k) :
    let op : α → α → α := if minimum then min else max
    let localVal : Fin k → α := fun s => (blocks s).foldl op ident
    ∃ localFlags : Fin k → Flags,
      (∀ s, (rawFlags s).foldlM merge_nonfinite_flags zeroFlags = ok (localFlags s)) ∧
      ∀ (reduced : α) (reducedFlags : Flags),
        [toInt reduced] = (if minimum
          then sem.allreduceMin (fun s => [toInt (localVal s)]) r
          else sem.allreduceMax (fun s => [toInt (localVal s)]) r) →
        wireFlags reducedFlags = sem.allreduceMax (fun s => wireFlags (localFlags s)) r →
        ∃ o, extreme_outcome globalCount (reducedFlags.val[0]!) = ok o ∧
          applyOrderedExtreme nanVal o reduced = extreme op ident (List.ofFn blocks) := by
  intro op localVal
  choose localFlags hfold hbits using fun s => fold_merge_nonfinite_flags (rawFlags s)
  have hloc0 : ∀ s, ((localFlags s).val[0]!).val = 0 := fun s => by
    have h0 : decide (((localFlags s).val[0]!).val ≠ 0) =
        (rawFlags s).any fun f => decide ((f.val[0]!).val ≠ 0) := hbits s 0
    have hnone : (rawFlags s).any (fun f => decide ((f.val[0]!).val ≠ 0)) = false := by
      rw [List.any_eq_false]
      intro f hf
      rw [hnoNan s f hf]
      decide
    rw [hnone] at h0
    exact not_not.mp (of_decide_eq_false h0)
  refine ⟨localFlags, hfold, fun reduced reducedFlags hred hredFlags => ?_⟩
  have hnan0 : (reducedFlags.val[0]!).val = 0 := by
    have hflag := allreduceMax_flag0 sem localFlags r reducedFlags hredFlags
    have hall0 : decide (∃ s : Fin k, ((localFlags s).val[0]!).val ≠ 0) = false := by
      rw [decide_eq_false_iff_not]
      rintro ⟨s, hs⟩
      exact hs (hloc0 s)
    rw [hall0] at hflag
    exact not_not.mp (of_decide_eq_false hflag)
  obtain ⟨o, ho, happ⟩ := finishExtreme_final globalCount (reducedFlags.val[0]!)
  have ho_eq : applyOrderedExtreme nanVal o reduced =
      if globalCount.val = 0 then none else some reduced := by
    have := happ ⊤
    unfold applyExtreme finishExtreme at this
    rw [hnan0] at this
    cases o <;> simp_all [applyOrderedExtreme]
  refine ⟨o, ho, ?_⟩
  rw [ho_eq, extreme]
  have hempty : globalCount.val = 0 ↔ (List.ofFn blocks).flatten = [] := by
    rw [hcnt, List.length_eq_zero_iff]
  by_cases he : (List.ofFn blocks).flatten = []
  · rw [ite_eq_left (hempty.2 he), ite_eq_left he]
  · rw [ite_eq_right (fun h => he (hempty.1 h)), ite_eq_right he]
    congr 1
    rw [blocks_foldl_eq_ofFn]
    cases minimum
    · simp only [Bool.false_eq_true, ↓reduceIte] at hident hred ⊢
      have hget := allreduceMax_single sem (fun s => toInt (localVal s)) r (toInt reduced) hred
      have hsup : toInt reduced = toInt (univ.sup' univ_nonempty localVal) := by
        rw [hget, mono_sup' toInt hmono]
      exact (mono_inj toInt hmono hsup).trans (foldl_max_eq_sup' ident hident localVal).symm
    · simp only [↓reduceIte] at hident hred ⊢
      have hget := allreduceMin_single sem (fun s => toInt (localVal s)) r (toInt reduced) hred
      have hinf : toInt reduced = toInt (univ.inf' univ_nonempty localVal) := by
        rw [hget, mono_inf' toInt hmono]
      exact (mono_inj toInt hmono hinf).trans (foldl_min_eq_inf' ident hident localVal).symm

/-- **`Collectives.Reduction.globalMin`** (`global_min` -> `mapped_extreme_layout` ->
`ExtremeState::{push, finish}` -> `merge_nonfinite_flags`, `extreme_outcome`): specialization of
`extreme_final` to `minimum = true` and `ident = ⊤`. -/
theorem globalMin_final {α : Type} [LinearOrder α] [OrderTop α] (sem : MpiSemantics k)
    (toInt : α → ℤ) (hmono : ∀ a b, a ≤ b ↔ toInt a ≤ toInt b)
    (blocks : Fin k → List α) (rawFlags : Fin k → List Flags)
    (hnoNan : ∀ s, ∀ f ∈ rawFlags s, (f.val[0]!).val = 0)
    (globalCount : Std.Usize) (hcnt : globalCount.val = (List.ofFn blocks).flatten.length)
    (nanVal : α) (r : Fin k) :
    let localVal : Fin k → α := fun s => (blocks s).foldl min ⊤
    ∃ localFlags : Fin k → Flags,
      (∀ s, (rawFlags s).foldlM merge_nonfinite_flags zeroFlags = ok (localFlags s)) ∧
      ∀ (reduced : α) (reducedFlags : Flags),
        [toInt reduced] = sem.allreduceMin (fun s => [toInt (localVal s)]) r →
        wireFlags reducedFlags = sem.allreduceMax (fun s => wireFlags (localFlags s)) r →
        ∃ o, extreme_outcome globalCount (reducedFlags.val[0]!) = ok o ∧
          applyOrderedExtreme nanVal o reduced = globalMin (List.ofFn blocks) := by
  simpa [globalMin] using
    extreme_final sem true toInt hmono (⊤ : α) (fun _ => min_eq_left le_top) blocks rawFlags
      hnoNan globalCount hcnt nanVal r

/-- **`Collectives.Reduction.globalMax`** (`global_max` -> `mapped_extreme_layout` ->
`ExtremeState::{push, finish}` -> `merge_nonfinite_flags`, `extreme_outcome`): specialization of
`extreme_final` to `minimum = false` and `ident = ⊥`. -/
theorem globalMax_final {α : Type} [LinearOrder α] [OrderBot α] (sem : MpiSemantics k)
    (toInt : α → ℤ) (hmono : ∀ a b, a ≤ b ↔ toInt a ≤ toInt b)
    (blocks : Fin k → List α) (rawFlags : Fin k → List Flags)
    (hnoNan : ∀ s, ∀ f ∈ rawFlags s, (f.val[0]!).val = 0)
    (globalCount : Std.Usize) (hcnt : globalCount.val = (List.ofFn blocks).flatten.length)
    (nanVal : α) (r : Fin k) :
    let localVal : Fin k → α := fun s => (blocks s).foldl max ⊥
    ∃ localFlags : Fin k → Flags,
      (∀ s, (rawFlags s).foldlM merge_nonfinite_flags zeroFlags = ok (localFlags s)) ∧
      ∀ (reduced : α) (reducedFlags : Flags),
        [toInt reduced] = sem.allreduceMax (fun s => [toInt (localVal s)]) r →
        wireFlags reducedFlags = sem.allreduceMax (fun s => wireFlags (localFlags s)) r →
        ∃ o, extreme_outcome globalCount (reducedFlags.val[0]!) = ok o ∧
          applyOrderedExtreme nanVal o reduced = globalMax (List.ofFn blocks) := by
  simpa [globalMax] using
    extreme_final sem false toInt hmono (⊥ : α) (fun _ => max_eq_left bot_le) blocks rawFlags
      hnoNan globalCount hcnt nanVal r

/-! ## `Collectives.Reduction.rankResult` and `twoStage` -/

omit [NeZero k] in
private lemma mapM_ofFn_eq_some {α β : Type} (f : α → Option β) (xs : Fin k → α) (ys : Fin k → β)
    (h : ∀ s, f (xs s) = some (ys s)) :
    (List.ofFn xs).mapM f = some (List.ofFn ys) := by
  rw [List.mapM_eq_some_iff_forall₂]
  rw [List.forall₂_iff_get]
  refine ⟨by simp, fun i hi1 hi2 => ?_⟩
  simp only [List.length_ofFn] at hi1
  simp only [List.get_eq_getElem, List.getElem_ofFn]
  exact h ⟨i, hi1⟩

omit [NeZero k] in
private lemma mapM_ofFn_eq_none {α β : Type} (f : α → Option β) (xs : Fin k → α)
    (h : ∃ s, f (xs s) = none) :
    (List.ofFn xs).mapM f = none := by
  rw [List.mapM_eq_none_iff]
  obtain ⟨s, hs⟩ := h
  exact ⟨xs s, List.mem_ofFn.mpr ⟨s, rfl⟩, hs⟩

private lemma overflow_max_eq_one (sem : MpiSemantics k) (okFlags : Fin k → Bool)
    (hfail : ∃ s, okFlags s = false) (r : Fin k) (globalOv : Std.I32)
    (hred : [globalOv.val] =
      sem.allreduceMax (fun s => [(if okFlags s then 0 else 1 : ℤ)]) r) :
    globalOv.val = 1 := by
  have hget := allreduceMax_single sem (fun s => (if okFlags s then 0 else 1 : ℤ)) r globalOv.val hred
  rw [hget]
  apply le_antisymm
  · exact Finset.sup'_le univ_nonempty _ fun s _ => by cases okFlags s <;> decide
  · obtain ⟨s, hs⟩ := hfail
    have hle : (if okFlags s = true then (0 : ℤ) else 1) ≤
        univ.sup' univ_nonempty (fun t => if okFlags t = true then (0 : ℤ) else 1) :=
      Finset.le_sup' (fun t => if okFlags t = true then (0 : ℤ) else 1) (mem_univ s)
    rw [hs] at hle
    exact hle

/-- **`Collectives.Reduction.rankResult`** (`global_sum` -> `agree_sum_result`,
`prepare_integer_collective_sum`, `integer_collective_sum_prepared` -> `checked_sum_i32`/`_i64`,
`gate_word`, `gate_outcome`): staged integer sum protocol for both `i32` (31 value bits) and
`i64` (63 value bits).
1. Each rank computes its local partial with `checked_sum_i32`/`_i64`.
2. `agree_sum_result` runs the `localSum` gate (`gate_word` -> `MPI_Allreduce(MIN, i32, 1)` ->
   `gate_outcome`). If any rank overflowed locally, `agree_sum_result` runs the overflow
   `MPI_Allreduce(MAX, i32, 1)` yielding `1` (`IntegerOverflow`) before partials reservation or
   `Allgather`, matching `rankResult = none`.
3. If every local fold succeeded, `prepare_integer_collective_sum` gates the partials reservation
   (`gate_word` -> `MPI_Allreduce(MIN, i32, 1)` -> `gate_outcome`); a failed reservation exits
   before `Allgather`.
4. After reservation succeeds, `integer_collective_sum_prepared` folds the received `Allgather`
   buffer `received` via `checked_sum_i32`/`_i64`, returning `rankResult` (including terminal
   `none` / `IntegerOverflow` on post-gather overflow with no further MPI calls). -/
theorem rankResult_final (sem : MpiSemantics k) (reserveOk : Fin k → Bool) (r : Fin k) :
    (∀ blocks : Fin k → Slice Std.I32,
      let blockInts : List (List ℤ) := List.ofFn fun s => (blocks s).val.map (·.val)
      ∃ locals : Fin k → Option Std.I32,
        (∀ s, checked_sum_i32 (blocks s) = ok (locals s)) ∧
        ∃ wordOk : Fin k → Std.I32,
          (∀ s, gate_word (locals s).isSome = ok (wordOk s)) ∧
          ∀ reducedOk : Std.I32,
            [reducedOk.val] = sem.allreduceMin (fun s => [(wordOk s).val]) r →
            ∃ goOk, gate_outcome (locals r).isSome reducedOk = ok goOk ∧
              match goOk with
              | .LocalFailed | .PeerFailed =>
                (∀ globalOv : Std.I32,
                  [globalOv.val] =
                    sem.allreduceMax (fun s => [(if (locals s).isSome then 0 else 1 : ℤ)]) r →
                  globalOv.val = 1) ∧
                ∀ received : List ℤ, rankResult 31 blockInts received = none
              | .Proceed =>
                ∃ parts : Fin k → Std.I32, (∀ s, locals s = some (parts s)) ∧
                  ∃ wordRes : Fin k → Std.I32,
                    (∀ s, gate_word (reserveOk s) = ok (wordRes s)) ∧
                    ∀ reducedRes : Std.I32,
                      [reducedRes.val] = sem.allreduceMin (fun s => [(wordRes s).val]) r →
                      ∃ goRes, gate_outcome (reserveOk r) reducedRes = ok goRes ∧
                        match goRes with
                        | .LocalFailed => reserveOk r = false
                        | .PeerFailed => reserveOk r = true ∧ ∃ s, reserveOk s = false
                        | .Proceed =>
                          (∀ s, reserveOk s = true) ∧
                          ∀ received : Slice Std.I32,
                            ∃ finalOpt, checked_sum_i32 received = ok finalOpt ∧
                              finalOpt.map (·.val) =
                                rankResult 31 blockInts (received.val.map (·.val))) ∧
    (∀ blocks : Fin k → Slice Std.I64,
      let blockInts : List (List ℤ) := List.ofFn fun s => (blocks s).val.map (·.val)
      ∃ locals : Fin k → Option Std.I64,
        (∀ s, checked_sum_i64 (blocks s) = ok (locals s)) ∧
        ∃ wordOk : Fin k → Std.I32,
          (∀ s, gate_word (locals s).isSome = ok (wordOk s)) ∧
          ∀ reducedOk : Std.I32,
            [reducedOk.val] = sem.allreduceMin (fun s => [(wordOk s).val]) r →
            ∃ goOk, gate_outcome (locals r).isSome reducedOk = ok goOk ∧
              match goOk with
              | .LocalFailed | .PeerFailed =>
                (∀ globalOv : Std.I32,
                  [globalOv.val] =
                    sem.allreduceMax (fun s => [(if (locals s).isSome then 0 else 1 : ℤ)]) r →
                  globalOv.val = 1) ∧
                ∀ received : List ℤ, rankResult 63 blockInts received = none
              | .Proceed =>
                ∃ parts : Fin k → Std.I64, (∀ s, locals s = some (parts s)) ∧
                  ∃ wordRes : Fin k → Std.I32,
                    (∀ s, gate_word (reserveOk s) = ok (wordRes s)) ∧
                    ∀ reducedRes : Std.I32,
                      [reducedRes.val] = sem.allreduceMin (fun s => [(wordRes s).val]) r →
                      ∃ goRes, gate_outcome (reserveOk r) reducedRes = ok goRes ∧
                        match goRes with
                        | .LocalFailed => reserveOk r = false
                        | .PeerFailed => reserveOk r = true ∧ ∃ s, reserveOk s = false
                        | .Proceed =>
                          (∀ s, reserveOk s = true) ∧
                          ∀ received : Slice Std.I64,
                            ∃ finalOpt, checked_sum_i64 received = ok finalOpt ∧
                              finalOpt.map (·.val) =
                                rankResult 63 blockInts (received.val.map (·.val))) := by
  constructor
  · intro blocks blockInts
    choose locals hlocOk hlocVal using fun s => checkedSum_final.1 (blocks s)
    obtain ⟨wordOk, hwordOk, hgateOk⟩ := gate_composed sem (fun s => (locals s).isSome) r
    refine ⟨locals, hlocOk, wordOk, hwordOk, fun reducedOk hredOk => ?_⟩
    refine ⟨_, hgateOk reducedOk hredOk, ?_⟩
    by_cases hcv : PencilSpec.Algorithm.Array.Preflight.collectiveValid (R := univ) univ_nonempty
        (fun s => (locals s).isSome) = true
    · simp only [hcv, ↓reduceIte]
      have hall : ∀ s, (locals s).isSome = true := fun s =>
        (PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff univ_nonempty _).mp hcv s
          (mem_univ s)
      have hparts : ∀ s, ∃ p : Std.I32, locals s = some p := fun s => by
        cases hl : locals s with
        | none => have := hall s; simp [hl] at this
        | some p => exact ⟨p, rfl⟩
      choose parts hpartsEq using hparts
      have hmap : blockInts.mapM (checkedSum 31) = some (List.ofFn fun s => (parts s).val) :=
        mapM_ofFn_eq_some (checkedSum 31) (fun s => (blocks s).val.map (·.val))
          (fun s => (parts s).val) fun s => by rw [← hlocVal s, hpartsEq s]; rfl
      obtain ⟨wordRes, hwordRes, hgateRes⟩ := gate_composed sem reserveOk r
      refine ⟨parts, hpartsEq, wordRes, hwordRes, fun reducedRes hredRes => ?_⟩
      refine ⟨_, hgateRes reducedRes hredRes, ?_⟩
      by_cases hres : PencilSpec.Algorithm.Array.Preflight.collectiveValid (R := univ) univ_nonempty
          reserveOk = true
      · simp only [hres, ↓reduceIte]
        have hresAll : ∀ s, reserveOk s = true := fun s =>
          (PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff univ_nonempty _).mp hres s
            (mem_univ s)
        refine ⟨hresAll, fun received => ?_⟩
        obtain ⟨finalOpt, hfinOk, hfinVal⟩ := checkedSum_final.1 received
        exact ⟨finalOpt, hfinOk, by rw [hfinVal, rankResult, hmap]; rfl⟩
      · simp only [hres, Bool.false_eq_true, ↓reduceIte]
        have hex : ∃ s, reserveOk s = false := by
          by_contra hallRes
          push Not at hallRes
          have htrue : ∀ s ∈ (univ : Finset (Fin k)), reserveOk s = true := fun s _ =>
            Bool.eq_true_of_not_eq_false (hallRes s)
          exact hres ((PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff univ_nonempty _).mpr
            htrue)
        cases hr : reserveOk r
        · rfl
        · exact ⟨rfl, hex⟩
    · simp only [hcv, Bool.false_eq_true, ↓reduceIte]
      have hex : ∃ s, (locals s).isSome = false := by
        by_contra hallLoc
        push Not at hallLoc
        have htrue : ∀ s ∈ (univ : Finset (Fin k)), (locals s).isSome = true := fun s _ =>
          Bool.eq_true_of_not_eq_false (hallLoc s)
        exact hcv ((PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff univ_nonempty _).mpr
          htrue)
      have hnone : blockInts.mapM (checkedSum 31) = none := by
        apply mapM_ofFn_eq_none
        obtain ⟨s, hs⟩ := hex
        refine ⟨s, ?_⟩
        cases hl : locals s with
        | none => rw [← hlocVal s, hl]; rfl
        | some _ => simp [hl] at hs
      have hbranch : (∀ globalOv : Std.I32,
          [globalOv.val] =
            sem.allreduceMax (fun s => [(if (locals s).isSome then 0 else 1 : ℤ)]) r →
          globalOv.val = 1) ∧
          ∀ received : List ℤ, rankResult 31 blockInts received = none :=
        ⟨fun globalOv hred => overflow_max_eq_one sem (fun s => (locals s).isSome) hex r globalOv
            hred,
          fun received => by simp [rankResult, hnone]⟩
      cases (locals r).isSome <;> exact hbranch
  · intro blocks blockInts
    choose locals hlocOk hlocVal using fun s => checkedSum_final.2 (blocks s)
    obtain ⟨wordOk, hwordOk, hgateOk⟩ := gate_composed sem (fun s => (locals s).isSome) r
    refine ⟨locals, hlocOk, wordOk, hwordOk, fun reducedOk hredOk => ?_⟩
    refine ⟨_, hgateOk reducedOk hredOk, ?_⟩
    by_cases hcv : PencilSpec.Algorithm.Array.Preflight.collectiveValid (R := univ) univ_nonempty
        (fun s => (locals s).isSome) = true
    · simp only [hcv, ↓reduceIte]
      have hall : ∀ s, (locals s).isSome = true := fun s =>
        (PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff univ_nonempty _).mp hcv s
          (mem_univ s)
      have hparts : ∀ s, ∃ p : Std.I64, locals s = some p := fun s => by
        cases hl : locals s with
        | none => have := hall s; simp [hl] at this
        | some p => exact ⟨p, rfl⟩
      choose parts hpartsEq using hparts
      have hmap : blockInts.mapM (checkedSum 63) = some (List.ofFn fun s => (parts s).val) :=
        mapM_ofFn_eq_some (checkedSum 63) (fun s => (blocks s).val.map (·.val))
          (fun s => (parts s).val) fun s => by rw [← hlocVal s, hpartsEq s]; rfl
      obtain ⟨wordRes, hwordRes, hgateRes⟩ := gate_composed sem reserveOk r
      refine ⟨parts, hpartsEq, wordRes, hwordRes, fun reducedRes hredRes => ?_⟩
      refine ⟨_, hgateRes reducedRes hredRes, ?_⟩
      by_cases hres : PencilSpec.Algorithm.Array.Preflight.collectiveValid (R := univ) univ_nonempty
          reserveOk = true
      · simp only [hres, ↓reduceIte]
        have hresAll : ∀ s, reserveOk s = true := fun s =>
          (PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff univ_nonempty _).mp hres s
            (mem_univ s)
        refine ⟨hresAll, fun received => ?_⟩
        obtain ⟨finalOpt, hfinOk, hfinVal⟩ := checkedSum_final.2 received
        exact ⟨finalOpt, hfinOk, by rw [hfinVal, rankResult, hmap]; rfl⟩
      · simp only [hres, Bool.false_eq_true, ↓reduceIte]
        have hex : ∃ s, reserveOk s = false := by
          by_contra hallRes
          push Not at hallRes
          have htrue : ∀ s ∈ (univ : Finset (Fin k)), reserveOk s = true := fun s _ =>
            Bool.eq_true_of_not_eq_false (hallRes s)
          exact hres ((PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff univ_nonempty _).mpr
            htrue)
        cases hr : reserveOk r
        · rfl
        · exact ⟨rfl, hex⟩
    · simp only [hcv, Bool.false_eq_true, ↓reduceIte]
      have hex : ∃ s, (locals s).isSome = false := by
        by_contra hallLoc
        push Not at hallLoc
        have htrue : ∀ s ∈ (univ : Finset (Fin k)), (locals s).isSome = true := fun s _ =>
          Bool.eq_true_of_not_eq_false (hallLoc s)
        exact hcv ((PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff univ_nonempty _).mpr
          htrue)
      have hnone : blockInts.mapM (checkedSum 63) = none := by
        apply mapM_ofFn_eq_none
        obtain ⟨s, hs⟩ := hex
        refine ⟨s, ?_⟩
        cases hl : locals s with
        | none => rw [← hlocVal s, hl]; rfl
        | some _ => simp [hl] at hs
      have hbranch : (∀ globalOv : Std.I32,
          [globalOv.val] =
            sem.allreduceMax (fun s => [(if (locals s).isSome then 0 else 1 : ℤ)]) r →
          globalOv.val = 1) ∧
          ∀ received : List ℤ, rankResult 63 blockInts received = none :=
        ⟨fun globalOv hred => overflow_max_eq_one sem (fun s => (locals s).isSome) hex r globalOv
            hred,
          fun received => by simp [rankResult, hnone]⟩
      cases (locals r).isSome <;> exact hbranch

/-- **`Collectives.Reduction.twoStage`** (`global_sum` -> `agree_sum_result`,
`prepare_integer_collective_sum`, `integer_collective_sum_prepared` -> `checked_sum_i32`/`_i64`,
`gate_word`, `gate_outcome`, `MPI_Allgather`): composes `rankResult_final` with `sem.allgather`
so the received buffer `received` equals `List.ofFn parts` in rank order, and the second
`checked_sum_*` fold equals `twoStage` (returning `none` / `IntegerOverflow` on either local or
post-gather overflow). -/
theorem twoStage_final (sem : MpiSemantics k) (reserveOk : Fin k → Bool) (r : Fin k) :
    (∀ blocks : Fin k → Slice Std.I32,
      let blockInts : List (List ℤ) := List.ofFn fun s => (blocks s).val.map (·.val)
      ∃ locals : Fin k → Option Std.I32,
        (∀ s, checked_sum_i32 (blocks s) = ok (locals s)) ∧
        ∃ wordOk : Fin k → Std.I32,
          (∀ s, gate_word (locals s).isSome = ok (wordOk s)) ∧
          ∀ reducedOk : Std.I32,
            [reducedOk.val] = sem.allreduceMin (fun s => [(wordOk s).val]) r →
            ∃ goOk, gate_outcome (locals r).isSome reducedOk = ok goOk ∧
              match goOk with
              | .LocalFailed | .PeerFailed =>
                (∀ globalOv : Std.I32,
                  [globalOv.val] =
                    sem.allreduceMax (fun s => [(if (locals s).isSome then 0 else 1 : ℤ)]) r →
                  globalOv.val = 1) ∧
                twoStage 31 blockInts = none
              | .Proceed =>
                ∃ parts : Fin k → Std.I32, (∀ s, locals s = some (parts s)) ∧
                  ∃ wordRes : Fin k → Std.I32,
                    (∀ s, gate_word (reserveOk s) = ok (wordRes s)) ∧
                    ∀ reducedRes : Std.I32,
                      [reducedRes.val] = sem.allreduceMin (fun s => [(wordRes s).val]) r →
                      ∃ goRes, gate_outcome (reserveOk r) reducedRes = ok goRes ∧
                        match goRes with
                        | .LocalFailed => reserveOk r = false
                        | .PeerFailed => reserveOk r = true ∧ ∃ s, reserveOk s = false
                        | .Proceed =>
                          (∀ s, reserveOk s = true) ∧
                          ∀ received : Slice Std.I32,
                            received.val = sem.allgather (fun s => [parts s]) r →
                            ∃ finalOpt, checked_sum_i32 received = ok finalOpt ∧
                              finalOpt.map (·.val) = twoStage 31 blockInts) ∧
    (∀ blocks : Fin k → Slice Std.I64,
      let blockInts : List (List ℤ) := List.ofFn fun s => (blocks s).val.map (·.val)
      ∃ locals : Fin k → Option Std.I64,
        (∀ s, checked_sum_i64 (blocks s) = ok (locals s)) ∧
        ∃ wordOk : Fin k → Std.I32,
          (∀ s, gate_word (locals s).isSome = ok (wordOk s)) ∧
          ∀ reducedOk : Std.I32,
            [reducedOk.val] = sem.allreduceMin (fun s => [(wordOk s).val]) r →
            ∃ goOk, gate_outcome (locals r).isSome reducedOk = ok goOk ∧
              match goOk with
              | .LocalFailed | .PeerFailed =>
                (∀ globalOv : Std.I32,
                  [globalOv.val] =
                    sem.allreduceMax (fun s => [(if (locals s).isSome then 0 else 1 : ℤ)]) r →
                  globalOv.val = 1) ∧
                twoStage 63 blockInts = none
              | .Proceed =>
                ∃ parts : Fin k → Std.I64, (∀ s, locals s = some (parts s)) ∧
                  ∃ wordRes : Fin k → Std.I32,
                    (∀ s, gate_word (reserveOk s) = ok (wordRes s)) ∧
                    ∀ reducedRes : Std.I32,
                      [reducedRes.val] = sem.allreduceMin (fun s => [(wordRes s).val]) r →
                      ∃ goRes, gate_outcome (reserveOk r) reducedRes = ok goRes ∧
                        match goRes with
                        | .LocalFailed => reserveOk r = false
                        | .PeerFailed => reserveOk r = true ∧ ∃ s, reserveOk s = false
                        | .Proceed =>
                          (∀ s, reserveOk s = true) ∧
                          ∀ received : Slice Std.I64,
                            received.val = sem.allgather (fun s => [parts s]) r →
                            ∃ finalOpt, checked_sum_i64 received = ok finalOpt ∧
                              finalOpt.map (·.val) = twoStage 63 blockInts) := by
  obtain ⟨h32, h64⟩ := rankResult_final sem reserveOk r
  constructor
  · intro blocks blockInts
    obtain ⟨locals, hlocOk, wordOk, hwordOk, hstage⟩ := h32 blocks
    refine ⟨locals, hlocOk, wordOk, hwordOk, fun reducedOk hredOk => ?_⟩
    obtain ⟨goOk, hgoOk, hbranch⟩ := hstage reducedOk hredOk
    refine ⟨goOk, hgoOk, ?_⟩
    cases goOk with
    | LocalFailed =>
      obtain ⟨hov, hrr⟩ := hbranch
      refine ⟨hov, ?_⟩
      have := hrr []
      unfold rankResult at this
      cases hm : blockInts.mapM (checkedSum 31) with
      | none => simp [twoStage, hm]
      | some ps =>
        have h0 : checkedSum 31 [] = some 0 := rfl
        rw [hm, Option.bind_some, h0] at this
        exact absurd this (Option.some_ne_none 0)
    | PeerFailed =>
      obtain ⟨hov, hrr⟩ := hbranch
      refine ⟨hov, ?_⟩
      have := hrr []
      unfold rankResult at this
      cases hm : blockInts.mapM (checkedSum 31) with
      | none => simp [twoStage, hm]
      | some ps =>
        have h0 : checkedSum 31 [] = some 0 := rfl
        rw [hm, Option.bind_some, h0] at this
        exact absurd this (Option.some_ne_none 0)
    | Proceed =>
      obtain ⟨parts, hparts, wordRes, hwordRes, hresStage⟩ := hbranch
      refine ⟨parts, hparts, wordRes, hwordRes, fun reducedRes hredRes => ?_⟩
      obtain ⟨goRes, hgoRes, hresBranch⟩ := hresStage reducedRes hredRes
      refine ⟨goRes, hgoRes, ?_⟩
      cases goRes with
      | LocalFailed => exact hresBranch
      | PeerFailed => exact hresBranch
      | Proceed =>
        obtain ⟨hallRes, hrec⟩ := hresBranch
        refine ⟨hallRes, fun received hgather => ?_⟩
        obtain ⟨finalOpt, hfinOk, hfinVal⟩ := hrec received
        refine ⟨finalOpt, hfinOk, ?_⟩
        rw [hfinVal]
        apply rankResult_eq
        intro ps hps i
        have hpsEq : ps = List.ofFn fun s => (parts s).val := by
          have hmap : blockInts.mapM (checkedSum 31) = some (List.ofFn fun s => (parts s).val) :=
            mapM_ofFn_eq_some (checkedSum 31) (fun s => (blocks s).val.map (·.val))
              (fun s => (parts s).val) fun s => by
                obtain ⟨o, ho, hval⟩ := checkedSum_final.1 (blocks s)
                have heq : o = some (parts s) := (Result.ok_injective (ho.symm.trans (hlocOk s))).trans (hparts s)
                rw [← hval, heq]; rfl
          exact Option.some.inj (hps.symm.trans hmap)
        rw [hpsEq, hgather, MpiSemantics.allgather_single, List.map_ofFn, Function.comp_def]
  · intro blocks blockInts
    obtain ⟨locals, hlocOk, wordOk, hwordOk, hstage⟩ := h64 blocks
    refine ⟨locals, hlocOk, wordOk, hwordOk, fun reducedOk hredOk => ?_⟩
    obtain ⟨goOk, hgoOk, hbranch⟩ := hstage reducedOk hredOk
    refine ⟨goOk, hgoOk, ?_⟩
    cases goOk with
    | LocalFailed =>
      obtain ⟨hov, hrr⟩ := hbranch
      refine ⟨hov, ?_⟩
      have := hrr []
      unfold rankResult at this
      cases hm : blockInts.mapM (checkedSum 63) with
      | none => simp [twoStage, hm]
      | some ps =>
        have h0 : checkedSum 63 [] = some 0 := rfl
        rw [hm, Option.bind_some, h0] at this
        exact absurd this (Option.some_ne_none 0)
    | PeerFailed =>
      obtain ⟨hov, hrr⟩ := hbranch
      refine ⟨hov, ?_⟩
      have := hrr []
      unfold rankResult at this
      cases hm : blockInts.mapM (checkedSum 63) with
      | none => simp [twoStage, hm]
      | some ps =>
        have h0 : checkedSum 63 [] = some 0 := rfl
        rw [hm, Option.bind_some, h0] at this
        exact absurd this (Option.some_ne_none 0)
    | Proceed =>
      obtain ⟨parts, hparts, wordRes, hwordRes, hresStage⟩ := hbranch
      refine ⟨parts, hparts, wordRes, hwordRes, fun reducedRes hredRes => ?_⟩
      obtain ⟨goRes, hgoRes, hresBranch⟩ := hresStage reducedRes hredRes
      refine ⟨goRes, hgoRes, ?_⟩
      cases goRes with
      | LocalFailed => exact hresBranch
      | PeerFailed => exact hresBranch
      | Proceed =>
        obtain ⟨hallRes, hrec⟩ := hresBranch
        refine ⟨hallRes, fun received hgather => ?_⟩
        obtain ⟨finalOpt, hfinOk, hfinVal⟩ := hrec received
        refine ⟨finalOpt, hfinOk, ?_⟩
        rw [hfinVal]
        apply rankResult_eq
        intro ps hps i
        have hpsEq : ps = List.ofFn fun s => (parts s).val := by
          have hmap : blockInts.mapM (checkedSum 63) = some (List.ofFn fun s => (parts s).val) :=
            mapM_ofFn_eq_some (checkedSum 63) (fun s => (blocks s).val.map (·.val))
              (fun s => (parts s).val) fun s => by
                obtain ⟨o, ho, hval⟩ := checkedSum_final.2 (blocks s)
                have heq : o = some (parts s) := (Result.ok_injective (ho.symm.trans (hlocOk s))).trans (hparts s)
                rw [← hval, heq]; rfl
          exact Option.some.inj (hps.symm.trans hmap)
        rw [hpsEq, hgather, MpiSemantics.allgather_single, List.map_ofFn, Function.comp_def]

end PencilSpec.Impl.Array.CollectivesProtocolRefinement
