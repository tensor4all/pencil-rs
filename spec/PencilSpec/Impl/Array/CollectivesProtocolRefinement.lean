import Aeneas
import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Array.Collectives
import PencilSpec.Algorithm.Array.FloatCollectives
import PencilSpec.Algorithm.Array.LayoutPreflight
import PencilSpec.Impl.ArrayControlKernel
import PencilSpec.Impl.PreflightKernel
import PencilSpec.Impl.ScalarKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Array.ArrayControlKernelRefinement
import PencilSpec.Impl.Array.CheckedSumRefinement
import PencilSpec.Impl.Array.CollectiveDecisionRefinement
import PencilSpec.Impl.Array.HeaderGateRefinement
import PencilSpec.Impl.Array.LayoutPreflightRefinement

/-!
# Collective reductions and float-sum resolution composed under `MpiSemantics`

Refines the reduction and float-collective definitions of `Algorithm.Array.Collectives.Reduction`
and `Algorithm.Array.FloatCollectives` (`global_sum`, `global_min`, `global_max`, `all`, `any`,
`mapped_extreme_layout`, `resolve_sum_component`, `resolve_complex_sum` in `collectives.rs`),
composing `LayoutPreflight.prepareLayout` (refined by `prepareLayout_final`) and exact
`ReductionErr` outcomes from public entry:
- `sumComponentResolve_final`: after `prepare_layout`, connects `resolve_sum_nonfinite` on lanes
  `0..2` directly to the received 6-lane `MPI_Allreduce(MAX, u32, 6)` (`MpiSemantics.allreduceMax`)
  over each rank's local flags, refining `FloatCollectives.sumComponentResolve` for every opaque
  IEEE reduced sum.
- `complexSumResolve_final`: after `prepare_layout`, connects `resolve_sum_nonfinite` on lanes
  `0..2` (`re`) and `3..5` (`im`) directly to the received 6-lane `MPI_Allreduce(MAX, u32, 6)`,
  refining `FloatCollectives.complexSumResolve` for every opaque IEEE reduced complex sum.
- `hasNan_final`: after `prepare_layout`, `ExtremeState::push` folds per-element flags with
  `merge_nonfinite_flags`, `collective_flags` runs `MPI_Allreduce(MAX, u32, 6)` yielding
  `FloatCollectives.hasNan`, and `extreme_outcome` resolves `FloatCollectives.finishExtreme`.
- `globalAny_final` / `globalAll_final`: after `prepare_layout`, `by_truth_layout` maps each
  rank's local Boolean through `truth_word`, runs `MPI_Allreduce(MAX/MIN, i32, 1)`, and decodes
  through `truth_from_word`, refining `Collectives.Reduction.globalAny` and `globalAll`.
- `extreme_final` / `globalMin_final` / `globalMax_final`: after `prepare_layout`, covers BOTH
  the NaN-free ordered integer path (`Collectives.Reduction.{extreme, globalMin, globalMax}`) and
  the floating-point `ExtFloat` path (`FloatCollectives.{hasNan, finishExtreme}`, including
  `None`, `Some(NaN)`, and `Some(val reduced)`).
- `rankResult_final` / `twoStage_final`: after `prepare_layout`, integer `global_sum` (`i32` /
  `i64`) composes local `checked_sum_*`, `agree_sum_result`'s gate and received overflow
  `MPI_Allreduce(MAX, i32, 1)` decision (`IntegerOverflow`), `prepare_integer_collective_sum`'s
  reservation gate (exact local `AllocationFailed`/`CountOverflow` or peer
  `CollectivePreconditionFailed`), `MPI_Allgather`, and the post-gather `checked_sum_*` fold
  (returning `IntegerOverflow` on post-gather overflow with no further MPI calls).
-/

namespace PencilSpec.Impl.Array.CollectivesProtocolRefinement

open Aeneas Aeneas.Std Result
open Finset
open PencilSpec.Algorithm
open PencilSpec.Algorithm.Array
open PencilSpec.Algorithm.Array.Collectives.Reduction
open PencilSpec.Algorithm.Array.FloatCollectives
open PencilSpec.Algorithm.Array.LayoutPreflight
open PencilSpec.Impl.ArrayControlKernel
open PencilSpec.Impl.PreflightKernel
open PencilSpec.Impl.ScalarKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.Array.ArrayControlKernelRefinement
open PencilSpec.Impl.Array.CheckedSumRefinement
open PencilSpec.Impl.Array.CollectiveDecisionRefinement
open PencilSpec.Impl.Array.HeaderGateRefinement
open PencilSpec.Impl.Array.LayoutPreflightRefinement

variable {k : ℕ} [NeZero k]

/-- Public `CollectiveError` outcomes reachable in collective reductions. -/
inductive ReductionErr where
  | descriptorMismatch
  | preparationFailed
  | countOverflow
  | preconditionFailed
  | allocationFailed
  | integerOverflow
  deriving DecidableEq, Repr

/-- Maps a `prepare_layout` (`LayoutPreflight.Error`) outcome to `ReductionErr`. -/
def ofLayoutError : LayoutPreflight.Error → ReductionErr
  | .descriptorMismatch => .descriptorMismatch
  | .preparationFailed => .preparationFailed
  | .countOverflow => .countOverflow
  | .preconditionFailed => .preconditionFailed
  | .allocationFailed => .allocationFailed

/-- `agree_preflight` error semantics over `ReductionErr`: succeeds iff every rank succeeds;
otherwise preserves a rank's own local error and maps an `ok` rank to `peer`. -/
def agreeErr {γ : Type} (peer : ReductionErr)
    (results : Fin k → Except ReductionErr γ) (r : Fin k) : Except ReductionErr γ :=
  if PencilSpec.Algorithm.Array.Preflight.collectiveValid (R := univ) univ_nonempty
      fun s => (results s).isOk then
    results r
  else match results r with
    | .error e => .error e
    | .ok _ => .error peer

/-- Translates the checked integer sum `Option ℤ` (`some v` or `none` on overflow) into the public
`Except ReductionErr ℤ` outcome (`ok v` or `error integerOverflow`). -/
def optToSumResult : Option ℤ → Except ReductionErr ℤ
  | some v => .ok v
  | none => .error .integerOverflow

private lemma agreeErr_gate_step {γ : Type} (sem : MpiSemantics k)
    (peer : ReductionErr) (res : Fin k → Except ReductionErr γ) (r : Fin k) :
    ∃ word : Fin k → Std.I32, (∀ s, gate_word (res s).isOk = ok (word s)) ∧
      ∀ reduced : Std.I32,
        [reduced.val] = sem.allreduceMin (fun s => [(word s).val]) r →
        ∃ go, gate_outcome (res r).isOk reduced = ok go ∧
          match go with
          | .Proceed => ∃ v, res r = .ok v ∧ agreeErr peer res r = .ok v ∧
              ∀ s, (res s).isOk = true
          | .LocalFailed => ∃ e, res r = .error e ∧ agreeErr peer res r = .error e
          | .PeerFailed => (∃ s, (res s).isOk = false) ∧
              agreeErr peer res r = .error peer := by
  obtain ⟨word, hword, hgate⟩ := gate_composed sem (fun s => (res s).isOk) r
  refine ⟨word, hword, fun reduced hred => ⟨_, hgate reduced hred, ?_⟩⟩
  unfold agreeErr
  by_cases hcv : PencilSpec.Algorithm.Array.Preflight.collectiveValid (R := univ) univ_nonempty
      (fun s => (res s).isOk) = true
  · simp only [hcv, ↓reduceIte]
    have hall : ∀ s, (res s).isOk = true := fun s =>
      (PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff univ_nonempty _).mp hcv s
        (mem_univ s)
    cases hr : res r with
    | error e => have := hall r; rw [hr] at this; cases this
    | ok v => exact ⟨v, rfl, rfl, hall⟩
  · simp only [hcv, Bool.false_eq_true, ↓reduceIte]
    have hex : ∃ s, (res s).isOk = false := by
      by_contra hall
      push Not at hall
      exact hcv ((PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff univ_nonempty _).mpr
        fun s _ => Bool.eq_true_of_not_eq_false (hall s))
    cases hr : res r with
    | error e => exact ⟨e, rfl, rfl⟩
    | ok v => exact ⟨hex, rfl⟩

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

/-- Across all six flag lanes, `MPI_Allreduce(MAX, u32, 6)` (`MpiSemantics.allreduceMax`) sets
lane `i` nonzero iff some rank had lane `i` nonzero, i.e., `reduceFlags univ`. -/
lemma allreduceMax_flags (sem : MpiSemantics k) (localFlags : Fin k → Flags)
    (r : Fin k) (reduced : Flags)
    (hred : wireFlags reduced = sem.allreduceMax (fun s => wireFlags (localFlags s)) r) :
    wordFlags reduced =
      PencilSpec.Algorithm.Array.ArrayOps.Norms.reduceFlags univ
        (fun s => wordFlags (localFlags s)) := by
  rw [sem.allreduceMax_lanes 6 _ (fun s => wireFlags_length (localFlags s))] at hred
  funext i
  have hget := congrArg (fun l => l.getD i.val 0) hred
  simp only [wireFlags_getD] at hget
  rw [List.getD_eq_getElem?_getD, List.getElem?_ofFn, dite_eq_left i.isLt,
    Option.getD_some, Fin.val_mk] at hget
  have hlane : (reduced.val[i.val]!).val =
      univ.sup' univ_nonempty (fun s => ((localFlags s).val[i.val]!).val) := by
    rw [sup'_cast (fun s => ((localFlags s).val[i.val]!).val)] at hget
    exact Int.ofNat.inj hget
  apply Bool.eq_iff_iff.mpr
  simp only [wordFlags, PencilSpec.Algorithm.Array.ArrayOps.Norms.reduceFlags, hlane,
    decide_eq_true_eq, mem_univ, true_and]
  constructor
  · intro hne
    by_contra hnone
    push Not at hnone
    have hzero : univ.sup' univ_nonempty (fun s => ((localFlags s).val[i.val]!).val) = 0 :=
      Nat.le_zero.mp (Finset.sup'_le univ_nonempty _ fun s _ => Nat.le_zero.mpr (hnone s))
    exact hne hzero
  · rintro ⟨s, hs⟩
    have hle : ((localFlags s).val[i.val]!).val ≤
        univ.sup' univ_nonempty (fun t => ((localFlags t).val[i.val]!).val) :=
      Finset.le_sup' (fun t => ((localFlags t).val[i.val]!).val) (mem_univ s)
    omega

/-! ## `FloatCollectives.sumComponentResolve` and `complexSumResolve` -/

/-- **`FloatCollectives.sumComponentResolve`** (`global_sum` -> `prepare_layout`,
`reduce_sum_and_flags` -> `collective_flags` (`MPI_Allreduce(MAX, u32, 6)`),
`resolve_sum_component` -> `resolve_sum_nonfinite`):
1. If `prepare_layout` rejects, returns `.error (ofLayoutError e)` before any sum or flag
   reduction.
2. Otherwise, given each rank's local 6-word flag array (`FloatSumAcc::finish`) and the received
   6-lane `MPI_Allreduce(MAX, u32, 6)` (`MpiSemantics.allreduceMax`), `wordFlags reducedFlags`
   equals `reduceFlags univ (fun s => wordFlags (localFlags s))` and `resolve_sum_nonfinite` on
   lanes `0..2` computes `sumComponentResolve` for every opaque IEEE reduced sum. -/
theorem sumComponentResolve_final (sem : MpiSemantics k)
    (calls : Fin k → LayoutPreflight.Call) (m : LayoutPreflight.Machine k) (r : Fin k) :
    match LayoutPreflight.prepareLayout calls m r with
    | .error e =>
      (Except.error (ofLayoutError e) : Except ReductionErr FloatSumVal) = .error (ofLayoutError e)
    | .ok _ =>
      ∀ (localFlags : Fin k → Flags) (reducedFlags : Flags),
        wireFlags reducedFlags = sem.allreduceMax (fun s => wireFlags (localFlags s)) r →
        let globalFlags := PencilSpec.Algorithm.Array.ArrayOps.Norms.reduceFlags univ
          (fun s => wordFlags (localFlags s))
        wordFlags reducedFlags = globalFlags ∧
        ∃ o,
          resolve_sum_nonfinite (reducedFlags.val[0]!) (reducedFlags.val[1]!)
            (reducedFlags.val[2]!) = ok o ∧
          ∀ reduced : FloatSumVal,
            (Except.ok (applyOutcome o reduced) : Except ReductionErr FloatSumVal) =
              .ok (sumComponentResolve reduced (globalFlags 0) (globalFlags 1) (globalFlags 2)) := by
  cases LayoutPreflight.prepareLayout calls m r with
  | error e => rfl
  | ok _ =>
    intro localFlags reducedFlags hred
    have hflags := allreduceMax_flags sem localFlags r reducedFlags hred
    obtain ⟨o, ho, hSpec⟩ := resolve_sum_nonfinite_refines_floatCollectives
      (reducedFlags.val[0]!) (reducedFlags.val[1]!) (reducedFlags.val[2]!)
    refine ⟨hflags, o, ho, fun reduced => ?_⟩
    have h0 := congrFun hflags 0
    have h1 := congrFun hflags 1
    have h2 := congrFun hflags 2
    simp only [wordFlags] at h0 h1 h2
    rw [← h0, ← h1, ← h2]
    exact congrArg Except.ok (hSpec reduced)

/-- **`FloatCollectives.complexSumResolve`** (`global_sum` -> `prepare_layout`,
`reduce_sum_and_flags` -> `collective_flags` (`MPI_Allreduce(MAX, u32, 6)`),
`resolve_complex_sum` -> `resolve_sum_component` -> `resolve_sum_nonfinite`):
1. If `prepare_layout` rejects, returns `.error (ofLayoutError e)` before any sum or flag
   reduction.
2. Otherwise, given each rank's local 6-word flag array (`ComplexSumAcc::finish`) and the received
   6-lane `MPI_Allreduce(MAX, u32, 6)` (`MpiSemantics.allreduceMax`), `wordFlags reducedFlags`
   equals `reduceFlags univ (fun s => wordFlags (localFlags s))` and applying
   `resolve_sum_nonfinite` to lanes `0..2` (`re`) and `3..5` (`im`) computes `complexSumResolve`
   for every opaque IEEE reduced complex sum. -/
theorem complexSumResolve_final (sem : MpiSemantics k)
    (calls : Fin k → LayoutPreflight.Call) (m : LayoutPreflight.Machine k) (r : Fin k) :
    match LayoutPreflight.prepareLayout calls m r with
    | .error e =>
      (Except.error (ofLayoutError e) : Except ReductionErr ComplexSumVal) =
        .error (ofLayoutError e)
    | .ok _ =>
      ∀ (localFlags : Fin k → Flags) (reducedFlags : Flags),
        wireFlags reducedFlags = sem.allreduceMax (fun s => wireFlags (localFlags s)) r →
        let globalFlags := PencilSpec.Algorithm.Array.ArrayOps.Norms.reduceFlags univ
          (fun s => wordFlags (localFlags s))
        wordFlags reducedFlags = globalFlags ∧
        ∃ oRe oIm,
          resolve_sum_nonfinite (reducedFlags.val[0]!) (reducedFlags.val[1]!)
            (reducedFlags.val[2]!) = ok oRe ∧
          resolve_sum_nonfinite (reducedFlags.val[3]!) (reducedFlags.val[4]!)
            (reducedFlags.val[5]!) = ok oIm ∧
          ∀ reduced : ComplexSumVal,
            (Except.ok (⟨applyOutcome oRe reduced.re, applyOutcome oIm reduced.im⟩ : ComplexSumVal) :
                Except ReductionErr ComplexSumVal) =
              .ok (complexSumResolve reduced globalFlags) := by
  cases LayoutPreflight.prepareLayout calls m r with
  | error e => rfl
  | ok _ =>
    intro localFlags reducedFlags hred
    have hflags := allreduceMax_flags sem localFlags r reducedFlags hred
    obtain ⟨oRe, hRe, hReSpec⟩ := resolve_sum_nonfinite_refines_floatCollectives
      (reducedFlags.val[0]!) (reducedFlags.val[1]!) (reducedFlags.val[2]!)
    obtain ⟨oIm, hIm, hImSpec⟩ := resolve_sum_nonfinite_refines_floatCollectives
      (reducedFlags.val[3]!) (reducedFlags.val[4]!) (reducedFlags.val[5]!)
    refine ⟨hflags, oRe, oIm, hRe, hIm, fun reduced => ?_⟩
    rw [← hflags]
    simp only [complexSumResolve, wordFlags]
    exact congrArg Except.ok (congrArg₂ ComplexSumVal.mk (hReSpec reduced.re) (hImSpec reduced.im))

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
  have h0 := congrFun (allreduceMax_flags sem localFlags r reduced hred) 0
  simp only [wordFlags, PencilSpec.Algorithm.Array.ArrayOps.Norms.reduceFlags, Fin.val_zero] at h0
  rw [h0]
  apply Bool.eq_iff_iff.mpr
  simp

/-- **`FloatCollectives.hasNan`** (`global_min` -> `mapped_extreme_layout` -> `prepare_layout`,
`ExtremeState::{push, finish}` -> `merge_nonfinite_flags`, `collective_flags`, `extreme_outcome`):
1. If `prepare_layout` rejects, returns `.error (ofLayoutError e)` before any flag reduction.
2. Otherwise, folding each rank's element flags with `merge_nonfinite_flags` and reducing across
   ranks via `MPI_Allreduce(MAX, u32, 6)` sets word 0 iff `hasNan univ shards` holds, and
   `extreme_outcome` resolves `finishExtreme` (covering `None`, `Some(NaN)`, and
   `Some(val reduced)`). -/
theorem hasNan_final (sem : MpiSemantics k)
    (calls : Fin k → LayoutPreflight.Call) (m : LayoutPreflight.Machine k) (r : Fin k) :
    match LayoutPreflight.prepareLayout calls m r with
    | .error e =>
      (Except.error (ofLayoutError e) : Except ReductionErr (Option ExtFloat)) =
        .error (ofLayoutError e)
    | .ok gc =>
      ∀ (shards : Fin k → List ExtFloat) (rawFlags : Fin k → List Flags),
        (∀ s, List.Forall₂ (fun f v => ((f.val[0]!).val ≠ 0) ↔ v = .nan)
          (rawFlags s) (shards s)) →
        ∀ (globalCount : Std.Usize), globalCount.val = gc →
          ∃ localFlags : Fin k → Flags,
            (∀ s, (rawFlags s).foldlM merge_nonfinite_flags zeroFlags = ok (localFlags s)) ∧
            ∀ reduced : Flags,
              wireFlags reduced = sem.allreduceMax (fun s => wireFlags (localFlags s)) r →
              decide ((reduced.val[0]!).val ≠ 0) = hasNan univ shards ∧
              ∃ o, extreme_outcome globalCount (reduced.val[0]!) = ok o ∧
                ∀ red : WithTop (WithBot ℝ),
                  (Except.ok (applyExtreme o red) : Except ReductionErr (Option ExtFloat)) =
                    .ok (finishExtreme globalCount.val (hasNan univ shards) red) := by
  cases LayoutPreflight.prepareLayout calls m r with
  | error e => rfl
  | ok gc =>
    intro shards rawFlags hmatch globalCount _
    choose localFlags hfold hbits using fun s => fold_merge_nonfinite_flags (rawFlags s)
    refine ⟨localFlags, hfold, fun reduced hred => ?_⟩
    have hflag : decide ((reduced.val[0]!).val ≠ 0) = hasNan univ shards := by
      rw [allreduceMax_flag0 sem localFlags r reduced hred]
      unfold hasNan
      apply Bool.eq_iff_iff.mpr
      simp only [decide_eq_true_eq, mem_univ, true_and]
      constructor <;> rintro ⟨s, hs⟩
      · have h0 := hbits s 0
        dsimp only [Fin.val_zero] at h0
        have htrue : ((rawFlags s).any fun f => decide ((f.val[0]!).val ≠ 0)) = true := by
          rw [← h0, decide_eq_true_eq]; exact hs
        exact ⟨s, (any_nan_of_forall₂ (hmatch s)).mp htrue⟩
      · have h0 := hbits s 0
        dsimp only [Fin.val_zero] at h0
        have htrue : decide (((localFlags s).val[0]!).val ≠ 0) = true := by
          rw [h0]; exact (any_nan_of_forall₂ (hmatch s)).mpr hs
        exact ⟨s, of_decide_eq_true htrue⟩
    obtain ⟨o, ho, happ⟩ := finishExtreme_final globalCount (reduced.val[0]!)
    refine ⟨hflag, o, ho, fun red => ?_⟩
    rw [← hflag]
    exact congrArg Except.ok (happ red)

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
  · have hw : w = 0#i32 := IScalar.eq_of_val_eq h
    simp [hw]
  · have hw : w ≠ 0#i32 := fun e => h (congrArg IScalar.val e)
    simp [hw, h]

private lemma allreduceMax_single (sem : MpiSemantics k) (f : Fin k → ℤ) (r : Fin k) (v : ℤ)
    (hred : [v] = sem.allreduceMax (fun s => [f s]) r) :
    v = univ.sup' univ_nonempty f := by
  rw [sem.allreduceMax_lanes 1 _ (fun _ => rfl)] at hred
  have hget := congrArg (fun l => l.getD 0 0) hred
  simpa using hget

private lemma allreduceMin_single (sem : MpiSemantics k) (f : Fin k → ℤ) (r : Fin k) (v : ℤ)
    (hred : [v] = sem.allreduceMin (fun s => [f s]) r) :
    v = univ.inf' univ_nonempty f := by
  rw [sem.allreduceMin_lanes 1 _ (fun _ => rfl)] at hred
  have hget := congrArg (fun l => l.getD 0 0) hred
  simpa using hget

/-- **`Collectives.Reduction.globalAny`** (`any` -> `by_truth_layout` -> `prepare_layout`,
`truth_word`, `MPI_Allreduce(MAX, i32, 1)`, `truth_from_word`):
1. If `prepare_layout` rejects, returns `.error (ofLayoutError e)` before any truth reduction.
2. Otherwise, mapping each rank's local disjunction through `truth_word`, reducing by
   `MPI_Allreduce(MAX, i32, 1)`, and decoding through `truth_from_word` computes
   `globalAny (List.ofFn shards)`. -/
theorem globalAny_final (sem : MpiSemantics k)
    (calls : Fin k → LayoutPreflight.Call) (m : LayoutPreflight.Machine k)
    (shards : Fin k → List Bool) (r : Fin k) :
    match LayoutPreflight.prepareLayout calls m r with
    | .error e =>
      (Except.error (ofLayoutError e) : Except ReductionErr Bool) = .error (ofLayoutError e)
    | .ok _ =>
      ∃ words : Fin k → Std.I32,
        (∀ s, truth_word ((shards s).any id) = ok (words s)) ∧
        ∀ reduced : Std.I32,
          [reduced.val] = sem.allreduceMax (fun s => [(words s).val]) r →
          truth_from_word reduced = ok (globalAny (List.ofFn shards)) := by
  cases LayoutPreflight.prepareLayout calls m r with
  | error e => rfl
  | ok _ =>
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

/-- **`Collectives.Reduction.globalAll`** (`all` -> `by_truth_layout` -> `prepare_layout`,
`truth_word`, `MPI_Allreduce(MIN, i32, 1)`, `truth_from_word`):
1. If `prepare_layout` rejects, returns `.error (ofLayoutError e)` before any truth reduction.
2. Otherwise, mapping each rank's local conjunction through `truth_word`, reducing by
   `MPI_Allreduce(MIN, i32, 1)`, and decoding through `truth_from_word` computes
   `globalAll (List.ofFn shards)`. -/
theorem globalAll_final (sem : MpiSemantics k)
    (calls : Fin k → LayoutPreflight.Call) (m : LayoutPreflight.Machine k)
    (shards : Fin k → List Bool) (r : Fin k) :
    match LayoutPreflight.prepareLayout calls m r with
    | .error e =>
      (Except.error (ofLayoutError e) : Except ReductionErr Bool) = .error (ofLayoutError e)
    | .ok _ =>
      ∃ words : Fin k → Std.I32,
        (∀ s, truth_word ((shards s).all id) = ok (words s)) ∧
        ∀ reduced : Std.I32,
          [reduced.val] = sem.allreduceMin (fun s => [(words s).val]) r →
          truth_from_word reduced = ok (globalAll (List.ofFn shards)) := by
  cases LayoutPreflight.prepareLayout calls m r with
  | error e => rfl
  | ok _ =>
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
        simp only [List.foldl_cons, ih, le_min_iff, List.mem_cons]
        constructor
        · rintro ⟨⟨ha, hx⟩, hxs⟩
          exact ⟨ha, fun z hz => hz.elim (· ▸ hx) (hxs z)⟩
        · rintro ⟨ha, hxs⟩
          exact ⟨⟨ha, hxs x (.inl rfl)⟩, fun z hz => hxs z (.inr hz)⟩
    rw [hfold]
    constructor
    · intro ⟨_, hxs⟩ s _
      exact hxs (f s) (List.mem_ofFn.mpr ⟨s, rfl⟩)
    · intro h
      have h0 : y ≤ f 0 := h 0 (mem_univ 0)
      have h0id : f 0 ≤ ident := by
        have := hident (f 0)
        exact min_eq_left_iff.mp this
      refine ⟨h0.trans h0id, fun x hx => ?_⟩
      obtain ⟨s, rfl⟩ := List.mem_ofFn.mp hx
      exact h s (mem_univ s)
  exact le_antisymm ((hle _).mp le_rfl) ((hle _).mpr le_rfl)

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
        simp only [List.foldl_cons, ih, max_le_iff, List.mem_cons]
        constructor
        · rintro ⟨⟨ha, hx⟩, hxs⟩
          exact ⟨ha, fun z hz => hz.elim (· ▸ hx) (hxs z)⟩
        · rintro ⟨ha, hxs⟩
          exact ⟨⟨ha, hxs x (.inl rfl)⟩, fun z hz => hxs z (.inr hz)⟩
    rw [hfold]
    constructor
    · intro ⟨_, hxs⟩ s _
      exact hxs (f s) (List.mem_ofFn.mpr ⟨s, rfl⟩)
    · intro h
      have h0 : f 0 ≤ y := h 0 (mem_univ 0)
      have h0id : ident ≤ f 0 := by
        have := hident (f 0)
        exact max_eq_left_iff.mp this
      refine ⟨h0id.trans h0, fun x hx => ?_⟩
      obtain ⟨s, rfl⟩ := List.mem_ofFn.mp hx
      exact h s (mem_univ s)
  exact le_antisymm ((hle _).mpr le_rfl) ((hle _).mp le_rfl)

private lemma mono_inj {α : Type} [LinearOrder α] (toInt : α → ℤ)
    (hmono : ∀ a b, a ≤ b ↔ toInt a ≤ toInt b) {a b : α} (h : toInt a = toInt b) : a = b :=
  le_antisymm ((hmono a b).mpr h.le) ((hmono b a).mpr h.symm.le)

private lemma mono_inf' {α : Type} [LinearOrder α] (toInt : α → ℤ)
    (hmono : ∀ a b, a ≤ b ↔ toInt a ≤ toInt b) (f : Fin k → α) :
    univ.inf' univ_nonempty (fun s => toInt (f s)) = toInt (univ.inf' univ_nonempty f) := by
  apply le_antisymm
  · obtain ⟨s, hs, hval⟩ := Finset.exists_mem_eq_inf' univ_nonempty f
    rw [hval]
    exact Finset.inf'_le (fun t => toInt (f t)) hs
  · exact Finset.le_inf' univ_nonempty _ fun s hs =>
      (hmono _ _).mp (Finset.inf'_le f hs)

private lemma mono_sup' {α : Type} [LinearOrder α] (toInt : α → ℤ)
    (hmono : ∀ a b, a ≤ b ↔ toInt a ≤ toInt b) (f : Fin k → α) :
    univ.sup' univ_nonempty (fun s => toInt (f s)) = toInt (univ.sup' univ_nonempty f) := by
  apply le_antisymm
  · exact Finset.sup'_le univ_nonempty _ fun s hs =>
      (hmono _ _).mp (Finset.le_sup' f hs)
  · obtain ⟨s, hs, hval⟩ := Finset.exists_mem_eq_sup' univ_nonempty f
    rw [hval]
    exact Finset.le_sup' (fun t => toInt (f t)) hs

omit [NeZero k] in
private lemma blocks_foldl_eq_ofFn {α : Type} (op : α → α → α) (ident : α)
    (blocks : Fin k → List α) :
    (List.ofFn blocks).foldl (fun acc block => op acc (block.foldl op ident)) ident =
      (List.ofFn (fun s => (blocks s).foldl op ident)).foldl op ident := by
  have hmap : List.ofFn (fun s => (blocks s).foldl op ident) =
      (List.ofFn blocks).map (fun block => block.foldl op ident) := by
    simp [List.map_ofFn, Function.comp_def]
  rw [hmap, List.foldl_map]

/-- The one typed MPI MIN/MAX lane for the `f32`/`f64` path, in the `ExtFloat`
value model (which identifies signed zeros). The rank-local folds skip NaN, so
only finite values and the two infinities participate in MPI's comparison. -/
noncomputable def floatExtremeReceive (minimum : Bool) (shards : Fin k → List ExtFloat) :
    WithTop (WithBot ℝ) :=
  if minimum then univ.inf' univ_nonempty (fun s => localMin (shards s))
  else univ.sup' univ_nonempty (fun s => localMax (shards s))

/-- **`Collectives.Reduction.extreme`** (`mapped_extreme_layout` -> `prepare_layout`,
`ExtremeState::{push, finish}` -> `OrderedScalar::collective_extreme`, `merge_nonfinite_flags`,
`collective_flags`, `extreme_outcome`):
Covers BOTH ordered scalar paths on `domain = all`, each starting from `prepare_layout`:
1. **Integer / NaN-free ordered path** (`α` monotonically embedded in `ℤ`): layout rejection returns
   `.error (ofLayoutError e)`; after layout admission, folding each rank's block from its identity
   and reducing via `MPI_Allreduce(MIN/MAX)` + 6-lane flag `MAX` + `extreme_outcome` computes
   `Collectives.Reduction.extreme`.
2. **Float / `ExtFloat` path** (`f32`/`f64`, including NaN): layout rejection returns
   `.error (ofLayoutError e)`; after layout admission, folding per-element flags with
   `merge_nonfinite_flags` and reducing via `MPI_Allreduce(MAX, u32, 6)` + `extreme_outcome`
   combines the received typed MIN/MAX lane (`floatExtremeReceive` applied to the local
   `localMin`/`localMax` folds) with the global NaN flag. The typed collective result is
   separate from the six `u32` lanes, just as in Rust. -/
theorem extreme_final {α : Type} [LinearOrder α] (sem : MpiSemantics k) (minimum : Bool)
    (calls : Fin k → LayoutPreflight.Call) (m : LayoutPreflight.Machine k) (r : Fin k)
    (toInt : α → ℤ) (hmono : ∀ a b, a ≤ b ↔ toInt a ≤ toInt b)
    (ident : α) (hident : ∀ a : α, (if minimum then min a ident else max a ident) = a) :
    (match LayoutPreflight.prepareLayout calls m r with
    | .error e =>
      (Except.error (ofLayoutError e) : Except ReductionErr (Option α)) = .error (ofLayoutError e)
    | .ok gc =>
      ∀ (blocks : Fin k → List α) (rawFlags : Fin k → List Flags),
        (∀ s, ∀ f ∈ rawFlags s, (f.val[0]!).val = 0) →
        ∀ (globalCount : Std.Usize),
          globalCount.val = gc →
          globalCount.val = (List.ofFn blocks).flatten.length →
          ∀ (nanVal : α),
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
                  (Except.ok (applyOrderedExtreme nanVal o reduced) :
                      Except ReductionErr (Option α)) =
                    .ok (extreme op ident (List.ofFn blocks))) ∧
    (match LayoutPreflight.prepareLayout calls m r with
    | .error e =>
      (Except.error (ofLayoutError e) : Except ReductionErr (Option ExtFloat)) =
        .error (ofLayoutError e)
    | .ok gc =>
      ∀ (shards : Fin k → List ExtFloat) (rawFlags : Fin k → List Flags),
        (∀ s, List.Forall₂ (fun f v => ((f.val[0]!).val ≠ 0) ↔ v = .nan)
          (rawFlags s) (shards s)) →
        ∀ (globalCount : Std.Usize),
          globalCount.val = gc →
          globalCount.val = (List.ofFn shards).flatten.length →
          ∃ localFlags : Fin k → Flags,
            (∀ s, (rawFlags s).foldlM merge_nonfinite_flags zeroFlags = ok (localFlags s)) ∧
            ∀ reducedFlags : Flags,
              wireFlags reducedFlags = sem.allreduceMax (fun s => wireFlags (localFlags s)) r →
              decide ((reducedFlags.val[0]!).val ≠ 0) = hasNan univ shards ∧
              ∃ o, extreme_outcome globalCount (reducedFlags.val[0]!) = ok o ∧
                ∀ received : WithTop (WithBot ℝ),
                  received = floatExtremeReceive minimum shards →
                  (Except.ok (applyExtreme o received) : Except ReductionErr (Option ExtFloat)) =
                    .ok (finishExtreme globalCount.val (hasNan univ shards)
                      (floatExtremeReceive minimum shards))) := by
  refine ⟨?_, ?_⟩
  swap
  · have hnan := hasNan_final sem calls m r
    cases hpl : LayoutPreflight.prepareLayout calls m r with
    | error _ => rfl
    | ok gc =>
      rw [hpl] at hnan
      intro shards flags hflags gcU hgc _
      obtain ⟨localFlags, hlocal, hreduce⟩ := hnan shards flags hflags gcU hgc
      refine ⟨localFlags, hlocal, fun reducedFlags hred => ?_⟩
      obtain ⟨hnanEq, o, ho, happly⟩ := hreduce reducedFlags hred
      exact ⟨hnanEq, o, ho, fun received hrecv => hrecv ▸ happly received⟩
  cases LayoutPreflight.prepareLayout calls m r with
  | error e => rfl
  | ok gc =>
    intro blocks rawFlags hnoNan globalCount _ hcnt nanVal op localVal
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
    refine ⟨o, ho, congrArg Except.ok ?_⟩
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
`prepare_layout`, `ExtremeState::{push, finish}` -> `merge_nonfinite_flags`, `extreme_outcome`):
specialization of `extreme_final` to `minimum = true` and `ident = ⊤`, covering layout rejection,
integer `globalMin`, and float `ExtFloat` `finishExtreme`/`hasNan` (including `Some(NaN)`). -/
theorem globalMin_final {α : Type} [LinearOrder α] [OrderTop α] (sem : MpiSemantics k)
    (calls : Fin k → LayoutPreflight.Call) (m : LayoutPreflight.Machine k) (r : Fin k)
    (toInt : α → ℤ) (hmono : ∀ a b, a ≤ b ↔ toInt a ≤ toInt b) :
    (match LayoutPreflight.prepareLayout calls m r with
    | .error e =>
      (Except.error (ofLayoutError e) : Except ReductionErr (Option α)) = .error (ofLayoutError e)
    | .ok gc =>
      ∀ (blocks : Fin k → List α) (rawFlags : Fin k → List Flags),
        (∀ s, ∀ f ∈ rawFlags s, (f.val[0]!).val = 0) →
        ∀ (globalCount : Std.Usize),
          globalCount.val = gc →
          globalCount.val = (List.ofFn blocks).flatten.length →
          ∀ (nanVal : α),
            let localVal : Fin k → α := fun s => (blocks s).foldl min ⊤
            ∃ localFlags : Fin k → Flags,
              (∀ s, (rawFlags s).foldlM merge_nonfinite_flags zeroFlags = ok (localFlags s)) ∧
              ∀ (reduced : α) (reducedFlags : Flags),
                [toInt reduced] = sem.allreduceMin (fun s => [toInt (localVal s)]) r →
                wireFlags reducedFlags = sem.allreduceMax (fun s => wireFlags (localFlags s)) r →
                ∃ o, extreme_outcome globalCount (reducedFlags.val[0]!) = ok o ∧
                  (Except.ok (applyOrderedExtreme nanVal o reduced) :
                      Except ReductionErr (Option α)) =
                    .ok (globalMin (List.ofFn blocks))) ∧
    (match LayoutPreflight.prepareLayout calls m r with
    | .error e =>
      (Except.error (ofLayoutError e) : Except ReductionErr (Option ExtFloat)) =
        .error (ofLayoutError e)
    | .ok gc =>
      ∀ (shards : Fin k → List ExtFloat) (rawFlags : Fin k → List Flags),
        (∀ s, List.Forall₂ (fun f v => ((f.val[0]!).val ≠ 0) ↔ v = .nan)
          (rawFlags s) (shards s)) →
        ∀ (globalCount : Std.Usize),
          globalCount.val = gc →
          globalCount.val = (List.ofFn shards).flatten.length →
          ∃ localFlags : Fin k → Flags,
            (∀ s, (rawFlags s).foldlM merge_nonfinite_flags zeroFlags = ok (localFlags s)) ∧
            ∀ reducedFlags : Flags,
              wireFlags reducedFlags = sem.allreduceMax (fun s => wireFlags (localFlags s)) r →
              decide ((reducedFlags.val[0]!).val ≠ 0) = hasNan univ shards ∧
              ∃ o, extreme_outcome globalCount (reducedFlags.val[0]!) = ok o ∧
                ∀ received : WithTop (WithBot ℝ),
                  received = floatExtremeReceive true shards →
                  (Except.ok (applyExtreme o received) : Except ReductionErr (Option ExtFloat)) =
                    .ok (finishExtreme globalCount.val (hasNan univ shards)
                      (floatExtremeReceive true shards))) := by
  simpa [globalMin] using
    extreme_final sem true calls m r toInt hmono (⊤ : α) (fun _ => min_eq_left le_top)

/-- **`Collectives.Reduction.globalMax`** (`global_max` -> `mapped_extreme_layout` ->
`prepare_layout`, `ExtremeState::{push, finish}` -> `merge_nonfinite_flags`, `extreme_outcome`):
specialization of `extreme_final` to `minimum = false` and `ident = ⊥`, covering layout rejection,
integer `globalMax`, and float `ExtFloat` `finishExtreme`/`hasNan` (including `Some(NaN)`). -/
theorem globalMax_final {α : Type} [LinearOrder α] [OrderBot α] (sem : MpiSemantics k)
    (calls : Fin k → LayoutPreflight.Call) (m : LayoutPreflight.Machine k) (r : Fin k)
    (toInt : α → ℤ) (hmono : ∀ a b, a ≤ b ↔ toInt a ≤ toInt b) :
    (match LayoutPreflight.prepareLayout calls m r with
    | .error e =>
      (Except.error (ofLayoutError e) : Except ReductionErr (Option α)) = .error (ofLayoutError e)
    | .ok gc =>
      ∀ (blocks : Fin k → List α) (rawFlags : Fin k → List Flags),
        (∀ s, ∀ f ∈ rawFlags s, (f.val[0]!).val = 0) →
        ∀ (globalCount : Std.Usize),
          globalCount.val = gc →
          globalCount.val = (List.ofFn blocks).flatten.length →
          ∀ (nanVal : α),
            let localVal : Fin k → α := fun s => (blocks s).foldl max ⊥
            ∃ localFlags : Fin k → Flags,
              (∀ s, (rawFlags s).foldlM merge_nonfinite_flags zeroFlags = ok (localFlags s)) ∧
              ∀ (reduced : α) (reducedFlags : Flags),
                [toInt reduced] = sem.allreduceMax (fun s => [toInt (localVal s)]) r →
                wireFlags reducedFlags = sem.allreduceMax (fun s => wireFlags (localFlags s)) r →
                ∃ o, extreme_outcome globalCount (reducedFlags.val[0]!) = ok o ∧
                  (Except.ok (applyOrderedExtreme nanVal o reduced) :
                      Except ReductionErr (Option α)) =
                    .ok (globalMax (List.ofFn blocks))) ∧
    (match LayoutPreflight.prepareLayout calls m r with
    | .error e =>
      (Except.error (ofLayoutError e) : Except ReductionErr (Option ExtFloat)) =
        .error (ofLayoutError e)
    | .ok gc =>
      ∀ (shards : Fin k → List ExtFloat) (rawFlags : Fin k → List Flags),
        (∀ s, List.Forall₂ (fun f v => ((f.val[0]!).val ≠ 0) ↔ v = .nan)
          (rawFlags s) (shards s)) →
        ∀ (globalCount : Std.Usize),
          globalCount.val = gc →
          globalCount.val = (List.ofFn shards).flatten.length →
          ∃ localFlags : Fin k → Flags,
            (∀ s, (rawFlags s).foldlM merge_nonfinite_flags zeroFlags = ok (localFlags s)) ∧
            ∀ reducedFlags : Flags,
              wireFlags reducedFlags = sem.allreduceMax (fun s => wireFlags (localFlags s)) r →
              decide ((reducedFlags.val[0]!).val ≠ 0) = hasNan univ shards ∧
              ∃ o, extreme_outcome globalCount (reducedFlags.val[0]!) = ok o ∧
                ∀ received : WithTop (WithBot ℝ),
                  received = floatExtremeReceive false shards →
                  (Except.ok (applyExtreme o received) : Except ReductionErr (Option ExtFloat)) =
                    .ok (finishExtreme globalCount.val (hasNan univ shards)
                      (floatExtremeReceive false shards))) := by
  simpa [globalMax] using
    extreme_final sem false calls m r toInt hmono (⊥ : α) (fun _ => max_eq_left bot_le)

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

/-- The checked conversion from MPI's communicator size precedes `reserve_agreed_vec`.
Here `size` is the nonnegative size of the matched intracommunicator. -/
def integerCommunicatorSize (size usizeMax : ℕ) : Except ReductionErr ℕ :=
  if size ≤ usizeMax then .ok size else .error .countOverflow

/-- An MPI size is a positive `i32`; a 32- or 64-bit `usize` can represent it. -/
theorem integerCommunicatorSize_supported (size usizeMax : ℕ)
    (hMPI : size < 2 ^ 31) (hUsize : 2 ^ 32 - 1 ≤ usizeMax) :
    integerCommunicatorSize size usizeMax = .ok size := by
  have hfit : size ≤ usizeMax := by omega
  simp [integerCommunicatorSize, hfit]

/-- `try_reserve_exact elements` on the local partials vector can only fail with
`AllocationFailed` (`elements` is the converted communicator size). -/
def integerReservation {k : ℕ} (reserve : Fin k → ℕ → Bool) (elements : ℕ) (s : Fin k) :
    Except ReductionErr Unit :=
  if reserve s elements then .ok () else .error .allocationFailed

private theorem integerReservation_error {k : ℕ} (reserve : Fin k → ℕ → Bool)
    (elements : ℕ) (s : Fin k) (e : ReductionErr)
    (h : integerReservation reserve elements s = .error e) : e = .allocationFailed := by
  unfold integerReservation at h
  split at h
  · cases h
  · exact (Except.error.inj h).symm

/-- **`Collectives.Reduction.rankResult`** (`global_sum` -> `prepare_layout`, `agree_sum_result`,
`prepare_integer_collective_sum`, `integer_collective_sum_prepared` -> `checked_sum_i32`/`_i64`,
`gate_word`, `gate_outcome`): staged integer sum protocol for both `i32` (31 value bits) and
`i64` (63 value bits), from public entry:
1. `prepare_layout` (`LayoutPreflight.prepareLayout`): rejects with `.error (ofLayoutError e)`
   before local fold, `localSum` gate, overflow `MAX`, reservation, or `Allgather`.
2. Each rank computes its local partial with `checked_sum_i32`/`_i64`.
3. `agree_sum_result` runs the `localSum` gate (`gate_word` -> `MPI_Allreduce(MIN, i32, 1)` ->
   `gate_outcome`). If any rank overflowed locally, `agree_sum_result` runs the overflow
   `MPI_Allreduce(MAX, i32, 1)` yielding `globalOv.val = 1 ≠ 0`, so the received-MAX decision
   returns `.error .integerOverflow = optToSumResult (rankResult ...)` before partials reservation
   or `Allgather`.
4. If every local fold succeeded, `prepare_integer_collective_sum` first converts the communicator
   size. A failed conversion returns `CountOverflow` without a reservation MIN; on supported MPI
   targets `integerCommunicatorSize_supported` excludes it. On success the converted size is the
   exact reservation length. The reservation MIN returns `AllocationFailed` on a failing rank and
   `preconditionFailed` on healthy peers, before `Allgather`.
5. After reservation succeeds, `integer_collective_sum_prepared` folds the received `Allgather`
   buffer `received` via `checked_sum_i32`/`_i64`, returning `optToSumResult (rankResult ...)`
   (including terminal `.error .integerOverflow` on post-gather overflow with no further MPI
   calls). -/
theorem rankResult_final (sem : MpiSemantics k)
    (calls : Fin k → LayoutPreflight.Call) (m : LayoutPreflight.Machine k)
    (reserve : Fin k → ℕ → Bool) (r : Fin k) :
    match LayoutPreflight.prepareLayout calls m r with
    | .error e =>
      (Except.error (ofLayoutError e) : Except ReductionErr ℤ) = .error (ofLayoutError e)
    | .ok _ =>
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
                    globalOv.val = 1 ∧
                    (if globalOv.val ≠ 0 then
                      (Except.error ReductionErr.integerOverflow : Except ReductionErr ℤ)
                    else .error .preconditionFailed) = .error .integerOverflow) ∧
                  ∀ received : List ℤ,
                    optToSumResult (rankResult 31 blockInts received) = .error .integerOverflow
                | .Proceed =>
                  ∃ parts : Fin k → Std.I32, (∀ s, locals s = some (parts s)) ∧
                    match integerCommunicatorSize k m.usizeMax with
                    | .error e => (Except.error e : Except ReductionErr ℤ) = .error .countOverflow
                    | .ok elements =>
                      let reserveRes := integerReservation reserve elements
                        ∃ wordRes : Fin k → Std.I32,
                          (∀ s, gate_word (reserveRes s).isOk = ok (wordRes s)) ∧
                          ∀ reducedRes : Std.I32,
                            [reducedRes.val] = sem.allreduceMin (fun s => [(wordRes s).val]) r →
                            ∃ goRes, gate_outcome (reserveRes r).isOk reducedRes = ok goRes ∧
                              match goRes with
                              | .LocalFailed =>
                                reserveRes r = .error .allocationFailed ∧
                                  agreeErr .preconditionFailed reserveRes r = .error .allocationFailed
                              | .PeerFailed =>
                                agreeErr .preconditionFailed reserveRes r = .error .preconditionFailed
                              | .Proceed =>
                                (∀ s, reserveRes s = .ok ()) ∧
                                ∀ received : Slice Std.I32,
                                  ∃ finalOpt, checked_sum_i32 received = ok finalOpt ∧
                                    optToSumResult (finalOpt.map (·.val)) =
                                      optToSumResult
                                        (rankResult 31 blockInts (received.val.map (·.val)))) ∧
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
                    globalOv.val = 1 ∧
                    (if globalOv.val ≠ 0 then
                      (Except.error ReductionErr.integerOverflow : Except ReductionErr ℤ)
                    else .error .preconditionFailed) = .error .integerOverflow) ∧
                  ∀ received : List ℤ,
                    optToSumResult (rankResult 63 blockInts received) = .error .integerOverflow
                | .Proceed =>
                  ∃ parts : Fin k → Std.I64, (∀ s, locals s = some (parts s)) ∧
                    match integerCommunicatorSize k m.usizeMax with
                    | .error e => (Except.error e : Except ReductionErr ℤ) = .error .countOverflow
                    | .ok elements =>
                      let reserveRes := integerReservation reserve elements
                        ∃ wordRes : Fin k → Std.I32,
                          (∀ s, gate_word (reserveRes s).isOk = ok (wordRes s)) ∧
                          ∀ reducedRes : Std.I32,
                            [reducedRes.val] = sem.allreduceMin (fun s => [(wordRes s).val]) r →
                            ∃ goRes, gate_outcome (reserveRes r).isOk reducedRes = ok goRes ∧
                              match goRes with
                              | .LocalFailed =>
                                reserveRes r = .error .allocationFailed ∧
                                  agreeErr .preconditionFailed reserveRes r = .error .allocationFailed
                              | .PeerFailed =>
                                agreeErr .preconditionFailed reserveRes r = .error .preconditionFailed
                              | .Proceed =>
                                (∀ s, reserveRes s = .ok ()) ∧
                                ∀ received : Slice Std.I64,
                                  ∃ finalOpt, checked_sum_i64 received = ok finalOpt ∧
                                    optToSumResult (finalOpt.map (·.val)) =
                                      optToSumResult
                                        (rankResult 63 blockInts (received.val.map (·.val)))) := by
  cases LayoutPreflight.prepareLayout calls m r with
  | error e => rfl
  | ok _ =>
    constructor
    · -- i32 branch
      intro blocks blockInts
      choose locals hlocOk hlocVal using fun s => checkedSum_final.1 (blocks s)
      obtain ⟨wordOk, hwordOk, hgateOk⟩ := gate_composed sem (fun s => (locals s).isSome) r
      refine ⟨locals, hlocOk, wordOk, hwordOk, fun reducedOk hredOk => ?_⟩
      refine ⟨_, hgateOk reducedOk hredOk, ?_⟩
      by_cases hcv : PencilSpec.Algorithm.Array.Preflight.collectiveValid (R := univ) univ_nonempty
          (fun s => (locals s).isSome) = true
      · simp only [hcv, ↓reduceIte]
        have hallLoc : ∀ s, (locals s).isSome = true := fun s =>
          (PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff univ_nonempty _).mp hcv s
            (mem_univ s)
        have hexParts : ∀ s, ∃ p : Std.I32, locals s = some p := fun s => by
          cases hl : locals s with
          | none => have := hallLoc s; simp [hl] at this
          | some p => exact ⟨p, rfl⟩
        choose parts hparts using hexParts
        have hmapSome : blockInts.mapM (checkedSum 31) = some (List.ofFn fun s => (parts s).val) :=
          mapM_ofFn_eq_some (checkedSum 31) (fun s => (blocks s).val.map (·.val))
            (fun s => (parts s).val) fun s => by
              rw [← hlocVal s, hparts s]; rfl
        refine ⟨parts, hparts, ?_⟩
        by_cases hfit : k ≤ m.usizeMax
        · simp only [integerCommunicatorSize, hfit, ↓reduceIte]
          let reserveRes := integerReservation reserve k
          obtain ⟨wordRes, hwordRes, hgateRes⟩ :=
            agreeErr_gate_step sem .preconditionFailed reserveRes r
          refine ⟨wordRes, hwordRes, fun reducedRes hredRes => ?_⟩
          obtain ⟨goRes, hgoRes, hresBranch⟩ := hgateRes reducedRes hredRes
          refine ⟨goRes, hgoRes, ?_⟩
          cases goRes with
          | LocalFailed =>
            obtain ⟨e, he, hout⟩ := hresBranch
            have heq := integerReservation_error reserve k r e he
            subst e
            exact ⟨he, hout⟩
          | PeerFailed => exact hresBranch.2
          | Proceed =>
            obtain ⟨_, _, _, hallRes⟩ := hresBranch
            have hresAll : ∀ s, reserveRes s = .ok () := fun s => by
              cases hrs : reserveRes s with
              | error e => have := hallRes s; rw [hrs] at this; cases this
              | ok u => cases u; rfl
            refine ⟨hresAll, fun received => ?_⟩
            obtain ⟨finalOpt, hfinOk, hfinVal⟩ := checkedSum_final.1 received
            refine ⟨finalOpt, hfinOk, ?_⟩
            simp [rankResult, hmapSome, hfinVal]
        · simp [integerCommunicatorSize, hfit]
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
            globalOv.val = 1 ∧
            (if globalOv.val ≠ 0 then
              (Except.error ReductionErr.integerOverflow : Except ReductionErr ℤ)
            else .error .preconditionFailed) = .error .integerOverflow) ∧
            ∀ received : List ℤ,
              optToSumResult (rankResult 31 blockInts received) = .error .integerOverflow :=
          ⟨fun globalOv hred => by
              have h1 := overflow_max_eq_one sem (fun s => (locals s).isSome) hex r globalOv hred
              exact ⟨h1, by simp [h1]⟩,
            fun received => by simp [rankResult, hnone, optToSumResult]⟩
        cases (locals r).isSome <;> exact hbranch
    · -- i64 branch
      intro blocks blockInts
      choose locals hlocOk hlocVal using fun s => checkedSum_final.2 (blocks s)
      obtain ⟨wordOk, hwordOk, hgateOk⟩ := gate_composed sem (fun s => (locals s).isSome) r
      refine ⟨locals, hlocOk, wordOk, hwordOk, fun reducedOk hredOk => ?_⟩
      refine ⟨_, hgateOk reducedOk hredOk, ?_⟩
      by_cases hcv : PencilSpec.Algorithm.Array.Preflight.collectiveValid (R := univ) univ_nonempty
          (fun s => (locals s).isSome) = true
      · simp only [hcv, ↓reduceIte]
        have hallLoc : ∀ s, (locals s).isSome = true := fun s =>
          (PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff univ_nonempty _).mp hcv s
            (mem_univ s)
        have hexParts : ∀ s, ∃ p : Std.I64, locals s = some p := fun s => by
          cases hl : locals s with
          | none => have := hallLoc s; simp [hl] at this
          | some p => exact ⟨p, rfl⟩
        choose parts hparts using hexParts
        have hmapSome : blockInts.mapM (checkedSum 63) = some (List.ofFn fun s => (parts s).val) :=
          mapM_ofFn_eq_some (checkedSum 63) (fun s => (blocks s).val.map (·.val))
            (fun s => (parts s).val) fun s => by
              rw [← hlocVal s, hparts s]; rfl
        refine ⟨parts, hparts, ?_⟩
        by_cases hfit : k ≤ m.usizeMax
        · simp only [integerCommunicatorSize, hfit, ↓reduceIte]
          let reserveRes := integerReservation reserve k
          obtain ⟨wordRes, hwordRes, hgateRes⟩ :=
            agreeErr_gate_step sem .preconditionFailed reserveRes r
          refine ⟨wordRes, hwordRes, fun reducedRes hredRes => ?_⟩
          obtain ⟨goRes, hgoRes, hresBranch⟩ := hgateRes reducedRes hredRes
          refine ⟨goRes, hgoRes, ?_⟩
          cases goRes with
          | LocalFailed =>
            obtain ⟨e, he, hout⟩ := hresBranch
            have heq := integerReservation_error reserve k r e he
            subst e
            exact ⟨he, hout⟩
          | PeerFailed => exact hresBranch.2
          | Proceed =>
            obtain ⟨_, _, _, hallRes⟩ := hresBranch
            have hresAll : ∀ s, reserveRes s = .ok () := fun s => by
              cases hrs : reserveRes s with
              | error e => have := hallRes s; rw [hrs] at this; cases this
              | ok u => cases u; rfl
            refine ⟨hresAll, fun received => ?_⟩
            obtain ⟨finalOpt, hfinOk, hfinVal⟩ := checkedSum_final.2 received
            refine ⟨finalOpt, hfinOk, ?_⟩
            simp [rankResult, hmapSome, hfinVal]
        · simp [integerCommunicatorSize, hfit]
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
            globalOv.val = 1 ∧
            (if globalOv.val ≠ 0 then
              (Except.error ReductionErr.integerOverflow : Except ReductionErr ℤ)
            else .error .preconditionFailed) = .error .integerOverflow) ∧
            ∀ received : List ℤ,
              optToSumResult (rankResult 63 blockInts received) = .error .integerOverflow :=
          ⟨fun globalOv hred => by
              have h1 := overflow_max_eq_one sem (fun s => (locals s).isSome) hex r globalOv hred
              exact ⟨h1, by simp [h1]⟩,
            fun received => by simp [rankResult, hnone, optToSumResult]⟩
        cases (locals r).isSome <;> exact hbranch

private lemma optToSumResult_eq_error_iff (o : Option ℤ) :
    optToSumResult o = .error .integerOverflow ↔ o = none := by
  cases o <;> simp [optToSumResult]

/-- **`Collectives.Reduction.twoStage`** (`global_sum` -> `prepare_layout`, `agree_sum_result`,
`prepare_integer_collective_sum`, `integer_collective_sum_prepared` -> `checked_sum_i32`/`_i64`,
`gate_word`, `gate_outcome`, `MPI_Allgather`): composes `rankResult_final` with `sem.allgather`
from public entry so layout rejection, received overflow-MAX `IntegerOverflow`, exact partials
reservation errors, and rank-ordered post-gather `checked_sum_*` all produce exact `ReductionErr`
or `twoStage` outcomes. -/
theorem twoStage_final (sem : MpiSemantics k)
    (calls : Fin k → LayoutPreflight.Call) (m : LayoutPreflight.Machine k)
    (reserve : Fin k → ℕ → Bool) (r : Fin k) :
    match LayoutPreflight.prepareLayout calls m r with
    | .error e =>
      (Except.error (ofLayoutError e) : Except ReductionErr ℤ) = .error (ofLayoutError e)
    | .ok _ =>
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
                    globalOv.val = 1 ∧
                    (if globalOv.val ≠ 0 then
                      (Except.error ReductionErr.integerOverflow : Except ReductionErr ℤ)
                    else .error .preconditionFailed) = .error .integerOverflow) ∧
                  optToSumResult (twoStage 31 blockInts) = .error .integerOverflow
                | .Proceed =>
                  ∃ parts : Fin k → Std.I32, (∀ s, locals s = some (parts s)) ∧
                    match integerCommunicatorSize k m.usizeMax with
                    | .error e => (Except.error e : Except ReductionErr ℤ) = .error .countOverflow
                    | .ok elements =>
                      let reserveRes := integerReservation reserve elements
                        ∃ wordRes : Fin k → Std.I32,
                          (∀ s, gate_word (reserveRes s).isOk = ok (wordRes s)) ∧
                          ∀ reducedRes : Std.I32,
                            [reducedRes.val] = sem.allreduceMin (fun s => [(wordRes s).val]) r →
                            ∃ goRes, gate_outcome (reserveRes r).isOk reducedRes = ok goRes ∧
                              match goRes with
                              | .LocalFailed =>
                                reserveRes r = .error .allocationFailed ∧
                                  agreeErr .preconditionFailed reserveRes r = .error .allocationFailed
                              | .PeerFailed =>
                                agreeErr .preconditionFailed reserveRes r = .error .preconditionFailed
                              | .Proceed =>
                                (∀ s, reserveRes s = .ok ()) ∧
                                ∀ received : Slice Std.I32,
                                  received.val = sem.allgather (fun s => [parts s]) r →
                                  ∃ finalOpt, checked_sum_i32 received = ok finalOpt ∧
                                    optToSumResult (finalOpt.map (·.val)) =
                                      optToSumResult (twoStage 31 blockInts)) ∧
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
                    globalOv.val = 1 ∧
                    (if globalOv.val ≠ 0 then
                      (Except.error ReductionErr.integerOverflow : Except ReductionErr ℤ)
                    else .error .preconditionFailed) = .error .integerOverflow) ∧
                  optToSumResult (twoStage 63 blockInts) = .error .integerOverflow
                | .Proceed =>
                  ∃ parts : Fin k → Std.I64, (∀ s, locals s = some (parts s)) ∧
                    match integerCommunicatorSize k m.usizeMax with
                    | .error e => (Except.error e : Except ReductionErr ℤ) = .error .countOverflow
                    | .ok elements =>
                      let reserveRes := integerReservation reserve elements
                        ∃ wordRes : Fin k → Std.I32,
                          (∀ s, gate_word (reserveRes s).isOk = ok (wordRes s)) ∧
                          ∀ reducedRes : Std.I32,
                            [reducedRes.val] = sem.allreduceMin (fun s => [(wordRes s).val]) r →
                            ∃ goRes, gate_outcome (reserveRes r).isOk reducedRes = ok goRes ∧
                              match goRes with
                              | .LocalFailed =>
                                reserveRes r = .error .allocationFailed ∧
                                  agreeErr .preconditionFailed reserveRes r = .error .allocationFailed
                              | .PeerFailed =>
                                agreeErr .preconditionFailed reserveRes r = .error .preconditionFailed
                              | .Proceed =>
                                (∀ s, reserveRes s = .ok ()) ∧
                                ∀ received : Slice Std.I64,
                                  received.val = sem.allgather (fun s => [parts s]) r →
                                  ∃ finalOpt, checked_sum_i64 received = ok finalOpt ∧
                                    optToSumResult (finalOpt.map (·.val)) =
                                      optToSumResult (twoStage 63 blockInts)) := by
  have hrr := rankResult_final sem calls m reserve r
  cases hpl : LayoutPreflight.prepareLayout calls m r with
  | error e => rfl
  | ok gc =>
    rw [hpl] at hrr
    obtain ⟨h32, h64⟩ := hrr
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
        have hnone := (optToSumResult_eq_error_iff _).mp (hrr [])
        unfold rankResult at hnone
        cases hm : blockInts.mapM (checkedSum 31) with
        | none => simp [twoStage, hm, optToSumResult]
        | some ps =>
          have h0 : checkedSum 31 [] = some 0 := rfl
          rw [hm, Option.bind_some, h0] at hnone
          exact absurd hnone (Option.some_ne_none 0)
      | PeerFailed =>
        obtain ⟨hov, hrr⟩ := hbranch
        refine ⟨hov, ?_⟩
        have hnone := (optToSumResult_eq_error_iff _).mp (hrr [])
        unfold rankResult at hnone
        cases hm : blockInts.mapM (checkedSum 31) with
        | none => simp [twoStage, hm, optToSumResult]
        | some ps =>
          have h0 : checkedSum 31 [] = some 0 := rfl
          rw [hm, Option.bind_some, h0] at hnone
          exact absurd hnone (Option.some_ne_none 0)
      | Proceed =>
        obtain ⟨parts, hparts, hsize⟩ := hbranch
        refine ⟨parts, hparts, ?_⟩
        cases hz : integerCommunicatorSize k m.usizeMax with
        | error e => simpa only [hz] using hsize
        | ok elements =>
          rw [hz] at hsize
          obtain ⟨wordRes, hwordRes, hresStage⟩ := hsize
          refine ⟨wordRes, hwordRes, fun reducedRes hredRes => ?_⟩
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
            congr 1
            apply rankResult_eq
            intro ps hps i
            have hpsEq : ps = List.ofFn fun s => (parts s).val := by
              have hmap : blockInts.mapM (checkedSum 31) = some (List.ofFn fun s => (parts s).val) :=
                mapM_ofFn_eq_some (checkedSum 31) (fun s => (blocks s).val.map (·.val))
                  (fun s => (parts s).val) fun s => by
                    obtain ⟨o, ho, hval⟩ := checkedSum_final.1 (blocks s)
                    have heq : o = some (parts s) :=
                      (Result.ok_injective (ho.symm.trans (hlocOk s))).trans (hparts s)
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
        have hnone := (optToSumResult_eq_error_iff _).mp (hrr [])
        unfold rankResult at hnone
        cases hm : blockInts.mapM (checkedSum 63) with
        | none => simp [twoStage, hm, optToSumResult]
        | some ps =>
          have h0 : checkedSum 63 [] = some 0 := rfl
          rw [hm, Option.bind_some, h0] at hnone
          exact absurd hnone (Option.some_ne_none 0)
      | PeerFailed =>
        obtain ⟨hov, hrr⟩ := hbranch
        refine ⟨hov, ?_⟩
        have hnone := (optToSumResult_eq_error_iff _).mp (hrr [])
        unfold rankResult at hnone
        cases hm : blockInts.mapM (checkedSum 63) with
        | none => simp [twoStage, hm, optToSumResult]
        | some ps =>
          have h0 : checkedSum 63 [] = some 0 := rfl
          rw [hm, Option.bind_some, h0] at hnone
          exact absurd hnone (Option.some_ne_none 0)
      | Proceed =>
        obtain ⟨parts, hparts, hsize⟩ := hbranch
        refine ⟨parts, hparts, ?_⟩
        cases hz : integerCommunicatorSize k m.usizeMax with
        | error e => simpa only [hz] using hsize
        | ok elements =>
          rw [hz] at hsize
          obtain ⟨wordRes, hwordRes, hresStage⟩ := hsize
          refine ⟨wordRes, hwordRes, fun reducedRes hredRes => ?_⟩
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
            congr 1
            apply rankResult_eq
            intro ps hps i
            have hpsEq : ps = List.ofFn fun s => (parts s).val := by
              have hmap : blockInts.mapM (checkedSum 63) = some (List.ofFn fun s => (parts s).val) :=
                mapM_ofFn_eq_some (checkedSum 63) (fun s => (blocks s).val.map (·.val))
                  (fun s => (parts s).val) fun s => by
                    obtain ⟨o, ho, hval⟩ := checkedSum_final.2 (blocks s)
                    have heq : o = some (parts s) :=
                      (Result.ok_injective (ho.symm.trans (hlocOk s))).trans (hparts s)
                    rw [← hval, heq]; rfl
              exact Option.some.inj (hps.symm.trans hmap)
            rw [hpsEq, hgather, MpiSemantics.allgather_single, List.map_ofFn, Function.comp_def]

end PencilSpec.Impl.Array.CollectivesProtocolRefinement
