import Aeneas
import PencilSpec.Algorithm.Array.Collectives
import PencilSpec.Algorithm.Array.FloatCollectives
import PencilSpec.Algorithm.Array.ArrayOps.Norms
import PencilSpec.Impl.ArrayControlKernel
import PencilSpec.Impl.RefinementCommon

/-!
# Collective decisions of `array_control_kernel.rs`: `extreme_outcome`, `local_first`, `norm_edge`

- `finishExtreme_final`: `ExtremeState::finish` (`collectives.rs`) matches `extreme_outcome` on
  the global element count and the reduced NaN flag (`applyExtreme`); for every reduced value
  this is `FloatCollectives.finishExtreme`. The reduced value itself is an IEEE result for float
  `OrderedScalar` instantiations (`f32`/`f64`); integer instantiations pass `flags[0] = 0` with
  integer `MPI_MIN`/`MPI_MAX` (`Collectives.Reduction.extreme`).
- `localFirst_final`: `gather_layout` passes `local_first` its view length, rank and the
  communicator size; that is `Collectives.Gather.localFirst`.
- `normEdge_final`: `finish_scaled_norm` passes `norm_edge` the reduced flags and whether the
  reduced scale is infinite or zero; its outcome is `Norms.normEdge` for every flag word, scale
  and count. Reading the `f64` scale as a `NormMag` is IEEE behaviour.
- `finish_final`: `finish_scaled_norm`'s discrete result. `norm_is_nan` on the reduced flag words is
  `Norms.nanFlag`; on NaN it returns before the scale MAX, else `norm_edge` picks `+Inf`, zero or
  the scaled sum (`finishOf`). Edge, value and reduction count are `Norms.finish`; only the scaled
  value itself is an IEEE result.
-/

namespace PencilSpec.Impl.Array.CollectiveDecisionRefinement

open Aeneas Aeneas.Std Result
open PencilSpec.Impl.ArrayControlKernel
open PencilSpec.Impl.RefinementCommon

open PencilSpec.Algorithm.Array.FloatCollectives in
/-- What `ExtremeState::finish` returns for each outcome. -/
def applyExtreme : ExtremeOutcome → WithTop (WithBot ℝ) → Option ExtFloat
  | .Empty, _ => none
  | .Nan, _ => some .nan
  | .UseReduced, reduced => some (.val reduced)

open PencilSpec.Algorithm.Array.FloatCollectives in
/-- `extreme_outcome` followed by `ExtremeState::finish`'s match is `finishExtreme` on the global
count and the nonzero reading of the reduced NaN flag, for every reduced value. -/
theorem finishExtreme_final (globalCount : Std.Usize) (nan : Std.U32) :
    ∃ o, extreme_outcome globalCount nan = ok o ∧ ∀ reduced,
      applyExtreme o reduced = finishExtreme globalCount.val (decide (nan.val ≠ 0)) reduced := by
  unfold extreme_outcome
  have e (x : Std.U32) : (x != 0#u32) = decide (x.val ≠ 0) := by
    by_cases h : x.val = 0
    · simp [UScalar.eq_of_val_eq (j := 0#u32) (by simpa using h)]
    · simp [show x ≠ 0#u32 from fun e => h (by simp [e]), h]
  simp only [e, usize_eq_zero_iff]
  by_cases hc : globalCount.val = 0 <;> by_cases hn : nan.val = 0 <;>
    simp [hc, hn, applyExtreme, finishExtreme]

open PencilSpec.Algorithm.Array.Collectives.Gather in
/-- `local_first` on this rank's block count, rank and the communicator size `R` is `localFirst`:
the rank, or `R` for an empty block. -/
theorem localFirst_final {R : ℕ} (counts : Fin R → ℕ) (r : Fin R)
    (count rank size : Std.Usize) (hcount : count.val = counts r) (hrank : rank.val = r.val)
    (hsize : size.val = R) :
    ∃ x, local_first count rank size = ok x ∧ x.val = localFirst counts r := by
  unfold local_first localFirst
  by_cases hc : counts r = 0
  · exact ⟨size, by simp [usize_eq_zero_iff, hcount, hc], by simp [hc, hsize]⟩
  · exact ⟨rank, by simp [hcount, hc], by simp [hc, hrank]⟩

private theorem u32_ne_zero (x : Std.U32) : (x != 0#u32) = decide (x.val ≠ 0) := by
  by_cases h : x.val = 0
  · simp [UScalar.eq_of_val_eq (j := 0#u32) (by simpa using h)]
  · simp [show x ≠ 0#u32 from fun e => h (by simp [e]), h]

private theorem flag_word (flags : Std.Array Std.U32 6#usize) (i : Std.Usize) (hi : i.val < 6) :
    flags.index_usize i = ok (flags.val[i.val]!) := by
  have hlen : flags.val.length = 6 := flags.property
  have h := Array.index_usize_spec flags i (by simp [Std.Array.length, hlen, hi])
  rw [← getElem_eq_getElem! _ _ (by omega)]
  exact eq_ok_of_spec h

open PencilSpec.Algorithm.Array.ArrayOps.Norms in
/-- What `finish_scaled_norm` does with each `norm_edge` outcome: return `+Inf` or zero, or go on to
the scaled sum (`none`). -/
def edgeOf : NormEdgeOutcome → Option PencilSpec.Spec.Array.ArrayOps.NormEdge
  | .PosInf => some .posInf
  | .Zero => some .zero
  | .Scaled => none

open PencilSpec.Algorithm.Array.ArrayOps.Norms in
/-- `norm_edge` on the reduced flag words (flag `i` set when word `i` is nonzero), whether the
reduced scale `scale` is `+Inf` or zero, and the global count is `normEdge`. -/
theorem normEdge_final (flags : Std.Array Std.U32 6#usize) (scaleInf scaleZero : Bool)
    (count : Std.Usize) (scale : NormMag) (hinf : scaleInf = decide (scale = .posInf))
    (hzero : scaleZero = decide (scale = .finite 0)) :
    ∃ o, norm_edge flags scaleInf scaleZero count = ok o ∧
      edgeOf o = normEdge (fun i => decide ((flags.val[i.val]!).val ≠ 0)) scale count.val := by
  unfold norm_edge
  simp only [flag_word flags 1#usize (by simp), flag_word flags 2#usize (by simp),
    flag_word flags 4#usize (by simp), flag_word flags 5#usize (by simp), bind_ok, u32_ne_zero,
    usize_eq_zero_iff, hinf, hzero, normEdge, infFlag]
  by_cases h1 : (flags.val[1]!).val = 0 <;> by_cases h2 : (flags.val[2]!).val = 0 <;>
    by_cases h4 : (flags.val[4]!).val = 0 <;> by_cases h5 : (flags.val[5]!).val = 0 <;>
    by_cases hs : scale = .posInf <;> by_cases hz : scale = .finite 0 <;>
    by_cases hc : count.val = 0 <;> simp_all [edgeOf]

/-- The reduced flag words read as flags: flag `i` is set when word `i` is nonzero. -/
def wordFlags (flags : Std.Array Std.U32 6#usize) : Fin 6 → Bool :=
  fun i => decide ((flags.val[i.val]!).val ≠ 0)

open PencilSpec.Algorithm.Array.ArrayOps.Norms in
/-- What `finish_scaled_norm` returns after `norm_is_nan` found no NaN, with its reduction count:
`+Inf` or zero after the flag and scale MAX (two reductions), else the scaled value `v` after the
SUM of the scaled sums (three). -/
def finishOf : NormEdgeOutcome → NNReal → NormResult
  | .PosInf, _ => ⟨.posInf, 2, none⟩
  | .Zero, _ => ⟨.zero, 2, some 0⟩
  | .Scaled, v => ⟨.finitePos, 3, some v⟩

open PencilSpec.Algorithm.Array.ArrayOps.Norms in
/-- `finish_scaled_norm` on the reduced flag words and the global count. `norm_is_nan` is `nanFlag`;
when it holds, the NaN result after one reduction is `Norms.finish` for every reduced scale and
scaled sum (Rust reduces neither). Otherwise, for the MAX-reduced scale read as `scale`,
`norm_edge`'s outcome followed by `finishOf` is `Norms.finish`, whose scaled value
`scale * sqrt (scaledSum scale)` is the IEEE result Rust computes. -/
theorem finish_final (flags : Std.Array Std.U32 6#usize) (count : Std.Usize) :
    norm_is_nan flags = ok (nanFlag (wordFlags flags)) ∧
    (nanFlag (wordFlags flags) = true → ∀ scale scaledSum,
      finish (wordFlags flags) scale count.val scaledSum = ⟨.nan, 1, none⟩) ∧
    (nanFlag (wordFlags flags) = false → ∀ (scale : NormMag) (scaleInf scaleZero : Bool),
      scaleInf = decide (scale = .posInf) → scaleZero = decide (scale = .finite 0) →
      ∃ o, norm_edge flags scaleInf scaleZero count = ok o ∧ ∀ scaledSum,
        finishOf o (scale.value * NNReal.sqrt (scaledSum scale.value)) =
          finish (wordFlags flags) scale count.val scaledSum) := by
  refine ⟨?_, fun hnan scale scaledSum => by simp [finish, hnan],
    fun hnan scale scaleInf scaleZero hinf hzero => ?_⟩
  · unfold norm_is_nan
    simp only [flag_word flags 0#usize (by simp), flag_word flags 3#usize (by simp), bind_ok,
      u32_ne_zero, nanFlag, wordFlags]
    split <;> simp_all
  · obtain ⟨o, ho, hedge⟩ := normEdge_final flags scaleInf scaleZero count scale hinf hzero
    have hedge' : edgeOf o = normEdge (wordFlags flags) scale count.val := hedge
    refine ⟨o, ho, fun scaledSum => ?_⟩
    simp only [finish, hnan, Bool.false_eq_true, ↓reduceIte]
    rw [← hedge']
    cases o <;> rfl

end PencilSpec.Impl.Array.CollectiveDecisionRefinement
