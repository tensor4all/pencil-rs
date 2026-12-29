import Aeneas
import PencilSpec.Algorithm.Array.Collectives
import PencilSpec.Algorithm.Array.FloatCollectives
import PencilSpec.Impl.ArrayControlKernel
import PencilSpec.Impl.RefinementCommon

/-!
# Collective decisions of `array_control_kernel.rs`: `extreme_outcome` and `local_first`

- `finishExtreme_final`: `ExtremeState::finish` (`collectives.rs`) matches `extreme_outcome` on
  the global element count and the reduced NaN flag (`applyExtreme`); for every reduced value
  this is `FloatCollectives.finishExtreme`. The reduced value itself is an IEEE result.
- `localFirst_final`: `gather_layout` passes `local_first` its view length, rank and the
  communicator size; that is `Collectives.Gather.localFirst`.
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

end PencilSpec.Impl.Array.CollectiveDecisionRefinement
