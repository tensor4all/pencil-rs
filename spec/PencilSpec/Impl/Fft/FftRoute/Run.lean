import Aeneas
import PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteExecution
import PencilSpec.Impl.FftRouteKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Fft.FftRoute.Route

/-! Refinement of the FFT execution-path kernels `fft_stage_op`, `boundary_stage` and
`run_action` (`crates/pencil-fft/src/route_kernel.rs`), called by `run_c2c_stage`
(`crates/pencil-fft/src/distributed/unified.rs`), `MpiFftPlan::{execute_into, run_in_place}`
(`crates/pencil-fft/src/distributed/unified/same_type.rs`), and `real::execute_real`
(`crates/pencil-fft/src/distributed/unified/real.rs`), to `RouteExecution.{stageFor,
executeRoute}`. -/
namespace PencilSpec.Impl.Fft.FftRoute.Run

open Aeneas Aeneas.Std Result
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Spec.Fft.Dft (R2rKind)
open PencilSpec.Spec.Fft.FftApi (FftNorm)
open PencilSpec.Spec.Fft.DistributedFft (ApiDir MathDir Field Plan Transform fourierKernel)
open PencilSpec.Algorithm.Fft.DistributedFftRoute
open PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteExecution (ExecStage StageOp stageFor
  executeStages planRoute executeRoute)

/-- Kernel orientation corresponding to a real plan orientation. -/
def realOrientation : UnifiedBuildRoute.Orientation → FftRouteKernel.Orientation
  | .r2c => .R2c
  | .c2r => .C2r

/-! ## `fft_stage_op` -/

/-- Exact evaluation of `fft_stage_op` on every `(orientation, inverse, is_boundary)`. -/
theorem fft_stage_op_spec (orientation : Option FftRouteKernel.Orientation)
    (inverse is_boundary : Bool) :
    fft_stage_op orientation inverse is_boundary =
      let backward := match orientation with
        | some .C2r => !inverse
        | _ => inverse
      match orientation, is_boundary, backward with
      | some _, true, false => ok .RealToComplex
      | some _, true, true => ok .ComplexToReal
      | _, _, false => ok .ComplexForward
      | _, _, true => ok .ComplexBackward := by
  cases orientation with
  | none => cases inverse <;> cases is_boundary <;> simp [fft_stage_op]
  | some o => cases o <;> cases inverse <;> cases is_boundary <;> simp [fft_stage_op]

/-- The `StageOp` denoted by a kernel `FftStageOp` on axis `a` of plan `p`. -/
noncomputable def toStageOp {N : ℕ} (p : Plan N) (a : Fin N) : FftStageOp → StageOp
  | .ComplexForward => .line (fourierKernel .forward p.full a)
  | .ComplexBackward => .line (fourierKernel .backward p.full a)
  | .RealToComplex => .r2c
  | .ComplexToReal => .c2r

/-- The mathematical direction (`MathDir`) denoted by a kernel `FftStageOp`. -/
def toMathDir : FftStageOp → MathDir
  | .ComplexForward | .RealToComplex => .forward
  | .ComplexBackward | .ComplexToReal => .backward

/-- Per-axis FFT normalization scale for a `MathDir`. -/
noncomputable def fftScaleOf {N : ℕ} (p : Plan N) (norm : FftNorm) (dir : MathDir)
    (a : Fin N) : ℝ :=
  match dir with
  | .forward => norm.forwardScale (p.full a)
  | .backward => norm.backwardScale (p.full a)

/-! ## `boundary_stage` -/

/-- Exact evaluation of `boundary_stage` on every `(orientation, stage_count)`. -/
theorem boundary_stage_spec (orientation : FftRouteKernel.Orientation) (stage_count : Std.Usize) :
    ∃ r, boundary_stage orientation stage_count = ok r ∧
      if stage_count.val = 0 then
        r = .Err .PreparationFailed
      else
        ∃ idx, r = .Ok idx ∧
          idx.val = match orientation with
            | .R2c => 0
            | .C2r => stage_count.val - 1 := by
  unfold boundary_stage
  by_cases h0 : stage_count = 0#usize
  · have hv : stage_count.val = 0 := by rw [h0]; rfl
    refine ⟨.Err .PreparationFailed, by simp [h0], by simp [hv]⟩
  · have hv : stage_count.val ≠ 0 := fun h => h0 (UScalar.eq_of_val_eq h)
    cases orientation with
    | R2c =>
      refine ⟨.Ok 0#usize, by simp [h0], by simp [hv]⟩
    | C2r =>
      obtain ⟨i, hi, hiv⟩ := wp_spec_to_exists (Usize.sub_spec (x := stage_count) (y := 1#usize)
        (by simp; omega))
      refine ⟨.Ok i, by simp [h0, hi], by simp [hv, hiv.1]⟩

/-! ## `run_action` -/

/-- Exact evaluation of `run_action` on every `(stage_count, inverse, step)` across 32-bit and
64-bit `usize`. -/
theorem run_action_spec (stage_count : Std.Usize) (inverse : Bool) (step : Std.Usize) :
    ∃ r, run_action stage_count inverse step = ok r ∧
      if stage_count.val = 0 then
        r = .Err .PreparationFailed
      else if stage_count.val ≤ step.val / 2 then
        r = .Err .LengthMismatch
      else if !inverse then
        if step.val % 2 = 0 then
          ∃ t, r = .Ok (.Move t false) ∧ t.val = step.val / 2
        else
          ∃ s, r = .Ok (.Stage s) ∧ s.val = step.val / 2
      else
        if step.val % 2 = 0 then
          ∃ s, r = .Ok (.Stage s) ∧ s.val = stage_count.val - 1 - step.val / 2
        else
          ∃ t, r = .Ok (.Move t true) ∧ t.val = stage_count.val - 1 - step.val / 2 := by
  unfold run_action
  by_cases h0 : stage_count = 0#usize
  · have hv : stage_count.val = 0 := by rw [h0]; rfl
    refine ⟨.Err .PreparationFailed, by simp [h0], by simp [hv]⟩
  · have hv : stage_count.val ≠ 0 := fun h => h0 (UScalar.eq_of_val_eq h)
    have h2ne : (2#usize : Std.Usize).val ≠ 0 := by decide
    obtain ⟨pair, hdiv, hpair⟩ := wp_spec_to_exists (Usize.div_spec (x := step) (y := 2#usize) h2ne)
    have hpair' : pair.val = step.val / 2 := hpair
    by_cases hge : stage_count.val ≤ pair.val
    · have hge' : stage_count.val ≤ step.val / 2 := by omega
      refine ⟨.Err .LengthMismatch, by simp [h0, hdiv, Nat.not_lt.mpr hge], by simp [hv, hge']⟩
    · have hlt : step.val / 2 < stage_count.val := by omega
      have hltu : pair.val < stage_count.val := by omega
      obtain ⟨rem, hmod, hrem⟩ := wp_spec_to_exists (Usize.rem_spec (x := step) (y := 2#usize) h2ne)
      have hrem' : rem.val = step.val % 2 := hrem
      cases inverse with
      | false =>
        by_cases h1 : rem = 1#usize
        · have hmod1 : step.val % 2 = 1 := by rw [← hrem', h1]; rfl
          refine ⟨.Ok (.Stage pair), by simp [h0, hdiv, hltu, hmod, h1],
            by simp [hv, Nat.not_le.mpr hlt, hmod1, hpair']⟩
        · have hmod0 : step.val % 2 = 0 := by
            have hne : rem.val ≠ 1 := fun h => h1 (UScalar.eq_of_val_eq h)
            omega
          refine ⟨.Ok (.Move pair false), by simp [h0, hdiv, hltu, hmod, h1],
            by simp [hv, Nat.not_le.mpr hlt, hmod0, hpair']⟩
      | true =>
        obtain ⟨i1, hi1, hi1v⟩ :=
          wp_spec_to_exists (Usize.sub_spec (x := stage_count) (y := 1#usize) (by simp; omega))
        have hi1_val : i1.val = stage_count.val - 1 := by simpa using hi1v.1
        obtain ⟨st, hst, hstv⟩ :=
          wp_spec_to_exists (Usize.sub_spec (x := i1) (y := pair) (by omega))
        have hstv' : st.val = stage_count.val - 1 - step.val / 2 := by
          have := hstv.1; omega
        by_cases h1 : rem = 1#usize
        · have hmod1 : step.val % 2 = 1 := by rw [← hrem', h1]; rfl
          refine ⟨.Ok (.Move st true), by simp [h0, hdiv, hltu, hmod, hi1, hst, h1],
            by simp [hv, Nat.not_le.mpr hlt, hmod1, hstv']⟩
        · have hmod0 : step.val % 2 = 0 := by
            have hne : rem.val ≠ 1 := fun h => h1 (UScalar.eq_of_val_eq h)
            omega
          refine ⟨.Ok (.Stage st), by simp [h0, hdiv, hltu, hmod, hi1, hst, h1],
            by simp [hv, Nat.not_le.mpr hlt, hmod0, hstv']⟩

/-- Stage indices extracted by stepping `run_action` across `0 .. 2 * n` in direction `d`. -/
def runStageIndices (n : ℕ) (d : ApiDir) : List ℕ :=
  match d with
  | .forward => List.range n
  | .inverse => (List.range n).reverse

lemma runStageIndices_length (n : ℕ) (d : ApiDir) : (runStageIndices n d).length = n := by
  cases d <;> simp [runStageIndices]

lemma runStageIndices_getElem (n : ℕ) (d : ApiDir) (k : ℕ) (hk : k < n) :
    (runStageIndices n d)[k]'(by rw [runStageIndices_length]; exact hk) =
      match d with
      | .forward => k
      | .inverse => n - 1 - k := by
  cases d <;> simp [runStageIndices, List.getElem_reverse]

lemma map_runStageIndices {α : Type} (l : List α) (d : ApiDir) :
    (runStageIndices l.length d).attach.map
      (fun i => l[i.1]'(by
        have hi := i.2
        cases d <;> simp [runStageIndices] at hi <;> omega)) =
      match d with
      | .forward => l
      | .inverse => l.reverse := by
  refine List.ext_getElem ?_ fun k hk1 hk2 => ?_
  · cases d <;> simp [runStageIndices]
  · simp only [List.getElem_map, List.getElem_attach]
    cases d with
    | forward =>
      simp only [runStageIndices, List.getElem_range]
    | inverse =>
      simp only [runStageIndices, List.getElem_reverse, List.getElem_range, List.length_range]

lemma stages_from_runStageIndices {N : ℕ} (p : Plan N) (bound : Fin N → Option R2rKind)
    (d : ApiDir) :
    ((runStageIndices (planRoute p).length d).attach.map fun i =>
      stageFor p bound d ((planRoute p)[i.1]'(by
        have hi := i.2
        cases d <;> simp [runStageIndices] at hi <;> omega))) =
      (match d with | .forward => planRoute p | .inverse => (planRoute p).reverse).map
        (stageFor p bound d) := by
  rw [← map_runStageIndices (planRoute p) d, List.map_map]
  rfl

/-! ## `stageFor` finals (`run_c2c_stage` and `real::execute_real`) -/

/-- **`RouteExecution.stageFor`** (`run_c2c_stage`): on every complex plan (`fftn`) and every
transverse stage (`a ≠ r`) of a real plan (`rfftn`, `irfftn`), `fft_stage_op none
(decide (p.transform.direction d = .backward)) false` returns `ComplexForward` or
`ComplexBackward`, selecting `fft_in_place` or `ifft_in_place` with `stage_options(norm)`,
whose operation and scale match `stageFor p bound d a`. -/
theorem run_c2c_stage_stageFor_final {N : ℕ} (p : Plan N) (bound : Fin N → Option R2rKind)
    (d : ApiDir) (a : Fin N) :
    (∀ norm, p.transform = .c2c norm →
      ∃ op, fft_stage_op none (decide (p.transform.direction d = .backward)) false = ok op ∧
        (op = .ComplexForward ∨ op = .ComplexBackward) ∧
        stageFor p bound d a = ⟨a, toStageOp p a op, fftScaleOf p norm (toMathDir op) a⟩) ∧
    (∀ r norm, (p.transform = .r2c r norm ∨ p.transform = .c2r r norm) → a ≠ r →
      ∃ op, fft_stage_op none (decide (p.transform.direction d = .backward)) false = ok op ∧
        (op = .ComplexForward ∨ op = .ComplexBackward) ∧
        stageFor p bound d a = ⟨a, toStageOp p a op, fftScaleOf p norm (toMathDir op) a⟩) := by
  refine ⟨fun norm ht => ?_, fun r norm ht hne => ?_⟩
  · cases d <;> simp [ht, Transform.direction, fft_stage_op_spec, stageFor, toStageOp,
      toMathDir, fftScaleOf]
  · rcases ht with ht | ht <;> cases d <;>
      simp [ht, hne, Transform.direction, fft_stage_op_spec, stageFor, toStageOp,
        toMathDir, fftScaleOf]

/-- **`RouteExecution.stageFor`** (`real::execute_real`): for `rfftn` (`R2c`) and `irfftn`
(`C2r`), `boundary_stage` rejects `stage_count = 0` (`PreparationFailed`) and otherwise names the
real boundary stage index (`0` for `R2c`, `stage_count - 1` for `C2r`), and `fft_stage_op`
selects `RealToComplex`/`ComplexToReal` on the real boundary (`is_boundary = true`) and
`ComplexForward`/`ComplexBackward` on every transverse stage (`is_boundary = false`), matching
`stageFor p bound d a` in both API directions. -/
theorem execute_real_stageFor_final {N : ℕ} (p : Plan N) (bound : Fin N → Option R2rKind)
    (d : ApiDir) (a : Fin N) (o : UnifiedBuildRoute.Orientation) (r : Fin N) (norm : FftNorm)
    (ht : p.transform = match o with | .r2c => .r2c r norm | .c2r => .c2r r norm)
    (stage_count : Std.Usize) :
    ∃ rb, boundary_stage (realOrientation o) stage_count = ok rb ∧
      (if stage_count.val = 0 then
        rb = .Err .PreparationFailed
      else
        ∃ bidx, rb = .Ok bidx ∧
          bidx.val = (match o with | .r2c => 0 | .c2r => stage_count.val - 1)) ∧
      ∃ op, fft_stage_op (some (realOrientation o)) (decide (d = .inverse)) (decide (a = r)) =
          ok op ∧
        (if a = r then (op = .RealToComplex ∨ op = .ComplexToReal)
          else (op = .ComplexForward ∨ op = .ComplexBackward)) ∧
        stageFor p bound d a = ⟨a, toStageOp p a op, fftScaleOf p norm (toMathDir op) a⟩ := by
  obtain ⟨rb, hrb, hrb_spec⟩ := boundary_stage_spec (realOrientation o) stage_count
  refine ⟨rb, hrb, ?_, ?_⟩
  · cases o <;> simpa [realOrientation] using hrb_spec
  · cases o <;> cases d <;> by_cases har : a = r <;>
      simp [ht, har, realOrientation, fft_stage_op_spec, stageFor, Transform.direction,
        toStageOp, toMathDir, fftScaleOf]

/-! ## `executeRoute` finals (`execute_into`, `run_in_place`, `execute_real`) -/

/-- Stepping `run_action` over `0 .. 2 * n` visits every stage in exact route order (`0 .. n-1`
forward, `n-1 .. 0` inverse) and pairs each stage with its transition; `stage_count = 0` returns
`PreparationFailed` and `step / 2 ≥ stage_count` returns `LengthMismatch`. -/
lemma run_action_stage_schedule (stage_count : Std.Usize) (d : ApiDir) :
    (stage_count.val = 0 → ∀ step : Std.Usize,
      run_action stage_count (decide (d = .inverse)) step = ok (.Err .PreparationFailed)) ∧
    (0 < stage_count.val →
      (∀ step : Std.Usize, stage_count.val ≤ step.val / 2 →
        run_action stage_count (decide (d = .inverse)) step = ok (.Err .LengthMismatch)) ∧
      (∀ (k : ℕ) (hk : k < stage_count.val) (step : Std.Usize),
        step.val = (match d with | .forward => 2 * k + 1 | .inverse => 2 * k) →
        ∃ s, run_action stage_count (decide (d = .inverse)) step = ok (.Ok (.Stage s)) ∧
          s.val = (runStageIndices stage_count.val d)[k]'(by
            rw [runStageIndices_length]; exact hk))) := by
  refine ⟨fun h0 step => ?_, fun hpos => ⟨fun step hge => ?_, fun k hk step hstep => ?_⟩⟩
  · obtain ⟨r, hr, hspec⟩ := run_action_spec stage_count (decide (d = .inverse)) step
    rw [ite_eq_left h0] at hspec; exact hspec ▸ hr
  · obtain ⟨r, hr, hspec⟩ := run_action_spec stage_count (decide (d = .inverse)) step
    rw [ite_eq_right (Nat.ne_of_gt hpos), ite_eq_left hge] at hspec; exact hspec ▸ hr
  · obtain ⟨r, hr, hspec⟩ := run_action_spec stage_count (decide (d = .inverse)) step
    cases d with
    | forward =>
      dsimp only at hstep
      have hdiv : step.val / 2 = k := by omega
      have hmod : step.val % 2 = 1 := by omega
      simp only [Nat.ne_of_gt hpos, ↓reduceIte, hdiv, Nat.not_le.mpr hk, hmod,
        show decide (ApiDir.forward = ApiDir.inverse) = false from rfl, Bool.not_false,
        show (1 : ℕ) ≠ 0 by decide] at hspec
      obtain ⟨s, rfl, hsv⟩ := hspec
      exact ⟨s, hr, by rw [hsv, runStageIndices_getElem _ .forward k hk]⟩
    | inverse =>
      dsimp only at hstep
      have hdiv : step.val / 2 = k := by omega
      have hmod : step.val % 2 = 0 := by omega
      simp only [Nat.ne_of_gt hpos, ↓reduceIte, hdiv, Nat.not_le.mpr hk, hmod] at hspec
      obtain ⟨s, rfl, hsv⟩ := hspec
      exact ⟨s, hr, by rw [hsv, runStageIndices_getElem _ .inverse k hk]⟩

/-- Shared `executeRoute` refinement for same-type plans (`execute_into` and `run_in_place`):
`run_action` rejects `stage_count = 0` (`PreparationFailed`) and out-of-range steps
(`LengthMismatch`), emits every stage index of `planRoute p` (forward) or `(planRoute p).reverse`
(inverse) in exact order, and folding `stageFor p bound d` across those indices computes
`executeRoute p bound d x`. -/
theorem same_type_executeRoute_core {N : ℕ} (p : Plan N) (bound : Fin N → Option R2rKind)
    (d : ApiDir) (stage_count : Std.Usize) (x : Field N) :
    (stage_count.val = 0 → ∀ step : Std.Usize,
      run_action stage_count (decide (d = .inverse)) step = ok (.Err .PreparationFailed)) ∧
    (stage_count.val = (planRoute p).length →
      (∀ step : Std.Usize, stage_count.val ≤ step.val / 2 →
        run_action stage_count (decide (d = .inverse)) step = ok (.Err .LengthMismatch)) ∧
      (∀ (k : ℕ) (hk : k < stage_count.val) (step : Std.Usize),
        step.val = (match d with | .forward => 2 * k + 1 | .inverse => 2 * k) →
        ∃ s, run_action stage_count (decide (d = .inverse)) step = ok (.Ok (.Stage s)) ∧
          s.val = (runStageIndices stage_count.val d)[k]'(by
            rw [runStageIndices_length]; exact hk)) ∧
      executeStages p.full ((runStageIndices (planRoute p).length d).attach.map fun i =>
          stageFor p bound d ((planRoute p)[i.1]'(by
            have hi := i.2
            cases d <;> simp [runStageIndices] at hi <;> omega))) x =
        executeRoute p bound d x) := by
  have hsched := run_action_stage_schedule stage_count d
  refine ⟨hsched.1, fun hlen => ?_⟩
  have hpos : 0 < stage_count.val := by
    rw [hlen]
    exact List.length_pos_iff.mpr (UnifiedBuildRoute.routeAxes_ne_nil _ _ _)
  obtain ⟨hoor, hsteps⟩ := hsched.2 hpos
  refine ⟨hoor, fun k hk step hstep => hsteps k hk step hstep, ?_⟩
  unfold executeRoute
  rw [stages_from_runStageIndices]
  rfl

/-- **`RouteExecution.executeRoute`** (`MpiFftPlan::execute_into`): out-of-place same-type runs
(`fftn`, `r2rn`, `dhtn`) step `run_action` over `0 .. 2 * stage_count` (`stage_count = 0` is
`PreparationFailed`, `step / 2 ≥ stage_count` is `LengthMismatch`), visiting every route stage in
forward or reverse order so the composition of per-stage transforms computes
`executeRoute p bound d x`. -/
theorem execute_into_executeRoute_final {N : ℕ} (p : Plan N) (bound : Fin N → Option R2rKind)
    (d : ApiDir) (stage_count : Std.Usize) (x : Field N) :
    (stage_count.val = 0 → ∀ step : Std.Usize,
      run_action stage_count (decide (d = .inverse)) step = ok (.Err .PreparationFailed)) ∧
    (stage_count.val = (planRoute p).length →
      (∀ step : Std.Usize, stage_count.val ≤ step.val / 2 →
        run_action stage_count (decide (d = .inverse)) step = ok (.Err .LengthMismatch)) ∧
      (∀ (k : ℕ) (hk : k < stage_count.val) (step : Std.Usize),
        step.val = (match d with | .forward => 2 * k + 1 | .inverse => 2 * k) →
        ∃ s, run_action stage_count (decide (d = .inverse)) step = ok (.Ok (.Stage s)) ∧
          s.val = (runStageIndices stage_count.val d)[k]'(by
            rw [runStageIndices_length]; exact hk)) ∧
      executeStages p.full ((runStageIndices (planRoute p).length d).attach.map fun i =>
          stageFor p bound d ((planRoute p)[i.1]'(by
            have hi := i.2
            cases d <;> simp [runStageIndices] at hi <;> omega))) x =
        executeRoute p bound d x) :=
  same_type_executeRoute_core p bound d stage_count x

/-- **`RouteExecution.executeRoute`** (`MpiFftPlan::run_in_place`): in-place same-type runs
(`fftn`, `r2rn`, `dhtn`) step `run_action` over `0 .. 2 * stage_count` (`stage_count = 0` is
`PreparationFailed`, `step / 2 ≥ stage_count` is `LengthMismatch`), visiting every route stage in
forward or reverse order so the composition of per-stage transforms computes
`executeRoute p bound d x`. -/
theorem run_in_place_executeRoute_final {N : ℕ} (p : Plan N) (bound : Fin N → Option R2rKind)
    (d : ApiDir) (stage_count : Std.Usize) (x : Field N) :
    (stage_count.val = 0 → ∀ step : Std.Usize,
      run_action stage_count (decide (d = .inverse)) step = ok (.Err .PreparationFailed)) ∧
    (stage_count.val = (planRoute p).length →
      (∀ step : Std.Usize, stage_count.val ≤ step.val / 2 →
        run_action stage_count (decide (d = .inverse)) step = ok (.Err .LengthMismatch)) ∧
      (∀ (k : ℕ) (hk : k < stage_count.val) (step : Std.Usize),
        step.val = (match d with | .forward => 2 * k + 1 | .inverse => 2 * k) →
        ∃ s, run_action stage_count (decide (d = .inverse)) step = ok (.Ok (.Stage s)) ∧
          s.val = (runStageIndices stage_count.val d)[k]'(by
            rw [runStageIndices_length]; exact hk)) ∧
      executeStages p.full ((runStageIndices (planRoute p).length d).attach.map fun i =>
          stageFor p bound d ((planRoute p)[i.1]'(by
            have hi := i.2
            cases d <;> simp [runStageIndices] at hi <;> omega))) x =
        executeRoute p bound d x) :=
  same_type_executeRoute_core p bound d stage_count x

/-- **`RouteExecution.executeRoute`** (`real::execute_real`): real plans (`rfftn`, `irfftn`) select
their boundary stage index via `boundary_stage`, their boundary and transverse operations via
`fft_stage_op`, and their stage walk via `run_action`, computing `executeRoute p bound d x` in
both API directions (with `stage_count = 0` returning `PreparationFailed` and `step / 2 ≥
stage_count` returning `LengthMismatch`). -/
theorem execute_real_executeRoute_final {N : ℕ} (p : Plan N) (bound : Fin N → Option R2rKind)
    (d : ApiDir) (o : UnifiedBuildRoute.Orientation) (r : Fin N) (norm : FftNorm)
    (ht : p.transform = match o with | .r2c => .r2c r norm | .c2r => .c2r r norm)
    (stage_count : Std.Usize) (x : Field N) :
    (stage_count.val = 0 →
      boundary_stage (realOrientation o) stage_count = ok (.Err .PreparationFailed) ∧
      ∀ step : Std.Usize,
        run_action stage_count (decide (d = .inverse)) step = ok (.Err .PreparationFailed)) ∧
    (stage_count.val = (planRoute p).length →
      (∃ bidx, boundary_stage (realOrientation o) stage_count = ok (.Ok bidx) ∧
        bidx.val = (match o with | .r2c => 0 | .c2r => stage_count.val - 1)) ∧
      (∀ a : Fin N, ∃ op,
        fft_stage_op (some (realOrientation o)) (decide (d = .inverse)) (decide (a = r)) = ok op ∧
        stageFor p bound d a = ⟨a, toStageOp p a op, fftScaleOf p norm (toMathDir op) a⟩) ∧
      (∀ step : Std.Usize, stage_count.val ≤ step.val / 2 →
        run_action stage_count (decide (d = .inverse)) step = ok (.Err .LengthMismatch)) ∧
      (∀ (k : ℕ) (hk : k < stage_count.val) (step : Std.Usize),
        step.val = (match d with | .forward => 2 * k + 1 | .inverse => 2 * k) →
        ∃ s, run_action stage_count (decide (d = .inverse)) step = ok (.Ok (.Stage s)) ∧
          s.val = (runStageIndices stage_count.val d)[k]'(by
            rw [runStageIndices_length]; exact hk)) ∧
      executeStages p.full ((runStageIndices (planRoute p).length d).attach.map fun i =>
          stageFor p bound d ((planRoute p)[i.1]'(by
            have hi := i.2
            cases d <;> simp [runStageIndices] at hi <;> omega))) x =
        executeRoute p bound d x) := by
  have hcore := same_type_executeRoute_core p bound d stage_count x
  obtain ⟨rb, hrb, hrb_spec⟩ := boundary_stage_spec (realOrientation o) stage_count
  refine ⟨fun h0 => ?_, fun hlen => ?_⟩
  · refine ⟨?_, hcore.1 h0⟩
    rw [ite_eq_left h0] at hrb_spec
    exact hrb_spec ▸ hrb
  · have hpos : 0 < stage_count.val := by
      rw [hlen]
      exact List.length_pos_iff.mpr (UnifiedBuildRoute.routeAxes_ne_nil _ _ _)
    rw [ite_eq_right (Nat.ne_of_gt hpos)] at hrb_spec
    obtain ⟨bidx, rfl, hbidx⟩ := hrb_spec
    obtain ⟨hoor, hsteps, hexec⟩ := hcore.2 hlen
    refine ⟨⟨bidx, hrb, by cases o <;> simpa [realOrientation] using hbidx⟩,
      fun a => ?_, hoor, hsteps, hexec⟩
    obtain ⟨_, _, _, op, hop, -, hsf⟩ :=
      execute_real_stageFor_final p bound d a o r norm ht stage_count
    exact ⟨op, hop, hsf⟩

end PencilSpec.Impl.Fft.FftRoute.Run
