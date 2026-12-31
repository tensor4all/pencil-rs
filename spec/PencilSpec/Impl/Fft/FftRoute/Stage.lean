import Aeneas
import PencilSpec.Algorithm.Fft.PlanBuild
import PencilSpec.Algorithm.Fft.R2rRequest
import PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteExecution
import PencilSpec.Impl.FftRouteKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Fft.FftRoute.Axis
import PencilSpec.Impl.Fft.FftRoute.Fold

/-! Refinement of the stage kernels `effective_kind`, `op_accepts` and `stage_lengths`: the kind a
stage runs in each direction (`R2rOp::for_direction`, `R2rStages::run`) and the length loop of
`build_core`'s local preparation (`check_stage_lengths`). -/
namespace PencilSpec.Impl.Fft.FftRoute.Stage

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Impl.RefinementCommon
open FftRoute.Axis FftRoute.Fold
open PencilSpec.Spec.Fft.Dft (R2rKind r2rCoeff dftKernel)
open PencilSpec.Spec.Fft.DistributedFft (ApiDir Plan)
open PencilSpec.Algorithm.Fft.PlanBuild (kindWord)
open PencilSpec.Algorithm.Fft.R2rRequest (checkedLogicalDftLen opAccepts r2rPrepareValidate
  checkedFoldLen PrepareFailure)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.UnifiedBuildRoute (effectiveKind)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteExecution (stageFor ExecStage StageOp)

/-! ## The kind of a stage in each direction -/

/-- **`effectiveKind`** (`R2rOp::for_direction`): on the discriminant of a kind, the kernel returns
the discriminant of the kind the stage runs in direction `d` (`inverse = (d = inverse)`). -/
theorem effective_kind_effectiveKind_final (d : ApiDir) (k : R2rKind) (kind : Std.Usize)
    (hk : kind.val = kindWord k) :
    ∃ e, effective_kind (decide (d = .inverse)) kind = ok e ∧
      e.val = kindWord (effectiveKind d k) := by
  cases d <;> cases k <;> simp_all [effective_kind, kindWord, effectiveKind, R2rKind.backwardKind]

/-! ## The length loop of a warm-up -/

/-- **`opAccepts`** (`build_core`, `op_accepts`): `logical` is `None` for a Hartley or Fourier
stage and the kind's checked logical DFT length of line length `n` for an R2R stage
(`Request::logical_len`). -/
theorem op_accepts_opAccepts_final (op : Option R2rKind) (n : ℕ)
    (logical : Option (Option Std.Usize))
    (hl : logical.map (Option.map (·.val)) = op.map fun k => checkedLogicalDftLen Usize.max k n) :
    op_accepts logical = ok (opAccepts Usize.max op n) := by
  cases op with
  | none => cases logical with
    | none => rfl
    | some x => simp at hl
  | some k => cases logical with
    | none => simp at hl
    | some x =>
      simp only [Option.map_some, Option.some.injEq] at hl
      cases x <;> simp [op_accepts, opAccepts, ← hl, core.option.Option.is_some]

/-- The values of the `logical` slice of `stage_lengths`. -/
abbrev lvals (s : Slice (Option (Option Std.Usize))) : List (Option (Option ℕ)) :=
  s.val.map (Option.map (Option.map (·.val)))

/-- The folds of the `dims` slice of `stage_lengths`. -/
abbrev dvals (s : Slice (Array Std.Usize 3#usize)) : List (List ℕ) := s.val.map avals

/-- `op_accepts` on values. -/
def accepts : Option (Option ℕ) → Bool
  | some len => len.isSome
  | none => true

/-- `stage_lengths` on values from `acc`: the first rejected line or overflowing fold fails. -/
def stageLengths : List (Option (Option ℕ) × List ℕ) → ℕ → core.result.Result ℕ RouteKernelError
  | [], acc => .Ok acc
  | (l, d) :: rest, acc =>
    if accepts l then
      match checkedProd 1 d with
      | some n => stageLengths rest (max acc n)
      | none => .Err .PreparationFailed
    else .Err .InvalidShape

/-- The value of a kernel result. -/
def rvals : core.result.Result Std.Usize RouteKernelError → core.result.Result ℕ RouteKernelError
  | .Ok x => .Ok x.val
  | .Err e => .Err e

private lemma op_accepts_spec (l : Option (Option Std.Usize)) :
    op_accepts l = ok (accepts (l.map (Option.map (·.val)))) := by
  cases l with
  | none => rfl
  | some x => cases x <;> rfl

private lemma stage_lengths_loop_spec (logical : Slice (Option (Option Std.Usize)))
    (dims : Slice (Array Std.Usize 3#usize)) (required index : Std.Usize)
    (hlen : logical.length = dims.length) (hi : index.val ≤ dims.length) :
    stage_lengths_loop logical dims required index ⦃ r =>
      rvals r = stageLengths (((lvals logical).zip (dvals dims)).drop index.val) required.val ⦄ := by
  have hmax := Slice.length_ineq dims
  wp_loop stage_lengths_loop measure (fun st : Std.Usize × Std.Usize => dims.length - st.2.val)
    inv (fun st => st.2.val ≤ dims.length ∧
      stageLengths (((lvals logical).zip (dvals dims)).drop index.val) required.val =
        stageLengths (((lvals logical).zip (dvals dims)).drop st.2.val) st.1.val)
  · rintro ⟨req, i⟩ ⟨hi', hinv⟩
    dsimp only at *
    unfold stage_lengths_loop.body
    wp_if_lt hlt | hge
    · have hil : i.val < logical.length := by omega
      wp_idx logical i as o ho
      rw [op_accepts_spec]
      simp only [bind_ok]
      have hdrop : ((lvals logical).zip (dvals dims)).drop i.val =
          (o.map (Option.map (·.val)), avals (dims.val[i.val]'(by simp [Slice.length] at hlt; omega))) ::
            ((lvals logical).zip (dvals dims)).drop (i.val + 1) := by
        rw [List.drop_eq_getElem_cons (by simp [Slice.length] at *; omega)]
        simp [ho, Slice.length] at *
      rw [hdrop] at hinv
      by_cases hacc : accepts (o.map (Option.map (·.val))) = true
      · simp only [hacc, ↓reduceIte]
        wp_idx dims i as a ha
        obtain ⟨r, hr, hpost⟩ := fold_len_spec a
        rw [hr, bind_ok]
        have hav : avals a = avals (dims.val[i.val]'(by simp [Slice.length] at hlt; omega)) := by
          rw [ha]
        rw [stageLengths.eq_2, ite_eq_left hacc, ← hav] at hinv
        revert hpost
        cases hc : checkedProd 1 (avals a) with
        | none =>
          rintro rfl
          rw [hc] at hinv
          wp_try_err_ok Std.Usize RouteKernelError RouteKernelError.PreparationFailed
          rw [hinv]; rfl
        | some n =>
          rintro ⟨len, rfl, hlen⟩
          rw [hc] at hinv
          wp_try_ok len
          have hreq : (if len > req then ok len else ok req : Result Std.Usize) =
              ok (if len > req then len else req) := by split_ifs <;> rfl
          rw [hreq, bind_ok]
          wp_step_i dims i as i1 hi1
          have hmaxv : (if len > req then len else req).val = max req.val n := by
            subst hlen
            split_ifs with h
            · rw [gt_iff_lt, UScalar.lt_equiv] at h; omega
            · rw [gt_iff_lt, UScalar.lt_equiv] at h; omega
          wp_ok ⟨⟨by omega, by rw [hinv, hi1, hmaxv]⟩, by omega⟩
      · simp only [hacc, Bool.false_eq_true, ↓reduceIte]
        rw [stageLengths.eq_2, ite_eq_right hacc] at hinv
        wp_ok (by rw [hinv]; rfl)
    · wp_ok (by
        rw [hinv, List.drop_of_length_le (by simp [Slice.length] at *; omega)]
        rfl)
  · exact ⟨hi, rfl⟩

private lemma stageLengths_r2rPrepareValidate (L : List ((ℕ × ℕ × ℕ) × Option R2rKind)) (acc : ℕ)
    (hlead : ∀ s ∈ L, s.1.1 ≤ Usize.max) :
    stageLengths (L.map fun s => (s.2.map fun k => checkedLogicalDftLen Usize.max k s.1.2.1,
        [s.1.1, s.1.2.1, s.1.2.2])) acc =
      match r2rPrepareValidate Usize.max L with
      | some .invalidShape => .Err .InvalidShape
      | some .foldLen => .Err .PreparationFailed
      | none => .Ok (L.foldl (fun m s => max m (s.1.1 * s.1.2.1 * s.1.2.2)) acc) := by
  induction L generalizing acc with
  | nil => rfl
  | cons s rest ih =>
    obtain ⟨⟨a, b, c⟩, op⟩ := s
    have hacc : accepts (op.map fun k => checkedLogicalDftLen Usize.max k b) = opAccepts Usize.max op b := by
      cases op <;> rfl
    have hprod := checkedProd_eq_checkedFoldLen a b c (hlead _ List.mem_cons_self)
    simp only [List.map_cons, stageLengths, hacc, r2rPrepareValidate, hprod, List.foldl_cons]
    by_cases hop : opAccepts Usize.max op b = true
    · simp only [hop, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      cases hf : checkedFoldLen Usize.max (a, b, c) with
      | none => rfl
      | some n =>
        have hn : n = a * b * c := by
          unfold checkedFoldLen at hf; split_ifs at hf; exact (Option.some.inj hf).symm
        simp only [Option.isNone_some, Bool.false_eq_true, ↓reduceIte]
        rw [ih _ fun x hx => hlead x (List.mem_cons_of_mem _ hx), hn]
    · simp [hop]

/-- **`r2rPrepareValidate`** (`build_core`, `stage_lengths`): over the stages' folds and,
for each R2R stage, its kind's checked logical DFT length, the kernel fails at the first stage
whose line is rejected (`InvalidShape`) or whose fold length overflows (`PreparationFailed`), as
`r2rPrepareValidate` orders them; otherwise it returns the largest fold length, the warm-up
buffer's length. -/
theorem stage_lengths_r2rPrepareValidate_final (L : List ((ℕ × ℕ × ℕ) × Option R2rKind))
    (logical : Slice (Option (Option Std.Usize))) (dims : Slice (Array Std.Usize 3#usize))
    (hd : dvals dims = L.map fun s => [s.1.1, s.1.2.1, s.1.2.2])
    (hl : lvals logical = L.map fun s => s.2.map fun k => checkedLogicalDftLen Usize.max k s.1.2.1) :
    ∃ r, stage_lengths logical dims = ok r ∧
      match r2rPrepareValidate Usize.max L with
      | some .invalidShape => r = .Err .InvalidShape
      | some .foldLen => r = .Err .PreparationFailed
      | none => ∃ req, r = .Ok req ∧
          req.val = L.foldl (fun m s => max m (s.1.1 * s.1.2.1 * s.1.2.2)) 0 := by
  have hlen : logical.length = dims.length := by
    have h1 := congrArg List.length hd
    have h2 := congrArg List.length hl
    simp [Slice.length] at h1 h2 ⊢
    omega
  obtain ⟨r, hr, hpost⟩ := wp_spec_to_exists
    (stage_lengths_loop_spec logical dims 0#usize 0#usize hlen (by simp))
  refine ⟨r, hr, ?_⟩
  have hlead : ∀ s ∈ L, s.1.1 ≤ Usize.max := by
    intro s hs
    have : [s.1.1, s.1.2.1, s.1.2.2] ∈ dvals dims := by rw [hd]; exact List.mem_map_of_mem hs
    obtain ⟨x, -, hx⟩ := List.mem_map.1 this
    have hmem : s.1.1 ∈ avals x := by rw [hx]; simp
    obtain ⟨y, -, hy⟩ := List.mem_map.1 hmem
    rw [← hy]; exact usize_val_le_max y
  have hzip : (lvals logical).zip (dvals dims) = L.map fun s =>
      (s.2.map fun k => checkedLogicalDftLen Usize.max k s.1.2.1, [s.1.1, s.1.2.1, s.1.2.2]) := by
    rw [hl, hd, List.zip_map']
  have h0 : ((0#usize : Std.Usize).val) = 0 := rfl
  rw [h0, List.drop_zero, hzip, stageLengths_r2rPrepareValidate L _ hlead] at hpost
  revert hpost
  rcases r with req | e <;> rcases r2rPrepareValidate Usize.max L with _ | f <;>
    (try rcases f with _ | _) <;> simp [rvals]

/-! ## `Call.prepare` -/

section Prepare

open PencilSpec.Algorithm.Fft.PlanBuild (Call stageKind)
open PencilSpec.Algorithm.Fft.PlanRequest (Request)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold (stageFold)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.StorageRoute (onGrid)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.UnifiedBuildRoute (RouteParts)

variable {N M : ℕ}

/-- The `(fold, kind)` list that `Call.prepare`'s length loop reads, in route order. -/
noncomputable def prepareList (c : Call N M) (q : Request N) (parts : RouteParts N M) :
    List ((ℕ × ℕ × ℕ) × Option R2rKind) :=
  parts.stages.map fun s =>
    (stageFold ((onGrid c.input s.output).layout c.coord) s.axis c.extra.prod,
      stageKind q.transform s.axis)

/-- **`Call.prepare`** (`build_core`'s local preparation): a fault of `prepare_stages` or
`real::prepare_boundary` (`setup`) is returned before any fold exists; after them the length loop
`stage_lengths` (`check_stage_lengths`) runs over the stage folds and R2R logical lengths, and its
first failure is the result (`InvalidShape` is `MpiFftError::InvalidShape`, `PreparationFailed` is
`FftError::PreparationFailed`); only when it passes does the family's warm-up (`warm`) run, with a
buffer of the returned largest fold length. -/
theorem build_core_prepare_final (c : Call N M) (q : Request N) (parts : RouteParts N M)
    (setup warm : Option PencilSpec.Spec.Fft.DistributedFft.Error) :
    (∀ e, setup = some e → c.prepare q parts Usize.max setup warm = .error e) ∧
    (setup = none → ∀ (logical : Slice (Option (Option Std.Usize)))
        (dims : Slice (Array Std.Usize 3#usize)),
      dvals dims = (prepareList c q parts).map (fun s => [s.1.1, s.1.2.1, s.1.2.2]) →
      lvals logical = (prepareList c q parts).map
        (fun s => s.2.map fun k => checkedLogicalDftLen Usize.max k s.1.2.1) →
      ∃ r, stage_lengths logical dims = ok r ∧
        match r with
        | .Ok req => req.val = (prepareList c q parts).foldl
              (fun m s => max m (s.1.1 * s.1.2.1 * s.1.2.2)) 0 ∧
            c.prepare q parts Usize.max setup warm = (match warm with
              | some e => .error e
              | none => .ok ())
        | .Err .InvalidShape => c.prepare q parts Usize.max setup warm = .error .invalidShape
        | .Err .PreparationFailed =>
            c.prepare q parts Usize.max setup warm = .error .otherPreflight
        | .Err _ => False) := by
  refine ⟨fun e he => by rw [he]; rfl, fun hs logical dims hd hl => ?_⟩
  subst hs
  obtain ⟨r, hr, hpost⟩ := stage_lengths_r2rPrepareValidate_final _ logical dims hd hl
  refine ⟨r, hr, ?_⟩
  have hprep : c.prepare q parts Usize.max none warm =
      match r2rPrepareValidate Usize.max (prepareList c q parts) with
      | some f => .error f.toError
      | none => match warm with
        | some e => .error e
        | none => .ok () := rfl
  rw [hprep]
  revert hpost
  rcases r2rPrepareValidate Usize.max (prepareList c q parts) with _ | f
  · rintro ⟨req, rfl, hreq⟩; exact ⟨hreq, by cases warm <;> rfl⟩
  · rcases f with _ | _ <;> rintro rfl <;> rfl

end Prepare

/-! ## The stage of an R2R or Hartley plan -/

/-- **`stageFor`** (`R2rStages::run`, R2R and Hartley plans): the stage's operation is its bound
kind turned by `R2rOp::for_direction` (`effective_kind` on the discriminant; `R2R_KINDS` maps the
result back to the kind), run as the line transform of that kind with the plan's `R2rNorm`; a
Hartley stage runs the same Hartley line transform in both directions. -/
theorem r2r_stages_run_stageFor_final {N : ℕ} (p : Plan N) (bound : Fin N → Option R2rKind)
    (d : ApiDir) (a : Fin N) :
    (∀ kinds norm k (kind : Std.Usize), p.transform = .r2r kinds norm → bound a = some k →
      kind.val = kindWord k →
      ∃ e, effective_kind (decide (d = .inverse)) kind = ok e ∧ ∃ K, e.val = kindWord K ∧
        stageFor p bound d a = ⟨a, .line fun j m => ↑(r2rCoeff K (p.full a) j m),
          norm.scale (K.normalizationFactor (p.full a))⟩) ∧
    (∀ norm, p.transform = .dht norm → stageFor p bound d a = ⟨a, .line fun j m =>
        (((dftKernel (p.full a) j m).re - (dftKernel (p.full a) j m).im : ℝ) : ℂ),
        norm.scale (p.full a)⟩) := by
  refine ⟨fun kinds norm k kind ht hb hk => ?_, fun norm ht => ?_⟩
  · obtain ⟨e, he, hev⟩ := effective_kind_effectiveKind_final d k kind hk
    refine ⟨e, he, effectiveKind d k, hev, ?_⟩
    unfold stageFor
    rw [ht, hb]
    rfl
  · unfold stageFor
    rw [ht]

end PencilSpec.Impl.Fft.FftRoute.Stage
