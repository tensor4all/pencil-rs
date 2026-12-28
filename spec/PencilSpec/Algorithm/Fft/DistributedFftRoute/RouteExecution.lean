import PencilSpec.Algorithm.Fft.DistributedFftRoute.UnifiedBuildRoute

/-! Executing a route on the logical field: stage operations, bound kinds and scales. -/
namespace PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteExecution

open PencilSpec.Spec.Fft.Dft PencilSpec.Spec.Fft.FftApi PencilSpec.Spec.Fft.R2cNd
open PencilSpec.Algorithm.Array.TransposeDistributed (Pencil DecompChange)

variable {N M : ℕ}

open PencilSpec.Spec.Fft.DistributedFft (ApiDir Transform Plan ValidRequest StageOrder)
open DistributedFftRoute.UnifiedBuildRoute

/-! ## Executing a route on the logical field -/

open PencilSpec.Spec.Fft.DistributedFft (MathDir Field Coord fourierKernel r2cNd c2rNd
  transverseInverse globalTransform scale_by_axis)

/-- The local work of one stage. -/
inductive StageOp
  | line (kernel : ℕ → ℕ → ℂ)
  | r2c
  | c2r

structure ExecStage (N : ℕ) where
  axis : Fin N
  op : StageOp
  scale : ℝ

/-- One 1-D transform along the stage axis with its per-axis normalization (`stage_options`,
`R2rOp::run`, `rfft_folded`). -/
noncomputable def ExecStage.run (full : Coord N) (s : ExecStage N) (x : Field N) : Field N :=
  fun g => match s.op with
  | .line K => (s.scale : ℂ) * applyAxis full s.axis K x g
  | .r2c => (s.scale : ℂ) * r2c (full s.axis) (fun j => (x (Function.update g s.axis j)).re) (g s.axis)
  | .c2r => ((s.scale * c2r (full s.axis) (fun k => x (Function.update g s.axis k)) (g s.axis) : ℝ) : ℂ)

noncomputable def executeStages (full : Coord N) (stages : List (ExecStage N)) (x : Field N) :
    Field N :=
  stages.foldl (fun f s => s.run full f) x

lemma executeStages_cons (full : Coord N) (s : ExecStage N) (l : List (ExecStage N))
    (x : Field N) : executeStages full (s :: l) x = executeStages full l (s.run full x) := rfl

lemma executeStages_append (full : Coord N) (l₁ l₂ : List (ExecStage N)) (x : Field N) :
    executeStages full (l₁ ++ l₂) x = executeStages full l₂ (executeStages full l₁ x) :=
  List.foldl_append

lemma run_line (full : Coord N) (a : Fin N) (K : ℕ → ℕ → ℂ) (c : ℝ) (x : Field N) :
    (⟨a, .line K, c⟩ : ExecStage N).run full x = fun g => (c : ℂ) * applyAxis full a K x g := rfl

lemma run_c2r (full : Coord N) (a : Fin N) (c : ℝ) (x : Field N) :
    (⟨a, .c2r, c⟩ : ExecStage N).run full x =
      fun g => ((c * c2r (full a) (fun k => x (Function.update g a k)) (g a) : ℝ) : ℂ) := rfl

/-- The kind of `axis` after `route_kernel::assign_r2r_kind_indices`
(`crates/pencil-fft/src/route_kernel.rs`), called by `MpiFftPlan::r2rn`'s request resolution
(`crates/pencil-fft/src/distributed/unified/r2r_stage.rs`): kinds bind to the listed order before
the route sorts. With the accepted kind counts (one shared kind or one per listed axis),
`i % kinds.length` is Rust's index `0` or `i`. -/
def bindKinds (listed : List (Fin N)) (kinds : List R2rKind) (a : Fin N) : Option R2rKind :=
  (listed.idxOf? a).bind fun i => kinds[i % kinds.length]?

/-- The stage the plan runs on route axis `a` in API direction `d`. -/
noncomputable def stageFor (p : Plan N) (bound : Fin N → Option R2rKind) (d : ApiDir)
    (a : Fin N) : ExecStage N :=
  let dir := p.transform.direction d
  let fftScale (norm : FftNorm) : ℝ := match dir with
    | .forward => norm.forwardScale (p.full a)
    | .backward => norm.backwardScale (p.full a)
  match p.transform with
  | .c2c norm => ⟨a, .line (fourierKernel dir p.full a), fftScale norm⟩
  | .r2c r norm | .c2r r norm =>
    if a = r then ⟨a, match dir with | .forward => .r2c | .backward => .c2r, fftScale norm⟩
    else ⟨a, .line (fourierKernel dir p.full a), fftScale norm⟩
  | .r2r _ norm =>
    -- `bindKinds_eq`: every route axis is bound, so the default is never read
    let k := effectiveKind d ((bound a).getD .dctI)
    ⟨a, .line fun j m => ↑(r2rCoeff k (p.full a) j m), norm.scale (k.normalizationFactor (p.full a))⟩
  | .dht norm => ⟨a, .line fun j m =>
      let z := dftKernel (p.full a) j m
      ((z.re - z.im : ℝ) : ℂ), norm.scale (p.full a)⟩

def orientationOf : Transform N → Option Orientation
  | .r2c .. => some .r2c
  | .c2r .. => some .c2r
  | _ => none

def planRoute (p : Plan N) : List (Fin N) :=
  routeAxes p.axes p.nonempty (orientationOf p.transform)

/-- `forward_into` runs the stages in route order; `inverse_into` walks the route in reverse
(`crates/pencil-fft/src/distributed/unified.rs::build_route`). -/
noncomputable def executeRoute (p : Plan N) (bound : Fin N → Option R2rKind) (d : ApiDir)
    (x : Field N) : Field N :=
  executeStages p.full
    ((match d with | .forward => planRoute p | .inverse => (planRoute p).reverse).map
      (stageFor p bound d)) x

/-- `bindKinds` on a duplicate-free list: position `i` takes kind `0` or kind `i`. -/
theorem bindKinds_getElem (listed : List (Fin N)) (hnd : listed.Nodup) (kinds : List R2rKind)
    (hlen : kinds.length = 1 ∨ kinds.length = listed.length) (i : ℕ) (hi : i < listed.length) :
    bindKinds listed kinds listed[i] = kinds[if kinds.length = 1 then 0 else i]? := by
  have hidx : listed.idxOf? listed[i] = some i := List.idxOf?_eq_some_iff.mpr
    ⟨hi, rfl, fun j hj h => absurd (hnd.getElem_inj_iff.mp h) (by omega)⟩
  by_cases h1 : kinds.length = 1
  · simp [bindKinds, hidx, h1, Nat.mod_one]
  · simp [bindKinds, hidx, h1, Nat.mod_eq_of_lt (hlen.resolve_left h1 ▸ hi : i < kinds.length)]

theorem bindKinds_eq (axes : List (Fin N)) (hnd : axes.Nodup) (kinds : List R2rKind)
    (kind : Fin N → R2rKind) (hlen : kinds.length = 1 ∨ kinds.length = axes.length)
    (hk : ∀ i : Fin axes.length,
      kinds[if kinds.length = 1 then 0 else i.val]? = some (kind axes[i])) :
    ∀ a ∈ axes, bindKinds axes kinds a = some (kind a) := by
  intro a ha
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp ha
  rw [bindKinds_getElem axes hnd kinds hlen i hi]
  exact hk ⟨i, hi⟩

theorem realAxis_eq_getLast {p : Plan N} {listed : List ℤ} {shape : Option (List ℕ)}
    {kinds : List R2rKind} (hreq : ValidRequest p listed shape kinds) (r : Fin N)
    (hr : p.transform.realAxis = some r) : r = p.axes.getLast p.nonempty := by
  have htr := hreq.2
  cases ht : p.transform with
  | r2c _ _ =>
    simp only [ht, Transform.realAxis, Option.some.injEq] at htr hr
    obtain ⟨-, resolved, hne, h1, h2, -⟩ := htr
    obtain rfl := Option.some.inj (h1.symm.trans hreq.1); exact hr.symm.trans h2
  | c2r _ _ =>
    simp only [ht, Transform.realAxis, Option.some.injEq] at htr hr
    obtain ⟨resolved, -, hne, h1, h2, -⟩ := htr
    obtain rfl := Option.some.inj (h1.symm.trans hreq.1); exact hr.symm.trans h2
  | _ => simp [ht, Transform.realAxis] at hr

theorem transverse_perm_none (l : List (Fin N)) (hnd : l.Nodup) : (transverse l none).Perm l := by
  rw [List.perm_ext_iff_of_nodup (transverse_nodup _ _) hnd]; intro a; simp [mem_transverse]

theorem transverse_perm_dropLast (l : List (Fin N)) (hne : l ≠ []) (hnd : l.Nodup) :
    (transverse l (some (l.getLast hne))).Perm l.dropLast := by
  have hsplit := List.dropLast_append_getLast hne
  have hnd' : (l.dropLast ++ [l.getLast hne]).Nodup := hsplit.symm ▸ hnd
  have hz : l.getLast hne ∉ l.dropLast := fun h =>
    (List.nodup_append.mp hnd').2.2 _ h _ (List.mem_singleton_self _) rfl
  rw [List.perm_ext_iff_of_nodup (transverse_nodup _ _) (hnd'.sublist (List.sublist_append_left _ _))]
  intro a; rw [mem_transverse]
  refine ⟨fun ⟨ha, hne'⟩ => ?_, fun ha => ⟨List.mem_of_mem_dropLast ha, fun h => hz (Option.some.inj h ▸ ha)⟩⟩
  rw [← hsplit, List.mem_append, List.mem_singleton] at ha
  exact ha.resolve_right fun h => hne' (h ▸ rfl)

theorem transverse_sorted (resolved : List (Fin N)) (real : Option (Fin N)) :
    (transverse resolved real).Pairwise (· < ·) :=
  (List.pairwise_lt_finRange N).filter _

/-- The exact stage order of `build_route`, which fixes the output layout: ascending for same-type
plans, `[real] ++ ascending transverse` for R2C, and `descending transverse ++ [real]` for
standalone C2R. -/
theorem planRoute_exact {p : Plan N} {listed : List ℤ} {shape : Option (List ℕ)}
    {kinds : List R2rKind} (hreq : ValidRequest p listed shape kinds) :
    match p.transform with
    | .r2c r _ => ∃ T, planRoute p = r :: T ∧ T.Perm p.axes.dropLast ∧ T.Pairwise (· < ·)
    | .c2r r _ => ∃ T, planRoute p = T ++ [r] ∧ T.Perm p.axes.dropLast ∧ T.Pairwise (· > ·)
    | _ => (planRoute p).Perm p.axes ∧ (planRoute p).Pairwise (· < ·) := by
  have hD := transverse_perm_dropLast p.axes p.nonempty p.distinct
  unfold planRoute
  cases ht : p.transform with
  | r2c r _ =>
    obtain rfl := realAxis_eq_getLast hreq r (by simp [ht, Transform.realAxis])
    exact ⟨_, rfl, hD, transverse_sorted _ _⟩
  | c2r r _ =>
    obtain rfl := realAxis_eq_getLast hreq r (by simp [ht, Transform.realAxis])
    exact ⟨_, rfl, (List.reverse_perm _).trans hD, List.pairwise_reverse.mpr (transverse_sorted _ _)⟩
  | _ => exact ⟨transverse_perm_none _ p.distinct, transverse_sorted _ _⟩

/-- `StageOrder` of `Spec.Fft.DistributedFft.ValidRoute` holds for the route axes. -/
theorem planRoute_stageOrder {p : Plan N} {listed : List ℤ} {shape : Option (List ℕ)}
    {kinds : List R2rKind} (hreq : ValidRequest p listed shape kinds) :
    StageOrder p (planRoute p) := by
  have hex := planRoute_exact hreq
  have hsplit := List.dropLast_append_getLast p.nonempty
  unfold StageOrder
  cases ht : p.transform with
  | r2c r _ =>
    simp only [ht] at hex; obtain ⟨T, hroute, hperm, -⟩ := hex
    have hr := realAxis_eq_getLast hreq r (by simp [ht, Transform.realAxis])
    exact ⟨hroute ▸ (hperm.cons r).trans ((List.perm_append_singleton _ _).symm.trans (by rw [hr, hsplit])),
      by simp [hroute]⟩
  | c2r r _ =>
    simp only [ht] at hex; obtain ⟨T, hroute, hperm, -⟩ := hex
    have hr := realAxis_eq_getLast hreq r (by simp [ht, Transform.realAxis])
    exact ⟨hroute ▸ (hperm.append_right [r]).trans (by rw [hr, hsplit]), by simp [hroute]⟩
  | _ => simp only [ht] at hex; exact ⟨hex.1, trivial⟩

/-- Listed axes `[2, 0, 3, 1]` of `N = 4`: real axis `1`. -/
theorem routeAxes_witness :
    routeAxes ([2, 0, 3, 1] : List (Fin 4)) (by simp) none = [0, 1, 2, 3] ∧
    routeAxes ([2, 0, 3, 1] : List (Fin 4)) (by simp) (some .r2c) = [1, 0, 2, 3] ∧
    routeAxes ([2, 0, 3, 1] : List (Fin 4)) (by simp) (some .c2r) = [3, 2, 0, 1] := by
  decide

/-- The per-axis stage factors multiply to the plan's scale, including the inverse R2R stages that
run `backwardKind` (`normalizationFactor_backwardKind`). -/
theorem stageScale_prod_eq_planScale (p : Plan N) (bound : Fin N → Option R2rKind) (d : ApiDir)
    (hbound : ∀ kind norm, p.transform = .r2r kind norm → ∀ a ∈ p.axes, bound a = some (kind a)) :
    (p.axes.map fun a => (stageFor p bound d a).scale).prod = p.scale d := by
  rw [scale_by_axis]
  congr 1
  refine List.map_congr_left fun a ha => ?_
  cases ht : p.transform with
  | r2r kind norm =>
    simp [stageFor, ht, Spec.Fft.DistributedFft.Plan.factor, hbound kind norm ht a ha,
      effectiveKind_normalizationFactor]
  | r2c r norm | c2r r norm =>
    by_cases h : a = r <;> cases d <;>
      simp [stageFor, ht, h, Spec.Fft.DistributedFft.Plan.factor, Transform.direction]
  | _ => cases d <;> simp [stageFor, ht, Spec.Fft.DistributedFft.Plan.factor, Transform.direction]

end PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteExecution
