import PencilSpec.Algorithm.Fft.DistributedFftRoute.StageTransitions

/-! `build_route` of the unified engine and the R2C and C2R real-boundary split. -/
namespace PencilSpec.Algorithm.Fft.DistributedFftRoute.UnifiedBuildRoute

open PencilSpec.Spec.Fft.Dft PencilSpec.Spec.Fft.FftApi
open PencilSpec.Algorithm.Array.TransposeDistributed (Pencil DecompChange)

variable {N M : ℕ}
open DistributedFftRoute.StageRoute

/-! ## `build_route` of the unified engine -/

open PencilSpec.Spec.Fft.DistributedFft (ApiDir Transform Plan ValidRequest StageOrder)

/-- `R2rOp::for_direction` (`crates/pencil-fft/src/distributed/unified/r2r_stage.rs`). -/
def effectiveKind (dir : ApiDir) (kind : R2rKind) : R2rKind :=
  match dir with
  | .forward => kind
  | .inverse => kind.backwardKind

theorem effectiveKind_eq_spec : effectiveKind = Spec.Fft.DistributedFft.effectiveKind := by
  funext d k
  cases d <;> rfl

theorem effectiveKind_normalizationFactor (d : ApiDir) (k : R2rKind) (n : ℕ) :
    (effectiveKind d k).normalizationFactor n = k.normalizationFactor n := by
  cases d
  · rfl
  · exact R2rKind.normalizationFactor_backwardKind k n

/-- `(0..N).filter(|&axis| mask[axis] && Some(axis) != real_axis)`: ascending. -/
def transverse (resolved : List (Fin N)) (real : Option (Fin N)) : List (Fin N) :=
  (List.finRange N).filter fun a => a ∈ resolved ∧ some a ≠ real

inductive Orientation
  | r2c | c2r

/-- The stage axes: ascending for same-type plans, the real axis first for R2C and last for
standalone C2R. -/
def routeAxes (resolved : List (Fin N)) (hne : resolved ≠ []) : Option Orientation → List (Fin N)
  | none => transverse resolved none
  | some .r2c => resolved.getLast hne :: transverse resolved (some (resolved.getLast hne))
  | some .c2r =>
    (transverse resolved (some (resolved.getLast hne))).reverse ++ [resolved.getLast hne]

structure RouteParts (N M : ℕ) where
  stages : List (RouteStage N M)
  initialTarget : StageLayout N M
  realLayout : Option (StageLayout N M)

/-- `build_route`. -/
def unifiedBuildRoute [NeZero N] (input : StageLayout N M) (resolved : List (Fin N))
    (hne : resolved ≠ []) (orientation : Option Orientation) (n : ℕ) (permuteDims : Bool) :
    Option (RouteParts N M) :=
  let axes := routeAxes resolved hne orientation
  let a := resolved.getLast hne
  match orientation with
  | none => (buildRouteOrdered input axes permuteDims).bind fun route =>
    route.head?.map fun first => ⟨route, first.output, none⟩
  | some .r2c =>
    let complexShape := Function.update input.shape a (halfSpectrumLen (input.shape a))
    (buildRouteOrdered input axes permuteDims).bind fun realRoute =>
    (buildRouteOrdered (input.reshape complexShape) axes permuteDims).bind fun complexRoute =>
      match realRoute, complexRoute with
      | real0 :: _, complex0 :: rest =>
        some ⟨{ complex0 with source := input, distributed := real0.distributed } :: rest,
          real0.output, some real0.output⟩
      | _, _ => none
  | some .c2r => (buildRouteOrdered input axes permuteDims).bind fun route =>
    route.getLast?.bind fun last => route.head?.map fun first =>
      ⟨route, first.output, some (last.output.reshape (Function.update input.shape a n))⟩

theorem routeStep_reshape [NeZero N] (pd : Bool) (prev : Option (Fin N)) (cur : StageLayout N M)
    (axis : Fin N) (shape : Fin N → ℕ) :
    routeStep pd prev (cur.reshape shape) axis =
      (routeStep pd prev cur axis).map (RouteStage.reshape shape) := by
  have hd : (cur.reshape shape).decomp = cur.decomp := rfl
  unfold routeStep
  rw [hd]
  rcases (List.finRange M).find? (fun t => decide (cur.decomp t = axis)) with _ | slot
  · rfl
  · rcases prev.or (freeAxis cur.decomp) with _ | c
    · rfl
    · by_cases hc : c ∈ List.ofFn cur.decomp <;> simp [hc, RouteStage.reshape, StageLayout.reshape]

theorem routeLoop_reshape [NeZero N] (pd : Bool) (shape : Fin N → ℕ) :
    ∀ (axes : List (Fin N)) (prev : Option (Fin N)) (cur : StageLayout N M),
      routeLoop pd prev (cur.reshape shape) axes =
        (routeLoop pd prev cur axes).map (List.map (RouteStage.reshape shape))
  | [], _, _ => rfl
  | axis :: rest, prev, cur => by
    simp only [routeLoop, routeStep_reshape]
    cases routeStep pd prev cur axis with
    | none => rfl
    | some s =>
      simp only [Option.map_some, Option.bind_some]
      rw [show (s.reshape shape).output = s.output.reshape shape from rfl,
        routeLoop_reshape pd shape rest (some axis) s.output]
      cases routeLoop pd (some axis) s.output rest <;> rfl

/-- The planner never reads the shape. -/
theorem buildRouteOrdered_reshape [NeZero N] (input : StageLayout N M) (axes : List (Fin N))
    (pd : Bool) (shape : Fin N → ℕ) :
    buildRouteOrdered (input.reshape shape) axes pd =
      (buildRouteOrdered input axes pd).map (List.map (RouteStage.reshape shape)) := by
  unfold buildRouteOrdered
  split_ifs
  · cases axes with
    | nil => rfl
    | cons a rest => exact routeLoop_reshape pd shape _ none input
  · rfl

theorem StageValid.reshape [NeZero N] {pd : Bool} {s : RouteStage N M} (h : StageValid pd s)
    (shape : Fin N → ℕ) : StageValid pd (s.reshape shape) :=
  ⟨rfl, h.injective, h.isLocal, h.perm, h.distributed_iff, h.oneSlot⟩

theorem Chained.reshape (shape : Fin N → ℕ) :
    ∀ (cur : StageLayout N M) (stages : List (RouteStage N M)), Chained cur stages →
      Chained (cur.reshape shape) (stages.map (RouteStage.reshape shape))
  | _, [], _ => trivial
  | _, s :: rest, h => ⟨by rw [← h.1]; rfl, Chained.reshape shape s.output rest h.2⟩

theorem transverse_nodup (resolved : List (Fin N)) (real : Option (Fin N)) :
    (transverse resolved real).Nodup :=
  (List.nodup_finRange N).filter _

theorem mem_transverse {resolved : List (Fin N)} {real : Option (Fin N)} {a : Fin N} :
    a ∈ transverse resolved real ↔ a ∈ resolved ∧ some a ≠ real := by
  simp [transverse]

theorem routeAxes_nodup (resolved : List (Fin N)) (hne : resolved ≠ []) (o : Option Orientation) :
    (routeAxes resolved hne o).Nodup := by
  rcases o with _ | _ | _
  · exact transverse_nodup _ _
  · exact List.nodup_cons.mpr ⟨fun h => (mem_transverse.mp h).2 rfl, transverse_nodup _ _⟩
  · refine List.nodup_append.mpr ⟨List.nodup_reverse.mpr (transverse_nodup _ _),
      List.nodup_singleton _, ?_⟩
    intro x hx y hy
    rw [List.mem_singleton] at hy
    rw [List.mem_reverse, mem_transverse] at hx
    rintro rfl
    exact hx.2 (by rw [hy])

theorem routeAxes_ne_nil (resolved : List (Fin N)) (hne : resolved ≠ []) (o : Option Orientation) :
    routeAxes resolved hne o ≠ [] := by
  rcases o with _ | _ | _
  · obtain ⟨a, ha⟩ := List.exists_mem_of_ne_nil resolved hne
    exact List.ne_nil_of_mem (mem_transverse.mpr ⟨ha, by simp⟩)
  · simp [routeAxes]
  · simp [routeAxes]

private lemma buildRouteOrdered_nonempty [NeZero N] (hMN : M < N) (input : StageLayout N M)
    (hcan : Canonical input) (resolved : List (Fin N)) (hne : resolved ≠ [])
    (mode : Option Orientation) (pd : Bool) :
    ∃ first rest,
      buildRouteOrdered input (routeAxes resolved hne mode) pd = some (first :: rest) ∧
      (first :: rest).map RouteStage.axis = routeAxes resolved hne mode ∧
      Chained input (first :: rest) ∧ ∀ s ∈ first :: rest, StageValid pd s := by
  obtain ⟨stages, hrun, hch, hmap, hall, -⟩ := buildRouteOrdered_rust_valid hMN input hcan
    (routeAxes resolved hne mode) (routeAxes_nodup _ _ _) pd
  simp only [routeAxes_ne_nil, ↓reduceIte] at hmap
  rcases stages with _ | ⟨first, rest⟩
  · exact absurd (by simpa using hmap.symm) (routeAxes_ne_nil resolved hne mode)
  · exact ⟨first, rest, hrun, hmap, hch, hall⟩

/-- Same-type plans: one route, its stage axes ascending. -/
theorem unifiedBuildRoute_sameType [NeZero N] (hMN : M < N) (input : StageLayout N M)
    (hcan : Canonical input) (resolved : List (Fin N)) (hne : resolved ≠ []) (n : ℕ) (pd : Bool) :
    ∃ parts, unifiedBuildRoute input resolved hne none n pd = some parts ∧
      parts.stages.map RouteStage.axis = transverse resolved none ∧ Chained input parts.stages ∧
      (∀ s ∈ parts.stages, StageValid pd s) ∧ parts.realLayout = none := by
  obtain ⟨first, rest, hrun, hmap, hch, hall⟩ :=
    buildRouteOrdered_nonempty hMN input hcan resolved hne none pd
  exact ⟨⟨first :: rest, first.output, none⟩, by simp [unifiedBuildRoute, hrun], hmap, hch, hall, rfl⟩

/-- R2C: stage 0 of the plan is the same-shape real transition of the real route (the only place a
real `DecompChange` happens), then a local shape change into the complex route, whose layouts
equal the real route's on the half-spectrum shape. -/
theorem r2c_real_complex_layout_eq [NeZero N] (hMN : M < N) (input : StageLayout N M)
    (hcan : Canonical input) (resolved : List (Fin N)) (hne : resolved ≠ []) (n : ℕ) (pd : Bool) :
    let a := resolved.getLast hne
    let complexShape := Function.update input.shape a (halfSpectrumLen (input.shape a))
    ∃ parts real0 complex0 rest,
      unifiedBuildRoute input resolved hne (some .r2c) n pd = some parts ∧
      StageValid pd real0 ∧ real0.source = input ∧ real0.axis = a ∧
      real0.output.shape = input.shape ∧
      parts.initialTarget = real0.output ∧ parts.realLayout = some real0.output ∧
      parts.stages = { complex0 with source := input, distributed := real0.distributed } :: rest ∧
      complex0.axis = a ∧ complex0.output = real0.output.reshape complexShape ∧
      (complex0 :: rest).map RouteStage.axis = routeAxes resolved hne (some .r2c) ∧
      Chained complex0.output rest ∧ ∀ s ∈ rest, StageValid pd s ∧ s.output.shape = complexShape := by
  intro a complexShape
  obtain ⟨real0, rest, hrun, hmap, hch, hall⟩ :=
    buildRouteOrdered_nonempty hMN input hcan resolved hne (some .r2c) pd
  have hcomplex := hrun ▸ buildRouteOrdered_reshape input (routeAxes resolved hne (some .r2c)) pd complexShape
  have h0 := hall real0 (by simp)
  have hax : real0.axis = a := (List.cons.inj hmap).1
  refine ⟨⟨{ real0.reshape complexShape with source := input, distributed := real0.distributed } ::
      rest.map (RouteStage.reshape complexShape), real0.output, some real0.output⟩,
    real0, real0.reshape complexShape, rest.map (RouteStage.reshape complexShape),
    by simp [unifiedBuildRoute, hrun, hcomplex, complexShape, a], h0, hch.1, hax,
    by rw [h0.shape, hch.1], rfl, rfl, rfl, hax, rfl,
    by simp only [List.map_cons, List.map_map]; exact hmap,
    Chained.reshape complexShape _ rest hch.2, fun s hs => ?_⟩
  obtain ⟨s', hs', rfl⟩ := List.mem_map.mp hs
  exact ⟨StageValid.reshape (hall s' (List.mem_cons_of_mem _ hs')) complexShape, rfl⟩

/-- Standalone C2R: the real output keeps the last complex stage's decomposition and permutation,
on which the real axis is local. -/
theorem c2r_real_layout_eq [NeZero N] (hMN : M < N) (input : StageLayout N M)
    (hcan : Canonical input) (resolved : List (Fin N)) (hne : resolved ≠ []) (n : ℕ) (pd : Bool) :
    let a := resolved.getLast hne
    ∃ parts last, unifiedBuildRoute input resolved hne (some .c2r) n pd = some parts ∧
      parts.stages.map RouteStage.axis = routeAxes resolved hne (some .c2r) ∧
      Chained input parts.stages ∧ (∀ s ∈ parts.stages, StageValid pd s) ∧
      parts.stages.getLast? = some last ∧ last.axis = a ∧
      parts.realLayout = some (last.output.reshape (Function.update input.shape a n)) ∧
      ∀ t, last.output.decomp t ≠ a := by
  intro a
  obtain ⟨first, rest, hrun, hmap, hch, hall⟩ :=
    buildRouteOrdered_nonempty hMN input hcan resolved hne (some .c2r) pd
  have hlast : ((first :: rest).map RouteStage.axis).getLast? = some a := by simp [hmap, routeAxes, a]
  rw [List.getLast?_map] at hlast
  obtain ⟨last, hl, hla⟩ := Option.map_eq_some_iff.mp hlast
  refine ⟨⟨first :: rest, first.output,
      some (last.output.reshape (Function.update input.shape a n))⟩, last,
    by simp [unifiedBuildRoute, hrun, hl]; rfl, hmap, hch, hall, hl, hla, rfl,
    hla ▸ (hall last (List.mem_of_getLast? hl)).isLocal⟩

end PencilSpec.Algorithm.Fft.DistributedFftRoute.UnifiedBuildRoute
