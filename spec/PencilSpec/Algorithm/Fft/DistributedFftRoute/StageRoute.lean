import Mathlib.GroupTheory.Perm.Fin
import PencilSpec.Spec.Fft.DistributedFft
import PencilSpec.Algorithm.Array.TransposeExchange

/-! The multi-stage route planner of `crates/pencil-fft` (revision `446eb64`). -/
namespace PencilSpec.Algorithm.Fft.DistributedFftRoute.StageRoute

open PencilSpec.Algorithm.Array.TransposeDistributed (Pencil DecompChange)

variable {N M : ℕ}

/-! ## Memory order of a stage -/

/-- The stage axis goes to memory position `0`; the other axes keep `prev`'s order. -/
def moveToFrontPerm [NeZero N] (prev : Equiv.Perm (Fin N)) (axis : Fin N) :
    Equiv.Perm (Fin N) :=
  (Fin.cycleRange (prev.symm axis)).symm.trans prev

private lemma ofFn_succAbove {n : ℕ} (f : Fin (n + 1) → Fin N) (hf : Function.Injective f)
    (q : Fin (n + 1)) :
    List.ofFn (fun i => f (q.succAbove i)) = (List.ofFn f).filter (· ≠ f q) := by
  have key : (List.finRange n).map q.succAbove = (List.finRange (n + 1)).filter (· ≠ q) := by
    refine List.Pairwise.eq_of_mem_iff (r := (· < ·)) ?_ ?_ ?_
    · exact (List.pairwise_lt_finRange n).map _ fun _ _ h => q.strictMono_succAbove h
    · exact (List.pairwise_lt_finRange (n + 1)).filter _
    · intro j
      simp [Fin.exists_succAbove_eq_iff]
  have hp : ((fun x => decide (x ≠ f q)) ∘ f) = fun j => decide (j ≠ q) := by
    funext j
    simp [hf.eq_iff]
  rw [List.ofFn_eq_map, List.ofFn_eq_map, List.filter_map, hp, ← key, List.map_map]
  rfl

/-- `next_axes[0] = axis`, then every other axis of `prev` in its old order. -/
theorem moveToFrontPerm_spec [NeZero N] (prev : Equiv.Perm (Fin N)) (axis : Fin N) :
    List.ofFn (moveToFrontPerm prev axis) = axis :: (List.ofFn prev).filter (· ≠ axis) := by
  obtain ⟨n, rfl⟩ : ∃ n, N = n + 1 := ⟨N - 1, by have := NeZero.pos N; omega⟩
  have hs : ∀ i : Fin n, moveToFrontPerm prev axis i.succ = prev ((prev.symm axis).succAbove i) := by
    intro i
    simp [moveToFrontPerm]
  rw [List.ofFn_succ, show moveToFrontPerm prev axis 0 = axis by simp [moveToFrontPerm]]
  simp only [hs]
  rw [ofFn_succAbove prev prev.injective, Equiv.apply_symm_apply]

theorem moveToFrontPerm_refl_zero [NeZero N] :
    moveToFrontPerm (Equiv.refl (Fin N)) 0 = Equiv.refl _ := by
  ext i
  simp [moveToFrontPerm, Fin.cycleRange_zero, Equiv.Perm.one_def]

/-! ## `build_route_ordered` -/

/-- The fields of a stage pencil the planner reads or writes. -/
structure StageLayout (N M : ℕ) where
  shape : Fin N → ℕ
  decomp : Fin M → Fin N
  perm : Equiv.Perm (Fin N)
  deriving DecidableEq

structure RouteStage (N M : ℕ) where
  axis : Fin N
  source : StageLayout N M
  output : StageLayout N M
  distributed : Bool

def StageLayout.reshape (shape : Fin N → ℕ) (l : StageLayout N M) : StageLayout N M :=
  { l with shape }

def RouteStage.reshape (shape : Fin N → ℕ) (s : RouteStage N M) : RouteStage N M :=
  { s with source := s.source.reshape shape, output := s.output.reshape shape }

/-- `(0..N).find(|c| !decomposition.contains(c))`. -/
def freeAxis (decomp : Fin M → Fin N) : Option (Fin N) :=
  (List.finRange N).find? fun c => c ∉ List.ofFn decomp

/-- One iteration of the loop. `prev` is `axes[index - 1]`, `none` at `index = 0`; `none` as the
result is `PreparationFailed`. -/
def routeStep [NeZero N] (permuteDims : Bool) (prev : Option (Fin N)) (cur : StageLayout N M)
    (axis : Fin N) : Option (RouteStage N M) :=
  let perm := if permuteDims then moveToFrontPerm cur.perm axis else Equiv.refl _
  match (List.finRange M).find? fun t => cur.decomp t = axis with
  | none => some ⟨axis, cur, { cur with perm }, false⟩
  | some slot =>
    match prev.or (freeAxis cur.decomp) with
    | none => none
    | some previousLocal =>
      if previousLocal ∈ List.ofFn cur.decomp then none
      else some ⟨axis, cur, { cur with decomp := Function.update cur.decomp slot previousLocal, perm },
        true⟩

def routeLoop [NeZero N] (permuteDims : Bool) :
    Option (Fin N) → StageLayout N M → List (Fin N) → Option (List (RouteStage N M))
  | _, _, [] => some []
  | prev, cur, axis :: rest =>
    (routeStep permuteDims prev cur axis).bind fun stage =>
      (routeLoop permuteDims (some axis) stage.output rest).map (stage :: ·)

/-- `Canonical` is the input layout precondition checked by `build_route`'s geometry check
(`crates/pencil-fft/src/distributed.rs::build_route_ordered`, modeled by
`PlanRequest.geometryError`). -/
def buildRouteOrdered [NeZero N] (input : StageLayout N M) (axes : List (Fin N))
    (permuteDims : Bool) : Option (List (RouteStage N M)) :=
  if axes.Nodup then
    match axes with
    | [] => some [⟨0, input, input, false⟩]
    | _ :: _ => routeLoop permuteDims none input axes
  else none

/-- What every emitted stage satisfies. -/
structure StageValid [NeZero N] (permuteDims : Bool) (s : RouteStage N M) : Prop where
  shape : s.output.shape = s.source.shape
  injective : Function.Injective s.output.decomp
  isLocal : ∀ t, s.output.decomp t ≠ s.axis
  perm : s.output.perm =
    if permuteDims then moveToFrontPerm s.source.perm s.axis else Equiv.refl _
  distributed_iff : s.distributed = true ↔ s.source.decomp ≠ s.output.decomp
  oneSlot : ∀ t t', s.source.decomp t ≠ s.output.decomp t → t' ≠ t →
    s.source.decomp t' = s.output.decomp t'

/-- Each stage reads the previous stage's output. -/
def Chained : StageLayout N M → List (RouteStage N M) → Prop
  | _, [] => True
  | cur, s :: rest => s.source = cur ∧ Chained s.output rest

theorem routeStep_valid [NeZero N] (hMN : M < N) (pd : Bool) (prev : Option (Fin N))
    (cur : StageLayout N M) (axis : Fin N) (hinj : Function.Injective cur.decomp)
    (hprev : ∀ a ∈ prev, ∀ t, cur.decomp t ≠ a) :
    ∃ s, routeStep pd prev cur axis = some s ∧ s.axis = axis ∧ s.source = cur ∧
      StageValid pd s := by
  unfold routeStep
  cases hslot : (List.finRange M).find? (fun t => cur.decomp t = axis) with
  | none =>
    have hfree : ∀ t, cur.decomp t ≠ axis := by
      intro t ht
      simpa [ht] using List.find?_eq_none.mp hslot t (List.mem_finRange t)
    exact ⟨_, rfl, rfl, rfl, ⟨rfl, hinj, hfree, rfl, by simp, fun _ _ h => absurd rfl h⟩⟩
  | some slot =>
    have hslotAx : cur.decomp slot = axis := by simpa using List.find?_some hslot
    obtain ⟨c, hc, hcne⟩ : ∃ c, prev.or (freeAxis cur.decomp) = some c ∧
        ∀ t, cur.decomp t ≠ c := by
      cases prev with
      | some a => exact ⟨a, rfl, hprev a rfl⟩
      | none =>
        cases hf : freeAxis cur.decomp with
        | none =>
          exfalso
          have hsurj : Function.Surjective cur.decomp := by
            intro c
            simpa [List.mem_ofFn] using List.find?_eq_none.mp hf c (List.mem_finRange c)
          have := Fintype.card_le_of_surjective _ hsurj
          simp only [Fintype.card_fin] at this
          omega
        | some c =>
          refine ⟨c, by simp, ?_⟩
          simpa [List.mem_ofFn] using List.find?_some hf
    have hnot : c ∉ List.ofFn cur.decomp := by simpa [List.mem_ofFn] using hcne
    have hcax : c ≠ axis := fun h => hcne slot (hslotAx.trans h.symm)
    simp only [hc, hnot, ↓reduceIte]
    refine ⟨_, rfl, rfl, rfl, ⟨rfl, ?_, ?_, rfl, ?_, ?_⟩⟩
    · intro t₁ t₂ h
      by_cases h₁ : t₁ = slot <;> by_cases h₂ : t₂ = slot
      · rw [h₁, h₂]
      · simp [h₁, h₂] at h
        exact absurd h.symm (hcne t₂)
      · simp [h₁, h₂] at h
        exact absurd h (hcne t₁)
      · simp only [Function.update_of_ne h₁, Function.update_of_ne h₂] at h
        exact hinj h
    · intro t
      by_cases ht : t = slot
      · simp [ht, hcax]
      · show Function.update cur.decomp slot c t ≠ axis
        rw [Function.update_of_ne ht, ← hslotAx]
        exact fun h => ht (hinj h)
    · simp only [ne_eq, true_iff]
      intro h
      have := congrFun h slot
      simp only [Function.update_self] at this
      exact hcne slot this
    · intro t t' hdiff ht'
      by_cases ht : t = slot
      · subst ht
        exact (Function.update_of_ne ht' _ _).symm
      · exact absurd (Function.update_of_ne ht _ _).symm hdiff

theorem routeLoop_valid [NeZero N] (hMN : M < N) (pd : Bool) :
    ∀ (axes : List (Fin N)) (prev : Option (Fin N)) (cur : StageLayout N M),
      Function.Injective cur.decomp → (∀ a ∈ prev, ∀ t, cur.decomp t ≠ a) →
      ∃ stages, routeLoop pd prev cur axes = some stages ∧
        stages.map RouteStage.axis = axes ∧ Chained cur stages ∧ ∀ s ∈ stages, StageValid pd s
  | [], _, _, _, _ => ⟨[], rfl, rfl, trivial, by simp⟩
  | axis :: rest, prev, cur, hinj, hprev => by
    obtain ⟨s, hs, hax, hsrc, hv⟩ := routeStep_valid hMN pd prev cur axis hinj hprev
    obtain ⟨tail, ht, hmap, hch, hall⟩ := routeLoop_valid hMN pd rest (some axis) s.output
      hv.injective (by
        intro a ha t
        rw [Option.mem_def, Option.some.injEq] at ha
        rw [← ha, ← hax]
        exact hv.isLocal t)
    refine ⟨s :: tail, by simp [routeLoop, hs, ht], by simp [hax, hmap], ⟨hsrc, hch⟩, ?_⟩
    intro x hx
    rcases List.mem_cons.mp hx with rfl | hx
    · exact hv
    · exact hall x hx

/-- `axes[index - 1]` is local in the source of stage `index`. -/
theorem chained_previous_local : ∀ (cur : StageLayout N M) (stages : List (RouteStage N M)),
    Chained cur stages → (∀ s ∈ stages, ∀ t, s.output.decomp t ≠ s.axis) →
    ∀ i (h : i + 1 < stages.length) t, stages[i + 1].source.decomp t ≠ stages[i].axis
  | _, [], _, _, i, h, _ => by simp at h
  | _, [_], _, _, i, h, _ => by simp at h
  | _, s :: r :: rest, hch, hloc, 0, _, t => by
    simp only [List.getElem_cons_succ, List.getElem_cons_zero]
    rw [hch.2.1]
    exact hloc s (by simp) t
  | _, s :: r :: rest, hch, hloc, i + 1, h, t => by
    have := chained_previous_local _ (r :: rest) hch.2
      (fun x hx => hloc x (List.mem_cons_of_mem _ hx)) i (by simp at h ⊢; omega) t
    simpa using this

theorem buildRouteOrdered_combinatorial [NeZero N] (hMN : M < N) (input : StageLayout N M)
    (hinj : Function.Injective input.decomp) (axes : List (Fin N)) (hnd : axes.Nodup)
    (pd : Bool) :
    ∃ stages, buildRouteOrdered input axes pd = some stages ∧ Chained input stages ∧
      (∀ s ∈ stages, s.distributed = true ↔ s.source.decomp ≠ s.output.decomp) ∧
      (axes ≠ [] → stages.map RouteStage.axis = axes ∧ (∀ s ∈ stages, StageValid pd s) ∧
        ∀ i (h : i + 1 < stages.length) t, stages[i + 1].source.decomp t ≠ stages[i].axis) ∧
      (axes = [] → stages = [⟨0, input, input, false⟩] ∧
        ((∀ t, input.decomp t ≠ 0) → ∀ s ∈ stages, ∀ t, s.output.decomp t ≠ s.axis)) := by
  cases axes with
  | nil =>
    refine ⟨_, by simp [buildRouteOrdered], by simp [Chained], by simp, fun h => absurd rfl h,
      fun _ => ⟨rfl, ?_⟩⟩
    intro h0 s hs t
    simp only [List.mem_singleton] at hs
    subst hs
    exact h0 t
  | cons a rest =>
    obtain ⟨stages, hrun, hmap, hch, hall⟩ :=
      routeLoop_valid hMN pd (a :: rest) none input hinj (by simp)
    refine ⟨stages, by simp [buildRouteOrdered, hnd, hrun], hch,
      fun s hs => (hall s hs).distributed_iff, fun _ => ⟨hmap, hall, ?_⟩, fun h => by simp at h⟩
    exact chained_previous_local input stages hch fun s hs => (hall s hs).isLocal

/-- The input layout `build_route_ordered` accepts. -/
def Canonical (input : StageLayout N M) : Prop :=
  input.perm = Equiv.refl _ ∧ ∀ t, (input.decomp t).val = N - M + t.val

theorem Canonical.injective {input : StageLayout N M} (h : Canonical input) :
    Function.Injective input.decomp := by
  intro t₁ t₂ heq
  have := h.2 t₁
  have := h.2 t₂
  have : (input.decomp t₁).val = (input.decomp t₂).val := by rw [heq]
  exact Fin.ext (by omega)

/-- Under the checks Rust runs first, every stage, the synthetic one included, is valid. -/
theorem buildRouteOrdered_rust_valid [NeZero N] (hMN : M < N) (input : StageLayout N M)
    (hcan : Canonical input) (axes : List (Fin N)) (hnd : axes.Nodup) (pd : Bool) :
    ∃ stages, buildRouteOrdered input axes pd = some stages ∧ Chained input stages ∧
      stages.map RouteStage.axis = (if axes = [] then [0] else axes) ∧
      (∀ s ∈ stages, StageValid pd s) ∧
      ∀ i (h : i + 1 < stages.length) t, stages[i + 1].source.decomp t ≠ stages[i].axis := by
  obtain ⟨stages, hrun, hch, -, hne, hnil⟩ :=
    buildRouteOrdered_combinatorial hMN input hcan.injective axes hnd pd
  by_cases h : axes = []
  · obtain ⟨rfl, -⟩ := hnil h
    refine ⟨_, hrun, hch, by simp [h], ?_, fun i hi => by simp at hi⟩
    intro s hs
    simp only [List.mem_singleton] at hs
    subst hs
    have h0 : ∀ t, input.decomp t ≠ 0 := fun t ht => by
      have := hcan.2 t
      rw [ht, Fin.val_zero] at this
      omega
    refine ⟨rfl, hcan.injective, h0, ?_, by simp, fun _ _ h => absurd rfl h⟩
    cases pd <;> simp [hcan.1, moveToFrontPerm_refl_zero]
  · obtain ⟨hmap, hall, hprev⟩ := hne h
    exact ⟨stages, hrun, hch, by simp [h, hmap], hall, hprev⟩

/-- `N = 3, M = 1`, input decomposition `[2]`, `axes = [1, 2]`: stage 0 only reorders memory,
stage 1 redistributes axis `2` onto `1`. -/
theorem buildRouteOrdered_witness (shape : Fin 3 → ℕ) :
    ∃ stages, buildRouteOrdered (⟨shape, fun _ => 2, Equiv.refl _⟩ : StageLayout 3 1) [1, 2]
        true = some stages ∧ stages.length = 2 ∧
      (stages.map fun s => (s.distributed, List.ofFn s.output.decomp, List.ofFn s.output.perm)) =
        [(false, [2], [1, 0, 2]), (true, [1], [2, 1, 0])] := by
  exact ⟨_, rfl, rfl, rfl⟩

end PencilSpec.Algorithm.Fft.DistributedFftRoute.StageRoute
