import Mathlib.GroupTheory.Perm.Fin
import PencilSpec.Spec.DistributedFft
import PencilSpec.Algorithm.Transpose
import PencilSpec.Algorithm.TransposeDistributed
import PencilSpec.Algorithm.TransposeExchange

/-!
# The multi-stage route planner of `pencil-fft` and its global refinement

Models the route planner and stage execution of `crates/pencil-fft` (revision
`446eb64`) and proves that it computes `Spec.DistributedFft.globalTransform`.

- `moveToFrontPerm` is the `permute_dims` memory order of one stage
  (`distributed.rs:409-424`); `moveToFrontPerm_spec` is the Rust loop.
- `buildRouteOrdered` is `build_route_ordered` (`distributed.rs:353-445`) on the
  decomposition and permutation of each stage; the global shape only rides along.
  `buildRouteOrdered_combinatorial` and `buildRouteOrdered_rust_valid` prove that
  the `PreparationFailed` branches are unreachable, every stage axis is local, and
  `distributed` flags exactly the one-slot decomposition changes.
- `classify` is `build_transitions` (`distributed.rs:498, 529-563`); the three
  cases feed `Algorithm.Transpose` and `Algorithm.TransposeExchange`.
- `unifiedBuildRoute` is `build_route` (`unified.rs:1088-1173`) with the R2C
  real/complex split; `foldDims` is `Fold::new` (`unified.rs:385-405`).
- `executeRoute_refines_distributedFft`: running one 1-D transform per stage in
  route order (reverse order for `inverse_into`) equals `globalTransform`.
-/

namespace PencilSpec.Algorithm.DistributedFftRoute

open PencilSpec.Spec.Fft PencilSpec.Spec.FftApi PencilSpec.Spec.R2cNd
open PencilSpec.Algorithm.TransposeDistributed (Pencil DecompChange)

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

/-- `(0..N).find(|c| !decomposition.contains(c))`. -/
def freeAxis (decomp : Fin M → Fin N) : Option (Fin N) :=
  (List.finRange N).find? fun c => c ∉ List.ofFn decomp

/-- One iteration of the loop. `prev` is `axes[index - 1]`, `none` at `index = 0`;
`none` as the result is `PreparationFailed`. -/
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

/-- `validate_route_input` is the separate precondition `Canonical`. -/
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

/-- The input layout `validate_route_input` accepts. -/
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

/-- `N = 3, M = 1`, input decomposition `[2]`, `axes = [1, 2]`: stage 0 only
reorders memory, stage 1 redistributes axis `2` onto `1`. -/
theorem buildRouteOrdered_witness (shape : Fin 3 → ℕ) :
    ∃ stages, buildRouteOrdered (⟨shape, fun _ => 2, Equiv.refl _⟩ : StageLayout 3 1) [1, 2]
        true = some stages ∧ stages.length = 2 ∧
      (stages.map fun s => (s.distributed, List.ofFn s.output.decomp, List.ofFn s.output.perm)) =
        [(false, [2], [1, 0, 2]), (true, [1], [2, 1, 0])] := by
  exact ⟨_, rfl, rfl, rfl⟩

/-! ## Same-shape transitions -/

theorem StageLayout.eq_iff {a b : StageLayout N M} :
    a = b ↔ a.shape = b.shape ∧ a.decomp = b.decomp ∧ a.perm = b.perm := by
  cases a; cases b; simp

inductive Transition
  | identity | «local» | distributed

/-- `build_transitions`: the `distributed` flag first, then `same_layout`. -/
def classify (s : RouteStage N M) : Transition :=
  if s.distributed then .distributed else if s.source = s.output then .identity else .local

theorem classify_spec [NeZero N] {pd : Bool} {s : RouteStage N M} (h : StageValid pd s) :
    (classify s = .identity ↔ s.distributed = false ∧ s.output = s.source) ∧
    (classify s = .local ↔ s.distributed = false ∧ s.output.shape = s.source.shape ∧
      s.output.decomp = s.source.decomp ∧ s.output.perm ≠ s.source.perm) ∧
    (classify s = .distributed ↔ ∃ t, s.source.decomp t ≠ s.output.decomp t ∧
      ∀ t', t' ≠ t → s.source.decomp t' = s.output.decomp t') := by
  have hd := h.distributed_iff
  unfold classify
  cases hdist : s.distributed
  · simp only [hdist, Bool.false_eq_true, false_iff, ne_eq, not_not] at hd
    by_cases heq : s.source = s.output
    · simp [heq]
    · have hp : s.output.perm ≠ s.source.perm := fun hp =>
        heq (StageLayout.eq_iff.mpr ⟨h.shape.symm, hd, hp.symm⟩)
      simp [heq, Ne.symm heq, h.shape, hd, hp]
  · simp only [hdist, true_iff] at hd
    obtain ⟨t, ht⟩ := Function.ne_iff.mp hd
    exact ⟨iff_of_false (by simp) (by simp), iff_of_false (by simp) (by simp),
      iff_of_true (by simp) ⟨t, ht, fun t' ht' => h.oneSlot t t' ht ht'⟩⟩

/-- Pencils carrying a stage's two layouts on one process grid. -/
structure Realizes (s : RouteStage N M) (PS PD : Pencil N M) : Prop where
  source_shape : PS.globalShape = s.source.shape
  output_shape : PD.globalShape = s.output.shape
  parts : PS.parts = PD.parts
  source_dec : PS.dec = s.source.decomp
  output_dec : PD.dec = s.output.decomp
  source_perm : PS.perm = s.source.perm
  output_perm : PD.perm = s.output.perm

theorem identity_transition [NeZero N] {pd : Bool} {s : RouteStage N M} {PS PD : Pencil N M}
    (h : StageValid pd s) (hr : Realizes s PS PD) (hc : classify s = .identity) : PS = PD := by
  obtain ⟨-, heq⟩ := (classify_spec h).1.mp hc
  obtain ⟨hs, hd, hp⟩ := StageLayout.eq_iff.mp heq
  obtain ⟨h1, h2, h3, h4, h5, h6, h7⟩ := hr
  cases PS; cases PD
  simp only at h1 h2 h3 h4 h5 h6 h7
  simp only [Pencil.mk.injEq]
  exact ⟨by rw [h1, h2, hs], h3, by rw [h4, h5, hd], by rw [h6, h7, hp]⟩

/-- A `Local` transition is a `LocalTransposePlan` on one box. -/
theorem local_transition [NeZero N] {pd : Bool} {s : RouteStage N M} {PS PD : Pencil N M}
    (h : StageValid pd s) (hr : Realizes s PS PD) (hc : classify s = .local) :
    PS.perm ≠ PD.perm ∧ ∀ c, Transpose.SameBox (PS.layout c) (PD.layout c) := by
  obtain ⟨-, hs, hd, hp⟩ := (classify_spec h).2.1.mp hc
  have hshape : PS.globalShape = PD.globalShape := by rw [hr.source_shape, hr.output_shape, hs]
  have hdec : PS.dec = PD.dec := by rw [hr.source_dec, hr.output_dec, hd]
  refine ⟨by rw [hr.source_perm, hr.output_perm]; exact Ne.symm hp, fun c => ⟨?_, ?_⟩⟩ <;>
    intro a <;>
    simp [Pencil.layout, TransposeDistributed.Region.layout, Pencil.box, Pencil.axisParts,
      Pencil.axisCoord, hshape, hdec, hr.parts]

/-- A `distributed` transition is exactly one `DecompChange`. -/
theorem distributed_transition [NeZero N] {pd : Bool} {s : RouteStage N M} {PS PD : Pencil N M}
    (h : StageValid pd s) (hr : Realizes s PS PD) (hc : classify s = .distributed) :
    ∃ t, DecompChange PS PD t := by
  obtain ⟨t, hne, hoff⟩ := (classify_spec h).2.2.mp hc
  refine ⟨t, ⟨by rw [hr.source_shape, hr.output_shape, h.shape], hr.parts, ?_, ?_⟩⟩
  · intro t' ht'
    rw [hr.source_dec, hr.output_dec]
    exact hoff t' ht'
  · rw [hr.source_dec, hr.output_dec]
    exact hne

theorem local_transition_preserves_values [NeZero N] {α : Type} {pd : Bool} {s : RouteStage N M}
    {PS PD : Pencil N M} (h : StageValid pd s) (hr : Realizes s PS PD) (hc : classify s = .local)
    (c : Fin M → ℕ) (extra : ℕ) (src : ℕ → α) (fallback : α) :
    ∃ hbox : Transpose.SameBox (PS.layout c) (PD.layout c),
      Spec.Transpose.LocalTransposePreservesValues
        (Point := { q : (Fin N → ℕ) × ℕ // (PS.layout c).inBox q.1 ∧ q.2 < extra })
        (fun q => q.1.2 * (PS.layout c).localLen + (PS.layout c).off q.1.1)
        (fun q => q.1.2 * (PD.layout c).localLen + (PD.layout c).off q.1.1) src
        (fun slot => if hs : slot < (PD.layout c).localLen * extra then
          Transpose.localTransposeAt (PS.layout c) (PD.layout c) hbox extra src ⟨slot, hs⟩
          else fallback) :=
  ⟨(local_transition h hr hc).2 c, Transpose.localTranspose_refines_spec _ _ _ extra src fallback⟩

theorem distributed_transition_preserves_values [NeZero N] {α : Type} {pd : Bool}
    {s : RouteStage N M} {PS PD : Pencil N M} (h : StageValid pd s) (hr : Realizes s PS PD)
    (hc : classify s = .distributed) (extra : ℕ) (src : (Fin M → ℕ) → ℕ → α) (fallback : α) :
    ∃ t, ∃ hchange : DecompChange PS PD t,
      Spec.Transpose.DistributedTransposePreservesValues PS.toPencilDist PD.toPencilDist
        (fun c g e => e * (PS.layout c).localLen + (PS.layout c).off g)
        (fun c g e => TransposeDistributed.dstSlot PD c e g) src
        (TransposeExchange.distributedDstBuf PS PD t hchange extra src fallback) extra :=
  let ⟨t, hchange⟩ := distributed_transition h hr hc
  ⟨t, hchange, TransposeExchange.distributedTranspose_refines_spec PS PD t hchange extra src fallback⟩

/-! ## `build_route` of the unified engine -/

open PencilSpec.Spec.DistributedFft (ApiDir Transform Plan ValidRequest StageOrder)

/-- `R2rOp::for_direction` (`r2r_stage.rs:13-19`). -/
def effectiveKind (dir : ApiDir) (kind : R2rKind) : R2rKind :=
  match dir with
  | .forward => kind
  | .inverse => kind.backwardKind

theorem effectiveKind_eq_spec : effectiveKind = Spec.DistributedFft.effectiveKind := by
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

/-- The stage axes: ascending for same-type plans, the real axis first for R2C
and last for standalone C2R. -/
def routeAxes (resolved : List (Fin N)) (hne : resolved ≠ []) : Option Orientation → List (Fin N)
  | none => transverse resolved none
  | some .r2c => resolved.getLast hne :: transverse resolved (some (resolved.getLast hne))
  | some .c2r =>
    (transverse resolved (some (resolved.getLast hne))).reverse ++ [resolved.getLast hne]

def StageLayout.reshape (shape : Fin N → ℕ) (l : StageLayout N M) : StageLayout N M :=
  { l with shape }

def RouteStage.reshape (shape : Fin N → ℕ) (s : RouteStage N M) : RouteStage N M :=
  { s with source := s.source.reshape shape, output := s.output.reshape shape }

structure RouteParts (N M : ℕ) where
  stages : List (RouteStage N M)
  initialTarget : StageLayout N M
  realLayout : Option (StageLayout N M)

/-- `build_route`. The complex R2C route starts from `Pencil::new_default` on the
half-spectrum shape, which is the canonical `input` reshaped. For R2C the real
length is `input.shape a`; `n` is the standalone C2R output length. -/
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

/-- Same-type plans: one route, its stage axes ascending. -/
theorem unifiedBuildRoute_sameType [NeZero N] (hMN : M < N) (input : StageLayout N M)
    (hcan : Canonical input) (resolved : List (Fin N)) (hne : resolved ≠ []) (n : ℕ) (pd : Bool) :
    ∃ parts, unifiedBuildRoute input resolved hne none n pd = some parts ∧
      parts.stages.map RouteStage.axis = transverse resolved none ∧ Chained input parts.stages ∧
      (∀ s ∈ parts.stages, StageValid pd s) ∧ parts.realLayout = none := by
  obtain ⟨stages, hrun, hch, hmap, hall, -⟩ := buildRouteOrdered_rust_valid hMN input hcan
    (routeAxes resolved hne none) (routeAxes_nodup _ _ _) pd
  simp only [routeAxes_ne_nil, ↓reduceIte] at hmap
  obtain ⟨first, rest, rfl⟩ : ∃ first rest, stages = first :: rest := by
    cases stages with
    | nil => exact absurd (by simpa using hmap.symm) (routeAxes_ne_nil resolved hne none)
    | cons first rest => exact ⟨first, rest, rfl⟩
  exact ⟨⟨first :: rest, first.output, none⟩, by simp [unifiedBuildRoute, hrun], hmap, hch, hall,
    rfl⟩

/-- R2C: stage 0 of the plan is the same-shape real transition of the real route
(the only place a real `DecompChange` happens), then a local shape change into the
complex route, whose layouts equal the real route's on the half-spectrum shape. -/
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
  obtain ⟨stages, hrun, hch, hmap, hall, -⟩ := buildRouteOrdered_rust_valid hMN input hcan
    (routeAxes resolved hne (some .r2c)) (routeAxes_nodup _ _ _) pd
  simp only [routeAxes_ne_nil, ↓reduceIte] at hmap
  obtain ⟨real0, rest, rfl⟩ : ∃ real0 rest, stages = real0 :: rest := by
    cases stages with
    | nil => simp [routeAxes] at hmap
    | cons real0 rest => exact ⟨real0, rest, rfl⟩
  have hcomplex := buildRouteOrdered_reshape input (routeAxes resolved hne (some .r2c)) pd
    complexShape
  rw [hrun] at hcomplex
  have h0 := hall real0 (by simp)
  have hax : real0.axis = a := by simp only [routeAxes, List.map_cons, List.cons.injEq] at hmap; exact hmap.1
  refine ⟨⟨{ real0.reshape complexShape with source := input, distributed := real0.distributed } ::
      rest.map (RouteStage.reshape complexShape), real0.output, some real0.output⟩,
    real0, real0.reshape complexShape, rest.map (RouteStage.reshape complexShape),
    by simp [unifiedBuildRoute, hrun, hcomplex, complexShape, a], h0, hch.1, hax,
    by rw [h0.shape, hch.1], rfl, rfl, rfl, hax,
    rfl, by simp only [List.map_cons, List.map_map]; exact hmap,
    Chained.reshape complexShape _ rest hch.2, ?_⟩
  intro s hs
  obtain ⟨s', hs', rfl⟩ := List.mem_map.mp hs
  exact ⟨(hall s' (List.mem_cons_of_mem _ hs')).reshape complexShape, rfl⟩

/-- Standalone C2R: the real output keeps the last complex stage's decomposition and
permutation, on which the real axis is local. -/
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
  obtain ⟨stages, hrun, hch, hmap, hall, -⟩ := buildRouteOrdered_rust_valid hMN input hcan
    (routeAxes resolved hne (some .c2r)) (routeAxes_nodup _ _ _) pd
  simp only [routeAxes_ne_nil, ↓reduceIte] at hmap
  have hlast : (stages.map RouteStage.axis).getLast? = some a := by
    rw [hmap]
    simp [routeAxes, a]
  rw [List.getLast?_map] at hlast
  obtain ⟨last, hl, hla⟩ := Option.map_eq_some_iff.mp hlast
  obtain ⟨first, rest, rfl⟩ : ∃ first rest, stages = first :: rest := by
    cases stages with
    | nil => simp at hl
    | cons first rest => exact ⟨first, rest, rfl⟩
  have hv := hall last (List.mem_of_getLast? hl)
  refine ⟨⟨first :: rest, first.output,
      some (last.output.reshape (Function.update input.shape a n))⟩, last,
    by simp [unifiedBuildRoute, hrun, hl]; rfl, hmap, hch, hall, hl, hla, rfl, ?_⟩
  rw [← hla]
  exact hv.isLocal

/-! ## The folded local view of one stage -/

def maskBelow (p : Fin N) (v : Fin N → ℕ) (fill : ℕ) : Fin N → ℕ :=
  fun q => if q < p then v q else fill

def maskAbove (p : Fin N) (v : Fin N → ℕ) (fill : ℕ) : Fin N → ℕ :=
  fun q => if p < q then v q else fill

/-- `Fold::new` (`unified.rs:385-405`) at physical slot `p` of the memory shape `ms`. -/
def foldDims (ms : Fin N → ℕ) (p : Fin N) (extraCount : ℕ) : ℕ × ℕ × ℕ :=
  (∏ q, maskBelow p ms 1 q, ms p, (∏ q, maskAbove p ms 1 q) * extraCount)

/-- `Fold::is_empty`. -/
def foldEmpty (ms : Fin N → ℕ) (p : Fin N) (extraCount : ℕ) : Prop :=
  let d := foldDims ms p extraCount
  d.1 = 0 ∨ d.2.1 = 0 ∨ d.2.2 = 0

private lemma prod_split_at (d : Fin N → ℕ) (p : Fin N) :
    ∏ r, d r = (∏ r, maskBelow p d 1 r) * d p * ∏ r, maskAbove p d 1 r := by
  have hp : d p = ∏ r, if r = p then d r else 1 := by simp
  rw [hp, ← Finset.prod_mul_distrib, ← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun r _ => ?_
  rcases lt_trichotomy r p with h | rfl | h
  · simp [maskBelow, maskAbove, h, not_lt.mpr h.le, h.ne]
  · simp [maskBelow, maskAbove]
  · simp [maskBelow, maskAbove, h, not_lt.mpr h.le, h.ne']

private lemma prefix_split (d : Fin N → ℕ) (p q : Fin N) (hpq : p < q) :
    ∏ r, (if r < q then d r else 1) =
      (∏ r, maskBelow p d 1 r) * d p * ∏ r, (if r < q then maskAbove p d 1 r else 1) := by
  have hp : d p = ∏ r, if r = p then d r else 1 := by simp
  rw [hp, ← Finset.prod_mul_distrib, ← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun r _ => ?_
  rcases lt_trichotomy r p with h | rfl | h
  · simp [maskBelow, maskAbove, h, h.trans hpq, not_lt.mpr h.le, h.ne]
  · simp [maskBelow, maskAbove, hpq]
  · by_cases hrq : r < q <;> simp [maskBelow, maskAbove, h, hrq, not_lt.mpr h.le, h.ne']

theorem foldLen_eq (ms : Fin N → ℕ) (p : Fin N) (extraCount : ℕ) :
    let d := foldDims ms p extraCount
    d.1 * d.2.1 * d.2.2 = (∏ q, ms q) * extraCount := by
  simp only [foldDims, prod_split_at ms p]
  ring

/-- The stage kernel runs iff `0 < spatialLocalLen * extraCount`. -/
theorem foldEmpty_iff (ms : Fin N → ℕ) (p : Fin N) (extraCount : ℕ) :
    foldEmpty ms p extraCount ↔ ∏ q, ms q = 0 ∨ extraCount = 0 := by
  have h := foldLen_eq ms p extraCount
  simp only at h
  have hz : foldEmpty ms p extraCount ↔ (foldDims ms p extraCount).1 *
      (foldDims ms p extraCount).2.1 * (foldDims ms p extraCount).2.2 = 0 := by
    simp only [foldEmpty, mul_eq_zero, or_assoc]
  rw [hz, h, mul_eq_zero]

private lemma colMajor_split (d v : Fin N → ℕ) (p : Fin N) (e E : ℕ) (hv : ∀ q, v q < d q)
    (he : e < E) :
    let inner := Transpose.finColMajor (maskBelow p d 1) (maskBelow p v 0)
    let outer := e * (∏ q, maskAbove p d 1 q) +
      Transpose.finColMajor (maskAbove p d 1) (maskAbove p v 0)
    inner < ∏ q, maskBelow p d 1 q ∧ outer < (∏ q, maskAbove p d 1 q) * E ∧
      (outer * d p + v p) * (∏ q, maskBelow p d 1 q) + inner =
        e * (∏ q, d q) + Transpose.finColMajor d v := by
  intro inner outer
  have hinner : inner < ∏ q, maskBelow p d 1 q :=
    Transpose.finColMajor_lt _ _ fun q => by
      unfold maskBelow; split_ifs
      · exact hv q
      · exact Nat.one_pos
  have habove : Transpose.finColMajor (maskAbove p d 1) (maskAbove p v 0) <
      ∏ q, maskAbove p d 1 q :=
    Transpose.finColMajor_lt _ _ fun q => by
      unfold maskAbove; split_ifs
      · exact hv q
      · exact Nat.one_pos
  refine ⟨hinner, ?_, ?_⟩
  · calc outer < e * (∏ q, maskAbove p d 1 q) + ∏ q, maskAbove p d 1 q := by omega
      _ = (e + 1) * ∏ q, maskAbove p d 1 q := by ring
      _ ≤ (∏ q, maskAbove p d 1 q) * E := by rw [mul_comm]; exact Nat.mul_le_mul_left _ he
  · simp only [inner, outer, Transpose.finColMajor, Finset.prod_filter]
    set S := fun q : Fin N => ∏ r, if r < q then d r else 1
    have hsum : ∑ q, v q * S q = (∑ q, if q < p then v q * S q else 0) + v p * S p +
        (∑ q, maskAbove p v 0 q * ∏ r, if r < q then maskAbove p d 1 r else 1) * d p *
          ∏ q, maskBelow p d 1 q := by
      have hp : v p * S p = ∑ q, if q = p then v q * S q else 0 := by simp
      rw [hp, Finset.sum_mul, Finset.sum_mul, ← Finset.sum_add_distrib,
        ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun q _ => ?_
      rcases lt_trichotomy q p with h | rfl | h
      · simp [maskAbove, h, not_lt.mpr h.le, h.ne]
      · simp [maskAbove]
      · simp only [maskAbove, h, not_lt.mpr h.le, h.ne', ↓reduceIte, S, zero_add,
          prefix_split d p q h]
        ring
    have hinner' : (∑ q, maskBelow p v 0 q * ∏ r, if r < q then maskBelow p d 1 r else 1) =
        ∑ q, if q < p then v q * S q else 0 := by
      refine Finset.sum_congr rfl fun q _ => ?_
      by_cases h : q < p
      · simp only [maskBelow, h, ↓reduceIte, S]
        congr 1
        refine Finset.prod_congr rfl fun r _ => ?_
        by_cases hr : r < q
        · simp [hr, hr.trans h]
        · simp [hr]
      · simp [maskBelow, h]
    have hSp : S p = ∏ q, maskBelow p d 1 q := rfl
    rw [hinner', hsum, prod_split_at d p, hSp]
    ring

/-- Index `(inner, k, outer)` of the `[leading, line, trailing]` fold equals the
permuted column-major storage slot `e * localLen + off g` of `Layout`. -/
theorem foldedView_offset_eq (L : Transpose.Layout N) (p : Fin N) (extraCount : ℕ)
    (g : Fin N → ℕ) (hg : L.inBox g) (e : ℕ) (he : e < extraCount) :
    let d := foldDims L.memExt p extraCount
    let inner := Transpose.finColMajor (maskBelow p L.memExt 1) (maskBelow p (L.memIdx g) 0)
    let k := L.memIdx g p
    let outer := e * (∏ q, maskAbove p L.memExt 1 q) +
      Transpose.finColMajor (maskAbove p L.memExt 1) (maskAbove p (L.memIdx g) 0)
    0 < d.1 * d.2.1 * d.2.2 ∧ inner < d.1 ∧ k < d.2.1 ∧ outer < d.2.2 ∧
      (outer * d.2.1 + k) * d.1 + inner = e * L.localLen + L.off g := by
  intro d inner k outer
  have hv : ∀ q, L.memIdx g q < L.memExt q := fun q => by
    have := hg (L.perm q)
    simp only [Transpose.Layout.memIdx, Transpose.Layout.memExt, Transpose.Layout.ext]
    omega
  obtain ⟨h1, h2, h3⟩ := colMajor_split L.memExt (L.memIdx g) p e extraCount hv he
  refine ⟨?_, h1, hv p, h2, ?_⟩
  · rw [foldLen_eq, ← Transpose.Layout.localLen_eq_memProd]
    have : 0 < L.localLen := by
      rw [Transpose.Layout.localLen_eq_memProd]
      exact Finset.prod_pos fun q _ => Nat.lt_of_le_of_lt (Nat.zero_le _) (hv q)
    exact Nat.mul_pos this (by omega)
  · rw [Transpose.Layout.off_eq_finColMajor_mem, Transpose.Layout.localLen_eq_memProd]
    exact h3

/-- `Fold::new` folds at `permutation.inverse_position(axis)`, the stage axis's
memory position. -/
def stageFold (L : Transpose.Layout N) (axis : Fin N) (extraCount : ℕ) : ℕ × ℕ × ℕ :=
  foldDims L.memExt (L.perm.symm axis) extraCount

/-- On every rank of an executed stage, the fold line is the full global extent of
the stage axis and the line index `k` is the stage-axis coordinate itself. -/
theorem stageFold_line_exact [NeZero N] {pd : Bool} {s : RouteStage N M} {PS PD : Pencil N M}
    (h : StageValid pd s) (hr : Realizes s PS PD) (c : Fin M → ℕ) (extraCount : ℕ)
    (g : Fin N → ℕ) (hg : (PD.layout c).inBox g) (e : ℕ) (he : e < extraCount) :
    let L := PD.layout c
    let d := stageFold L s.axis extraCount
    d.2.1 = PD.globalShape s.axis ∧ L.memIdx g (L.perm.symm s.axis) = g s.axis ∧
      0 < d.1 * d.2.1 * d.2.2 ∧ ∃ inner outer, inner < d.1 ∧ outer < d.2.2 ∧
        (outer * d.2.1 + g s.axis) * d.1 + inner = e * L.localLen + L.off g := by
  intro L d
  have hloc : ∀ t, PD.dec t ≠ s.axis := by rw [hr.output_dec]; exact h.isLocal
  have hlo := Pencil.box_lo_of_notMem PD c s.axis hloc
  have hhi := Pencil.box_hi_of_notMem PD c s.axis hloc
  have hline : d.2.1 = PD.globalShape s.axis := by
    simp [d, stageFold, foldDims, L, Transpose.Layout.memExt, Transpose.Layout.ext, Pencil.layout,
      TransposeDistributed.Region.layout, hlo, hhi]
  have hk : L.memIdx g (L.perm.symm s.axis) = g s.axis := by
    simp [L, Transpose.Layout.memIdx, Pencil.layout, TransposeDistributed.Region.layout, hlo]
  obtain ⟨hpos, hin, -, hout, heq⟩ := foldedView_offset_eq L (L.perm.symm s.axis) extraCount g hg e he
  rw [hk] at heq
  exact ⟨hline, hk, hpos, _, _, hin, hout, heq⟩

/-! ## Executing a route on the logical field -/

open PencilSpec.Spec.DistributedFft (MathDir Field Coord fourierKernel r2cNd c2rNd
  transverseInverse globalTransform scale_by_axis)

/-- The local work of one stage. The transitions between stages move values
without changing them (`local_transition_preserves_values`,
`distributed_transition_preserves_values`), so a route is its stage sequence. -/
inductive StageOp
  | line (kernel : ℕ → ℕ → ℂ)
  | r2c
  | c2r

structure ExecStage (N : ℕ) where
  axis : Fin N
  op : StageOp
  scale : ℝ

/-- One 1-D transform along the stage axis with its per-axis normalization
(`stage_options`, `R2rOp::run`, `rfft_folded`). -/
noncomputable def ExecStage.run (full : Coord N) (s : ExecStage N) (x : Field N) : Field N :=
  fun g => match s.op with
  | .line K => (s.scale : ℂ) * applyAxis full s.axis K x g
  | .r2c => (s.scale : ℂ) * r2c (full s.axis) (fun j => (x (Function.update g s.axis j)).re) (g s.axis)
  | .c2r => ((s.scale * c2r (full s.axis) (fun k => x (Function.update g s.axis k)) (g s.axis) : ℝ) : ℂ)

noncomputable def executeStages (full : Coord N) (stages : List (ExecStage N)) (x : Field N) :
    Field N :=
  stages.foldl (fun f s => s.run full f) x

private lemma executeStages_cons (full : Coord N) (s : ExecStage N) (l : List (ExecStage N))
    (x : Field N) : executeStages full (s :: l) x = executeStages full l (s.run full x) := rfl

private lemma executeStages_append (full : Coord N) (l₁ l₂ : List (ExecStage N)) (x : Field N) :
    executeStages full (l₁ ++ l₂) x = executeStages full l₂ (executeStages full l₁ x) :=
  List.foldl_append

private lemma run_line (full : Coord N) (a : Fin N) (K : ℕ → ℕ → ℂ) (c : ℝ) (x : Field N) :
    (⟨a, .line K, c⟩ : ExecStage N).run full x = fun g => (c : ℂ) * applyAxis full a K x g := rfl

private lemma run_c2r (full : Coord N) (a : Fin N) (c : ℝ) (x : Field N) :
    (⟨a, .c2r, c⟩ : ExecStage N).run full x =
      fun g => ((c * c2r (full a) (fun k => x (Function.update g a k)) (g a) : ℝ) : ℂ) := rfl

/-- `axes[axis]` after `for (axis, kind) in listed.zip(kinds.cycle())`
(`real_same.rs:173-184`): kinds bind to the listed order before the route sorts. -/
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

/-- `forward_into` runs the stages in route order; `inverse_into` walks the route
in reverse (`unified.rs:1085-1087`). -/
noncomputable def executeRoute (p : Plan N) (bound : Fin N → Option R2rKind) (d : ApiDir)
    (x : Field N) : Field N :=
  executeStages p.full
    ((match d with | .forward => planRoute p | .inverse => (planRoute p).reverse).map
      (stageFor p bound d)) x

theorem bindKinds_eq (axes : List (Fin N)) (hnd : axes.Nodup) (kinds : List R2rKind)
    (kind : Fin N → R2rKind) (hlen : kinds.length = 1 ∨ kinds.length = axes.length)
    (hk : ∀ i : Fin axes.length,
      kinds[if kinds.length = 1 then 0 else i.val]? = some (kind axes[i])) :
    ∀ a ∈ axes, bindKinds axes kinds a = some (kind a) := by
  intro a ha
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp ha
  have hidx : axes.idxOf? axes[i] = some i := List.idxOf?_eq_some_iff.mpr
    ⟨hi, rfl, fun j hj h => absurd ((hnd.getElem_inj_iff).mp h) (by omega)⟩
  have := hk ⟨i, hi⟩
  simp only [bindKinds, hidx, Option.bind_some]
  by_cases h1 : kinds.length = 1
  · rw [h1, Nat.mod_one]
    simpa [h1] using this
  · have hl : kinds.length = axes.length := hlen.resolve_left h1
    simpa [h1, Nat.mod_eq_of_lt (hl ▸ hi : i < kinds.length)] using this

theorem realAxis_eq_getLast {p : Plan N} {listed : List ℤ} {shape : Option (List ℕ)}
    {kinds : List R2rKind} (hreq : ValidRequest p listed shape kinds) (r : Fin N)
    (hr : p.transform.realAxis = some r) : r = p.axes.getLast p.nonempty := by
  obtain ⟨hres, htr⟩ := hreq
  cases ht : p.transform with
  | r2c a norm =>
    simp only [ht] at htr hr
    obtain ⟨-, resolved, hne, h1, h2, -⟩ := htr
    obtain rfl : resolved = p.axes := Option.some.inj (h1.symm.trans hres)
    simp only [Transform.realAxis, Option.some.injEq] at hr
    rw [← hr, h2]
  | c2r a norm =>
    simp only [ht] at htr hr
    obtain ⟨resolved, -, hne, h1, h2, -⟩ := htr
    obtain rfl : resolved = p.axes := Option.some.inj (h1.symm.trans hres)
    simp only [Transform.realAxis, Option.some.injEq] at hr
    rw [← hr, h2]
  | _ => simp [ht, Transform.realAxis] at hr

theorem transverse_perm_none (l : List (Fin N)) (hnd : l.Nodup) : (transverse l none).Perm l := by
  rw [List.perm_ext_iff_of_nodup (transverse_nodup _ _) hnd]
  intro a
  simp [mem_transverse]

theorem transverse_perm_dropLast (l : List (Fin N)) (hne : l ≠ []) (hnd : l.Nodup) :
    (transverse l (some (l.getLast hne))).Perm l.dropLast := by
  have hsplit := List.dropLast_append_getLast hne
  have hnd' : (l.dropLast ++ [l.getLast hne]).Nodup := by rw [hsplit]; exact hnd
  have hz : l.getLast hne ∉ l.dropLast := fun h =>
    (List.nodup_append.mp hnd').2.2 _ h _ (List.mem_singleton_self _) rfl
  rw [List.perm_ext_iff_of_nodup (transverse_nodup _ _)
    (hnd'.sublist (List.sublist_append_left _ _))]
  intro a
  rw [mem_transverse]
  constructor
  · rintro ⟨ha, hne'⟩
    rw [← hsplit, List.mem_append, List.mem_singleton] at ha
    exact ha.resolve_right fun h => hne' (by rw [h])
  · intro ha
    exact ⟨List.mem_of_mem_dropLast ha, fun h => hz (by simp only [Option.some.injEq] at h; rwa [← h])⟩

/-- `StageOrder` of `Spec.DistributedFft.ValidRoute` holds for the route axes. -/
theorem planRoute_stageOrder {p : Plan N} {listed : List ℤ} {shape : Option (List ℕ)}
    {kinds : List R2rKind} (hreq : ValidRequest p listed shape kinds) :
    StageOrder p (planRoute p) := by
  have hreal := realAxis_eq_getLast hreq
  have hD := transverse_perm_dropLast p.axes p.nonempty p.distinct
  have hsplit := List.dropLast_append_getLast p.nonempty
  unfold StageOrder planRoute
  cases ht : p.transform with
  | r2c r norm =>
    have hr := hreal r (by simp [ht, Transform.realAxis])
    refine ⟨?_, by simp [orientationOf, routeAxes, hr]⟩
    simp only [orientationOf, routeAxes]
    exact ((hD.cons _).trans (List.perm_append_singleton _ _).symm).trans (by rw [hsplit])
  | c2r r norm =>
    have hr := hreal r (by simp [ht, Transform.realAxis])
    refine ⟨?_, by simp [orientationOf, routeAxes, hr]⟩
    simp only [orientationOf, routeAxes]
    exact ((List.reverse_perm _).append_right _).trans ((hD.append_right _).trans (by rw [hsplit]))
  | _ => exact ⟨transverse_perm_none _ p.distinct, trivial⟩

theorem transverse_sorted (resolved : List (Fin N)) (real : Option (Fin N)) :
    (transverse resolved real).Pairwise (· < ·) :=
  (List.pairwise_lt_finRange N).filter _

/-- The exact stage order of `build_route`, which fixes the output layout: ascending
for same-type plans, `[real] ++ ascending transverse` for R2C, and
`descending transverse ++ [real]` for standalone C2R. -/
theorem planRoute_exact {p : Plan N} {listed : List ℤ} {shape : Option (List ℕ)}
    {kinds : List R2rKind} (hreq : ValidRequest p listed shape kinds) :
    match p.transform with
    | .r2c r _ => ∃ T, planRoute p = r :: T ∧ T.Perm p.axes.dropLast ∧ T.Pairwise (· < ·)
    | .c2r r _ => ∃ T, planRoute p = T ++ [r] ∧ T.Perm p.axes.dropLast ∧ T.Pairwise (· > ·)
    | _ => (planRoute p).Perm p.axes ∧ (planRoute p).Pairwise (· < ·) := by
  have hreal := realAxis_eq_getLast hreq
  have hD := transverse_perm_dropLast p.axes p.nonempty p.distinct
  unfold planRoute
  cases ht : p.transform with
  | r2c r norm =>
    obtain rfl := hreal r (by simp [ht, Transform.realAxis])
    exact ⟨_, rfl, hD, transverse_sorted _ _⟩
  | c2r r norm =>
    obtain rfl := hreal r (by simp [ht, Transform.realAxis])
    exact ⟨_, rfl, (List.reverse_perm _).trans hD,
      List.pairwise_reverse.mpr (transverse_sorted _ _)⟩
  | _ => exact ⟨transverse_perm_none _ p.distinct, transverse_sorted _ _⟩

/-- Listed axes `[2, 0, 3, 1]` of `N = 4`: real axis `1`. -/
theorem routeAxes_witness :
    routeAxes ([2, 0, 3, 1] : List (Fin 4)) (by simp) none = [0, 1, 2, 3] ∧
    routeAxes ([2, 0, 3, 1] : List (Fin 4)) (by simp) (some .r2c) = [1, 0, 2, 3] ∧
    routeAxes ([2, 0, 3, 1] : List (Fin 4)) (by simp) (some .c2r) = [3, 2, 0, 1] := by
  decide

/-- The per-axis stage factors multiply to the plan's scale, including the
inverse R2R stages that run `backwardKind` (`normalizationFactor_backwardKind`). -/
theorem stageScale_prod_eq_planScale (p : Plan N) (bound : Fin N → Option R2rKind) (d : ApiDir)
    (hbound : ∀ kind norm, p.transform = .r2r kind norm → ∀ a ∈ p.axes, bound a = some (kind a)) :
    (p.axes.map fun a => (stageFor p bound d a).scale).prod = p.scale d := by
  rw [scale_by_axis]
  congr 1
  refine List.map_congr_left fun a ha => ?_
  cases ht : p.transform with
  | r2r kind norm =>
    simp [stageFor, ht, Spec.DistributedFft.Plan.factor, hbound kind norm ht a ha,
      effectiveKind_normalizationFactor]
  | r2c r norm | c2r r norm =>
    by_cases h : a = r <;> cases d <;>
      simp [stageFor, ht, h, Spec.DistributedFft.Plan.factor, Transform.direction]
  | _ => cases d <;> simp [stageFor, ht, Spec.DistributedFft.Plan.factor, Transform.direction]

private lemma applyAxisList_smul (s : Coord N) (K : Fin N → ℕ → ℕ → ℂ) (z : ℂ) (f : Field N) :
    ∀ l : List (Fin N), applyAxisList s l K (fun g => z * f g) = fun g => z * applyAxisList s l K f g
  | [] => rfl
  | a :: l => by
    funext g
    show applyAxis s a (K a) (applyAxisList s l K _) g = z * applyAxis s a (K a) (applyAxisList s l K f) g
    rw [applyAxisList_smul s K z f l]
    simp only [applyAxis, Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => by ring

private lemma applyAxisList_perm (s : Coord N) (K : Fin N → ℕ → ℕ → ℂ) (f : Field N)
    {l₁ l₂ : List (Fin N)} (h : l₁.Perm l₂) : applyAxisList s l₁ K f = applyAxisList s l₂ K f := by
  unfold applyAxisList
  refine h.foldr_eq' (fun a _ b _ z => ?_) f
  by_cases hab : b = a
  · rw [hab]
  · funext g
    exact applyAxis_comm s b a hab (K b) (K a) z g

private lemma applyAxisList_congr (s : Coord N) (f : Field N) {K K' : Fin N → ℕ → ℕ → ℂ} :
    ∀ l : List (Fin N), (∀ a ∈ l, K a = K' a) → applyAxisList s l K f = applyAxisList s l K' f
  | [], _ => rfl
  | a :: l, h => by
    show applyAxis s a (K a) (applyAxisList s l K f) = applyAxis s a (K' a) (applyAxisList s l K' f)
    rw [h a (List.mem_cons_self ..), applyAxisList_congr s f l fun b hb => h b (List.mem_cons_of_mem _ hb)]

private lemma c2r_smul (n : ℕ) (z : ℝ) (X : ℕ → ℂ) (j : ℕ) :
    c2r n (fun k => (z : ℂ) * X k) j = z * c2r n X j := by
  have hext : ∀ k, c2rExtend n (fun k => (z : ℂ) * X k) k = (z : ℂ) * c2rExtend n X k := by
    intro k
    unfold c2rExtend
    split_ifs <;> simp [Complex.conj_ofReal]
  simp only [c2r, hext, mul_assoc, ← Finset.mul_sum, Complex.re_ofReal_mul]

/-- Line stages run in order `L` act as `applyAxisList` over `L.reverse`. -/
private lemma executeStages_lines (s : Coord N) (K : Fin N → ℕ → ℕ → ℂ) (c : Fin N → ℝ)
    (st : Fin N → ExecStage N) :
    ∀ L : List (Fin N), (∀ a ∈ L, st a = ⟨a, .line (K a), c a⟩) → ∀ x : Field N,
      executeStages s (L.map st) x =
        fun g => (((L.map c).prod : ℝ) : ℂ) * applyAxisList s L.reverse K x g
  | [], _, x => by
    funext g
    simp [executeStages, applyAxisList]
  | a :: L, h, x => by
    funext g
    rw [List.map_cons, executeStages_cons, executeStages_lines s K c st L
      (fun b hb => h b (List.mem_cons_of_mem _ hb)), h a (List.mem_cons_self ..), run_line,
      applyAxisList_smul]
    simp only [applyAxisList, List.reverse_cons, List.foldr_append, List.foldr_cons,
      List.foldr_nil, List.map_cons, List.prod_cons, Complex.ofReal_mul]
    ring

private lemma exec_lines (s : Coord N) (axes L : List (Fin N)) (hL : L.reverse.Perm axes)
    (st : Fin N → ExecStage N) (K : Fin N → ℕ → ℕ → ℂ) (c : Fin N → ℝ)
    (hst : ∀ a ∈ L, st a = ⟨a, .line (K a), c a⟩) (x : Field N) (g : Coord N) :
    executeStages s (L.map st) x g = (((axes.map c).prod : ℝ) : ℂ) * applyAxisList s axes K x g := by
  rw [executeStages_lines s K c st L hst x, applyAxisList_perm s K x hL,
    (((List.reverse_perm L).symm.trans hL).map c).prod_eq]

/-- Real-axis R2C stage first, then forward line stages over `L`. -/
private lemma exec_r2c_first (s : Coord N) (D L : List (Fin N)) (hL : L.reverse.Perm D) (r : Fin N)
    (st : Fin N → ExecStage N) (K : Fin N → ℕ → ℕ → ℂ) (c : Fin N → ℝ)
    (hr : st r = ⟨r, .r2c, c r⟩) (hst : ∀ a ∈ L, st a = ⟨a, .line (K a), c a⟩)
    (x : Field N) (g : Coord N) :
    executeStages s ((r :: L).map st) x g = ((c r * (D.map c).prod : ℝ) : ℂ) *
      applyAxisList s D K (fun g => r2c (s r) (fun j => (x (Function.update g r j)).re) (g r)) g := by
  have h0 : (st r).run s x = fun g =>
      (c r : ℂ) * r2c (s r) (fun j => (x (Function.update g r j)).re) (g r) := by
    rw [hr]; rfl
  rw [List.map_cons, executeStages_cons, exec_lines s D L hL st K c hst, h0, applyAxisList_smul, Complex.ofReal_mul]
  ring

/-- Backward line stages over `L`, then the real-axis C2R stage. -/
private lemma exec_c2r_last (s : Coord N) (D L : List (Fin N)) (hL : L.reverse.Perm D) (r : Fin N)
    (st : Fin N → ExecStage N) (K : Fin N → ℕ → ℕ → ℂ) (c : Fin N → ℝ)
    (hr : st r = ⟨r, .c2r, c r⟩) (hst : ∀ a ∈ L, st a = ⟨a, .line (K a), c a⟩)
    (x : Field N) (g : Coord N) :
    executeStages s ((L ++ [r]).map st) x g = ((c r * (D.map c).prod : ℝ) : ℂ) *
      ((c2r (s r) (fun k => applyAxisList s D K x (Function.update g r k)) (g r) : ℝ) : ℂ) := by
  have hY : executeStages s (L.map st) x = fun g =>
      (((D.map c).prod : ℝ) : ℂ) * applyAxisList s D K x g := funext (exec_lines s D L hL st K c hst x)
  rw [List.map_append, executeStages_append, hY, List.map_cons, List.map_nil, executeStages_cons, hr,
    run_c2r]
  show ((c r * c2r (s r) (fun k => _) (g r) : ℝ) : ℂ) = _
  rw [c2r_smul]
  push_cast
  ring

/-- Running one 1-D transform per stage in route order (reverse order for
`inverse_into`), with the stage's kind, direction and per-axis scale, computes
`Spec.DistributedFft.globalTransform` for every transform family. -/
theorem executeRoute_refines_distributedFft (p : Plan N) (listed : List ℤ)
    (shape : Option (List ℕ)) (kinds : List R2rKind) (hreq : ValidRequest p listed shape kinds)
    (d : ApiDir) (x : Field N) :
    executeRoute p (bindKinds p.axes kinds) d x = globalTransform p d x := by
  funext g
  have hreal := realAxis_eq_getLast hreq
  have hbound : ∀ kind norm, p.transform = .r2r kind norm → ∀ a ∈ p.axes,
      bindKinds p.axes kinds a = some (kind a) := by
    intro kind norm ht
    have h := hreq.2
    simp only [ht] at h
    exact bindKinds_eq p.axes p.distinct kinds kind h.2.1 h.2.2.1
  obtain ⟨c, hc⟩ : ∃ c : Fin N → ℝ, c = fun a => (stageFor p (bindKinds p.axes kinds) d a).scale :=
    ⟨_, rfl⟩
  have hscale : (p.axes.map c).prod = p.scale d :=
    hc ▸ stageScale_prod_eq_planScale p (bindKinds p.axes kinds) d hbound
  have hD := transverse_perm_dropLast p.axes p.nonempty p.distinct
  have hsplit := List.dropLast_append_getLast p.nonempty
  have hR := transverse_perm_none p.axes p.distinct
  unfold executeRoute planRoute globalTransform
  cases ht : p.transform with
  | c2c norm =>
    have hst : ∀ a, stageFor p (bindKinds p.axes kinds) d a =
        ⟨a, .line (fourierKernel (p.transform.direction d) p.full a), c a⟩ := fun a => by
      simp [stageFor, ht, hc]
    simp only [orientationOf, routeAxes]
    cases d
    · rw [exec_lines p.full p.axes _ ((List.reverse_perm _).trans hR) _ _ c (fun a _ => hst a),
        hscale, ht]
    · rw [exec_lines p.full p.axes _ (by simpa using hR) _ _ c (fun a _ => hst a), hscale, ht]
  | dht norm =>
    have hst : ∀ a, stageFor p (bindKinds p.axes kinds) d a = ⟨a, .line fun j m =>
        let z := dftKernel (p.full a) j m
        ((z.re - z.im : ℝ) : ℂ), c a⟩ := fun a => by
      simp [stageFor, ht, hc]
    simp only [orientationOf, routeAxes]
    cases d
    · rw [exec_lines p.full p.axes _ ((List.reverse_perm _).trans hR) _ _ c (fun a _ => hst a),
        hscale]
    · rw [exec_lines p.full p.axes _ (by simpa using hR) _ _ c (fun a _ => hst a), hscale]
  | r2r kind norm =>
    have hst : ∀ a, stageFor p (bindKinds p.axes kinds) d a = ⟨a, .line fun j m =>
        ↑(r2rCoeff (effectiveKind d ((bindKinds p.axes kinds a).getD .dctI)) (p.full a) j m),
        c a⟩ := fun a => by
      simp [stageFor, ht, hc]
    have hK : ∀ a ∈ p.axes, (fun j m =>
        (↑(r2rCoeff (effectiveKind d ((bindKinds p.axes kinds a).getD .dctI)) (p.full a) j m) : ℂ)) =
        fun j m => ↑(r2rCoeff (Spec.DistributedFft.effectiveKind d (kind a)) (p.full a) j m) := by
      intro a ha
      simp [hbound kind norm ht a ha, effectiveKind_eq_spec]
    simp only [orientationOf, routeAxes]
    cases d
    · rw [exec_lines p.full p.axes _ ((List.reverse_perm _).trans hR) _ _ c (fun a _ => hst a),
        hscale, applyAxisList_congr _ _ _ hK]
    · rw [exec_lines p.full p.axes _ (by simpa using hR) _ _ c (fun a _ => hst a), hscale,
        applyAxisList_congr _ _ _ hK]
  | r2c r norm =>
    have hr := hreal r (by simp [ht, Transform.realAxis])
    rw [← hr] at hD hsplit
    have hT : ∀ a ∈ transverse p.axes (some r), a ≠ r := fun a ha h =>
      (mem_transverse.mp ha).2 (by rw [h])
    have hprod : c r * (p.axes.dropLast.map c).prod = p.scale d := by
      have := congrArg (fun l => (l.map c).prod) hsplit
      simp only [List.map_append, List.prod_append, List.map_cons, List.map_nil, List.prod_cons,
        List.prod_nil, mul_one] at this
      rw [← hscale, ← this, mul_comm]
    simp only [orientationOf, routeAxes, ← hr]
    cases d
    · rw [exec_r2c_first p.full p.axes.dropLast _ ((List.reverse_perm _).trans hD) r _
        (fourierKernel .forward p.full) c (by simp [stageFor, ht, hc, Transform.direction])
        (fun a ha => by simp [stageFor, ht, hc, hT a ha, Transform.direction]), hprod]
      rfl
    · rw [List.reverse_cons, exec_c2r_last p.full p.axes.dropLast _ (by simpa using hD) r _
        (fourierKernel .backward p.full) c (by simp [stageFor, ht, hc, Transform.direction])
        (fun a ha => by simp [stageFor, ht, hc, hT a (List.mem_reverse.mp ha), Transform.direction]),
        hprod]
      rfl
  | c2r r norm =>
    have hr := hreal r (by simp [ht, Transform.realAxis])
    rw [← hr] at hD hsplit
    have hT : ∀ a ∈ transverse p.axes (some r), a ≠ r := fun a ha h =>
      (mem_transverse.mp ha).2 (by rw [h])
    have hprod : c r * (p.axes.dropLast.map c).prod = p.scale d := by
      have := congrArg (fun l => (l.map c).prod) hsplit
      simp only [List.map_append, List.prod_append, List.map_cons, List.map_nil, List.prod_cons,
        List.prod_nil, mul_one] at this
      rw [← hscale, ← this, mul_comm]
    simp only [orientationOf, routeAxes, ← hr]
    cases d
    · rw [exec_c2r_last p.full p.axes.dropLast _ (by simpa using hD) r _
        (fourierKernel .backward p.full) c (by simp [stageFor, ht, hc, Transform.direction])
        (fun a ha => by simp [stageFor, ht, hc, hT a (List.mem_reverse.mp ha), Transform.direction]),
        hprod]
      rfl
    · rw [List.reverse_append, List.reverse_reverse, List.reverse_singleton, List.singleton_append,
        exec_r2c_first p.full p.axes.dropLast _ ((List.reverse_perm _).trans hD) r _
        (fourierKernel .forward p.full) c (by simp [stageFor, ht, hc, Transform.direction])
        (fun a ha => by simp [stageFor, ht, hc, hT a ha, Transform.direction]), hprod]
      rfl

end PencilSpec.Algorithm.DistributedFftRoute
