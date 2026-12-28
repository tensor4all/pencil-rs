import PencilSpec.Algorithm.Fft.DistributedFftRoute.StageRoute

/-! Same-shape transitions between route stages: identity, local and distributed transposes. -/
namespace PencilSpec.Algorithm.Fft.DistributedFftRoute.StageTransitions

open PencilSpec.Algorithm.Array

open PencilSpec.Algorithm.Array.TransposeDistributed (Pencil DecompChange)

variable {N M : ℕ}
open DistributedFftRoute.StageRoute

/-! ## Same-shape transitions -/

theorem StageLayout.eq_iff {a b : StageLayout N M} :
    a = b ↔ a.shape = b.shape ∧ a.decomp = b.decomp ∧ a.perm = b.perm := by
  cases a; cases b; simp

inductive Transition
  | identity | «local» | distributed
  deriving DecidableEq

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
    PS.perm ≠ PD.perm ∧ ∀ c, Transpose.LayoutAndLocal.SameBox (PS.layout c) (PD.layout c) := by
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
    ∃ hbox : Transpose.LayoutAndLocal.SameBox (PS.layout c) (PD.layout c),
      Spec.Array.Transpose.LocalTransposePreservesValues
        (Point := { q : (Fin N → ℕ) × ℕ // (PS.layout c).inBox q.1 ∧ q.2 < extra })
        (fun q => q.1.2 * (PS.layout c).localLen + (PS.layout c).off q.1.1)
        (fun q => q.1.2 * (PD.layout c).localLen + (PD.layout c).off q.1.1) src
        (fun slot => if hs : slot < (PD.layout c).localLen * extra then
          Transpose.LayoutAndLocal.localTransposeAt (PS.layout c) (PD.layout c) hbox extra src ⟨slot, hs⟩
          else fallback) :=
  ⟨(local_transition h hr hc).2 c, Transpose.LayoutAndLocal.localTranspose_refines_spec _ _ _ extra src fallback⟩

theorem distributed_transition_preserves_values [NeZero N] {α : Type} {pd : Bool}
    {s : RouteStage N M} {PS PD : Pencil N M} (h : StageValid pd s) (hr : Realizes s PS PD)
    (hc : classify s = .distributed) (extra : ℕ) (src : (Fin M → ℕ) → ℕ → α) (fallback : α) :
    ∃ t, ∃ hchange : DecompChange PS PD t,
      Spec.Array.Transpose.DistributedTransposePreservesValues PS.toPencilDist PD.toPencilDist
        (fun c g e => e * (PS.layout c).localLen + (PS.layout c).off g)
        (fun c g e => TransposeDistributed.dstSlot PD c e g) src
        (TransposeExchange.distributedDstBuf PS PD t hchange extra src fallback) extra :=
  let ⟨t, hchange⟩ := distributed_transition h hr hc
  ⟨t, hchange, TransposeExchange.distributedTranspose_refines_spec PS PD t hchange extra src fallback⟩

end PencilSpec.Algorithm.Fft.DistributedFftRoute.StageTransitions
