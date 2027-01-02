import PencilSpec.Impl.Fft.FftRoute.Route
import PencilSpec.Impl.Array.Transpose.PreflightCounts
import PencilSpec.Impl.Fft.PlanBuildAgreement
import PencilSpec.Algorithm.Array.TransposeExecution

/-! The FFT-level transition gates. A distributed constructor has its own nested
pencil-array collectives; the four gates here are the outer FFT agreements. -/
namespace PencilSpec.Impl.Fft.PlanBuildTransitions

open Aeneas Aeneas.Std
open PencilSpec.Algorithm (MpiSemantics)
open PencilSpec.Impl.Fft.PlanBuildAgreement (agreeViaMin agreeViaMin_eq)
open PencilSpec.Algorithm.Fft.PlanBuild
open PencilSpec.Algorithm.Fft.DistributedFftRoute.StageTransitions (Transition)
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Impl.Fft.FftRoute.Route (transitionOf)
open PencilSpec.Algorithm.Array.TransposePreflight
open PencilSpec.Algorithm.Array.TransposeDistributed
open PencilSpec.Algorithm.Array.TransposeExecution (planPeers)
open PencilSpec.Spec.Array.Transpose
open PencilSpec.Impl.TransposeKernel (PeerSegment workspace_requirements)
open PencilSpec.Impl.Array.Transpose.PreflightCounts

/-- Calls after the transition-vector reservation, from the two arms of `build_transitions`
and the two ordered `agree_result` calls of each `build_one_distributed`. -/
def fftGates : TransitionKind → List TransitionGate
  | .Identity => []
  | .Local => [.local]
  | .Distributed => [.forwardPlan, .forwardRequirements, .backwardPlan, .backwardRequirements]

local notation "FftError" => PencilSpec.Spec.Fft.DistributedFft.Error

/-- Execute the selected FFT agreements, including the one that first rejects.
Nested transpose plan builds supply their local results; they are not themselves FFT MINs. -/
def runGates {n : Nat} [NeZero n] (sem : MpiSemantics n)
    (localResult : TransitionGate → Fin n → Except FftError Unit) (r : Fin n) :
    List TransitionGate → Result (List TransitionGate × Except FftError Unit)
  | [] => .ok ([], .ok ())
  | g :: gs => do
    let agreed ← agreeViaMin sem (localResult g) r
    match agreed with
    | .error e => .ok ([g], .error e)
    | .ok () =>
      let (trace, res) ← runGates sem localResult r gs
      .ok (g :: trace, res)

/-- The scheduled sequence runs up to and including its first rejecting agreement. -/
def observedGates (agreed : TransitionGate → Except FftError Unit) :
    List TransitionGate → List TransitionGate × Except FftError Unit
  | [] => ([], .ok ())
  | g :: gs => match agreed g with
    | .error e => ([g], .error e)
    | .ok () => let (trace, res) := observedGates agreed gs; (g :: trace, res)

lemma runGates_eq {n : Nat} [NeZero n] (sem : MpiSemantics n)
    (localResult : TransitionGate → Fin n → Except FftError Unit) (r : Fin n)
    (gates : List TransitionGate) : runGates sem localResult r gates =
      .ok (observedGates (fun g => agreeResult (localResult g) r) gates) := by
  induction gates with
  | nil => rfl
  | cons g gs ih =>
    simp only [runGates, observedGates, agreeViaMin_eq, Aeneas.Std.bind_ok]
    cases agreeResult (localResult g) r with
    | error e => rfl
    | ok u =>
      cases u
      simp only [ih, Aeneas.Std.bind_ok]
      cases observedGates (fun g => agreeResult (localResult g) r) gs; rfl

/-- The transition classifier selects zero, one, or four FFT agreements, in wire order.
This is the scheduled sequence: a failed gate stops it. -/
theorem transitionGates_final {n : Nat} [NeZero n] (sem : MpiSemantics n)
    (distributed identical : Bool) (localResult : TransitionGate → Fin n → Except FftError Unit)
    (r : Fin n) :
    let gates := transitionGates (if distributed then .distributed
      else if identical then .identity else .local)
    ∃ k, transition_kind distributed identical = .ok k ∧ fftGates k = gates ∧
      runGates sem localResult r (fftGates k) =
        .ok (observedGates (fun g => agreeResult (localResult g) r) gates) := by
  have h : ∃ k, transition_kind distributed identical = .ok k ∧ fftGates k =
      transitionGates (if distributed then .distributed else if identical then .identity else .local) := by
    cases distributed <;> cases identical <;> simp [transition_kind, fftGates, transitionGates]
  obtain ⟨k, hk, hg⟩ := h
  exact ⟨k, hk, hg, (runGates_eq sem localResult r _).trans (by rw [hg])⟩

/-- Reversing a plan exchanges each peer's send and receive metadata, not the indices.
The regions in `build_peer_metadata` are the intersections of the local source with the
peer destination and of the peer source with the local destination. Swapping the pencils
exchanges these intersections, and the corresponding prefix sums. -/
def swapSegment (s : PeerSpatialSegment) : PeerSpatialSegment :=
  ⟨s.recvSpatialLen, s.sendSpatialLen, s.recvSpatialDisp, s.sendSpatialDisp⟩

/-- The successful peer metadata with the subcommunicator's rank/coordinate binding. -/
def peerSegments {N M : Nat} (src dst : Pencil N M) (axis : Fin M) (coord : Fin M → Nat) :
    List PeerSpatialSegment :=
  (planPeers src dst axis coord fun j => j.val).map PlanPeerDescriptor.seg

private lemma regionInter_swap {N : Nat} (a b : Region N) : a.inter b = b.inter a := by
  cases a; cases b
  simp only [Region.inter, min_comm, max_comm]

private lemma sendSize_swap {N M : Nat} (src dst : Pencil N M) (axis : Fin M)
    (coord : Fin M → Nat) : sendSize src dst axis coord = recvSize dst src axis coord := by
  funext j
  unfold sendSize recvSize sendRegion recvRegion
  rw [regionInter_swap]

/-- Forward and reverse plans use the same peers in the same order. Intersections
exchange roles, so the prefix sums used as displacements exchange roles too. -/
lemma peerSegments_swap {N M : Nat} (src dst : Pencil N M) (axis : Fin M) (coord : Fin M → Nat)
    (sameGrid : src.parts = dst.parts) :
    peerSegments dst src axis coord = (peerSegments src dst axis coord).map swapSegment := by
  simp only [peerSegments, planPeers, List.map_ofFn, Function.comp_def]
  apply List.ext_getElem (by simp [sameGrid])
  intro i hi hi'
  simp only [List.getElem_ofFn, swapSegment, sendDisp, recvDisp, sendSize_swap]

private lemma swapStep (u c : Nat) (mode : TransportMode) (batch : Nat)
    (acc : Nat × Nat) (seg : PeerSpatialSegment) :
    requirementsStep u c mode batch acc.swap (swapSegment seg) =
      (requirementsStep u c mode batch acc seg).map Prod.swap := by
  rw [requirementsStep_eq, requirementsStep_eq]
  cases acc with
  | mk send receive =>
    cases seg with
    | mk sl rl sd rd =>
      by_cases hs : send + sl * batch ≤ u <;> by_cases hr : receive + rl * batch ≤ u <;>
        simp [workspaceRequirementsStep, swapSegment, Prod.swap, hs, hr, Bool.and_comm]

private lemma swapFold (u c : Nat) (mode : TransportMode) (batch : Nat)
    (peers : List PeerSpatialSegment) (acc : Nat × Nat) :
    (peers.map swapSegment).foldlM (requirementsStep u c mode batch) acc.swap =
      (peers.foldlM (requirementsStep u c mode batch) acc).map Prod.swap := by
  induction peers generalizing acc with
  | nil => rfl
  | cons seg peers ih =>
    simp only [List.map_cons, List.foldlM_cons, Option.bind_eq_bind, swapStep]
    cases requirementsStep u c mode batch acc seg with
    | none => rfl
    | some next => exact ih next

/-- Given the reverse plan's successfully constructed metadata, the extracted requirement
kernel returns the same error, or exactly the swapped totals, for the same batch and mode.
In particular the reverse requirement cannot be the first rejection. Neither the reverse
constructor nor its fourth FFT agreement is removed from the protocol. -/
theorem extractedRequirementsSwap (forward backward : Slice PeerSegment)
    (batch countMax : Std.Usize) (mode : TransportMode)
    (swapped : backward.val.map segModel = (forward.val.map segModel).map swapSegment) :
    ∃ fwd bwd,
      workspace_requirements forward batch (decide (mode = .allToAllv)) countMax = .ok fwd ∧
      workspace_requirements backward batch (decide (mode = .allToAllv)) countMax = .ok bwd ∧
      resModel (fun p => (p.1.val, p.2.val)) bwd =
        (resModel (fun p => (p.1.val, p.2.val)) fwd).map (Except.map Prod.swap) := by
  obtain ⟨fwd, hf, hf'⟩ := workspace_requirements_final forward batch countMax mode
  obtain ⟨bwd, hb, hb'⟩ := workspace_requirements_final backward batch countMax mode
  refine ⟨fwd, bwd, hf, hb, ?_⟩
  have hswap : requirements Usize.max countMax.val mode (backward.val.map segModel) batch.val =
      (requirements Usize.max countMax.val mode (forward.val.map segModel) batch.val).map
        Prod.swap := by
    rw [swapped]
    exact swapFold _ _ _ _ _ (0, 0)
  rw [hf', hb', hswap]
  cases requirements Usize.max countMax.val mode (forward.val.map segModel) batch.val <;> rfl

/-- In a built reverse plan on the same topology axis, forward success implies
reverse success with exactly the opposite lengths. This does not assert that
construction of the reverse plan itself succeeds. -/
theorem reverseRequirementsNotFirst {N M : Nat} (src dst : Pencil N M) (axis : Fin M)
    (coord : Fin M → Nat) (sameGrid : src.parts = dst.parts) (forward backward : Slice PeerSegment)
    (fpeers : forward.val.map segModel = peerSegments src dst axis coord)
    (bpeers : backward.val.map segModel = peerSegments dst src axis coord)
    (batch countMax send receive : Std.Usize) (mode : TransportMode)
    (success : workspace_requirements forward batch (decide (mode = .allToAllv)) countMax =
      .ok (.Ok (send, receive))) :
    workspace_requirements backward batch (decide (mode = .allToAllv)) countMax =
      .ok (.Ok (receive, send)) := by
  obtain ⟨fwd, bwd, hf, hb, swapped⟩ := extractedRequirementsSwap forward backward batch countMax mode
    (by rw [fpeers, bpeers, peerSegments_swap src dst axis coord sameGrid])
  have h : fwd = .Ok (send, receive) := by
    rw [success, Aeneas.Std.Result.ok.injEq] at hf
    exact hf.symm
  subst fwd
  rw [hb]
  cases bwd with
  | Err e => cases e <;> simp [resModel, errModel, Except.map] at swapped
  | Ok p =>
    obtain ⟨s, r⟩ := p
    simp only [resModel, Except.map, Prod.swap, Option.map_some, Option.some.injEq,
      Except.ok.injEq, Prod.mk.injEq] at swapped
    obtain rfl := UScalar.eq_of_val_eq swapped.1
    obtain rfl := UScalar.eq_of_val_eq swapped.2
    rfl

end PencilSpec.Impl.Fft.PlanBuildTransitions
