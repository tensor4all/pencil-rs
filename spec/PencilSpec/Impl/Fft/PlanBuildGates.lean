import PencilSpec.Impl.Fft.PlanBuildAgreement
import PencilSpec.Impl.Fft.PlanBuildTransitions

/-! Transition gates as observed by `build_core`. The work of constructing a
transpose is a nested pencil-array operation; its outer FFT agreement is a distinct
MIN. Inactive slots issue no FFT agreement and do not read a local fault. -/
namespace PencilSpec.Impl.Fft.PlanBuildGates

open Aeneas Aeneas.Std Result
open PencilSpec.Algorithm (MpiSemantics)
open PencilSpec.Algorithm.Fft.PlanBuild
open PencilSpec.Algorithm.Fft.DistributedFftRoute.UnifiedBuildRoute (RouteParts)
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Impl.Fft.FftRoute.Route (transitionOf transition_kind_transitionKindAt_final)
open PencilSpec.Impl.Fft.PlanBuildTransitions (fftGates)
open PencilSpec.Impl.Fft.PlanBuildAgreement (agreeViaMin agreeViaMin_eq)

local notation "FftError" => PencilSpec.Spec.Fft.DistributedFft.Error

variable {n N M : Nat} [NeZero N]

/-- The classifier reads the initial pair and the later output pairs separately,
just as the two calls of `build_transitions` do. -/
def slotGatesWith (classify : Bool → Bool → Result TransitionKind)
    (route : Option (RouteParts N M)) (slot : Nat) : Result (List TransitionGate) :=
  match route with
  | none => ok []
  | some p =>
    if h : slot < p.stages.length then do
      let source := if slot = 0 then (p.stages[0]'(by omega)).source
        else (p.stages[slot - 1]'(by omega)).output
      let target := if slot = 0 then p.initialTarget else p.stages[slot].output
      let k ← classify p.stages[slot].distributed (decide (source = target))
      ok (fftGates k)
    else ok []

omit [NeZero N] in
lemma slotGates_eq (route : Option (RouteParts N M)) (slot : Nat) :
    slotGatesWith transition_kind route slot = ok
      (((route.bind fun parts => transitionKindAt parts slot).map transitionGates).getD []) := by
  cases route with
  | none => rfl
  | some parts =>
    obtain ⟨outside, inside⟩ := transition_kind_transitionKindAt_final parts slot
    simp only [slotGatesWith, Option.bind_some]
    by_cases h : slot < parts.stages.length
    · obtain ⟨k, hk, hm⟩ := inside h
      rw [dite_eq_left h, hk, Aeneas.Std.bind_ok]
      simp only [hm, Option.map_some, Option.getD_some]
      cases k <;> rfl
    · rw [dite_eq_right h]
      have hout := outside.mpr (Nat.le_of_not_lt h)
      rw [hout]
      rfl

/-- Test membership only in the gates returned by the transition classifier. -/
noncomputable def slotActive (classify : Bool → Bool → Result TransitionKind)
    (route : Option (RouteParts N M)) (slot : Nat) (gate : TransitionGate) : Bool := by
  classical exact decide (∃ gates, slotGatesWith classify route slot = ok gates ∧ gate ∈ gates)

lemma slotActive_eq (calls : Fin n → Call N M) (res : Resources n) (s : Fin n)
    (slot : Nat) (gate : TransitionGate) :
    slotActive transition_kind (routePartsAt calls res s) slot gate =
      gateActiveAt (routeKindAt calls res s slot) gate := by
  unfold slotActive routeKindAt
  rw [slotGates_eq]
  simp only [Aeneas.Std.Result.ok.injEq, exists_eq_left']
  cases routePartsAt calls res s with
  | none => simp [gateActiveAt]
  | some parts => cases hc : transitionKindAt parts slot <;> simp [gateActiveAt, hc]

/-- A gate that is not selected performs no rank-local work; a selected gate
exposes its local operation's result before `agree_result`. -/
noncomputable def gateLocalWith (classify : Bool → Bool → Result TransitionKind)
    (calls : Fin n → Call N M) (res : Resources n) (s : Fin n) (slot : Nat)
    (gate : TransitionGate) : Except FftError Unit :=
  if slotActive classify (routePartsAt calls res s) slot gate then
    match res.transitionFault s slot gate with
    | some e => .error e
    | none => .ok ()
  else .ok ()

lemma gateLocal_eq (calls : Fin n → Call N M) (res : Resources n) (s : Fin n)
    (slot : Nat) (gate : TransitionGate) :
    gateLocalWith transition_kind calls res s slot gate = gateLocal calls res s slot gate := by
  simp only [gateLocalWith, slotActive_eq, gateLocal]
  cases gateActiveAt (routeKindAt calls res s slot) gate <;> rfl

/-- One scheduled gate: if active, use the outer MIN; otherwise no reduction.
Matching collective events are the wrapper's obligation. A rank cannot reach a MIN
that another rank skips in a matched execution. -/
noncomputable def checkGateWith (classify : Bool → Bool → Result TransitionKind)
    (agree : (Fin n → Except FftError Unit) → Result (Except FftError Unit))
    (calls : Fin n → Call N M) (res : Resources n) (slot : Nat) (gate : TransitionGate) :
    Result (Except FftError Unit) :=
  if (List.finRange n).any (fun s => slotActive classify (routePartsAt calls res s) slot gate) then
    agree (fun s => gateLocalWith classify calls res s slot gate)
  else ok (.ok ())

variable [NeZero n]

/-- The rank-local result is the one the gate's MIN consumes. Without an
active gate the local outcome is `Ok` and no reduction is issued. -/
theorem gateLocal_final (sem : MpiSemantics n) (calls : Fin n → Call N M) (res : Resources n)
    (s : Fin n) (slot : Nat) (gate : TransitionGate) :
    gateLocalWith transition_kind calls res s slot gate = gateLocal calls res s slot gate ∧
    ((List.finRange n).any (fun r => slotActive transition_kind (routePartsAt calls res r) slot gate) = true →
      agreeViaMin sem (fun r => gateLocalWith transition_kind calls res r slot gate) s =
        ok (agreeResult (fun r => gateLocal calls res r slot gate) s)) := by
  refine ⟨gateLocal_eq calls res s slot gate, fun _ => ?_⟩
  simp only [gateLocal_eq, agreeViaMin_eq]

/-- The agreed return, including a local fault or a peer precondition failure. -/
theorem checkGate_final (sem : MpiSemantics n) (calls : Fin n → Call N M) (res : Resources n)
    (r : Fin n) (slot : Nat) (gate : TransitionGate) :
    checkGateWith transition_kind (fun results => agreeViaMin sem results r) calls res slot gate =
      ok (checkGate calls res r slot gate) := by
  simp only [checkGateWith, slotActive_eq, gateLocal_eq, agreeViaMin_eq, checkGate]
  split <;> rfl

/-- Only a successful gate enters the rest of the list. This models the FFT
agreements, not the nested collectives in a transpose constructor. -/
noncomputable def checkGatesWith (classify : Bool → Bool → Result TransitionKind)
    (agree : (Fin n → Except FftError Unit) → Result (Except FftError Unit))
    (calls : Fin n → Call N M) (res : Resources n) :
    List (Nat × TransitionGate) → Result (Except FftError Unit)
  | [] => ok (.ok ())
  | (slot, gate) :: rest => do
    let result ← checkGateWith classify agree calls res slot gate
    match result with
    | .error e => ok (.error e)
    | .ok () => checkGatesWith classify agree calls res rest

/-- Short circuit on the first rejected FFT transition agreement. -/
theorem checkGates_final (sem : MpiSemantics n) (calls : Fin n → Call N M) (res : Resources n)
    (r : Fin n) (events : List (Nat × TransitionGate)) :
    checkGatesWith transition_kind (fun results => agreeViaMin sem results r) calls res events =
      ok (checkGates calls res r events) := by
  induction events with
  | nil => rfl
  | cons event rest ih =>
    obtain ⟨slot, gate⟩ := event
    simp only [checkGatesWith, checkGate_final, Aeneas.Std.bind_ok, checkGates]
    cases h : checkGate calls res r slot gate with
    | error e => rfl
    | ok u => cases u; exact ih

noncomputable abbrev checkGatesViaWire (sem : MpiSemantics n) (calls : Fin n → Call N M)
    (res : Resources n) (r : Fin n) (events : List (Nat × TransitionGate)) :
    Result (Except FftError Unit) :=
  checkGatesWith transition_kind (fun results => agreeViaMin sem results r) calls res events

lemma checkGatesViaWire_eq (sem : MpiSemantics n) (calls : Fin n → Call N M)
    (res : Resources n) (r : Fin n) (events : List (Nat × TransitionGate)) :
    checkGatesViaWire sem calls res r events = ok (checkGates calls res r events) :=
  checkGates_final sem calls res r events

end PencilSpec.Impl.Fft.PlanBuildGates
