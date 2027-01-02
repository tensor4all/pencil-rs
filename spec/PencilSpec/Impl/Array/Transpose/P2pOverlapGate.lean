import PencilSpec.Impl.Array.Transpose.P2pOverlapOutcome
import PencilSpec.Impl.Array.Transpose.P2pPreflight

namespace PencilSpec.Impl.Array.Transpose.P2pOverlapGate

open Aeneas Aeneas.Std Result
open PencilSpec.Algorithm.Array.P2pOverlap
open PencilSpec.Algorithm.Array.P2pOverlap.Model
open PencilSpec.Algorithm.Array.Preflight (indicator)
open PencilSpec.Algorithm.Array.TransposePreflight (indicator_sup_zero)
open PencilSpec.Spec.Array.P2pTransposeContract (Outcome)
open PencilSpec.Impl.PreflightKernel (PreflightOutcome preflight_outcome)
open PencilSpec.Impl.TransposeKernel (local_reservation_failed)
open PencilSpec.Impl.Array.ExecutionPreflightRefinement (preflight_outcome_spec)
open P2pPreflight (local_reservation_failed_spec)
open P2pOverlapOutcome (Boundary Exit exitAfterDrop)

variable {k m : ℕ}

inductive Rejection (E : Type) where
  | descriptor (boundary : Boundary)
  | localPreflight (error : E)
  | peerPreflight
  | localReserve
  | peerReserve
  deriving Repr

def Rejection.kind {E : Type} : Rejection E → Option Outcome
  | .descriptor _ => none
  | .localPreflight _ => some .localPreflightErr
  | .peerPreflight => some .peerPreflightErr
  | .localReserve => some .localReserveErr
  | .peerReserve => some .peerReserveErr

/-- The descriptor setup chooses one of three stages, not just a Boolean. A header rejection
has no `PreparedExchange`, request vector, tail buffer, or reservation result. -/
inductive AgreementStage where
  | headerMismatch | tailMismatch | agreed
  deriving DecidableEq, Repr

def descriptorOk (stage : AgreementStage) : Bool := stage == .agreed

def mapPreflight {E S : Type} (o : PreflightOutcome) (localResult : Except E S) :
    Except (Rejection E) S :=
  match o with
  | .DescriptorMismatch => .error (.descriptor .preflight)
  | .PreflightFailed => match localResult with
    | .error e => .error (.localPreflight e)
    | .ok _ => .error .peerPreflight
  | .LocalReservationFailed => .error .localReserve
  | .PeerReservationFailed => .error .peerReserve
  | .Proceed => localResult.mapError Rejection.localPreflight

/-- An ordinary entry has no unused user closure. The callback entry lets Rust drop the closure
only after rejection; the selected error is retained when it does not unwind. -/
def rejectionExit {E P : Type} (e : Rejection E) (captureDrop : Option P) : Exit (Rejection E) P :=
  exitAfterDrop (match e with | .descriptor b => b | _ => .preflight) e captureDrop

open Finset in
private lemma zero_flag [NeZero k] (f : Fin k → Bool) :
    (univ.sup' univ_nonempty fun s => indicator (!f s)) = 0 ↔ ∀ s, f s = true := by
  rw [indicator_sup_zero]
  simp

private lemma passed_iff_flags (p : Plan k m) :
    passed p = true ↔ (∀ s, p.preflight s = true) ∧ (∀ s, p.reserved s = true) := by
  simp [passed, List.all_eq_true, forall_and]

open Finset in
/-- The two flag lanes are from the same MAX as the tail (by `P2pPreflight.flagPass_final`).
The rank-local reservation kernel must run before computing the second lane. -/
theorem passed_final [NeZero k] (p : Plan k m) (r : Fin k) (stage : AgreementStage) :
    match stage with
    | .headerMismatch => True
    | .tailMismatch | .agreed =>
      ∀ validFailed reserveFailed : Std.U64,
        validFailed.val = (univ.sup' univ_nonempty fun s => indicator (!p.preflight s)) →
        reserveFailed.val = (univ.sup' univ_nonempty fun s => indicator (!(p.preflight s && p.reserved s))) →
        ∃ failed o, local_reservation_failed (p.preflight r) (p.reserved r) = ok failed ∧
          preflight_outcome (descriptorOk stage)
            (if descriptorOk stage then validFailed else 0#u64)
            (if descriptorOk stage then reserveFailed else 0#u64)
            (p.preflight r && !failed) = ok o ∧
          (o = .Proceed ↔ stage = .agreed ∧ passed p = true) := by
  cases stage with
  | headerMismatch => trivial
  | tailMismatch =>
    intro vf rf _ _
    exact ⟨_, .DescriptorMismatch, local_reservation_failed_spec _ _, by rw [preflight_outcome_spec]; rfl,
      by simp⟩
  | agreed =>
    intro vf rf hv hr
    refine ⟨_, _, local_reservation_failed_spec _ _, preflight_outcome_spec _ _ _ _, ?_⟩
    simp only [descriptorOk, BEq.rfl, ↓reduceIte, Bool.not_true, Bool.false_eq_true, true_and]
    have hv0 : vf.val = 0 ↔ ∀ s, p.preflight s = true := by rw [hv, zero_flag]
    have hr0 : rf.val = 0 ↔ ∀ s, (p.preflight s && p.reserved s) = true := by rw [hr, zero_flag]
    have hpass : passed p = true ↔ rf.val = 0 := by rw [hr0]; simp [passed, List.all_eq_true]
    by_cases hf : rf.val = 0
    · have hvf := hv0.mpr fun s => (Bool.and_eq_true_iff.mp (hr0.mp hf s)).1
      simp [hpass, hf, hvf]
    · by_cases hvf : vf.val = 0
      · cases (p.preflight r && !(p.preflight r && !p.reserved r)) <;> simp [hpass, hf, hvf]
      · simp [hpass, hf, hvf]

open Finset in
/-- At the agreed-descriptor branch the selected error is exact, including the original local
payload. `Rejection` retains local/peer reservation provenance before the callback wrapper maps
both to `OverlapError::CollectivePreconditionFailed`. A descriptor mismatch takes precedence over
these errors and projects to no `Safety.abortOutcome`. -/
theorem abortOutcome_final [NeZero k] {E S P : Type} (p : Plan k m) (r : Fin k)
    (stage : AgreementStage) (captureDrop : Option P) :
    match stage with
    | .headerMismatch => rejectionExit (E := E) (.descriptor .header) captureDrop =
        exitAfterDrop .header (.descriptor .header) captureDrop
    | .tailMismatch | .agreed =>
      ∀ (localResult : Except E S) (validFailed reserveFailed : Std.U64),
        localResult.isOk = p.preflight r →
        validFailed.val = (univ.sup' univ_nonempty fun s => indicator (!p.preflight s)) →
        reserveFailed.val = (univ.sup' univ_nonempty fun s => indicator (!(p.preflight s && p.reserved s))) →
        ∃ failed o, local_reservation_failed (p.preflight r) (p.reserved r) = ok failed ∧
          preflight_outcome (stage == .agreed)
            (if stage == .agreed then validFailed else 0#u64)
            (if stage == .agreed then reserveFailed else 0#u64)
            (p.preflight r && !failed) = ok o ∧
          if stage = .agreed then
            if passed p then mapPreflight o localResult = localResult.mapError Rejection.localPreflight
            else ∃ e, mapPreflight o localResult = .error e ∧ e.kind = some (Safety.abortOutcome p r) ∧
              rejectionExit e captureDrop = exitAfterDrop .preflight e captureDrop
          else mapPreflight o localResult = .error (.descriptor .preflight) ∧
            rejectionExit (E := E) (.descriptor .preflight) captureDrop =
              exitAfterDrop .preflight (.descriptor .preflight) captureDrop := by
  cases stage with
  | headerMismatch => rfl
  | tailMismatch =>
    intro lr vf rf _ _ _
    exact ⟨_, .DescriptorMismatch, local_reservation_failed_spec _ _, by rw [preflight_outcome_spec]; rfl,
      ⟨rfl, rfl⟩⟩
  | agreed =>
    intro lr vf rf hl hv hr
    refine ⟨_, _, local_reservation_failed_spec _ _, preflight_outcome_spec _ _ _ _, ?_⟩
    simp only [BEq.rfl, ↓reduceIte, Bool.not_true, Bool.false_eq_true]
    have hv0 : vf.val = 0 ↔ ∀ s, p.preflight s = true := by rw [hv, zero_flag]
    have hr0 : rf.val = 0 ↔ ∀ s, (p.preflight s && p.reserved s) = true := by rw [hr, zero_flag]
    have hAbort : ((List.finRange k).all p.preflight = true) ↔ ∀ s, p.preflight s = true := by simp
    simp only [Safety.abortOutcome, hAbort, ← hv0]
    have hp : passed p = true ↔ rf.val = 0 := by
      rw [hr0]; simp [passed, List.all_eq_true]
    by_cases hp1 : passed p = true
    · have hf : rf.val = 0 := hp.mp hp1
      have hvf : vf.val = 0 := hv0.mpr fun s => (Bool.and_eq_true_iff.mp (hr0.mp hf s)).1
      simp [hp1, hf, hvf, mapPreflight]
    · have hf : rf.val ≠ 0 := mt hp.mpr hp1
      by_cases hvf : vf.val = 0
      · have hloc := hv0.mp hvf r
        cases p.reserved r <;> simp [hp1, hf, hvf, hloc, mapPreflight, Rejection.kind, rejectionExit]
      · cases lr <;> simp_all [mapPreflight, Rejection.kind, rejectionExit, Except.isOk, Except.toBool]

end PencilSpec.Impl.Array.Transpose.P2pOverlapGate
