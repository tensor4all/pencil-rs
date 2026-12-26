import PencilSpecTests.Fixtures

namespace PencilSpecTests.Protocol

open PencilSpec.Spec.Array.Distribution
open PencilSpec.Spec.Array.Remap
open PencilSpec.Spec.Array.Transpose
open PencilSpec.Spec.Array.Collectives
open PencilSpec.Spec.Array.ArrayOps
open PencilSpec.Spec.Array.ArrayConstruction
open PencilSpec.Spec.Fft.FftApi
open PencilSpecTests.Fixtures

section ProtocolContracts

open PencilSpec.Spec.Array.CollectiveOperationContract

theorem metadata_first_call : (contract 2).Reachable (commit 2 1) :=
  (contract 2).advance ((contract 2).initial rfl) (Step.admitAndCommitAll 1)

theorem rejected_retry : (contract 2).Reachable (fresh 2 2) := by
  have rejected : (contract 2).Reachable (reject 2 1) :=
    (contract 2).advance ((contract 2).initial rfl) (Step.rejectCall 1)
  exact (contract 2).advance rejected (Step.retryAfterRejection 1)

theorem no_retry_after_success : ¬ (contract 2).Allowed (commit 2 1) (fresh 2 2) := by
  rintro (step | same)
  · change Step _ _ at step
    generalize ha : commit 2 1 = a at step
    generalize hb : fresh 2 2 = b at step
    cases step with
    | work h => rw [← ha] at h; obtain ⟨_, _, r, hr⟩ := h.active; contradiction
    | activate h _ => rw [← ha] at h; obtain ⟨_, _, r, hr⟩ := h; contradiction
    | _ => simp [fresh, commit, reject] at ha
  · exact absurd (congrArg State.epoch same) (by decide)

end ProtocolContracts

section IdlePeer

open PencilSpec.Spec.Array.P2pTransposeContract

private def idle : Input 1 := ⟨fun _ => true, fun _ => true, fun _ => false, fun _ => false⟩

/-- A rank with no peers can complete without starting transport. -/
theorem idle_peer_success : ∃ s, (contract idle).Reachable s ∧ s.started = false ∧
    (s.rank 0).outcome = .ok ∧ (s.rank 0).returned = true := by
  have ok : Admitted idle := fun _ => ⟨rfl, rfl⟩
  have init := (contract idle).initial (s := initial 1) ⟨by simp [idle], rfl⟩
  have recv := (contract idle).advance init (Step.receive 0 ok (by simp [idle]) rfl rfl)
  have cb := (contract idle).advance recv (Step.callback 0 .ok ok rfl rfl rfl rfl rfl)
  have done := (contract idle).advance cb (Step.complete ok
    (by intro r; have : r = 0 := Subsingleton.elim _ _; subst r; exact ⟨rfl, rfl⟩)
    (by intro r; have : r = 0 := Subsingleton.elim _ _; subst r; exact ⟨rfl, rfl, rfl⟩))
  refine ⟨_, done, rfl, ?_, rfl⟩
  simp [finish, result, change, initial, idle, Subsingleton.elim (α := Fin 1) _ 0]

theorem no_early_callback (t : State 1) (ran : (t.rank 0).cbDone = true) :
    ¬ (contract idle).Allowed (initial 1) t := by
  rintro (step | rfl)
  · change Step _ _ _ at step
    generalize ha : initial 1 = a at step
    cases step <;> subst a <;> simp [initial, finish, change, Function.update_apply] at *
    split at ran <;> contradiction
  · contradiction

end IdlePeer

end PencilSpecTests.Protocol
