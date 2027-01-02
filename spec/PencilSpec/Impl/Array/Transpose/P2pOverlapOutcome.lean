import PencilSpec.Algorithm.Array.P2pOverlap.Safety
import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Impl.Array.ManyStateRefinement

/-! The status match in `execute_point_to_point_exchange_callback` selects a protocol outcome.
Rust can unwind *after* selecting it: on rejection the unused `FnOnce` is dropped, and on
`PeerPanicked` an unreturned `Err(E)` is dropped. Neither destructor is a protocol transition. -/
namespace PencilSpec.Impl.Array.Transpose.P2pOverlapOutcome

open PencilSpec.Algorithm (MpiSemantics)
open PencilSpec.Algorithm.Array.P2pOverlap
open PencilSpec.Spec.Array.P2pTransposeContract (Callback Outcome)

/-- The result of `catch_unwind`: `Ok(Ok(()))`, `Ok(Err(E))`, or `Err(panic payload)`. -/
abbrev Caught (E P : Type) := Except P (Except E Unit)

def caughtKind {E P : Type} : Caught E P → Callback
  | .ok (.ok ()) => .ok
  | .ok (.error _) => .err
  | .error _ => .panic

def localStatus {E P : Type} : Caught E P → ℤ
  | .ok (.ok ()) => 0
  | .ok (.error _) => 1
  | .error _ => 2

theorem status_final {E P : Type} (result : Caught E P) :
    localStatus result = (Safety.status (caughtKind result) : ℤ) := by
  rcases result with (_ | (_ | ⟨⟩)) <;> rfl

inductive Error (E : Type) where
  | callback (error : E)
  | peerPanicked
  | peerCallbackFailed
  deriving Repr

inductive StatusChoice (E P : Type) where
  | return (result : Except (Error E) Unit)
  | resume (payload : P)
  deriving Repr

def StatusChoice.kind {E P : Type} : StatusChoice E P → Outcome
  | .return (.ok ()) => .ok
  | .return (.error (.callback _)) => .callbackErr
  | .return (.error .peerPanicked) => .peerPanicked
  | .return (.error .peerCallbackFailed) => .peerCallbackFailed
  | .resume _ => .panic

/-- The arm order of the production match; keep the original error and panic payload. -/
def selectStatus {E P : Type} (result : Caught E P) (reduced : ℤ) : StatusChoice E P :=
  match result with
  | .ok (.ok ()) =>
    if reduced = 0 then .return (.ok ())
    else if reduced = 2 then .return (.error .peerPanicked)
    else .return (.error .peerCallbackFailed)
  | .ok (.error e) =>
    if reduced = 1 then .return (.error (.callback e))
    else if reduced = 2 then .return (.error .peerPanicked)
    else .return (.error .peerCallbackFailed)
  | .error payload => .resume payload

private theorem highest_le {k : ℕ} (f : Fin k → Callback) : Safety.highest f ≤ 2 :=
  Finset.sup_le fun s _ => by cases f s <;> decide

private theorem status_le_highest {k : ℕ} (f : Fin k → Callback) (r : Fin k) :
    Safety.status (f r) ≤ Safety.highest f :=
  Finset.le_sup (f := fun s => Safety.status (f s)) (Finset.mem_univ r)

open Finset in
/-- One signed `i32` lane with MPI MAX, on the Cartesian communicator. -/
theorem status_wire {k : ℕ} [NeZero k] {E P : Type} (sem : MpiSemantics k)
    (rs : Fin k → Caught E P) (r : Fin k) :
    sem.allreduceMax (fun s => [localStatus (rs s)]) r =
      [(Safety.highest (caughtKind ∘ rs) : ℤ)] := by
  rw [sem.allreduceMax_lanes 1 _ (fun _ => rfl)]
  simp only [List.ofFn_succ, Fin.val_zero, List.getD_cons_zero, List.ofFn_zero, List.cons.injEq,
    and_true]
  let f := caughtKind ∘ rs
  have hmax : univ.sup' univ_nonempty (fun s => localStatus (rs s)) =
      (Safety.highest f : ℤ) := by
    apply le_antisymm
    · refine sup'_le _ _ fun s _ => ?_
      rw [status_final]
      exact_mod_cast status_le_highest f s
    · obtain ⟨s, _, h⟩ := exists_mem_eq_sup' (s := univ) univ_nonempty (fun s => Safety.status (f s))
      have he : Safety.highest f = Safety.status (f s) := by
        rw [Safety.highest, ← sup'_eq_sup univ_nonempty, h]
      rw [he]
      change (Safety.status (caughtKind (rs s)) : ℤ) ≤ _
      rw [← status_final (rs s)]
      exact le_sup' (fun s => localStatus (rs s)) (mem_univ s)
  exact hmax

/-- The status collective chooses a protocol outcome regardless of whether a discarded payload
later unwinds. A local panic wins over every other arm; a peer panic wins over a local error. -/
theorem statusOutcome_final {k : ℕ} [NeZero k] {E P : Type} (sem : MpiSemantics k)
    (rs : Fin k → Caught E P) (r : Fin k) :
    (selectStatus (rs r) ((sem.allreduceMax (fun s => [localStatus (rs s)]) r).getD 0 0)).kind =
      Safety.statusOutcome (caughtKind ∘ rs) r := by
  rw [status_wire]
  let f := caughtKind ∘ rs
  have htop := highest_le f
  have hlocal := status_le_highest f r
  change (selectStatus (rs r) (Safety.highest f : ℤ)).kind = Safety.statusOutcome f r
  have hc : f r = caughtKind (rs r) := rfl
  rcases e : rs r with (_ | (_ | ⟨⟩)) <;> simp only [e, caughtKind] at hc <;>
    simp only [selectStatus, StatusChoice.kind, Safety.statusOutcome, hc] <;>
    split_ifs <;> simp_all [Safety.status] <;> omega

inductive Boundary where
  | header | preflight | status
  deriving DecidableEq, Repr

inductive Exit (R P : Type) where
  | returned (result : R)
  | resumed (payload : P)
  | dropUnwind (boundary : Boundary) (payload : P)
  deriving Repr

/-- `dropPanic` classifies only the destructor run by this exit; it is not a callback result.
The boundary is the last collective to return locally, not an extra barrier on the communicator. -/
def exitAfterDrop {R P : Type} (boundary : Boundary) (selected : R)
    (dropPanic : Option P) : Exit R P :=
  match dropPanic with
  | none => .returned selected
  | some payload => .dropUnwind boundary payload

def statusExit {E P : Type} (result : Caught E P) (reduced : ℤ) (errDrop : E → Option P) :
    Exit (Except (Error E) Unit) P :=
  match selectStatus result reduced with
  | .resume p => .resumed p
  | .return (.error (.callback e)) => .returned (.error (.callback e))
  | .return ret =>
    let discarded := match result with | .ok (.error e) => errDrop e | _ => none
    exitAfterDrop .status ret discarded

/-- The discarded error can unwind only in the `PeerPanicked` arm after MAX returned.
When `E` is returned in `Callback(E)`, its destructor does not run inside the entry. -/
theorem discarded_error_exit {k : ℕ} [NeZero k] {E P : Type} (sem : MpiSemantics k)
    (rs : Fin k → Caught E P) (r : Fin k) (errDrop : E → Option P)
    (e : E) (he : rs r = .ok (.error e)) (hpanic : ∃ s, caughtKind (rs s) = .panic) :
    statusExit (rs r) ((sem.allreduceMax (fun s => [localStatus (rs s)]) r).getD 0 0) errDrop =
      exitAfterDrop .status (.error .peerPanicked) (errDrop e) := by
  rw [status_wire, (Safety.highest_panic (caughtKind ∘ rs)).mpr hpanic, he]
  rfl

/-- Closing the Rust match runs user `Drop` only for an `Err(E)` in the peer-panic arm. The
public exit either preserves the selected payload or exits by unwinding at the status boundary. -/
theorem public_status_exit {E P : Type} (result : Caught E P) (reduced : ℤ)
    (dropErr : E → Option P) (lower : localStatus result ≤ reduced) (upper : reduced ≤ 2) :
    (match statusExit result reduced dropErr, selectStatus result reduced with
      | .returned actual, .return expected => actual = expected
      | .resumed actual, .resume expected => actual = expected
      | .dropUnwind boundary payload, .return (.error .peerPanicked) =>
        boundary = .status ∧ ∃ e, result = .ok (.error e) ∧ dropErr e = some payload
      | _, _ => False) := by
  rcases result with (_ | (e | ⟨⟩))
  · rfl
  · by_cases h1 : reduced = 1
    · simp [statusExit, selectStatus, h1]
    · by_cases h2 : reduced = 2
      · cases h : dropErr e <;> simp [statusExit, selectStatus, h2, exitAfterDrop, h]
      · simp only [localStatus] at lower
        omega
  · by_cases h0 : reduced = 0
    · simp [statusExit, selectStatus, h0, exitAfterDrop]
    · by_cases h2 : reduced = 2 <;> simp [statusExit, selectStatus, h0, h2, exitAfterDrop]

open Aeneas Aeneas.Std Result PencilSpec.Impl.ArrayControlKernel in
def inPlaceLayout {E P : Type} (initial : LayoutState)
    (admission : Option (Std.Usize × Std.Usize)) (exit : Exit (Except (Error E) Unit) P) :
    Result (core.result.Result LayoutState ManyKernelError) :=
  match admission with
  | none => ok (.Ok initial)
  | some (target, count) => do
    let step ← begin_write initial count
    match step with
    | .Err e => ok (.Err e)
    | .Ok poisoned => match exit with
      | .returned (.ok ()) => commit_layout target count
      | _ => ok (.Ok poisoned)

open Aeneas Aeneas.Std PencilSpec.Impl.ArrayControlKernel in
def exitLayout {E P : Type} (initial : LayoutState) (admission : Option (Std.Usize × Std.Usize))
    (exit : Exit (Except (Error E) Unit) P) : LayoutState :=
  match admission, exit with
  | none, _ => initial
  | some (target, _), .returned (.ok ()) => .Valid target
  | some _, _ => .Poisoned

open Aeneas Aeneas.Std Result PencilSpec.Impl.ArrayControlKernel in
/-- `begin_in_place_write` runs before packing, not at commit. The guard's layout is poisoned
until the status selection succeeds; neither returning an error nor unwinding publishes a layout.
No guard is created on the preflight return (including a subsequent unused-closure unwind). -/
theorem in_place_layout {E P : Type} (initial : LayoutState)
    (admission : Option (Std.Usize × Std.Usize))
    (payload : ∀ target count, admission = some (target, count) →
      (∃ src : Std.Usize, initial = .Valid src ∧ src.val < count.val) ∧ target.val < count.val)
    (exit : Exit (Except (Error E) Unit) P) :
    inPlaceLayout initial admission exit = ok (.Ok (exitLayout initial admission exit)) := by
  cases h : admission with
  | none => rfl
  | some info =>
    obtain ⟨target, count⟩ := info
    obtain ⟨⟨src, hi, hs⟩, ht⟩ := payload _ _ h
    have hbeg : begin_write initial count = ok (.Ok .Poisoned) := by
      simp [PencilSpec.Impl.Array.ManyStateRefinement.begin_write_eq, hi, hs]
    rw [inPlaceLayout, hbeg]
    cases exit with
    | returned ret =>
      rcases ret with (_ | ⟨⟩) <;>
        simp [exitLayout, PencilSpec.Impl.Array.ManyStateRefinement.commit_layout_eq, ht]
    | resumed _ | dropUnwind _ _ => simp [exitLayout]

end PencilSpec.Impl.Array.Transpose.P2pOverlapOutcome
