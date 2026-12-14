import PencilSpec.Algorithm.CollectiveProtocol.Witnesses

/-! The five collective mutations of `verify_tla.sh` (1e8f11b). Reuse the
normal successor, then change only the field targeted by the mutation. -/
namespace PencilSpec.Algorithm.CollectiveProtocol.Mutations

open PencilSpec.Algorithm.CollectiveProtocol.Plan PencilSpec.Algorithm.CollectiveProtocol.Model
open PencilSpec.Algorithm.CollectiveProtocol.Observation PencilSpec.Algorithm.CollectiveProtocol.Witnesses
open PencilSpec.Spec.CollectiveOperationContract

inductive Fault where
  | m1 | m1b | m2 | m3 | m4
  deriving DecidableEq

def inputs : Fault → Inputs 3
  | .m3 | .m4 => gatherInput
  | _ => crossInput

def edit (f : Fault) (action : Action 3) (x : Data 3) : Data 3 :=
  match f, action with
  | .m1, .join => { x with wrote := x.wrote || x.rejected }
  | .m1b, .join => if x.rejected then { x with packed := {0} } else x
  | .m2, .join => if x.rejected then
      { x with outcome := fun r => if r = 0 then .ok else .err } else x
  | .m3, .block => { x with outcome := Function.update x.outcome (inputs f).root .ok }
  | .m4, .terminated => if !x.rejected && x.wrote then { x with writes := x.writes + 1 } else x
  | _, _ => x

/-- Only the final edge changes. All prefix steps must be present, unchanged,
in the selected mutant. For M4 we take the additional repeat-write branch. -/
def sameEdge (f : Fault) (s t : Stage 3) : Prop :=
  ∃ e, (e,t) ∈ successors (inputs f) s ∧ edit f e (snapshot (inputs f) t) = snapshot (inputs f) t

def Violated (f : Fault) : Prop :=
  ∃ s t e, (protocol (inputs f)).init (.check 0) ∧
    Relation.ReflTransGen (sameEdge f) (.check 0) s ∧ (e,t) ∈ successors (inputs f) s ∧
    ¬ (contract 3).Allowed (project (inputs f) s (snapshot (inputs f) s))
      (project (inputs f) t (edit f e (snapshot (inputs f) t)))

private theorem from_fresh {y : State 3} (h : (contract 3).Allowed (fresh 3 1) y) :
    y.rejected = true → y = reject 3 1 := by
  rintro rejected
  rcases h with step | rfl
  · change Step _ _ at step
    generalize eq : fresh 3 1 = s at step
    cases step with
    | rejectCall e => have := congrArg State.epoch eq; simp [fresh] at this; subst e; rfl
    | activate h _ => rw [← eq] at h; exact (Bool.false_ne_true h.1).elim
    | work h => have hh := h.active; rw [← eq] at hh; exact (Bool.false_ne_true hh.1).elim
    | retryAfterRejection => simp [fresh, reject] at eq
    | _ => contradiction
  · contradiction

private theorem reject_bug (f : Fault) (api : inputs f = crossInput)
    (rejected : (edit f .join (snapshot crossInput .rejected)).rejected = true)
    (bad : project crossInput .rejected (edit f .join (snapshot crossInput .rejected)) ≠ reject 3 1) :
    Violated f := by
  refine ⟨.check 0, .rejected, .join, by rw [api]; exact four_initial.2.2.1,
    .refl, ?_, ?_⟩
  · rw [api]; decide +kernel
  · rw [api, agrees]
    intro legal
    exact bad (from_fresh legal rejected)

theorem m1 : Violated .m1 := by
  apply reject_bug _ rfl rfl
  intro eq
  exact Bool.false_ne_true (congrArg State.payloadActive eq.symm)

theorem m1_only_flag :
    let x := edit .m1 .join (snapshot crossInput .rejected)
    x.wrote = true ∧ x.writes = 0 := ⟨rfl, rfl⟩

theorem m1b : Violated .m1b := by
  apply reject_bug _ rfl rfl
  intro eq
  exact Bool.false_ne_true (congrArg State.payloadActive eq.symm)

theorem m2 : Violated .m2 := by
  apply reject_bug _ rfl rfl
  intro eq
  exact (by decide : Outcome.ok ≠ .err) (congrArg (fun s => s.outcome 0) eq)

private theorem until_blocks (f : Fault) (h : f = .m3 ∨ f = .m4) :
    Relation.ReflTransGen (sameEdge f) (.check 0) (.blocks 0) := by
  have api : inputs f = gatherInput := by rcases h with rfl | rfl <;> rfl
  have join (s t : Stage 3) (hs : (Action.join,t) ∈ successors gatherInput s) : sameEdge f s t := by
    refine ⟨.join, by rw [api]; exact hs, ?_⟩
    rcases h with rfl | rfl <;> rfl
  have checksPath : ∀ i < checks gatherInput, Relation.ReflTransGen (sameEdge f) (.check 0) (.check i) := by
    intro i hi
    induction i with
    | zero => exact .refl
    | succ i ih => exact (ih (by omega)).tail (join _ _ (by simp [successors, hi]))
  have pos := checks_positive gatherInput
  have seeds := (checksPath (checks gatherInput - 1) (by omega)).tail
    (join _ .seed (by simp [successors, Nat.sub_add_cancel pos, show afterChecks gatherInput = .seed by decide]))
  refine seeds.tail ⟨.seed, by rw [api]; simp [successors], ?_⟩
  rcases h with rfl | rfl <;> rfl

private theorem working_rule {x y : State 3} (a : x.preflightDone = true) (b : x.rejected = false)
    (c : x.payloadActive = true) (h : (contract 3).Allowed x y) : x = y ∨ Work x y := by
  rcases h with step | same
  · change Step _ _ at step
    cases step with
    | work w => exact Or.inr w
    | activate _ idle => exact (Bool.false_ne_true (idle.symm.trans c)).elim
    | _ => contradiction
  · exact Or.inl same

theorem m3 : Violated .m3 := by
  refine ⟨.blocks 0, .blocks 1, .block, four_initial.1, until_blocks _ (Or.inl rfl),
    by simp [successors], ?_⟩
  rw [agrees]
  intro legal
  rcases working_rule rfl rfl rfl legal with same | w
  · exact (by decide : Outcome.pending ≠ .ok) (congrArg (fun s => s.outcome 0) same)
  · have bad := w.ready 0 (by decide)
    exact Bool.false_ne_true bad

theorem m4 : Violated .m4 := by
  have block (k : ℕ) (h : k < 3) : sameEdge .m4 (.blocks k) (.blocks (k+1)) :=
    ⟨.block, by simp [successors, h], rfl⟩
  have start := until_blocks .m4 (Or.inr rfl)
  have endPath := ((start.tail (block 0 (by decide))).tail (block 1 (by decide))).tail (block 2 (by decide))
  refine ⟨.blocks 3, .blocks 3, .terminated, four_initial.1, endPath, by simp [successors], ?_⟩
  rw [agrees]
  intro legal
  rcases working_rule rfl rfl rfl legal with same | w
  · exact (by decide : (1 : ℕ) ≠ 2) (congrArg State.writes same)
  · obtain ⟨i, pending⟩ := w.active.2.2
    have ok : ∀ r, (Refinement.view (inputs .m4) (.blocks 3)).outcome r = .ok := by decide
    exact (by decide : Outcome.ok ≠ .pending) ((ok i).symm.trans pending)

end PencilSpec.Algorithm.CollectiveProtocol.Mutations
