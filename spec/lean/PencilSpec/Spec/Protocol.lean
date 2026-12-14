import Mathlib.Logic.Relation
import Mathlib.Order.WellFounded

/-! Safety permits stuttering. Only concrete protocols assume weak fairness, and
only for the union of all transitions that change the state. -/
namespace PencilSpec.Spec.Protocol

variable {S T M : Type}

structure System (S : Type) where
  init : S → Prop
  next : S → S → Prop

namespace System

variable (p : System S) {s t : S} {x : ℕ → S}

def Reachable (s : S) : Prop :=
  ∃ a, p.init a ∧ Relation.ReflTransGen p.next a s

def Allowed (s t : S) : Prop := p.next s t ∨ s = t

def Trace (x : ℕ → S) : Prop :=
  p.init (x 0) ∧ ∀ i, p.Allowed (x i) (x (i + 1))

theorem initial (h : p.init s) : p.Reachable s := ⟨s, h, .refl⟩

theorem advance (hr : p.Reachable s) (h : p.next s t) : p.Reachable t := by
  obtain ⟨a, ha, r⟩ := hr
  exact ⟨a, ha, r.tail h⟩

theorem invariant {I : S → Prop} (start : ∀ a, p.init a → I a)
    (preserve : ∀ a b, I a → p.next a b → I b) (h : p.Reachable s) : I s := by
  obtain ⟨a, ha, r⟩ := h
  induction r with
  | refl => exact start _ ha
  | tail _ step ih => exact preserve _ _ ih step

theorem reachable_at (h : p.Trace x) (i : ℕ) : p.Reachable (x i) := by
  induction i with
  | zero => exact p.initial h.1
  | succ i ih =>
    rcases h.2 i with step | same
    · exact p.advance ih step
    · exact same ▸ ih

structure Refines (q : System T) (view : S → T) : Prop where
  initial : ∀ a, p.init a → q.init (view a)
  simulate : ∀ a b, p.Reachable a → p.next a b → q.Allowed (view a) (view b)

theorem map_reachable {q : System T} {view : S → T} (r : p.Refines q view)
    (hr : p.Reachable s) : q.Reachable (view s) := by
  obtain ⟨a, ha, path⟩ := hr
  induction path with
  | refl => exact q.initial (r.initial _ ha)
  | tail path step ih =>
    rcases r.simulate _ _ ⟨a, ha, path⟩ step with move | same
    · exact q.advance ih move
    · exact same ▸ ih

theorem map_trace {q : System T} {view : S → T} (r : p.Refines q view)
    (h : p.Trace x) : q.Trace (view ∘ x) := by
  refine ⟨r.initial _ h.1, fun i => ?_⟩
  rcases h.2 i with step | same
  · exact r.simulate _ _ (p.reachable_at h i) step
  · exact Or.inr (congrArg view same)

def Moves (s t : S) : Prop := p.next s t ∧ s ≠ t

def Enabled (s : S) : Prop := ∃ t, p.Moves s t

/-- Every suffix contains a disabled state or an actual move. -/
def Fair (x : ℕ → S) : Prop :=
  ∀ i, ∃ j ≥ i, ¬ p.Enabled (x j) ∨ p.Moves (x j) (x (j+1))

theorem fair_iff : p.Fair x ↔
    ∀ i, (∀ j ≥ i, ∃ t, p.next (x j) t ∧ x j ≠ t) →
      ∃ k ≥ i, p.next (x k) (x (k+1)) ∧ x k ≠ x (k+1) := by
  constructor
  · intro hf i he
    obtain ⟨j, hj, h⟩ := hf i
    exact ⟨j, hj, h.resolve_left (not_not.mpr (he j hj))⟩
  · intro hf i
    by_cases en : ∀ j ≥ i, p.Enabled (x j)
    · obtain ⟨j, hj, h⟩ := hf i en
      exact ⟨j, hj, Or.inr h⟩
    · push Not at en
      obtain ⟨j, hj, h⟩ := en
      exact ⟨j, hj, Or.inl h⟩

/-- Neither progress nor descent depends on the scheduler. -/
structure Terminates (done : S → Prop) (measure : S → M) (lt : M → M → Prop) : Prop where
  wf : WellFounded lt
  progress : ∀ a, p.Reachable a → ¬ done a → p.Enabled a
  decreases : ∀ a b, p.Reachable a → p.Moves a b → lt (measure b) (measure a)
  stable : ∀ a b, p.Reachable a → done a → p.next a b → done b

/-- At a minimum of the measures visited by this run, only stuttering remains.
Weak fairness then rules out an unfinished state. -/
theorem eventually_done {done : S → Prop} {measure : S → M} {lt : M → M → Prop}
    (term : p.Terminates done measure lt) (h : p.Trace x) (fair : p.Fair x) :
    ∃ i, ∀ j ≥ i, done (x j) := by
  obtain ⟨_, ⟨i, rfl⟩, minimal⟩ := term.wf.has_min (Set.range (measure ∘ x))
    ⟨_, 0, rfl⟩
  have fixed : ∀ j ≥ i, x j = x i := by
    intro j hj
    induction j, hj using Nat.le_induction with
    | base => rfl
    | succ k _ ih =>
      suffices x k = x (k+1) from this.symm.trans ih
      by_contra ne
      have smaller := term.decreases _ _ (p.reachable_at h k) ⟨(h.2 k).resolve_right ne, ne⟩
      rw [ih] at smaller
      exact minimal _ ⟨k+1, rfl⟩ smaller
  obtain ⟨k, hk, disabled | moved⟩ := fair i
  · have finished : done (x k) := by
      by_contra hu
      exact disabled (term.progress _ (p.reachable_at h k) hu)
    exact ⟨i, fun j hj => (fixed j hj).symm ▸ ((fixed k hk) ▸ finished : done (x i))⟩
  · exact (moved.2 ((fixed k hk).trans (fixed _ (Nat.le_succ_of_le hk)).symm)).elim

end System

section Examples

private def once : System Bool := ⟨(· = false), fun a b => a = false ∧ b = true⟩

private def delayed (n i : ℕ) : Bool := decide (n ≤ i)

/-- The first move may be arbitrarily late, including after a finite idle prefix. -/
theorem finite_delay (n : ℕ) : once.Trace (delayed (n+1)) ∧ once.Fair (delayed (n+1)) := by
  constructor
  · refine ⟨by simp [once, delayed], fun i => ?_⟩
    by_cases h : i = n
    · exact Or.inl (by simp [once, delayed, h])
    · exact Or.inr (by simp only [delayed, decide_eq_decide]; omega)
  · intro i
    refine ⟨i + (n+1), by omega, Or.inl ?_⟩
    rintro ⟨_, ⟨bad, _⟩, _⟩
    simp [delayed] at bad

theorem terminal_stutter : once.Fair (fun _ => true) := by
  intro i
  refine ⟨i, le_rfl, Or.inl ?_⟩
  rintro ⟨_, ⟨bad, _⟩, _⟩
  contradiction

theorem perpetual_idle : once.Trace (fun _ => false) ∧ ¬ once.Fair (fun _ => false) := by
  refine ⟨⟨rfl, fun _ => Or.inr rfl⟩, fun h => ?_⟩
  obtain ⟨_, _, no | move⟩ := h 0
  · exact no ⟨true, ⟨rfl, rfl⟩, Bool.false_ne_true⟩
  · exact move.2 rfl

private def stuck : System Bool := ⟨(· = false), Eq⟩

theorem deadlock_fails_progress :
    ¬ (∀ a, stuck.Reachable a → ¬ (a = true) → stuck.Enabled a) := by
  intro h
  obtain ⟨_, same, ne⟩ := h false (stuck.initial rfl) (by decide)
  exact ne same

end Examples
end PencilSpec.Spec.Protocol
