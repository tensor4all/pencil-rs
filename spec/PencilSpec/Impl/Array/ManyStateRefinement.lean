import Aeneas
import PencilSpec.Algorithm.Array.ArrayOps.GridAndGuards
import PencilSpec.Algorithm.Array.TransposeExecution
import PencilSpec.Impl.ArrayControlKernel
import PencilSpec.Impl.RefinementCommon

/-!
# Refinement of the `ManyPencilArray` layout-state kernels of `array_control_kernel.rs` (F12)

One integer state kernel set refines both models of the layout state. `layoutModel` reads a Rust
`LayoutState` as a `GridAndGuards.RustLayoutState`, `layoutActive` as the `active` field of
`TransposeExecution.Buffers` (`none` is poisoned).

- `rustMany_begin_final`: `begin_write` (`ManyPencilArray::begin_in_place_write`) poisons exactly a
  valid state, as `RustManyStep.beginWrite` does; a poisoned state is rejected and kept.
- `rustMany_commit_final`: `commit_layout` (`LayoutWriteGuard::commit`) publishes a registered
  index as `RustManyStep.guardCommit` does; an unregistered index keeps the array poisoned, as
  `RustManyStep.invalidCommit` does.
- `rustMany_overwrite_final`: the three state outcomes of `ManyPencilArray::overwrite_with`.
- `settingCommit_final`: `commit_layout` in the in-place transpose finish is
  `TransposeExecution.Setting.commit`.
-/

namespace PencilSpec.Impl.Array.ManyStateRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Impl.ArrayControlKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Spec.Array.ArrayOps
open PencilSpec.Algorithm.Array.ArrayOps.GridAndGuards

/-- The `GridAndGuards` state of a Rust `LayoutState` over `k` registered layouts. Rust never
stores `Valid i` with `i ≥ k`, which has no model state. -/
def layoutModel (k : ℕ) : LayoutState → Option (RustLayoutState k)
  | .Valid i => if h : i.val < k then some (.valid ⟨i.val, h⟩) else none
  | .Poisoned => some .poisoned

/-- The `TransposeExecution.Buffers.active` field of a Rust `LayoutState`. -/
def layoutActive : LayoutState → Option ℕ
  | .Valid i => some i.val
  | .Poisoned => none

theorem check_layout_index_eq (index count : Std.Usize) :
    check_layout_index index count = ok (if index.val < count.val then .Ok index
      else .Err (.InvalidActiveLayout index count)) := by
  unfold check_layout_index
  by_cases h : index.val < count.val
  · simp only [show index < count from h, ↓reduceIte, h]
  · simp only [show ¬ index < count from h, ↓reduceIte, h]

theorem active_layout_eq (state : LayoutState) (count : Std.Usize) :
    active_layout state count = ok (match state with
      | .Valid index => if index.val < count.val then .Ok index
          else .Err (.InvalidActiveLayout index count)
      | .Poisoned => .Err .Poisoned) := by
  cases state <;> simp [active_layout, check_layout_index_eq]

theorem begin_write_eq (state : LayoutState) (count : Std.Usize) :
    begin_write state count = ok (match state with
      | .Valid index => if index.val < count.val then .Ok .Poisoned
          else .Err (.InvalidActiveLayout index count)
      | .Poisoned => .Err .Poisoned) := by
  unfold begin_write
  rw [active_layout_eq]
  cases state with
  | Valid index => by_cases h : index.val < count.val <;> simp [h, core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
      core.convert.FromSame.from]
  | Poisoned => simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
      core.convert.FromSame.from]

theorem commit_layout_eq (index count : Std.Usize) :
    commit_layout index count = ok (if index.val < count.val then .Ok (.Valid index)
      else .Err (.InvalidActiveLayout index count)) := by
  unfold commit_layout
  rw [check_layout_index_eq]
  by_cases h : index.val < count.val <;> simp [h, core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
      core.convert.FromSame.from]

variable {N M k : ℕ} {α : Type} (R : ManyRegistry N M k)

/-- `begin_write` on a modelled state: `Ok Poisoned` exactly from `valid a`, where every guard
target `i` is a `rustMany` step (`beginWrite`); otherwise `Poisoned`, and the wrapper's `?` keeps
the state. -/
theorem rustMany_begin_final (state : LayoutState) (count : Std.Usize) (hk : count.val = k)
    (raw : RustLayoutState k) (hraw : layoutModel k state = some raw) (b : Buffer R α) :
    ∃ r, begin_write state count = ok r ∧
      match r with
      | .Ok next => layoutModel k next = some .poisoned ∧ ∃ a, raw = .valid a ∧
          ∀ i, RustManyStep R (.call (.beginInPlaceWrite i, .ok)) ⟨raw, none, b⟩
            ⟨.poisoned, some (i, b), b⟩ ∧
            (rustMany R).next ⟨raw, none, b⟩ ⟨.poisoned, some (i, b), b⟩
      | .Err e => raw = .poisoned ∧ e = .Poisoned := by
  refine ⟨_, begin_write_eq state count, ?_⟩
  cases state with
  | Valid index =>
    have h : index.val < k := by
      by_contra h; simp [layoutModel, h] at hraw
    have hraw' : raw = .valid ⟨index.val, h⟩ := by simp [layoutModel, h] at hraw; exact hraw.symm
    subst hraw'
    simp only [hk, h, ↓reduceIte]
    exact ⟨rfl, _, rfl, fun i => ⟨.beginWrite, _, .beginWrite⟩⟩
  | Poisoned =>
    simp [layoutModel] at hraw
    exact ⟨hraw.symm, rfl⟩

/-- `commit_layout` from a guard: a registered `index` gives `Valid index`, the `rustMany` step
`guardCommit` from the guard whose target is `index`; an unregistered one gives
`InvalidActiveLayout`, and the array stays poisoned, the step `invalidCommit` from every guard. -/
theorem rustMany_commit_final (index count : Std.Usize) (hk : count.val = k)
    (snapshot b : Buffer R α) :
    ∃ r, commit_layout index count = ok r ∧
      match r with
      | .Ok next => ∃ h : index.val < k, layoutModel k next = some (.valid ⟨index.val, h⟩) ∧
          RustManyStep R (.call (.write .commitInPlaceWrite ⟨index.val, h⟩
              (takeActive R ⟨index.val, h⟩ b), .ok))
            ⟨.poisoned, some (⟨index.val, h⟩, snapshot), b⟩ ⟨.valid ⟨index.val, h⟩, none, b⟩ ∧
          (rustMany R).next ⟨.poisoned, some (⟨index.val, h⟩, snapshot), b⟩
            ⟨.valid ⟨index.val, h⟩, none, b⟩
      | .Err e => k ≤ index.val ∧ e = .InvalidActiveLayout index count ∧
          layoutModel k .Poisoned = some .poisoned ∧
          ∀ i, RustManyStep R (.call (.abortOrUnwindInPlaceWrite, .errorOrUnwind))
              ⟨.poisoned, some (i, snapshot), b⟩ ⟨.poisoned, none, b⟩ ∧
            (rustMany R).next ⟨.poisoned, some (i, snapshot), b⟩ ⟨.poisoned, none, b⟩ := by
  refine ⟨_, commit_layout_eq index count, ?_⟩
  by_cases h : index.val < k
  · rw [ite_eq_left (by omega)]
    have step := RustManyStep.guardCommit (R := R) (snapshot := snapshot) (b := b) _ h rfl
    exact ⟨h, by simp [layoutModel, h], step, _, step⟩
  · rw [ite_eq_right (by omega)]
    have hle : k ≤ index.val := Nat.le_of_not_lt h
    exact ⟨hle, rfl, rfl, fun i => ⟨.invalidCommit _ hle, _, .invalidCommit _ hle⟩⟩

/-- `ManyPencilArray::overwrite_with` from any modelled state `raw`. Without a registered target
(`find_layout` is `None`) the state is kept, the `rustMany` step `findLayoutFail`. With target
`t` (`find_layout`'s position, `t < k`) and a writer that changes only the target prefix
(`Tail`), `LayoutWriteGuard::new` stores `Poisoned`: a writer error or unwind ends there, the step
`writerFailure`; after a writer `Ok`, `commit_layout t` gives `Valid t`, the step `overwrite`. -/
theorem rustMany_overwrite_final (count : Std.Usize) (hk : count.val = k)
    (raw : RustLayoutState k) (b b' : Buffer R α) :
    (rustMany R).next ⟨raw, none, b⟩ ⟨raw, none, b⟩ ∧
    ∀ (target : Std.Usize) (h : target.val < k), Tail R ⟨target.val, h⟩ b b' →
      (layoutModel k .Poisoned = some .poisoned ∧
        (rustMany R).next ⟨raw, none, b⟩ ⟨.poisoned, none, b'⟩) ∧
      ∃ next, commit_layout target count = ok (.Ok next) ∧
        layoutModel k next = some (.valid ⟨target.val, h⟩) ∧
        (rustMany R).next ⟨raw, none, b⟩ ⟨.valid ⟨target.val, h⟩, none, b'⟩ := by
  refine ⟨⟨_, .findLayoutFail⟩, fun target h tail => ⟨⟨rfl, _, .writerFailure tail⟩, ?_⟩⟩
  refine ⟨.Valid target, by rw [commit_layout_eq]; simp [hk, h], by simp [layoutModel, h],
    _, .overwrite rfl tail⟩

open PencilSpec.Algorithm.Array.TransposeExecution in
/-- `TransposePlanCore::timed_finish_in_place` commits `prepared.destination_index`, which
`prepare_in_place` took from `find_layout` (so below the layout count) and which is the plan's
destination layout: `commit_layout` returns `Valid` of it, whose `active` view is
`Setting.commit`'s on the in-place path. -/
theorem settingCommit_final {N M k : ℕ} {β : Type} (T : Setting N M k) (r : Fin k)
    (d : Buffers β) (index count : Std.Usize) (inPlace : T.inPlace = true)
    (destination : index.val = (T.locals r).planDestination) (registered : index.val < count.val) :
    ∃ next, commit_layout index count = ok (.Ok next) ∧
      layoutActive next = (T.commit r d).active := by
  refine ⟨.Valid index, by rw [commit_layout_eq]; simp [registered], ?_⟩
  simp [layoutActive, Setting.commit, inPlace, destination]

end PencilSpec.Impl.Array.ManyStateRefinement
