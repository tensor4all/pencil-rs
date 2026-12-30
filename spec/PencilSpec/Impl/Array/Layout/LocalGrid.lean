import Aeneas
import PencilSpec.Algorithm.Array.LocalAccess
import PencilSpec.Impl.LayoutKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Array.Layout.IndexWalk
import PencilSpec.Impl.Array.Layout.GatherAndGrid

/-!
# The local grid of a view: `LocalGrid::from_pencil` and `LocalGridIter`

- `grid_spec`: `first_length_mismatch` decides `LocalAccess.grid`'s `some`/`none` (with the first
  bad axis that the error reports); on `some`, the `i`-th iterator state (`stateAt i`: its indices
  and `local_len - i` items left) yields `grid`'s entry `i` and, through `grid_step` and
  `advance_memory_indices`, the state `i + 1`; at `i = local_len` `grid_step` stops. Support for
  `ViewAccess.grid_final` (the `LocalAccess.grid` row): the theorem takes the pencil's local box
  as given (`Construction.PencilNew.pencilNew_final` produces it), and the iteration kernels run in
  `LocalGridIter::next`, outside the `local_grid` entry.
-/
namespace PencilSpec.Impl.Array.Layout.LocalGrid

open Aeneas Aeneas.Std Result
open PencilSpec.Impl.LayoutKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.Array.Layout.IndexWalk (iterStep_final)
open PencilSpec.Algorithm.Array.ArrayOps.GridAndGuards
open PencilSpec.Algorithm.Array.TransposeDistributed (Pencil)
open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal (Layout finColOff finColOff_eq_finColMajor)

private lemma stateAt_remaining {N : ℕ} {α : Type} (L : Layout N) (v : Fin N → ℕ → α) (i : ℕ)
    (hi : i ≤ L.localLen) : (stateAt L v i).remaining = L.localLen - i := by
  induction i with
  | zero => rfl
  | succ i ih =>
    have h := ih (by omega)
    simp only [stateAt, iterStep, h, show L.localLen - i ≠ 0 by omega, ↓reduceIte]
    omega

private lemma stateAt_succ_of {N : ℕ} {α : Type} (L : Layout N) (v : Fin N → ℕ → α) (i : ℕ)
    {e : Fin N → α} {next : LocalGridIterState N} (h : iterStep L v (stateAt L v i) = some (e, next)) :
    stateAt L v (i + 1) = next := by
  simp only [stateAt, h]

/-- `PencilArrayView::local_grid` with the iteration of the returned grid. `LocalGrid::from_pencil`
passes the global shape and the coordinate lengths to `first_length_mismatch`: `Some axis` is
`grid = none` with the first bad axis, `None` is `grid = some entries`. Only then does
`from_pencil` read the memory extents (`shape`); `LocalGrid::iter` starts at state `0` (indices
zero, `local_len` items left). From state `i`, `next` reads entry `i` at the indices it holds
(`logical_to_memory = perm.symm`, the local range starts at `lo`), and `grid_step` with
`advance_memory_indices` gives state `i + 1`, or stops at `i = local_len`. -/
theorem grid_spec {N M : ℕ} {β : Type} (P : Pencil N M) (c : Fin M → ℕ) (axes : Fin N → List β)
    (expected actual : Slice Std.Usize) (hexpLen : expected.length = N)
    (hactLen : actual.length = N) (hexp : ∀ a : Fin N, (expected.val[a.val]!).val = P.globalShape a)
    (hact : ∀ a : Fin N, (actual.val[a.val]!).val = (axes a).length) :
    ∃ o, first_length_mismatch expected actual = ok (.Ok o) ∧
      match o with
      | some axis => PencilSpec.Algorithm.Array.LocalAccess.grid P c axes = none ∧
          ∃ a : Fin N, axis.val = a.val ∧ (axes a).length ≠ P.globalShape a ∧
            ∀ b : Fin N, b < a → (axes b).length = P.globalShape b
      | none => ∃ entries, PencilSpec.Algorithm.Array.LocalAccess.grid P c axes = some entries ∧
          ∀ shape : Slice Std.Usize, shape.length = N →
          (∀ p : Fin N, (vals shape).getD p 0 = (P.layout c).memExt p) →
          ∀ (i : ℕ) (idx : Slice Std.Usize) (remaining : Std.Usize), i ≤ (P.layout c).localLen →
            idx.length = N →
            (∀ p : Fin N, (vals idx).getD p 0 =
              (stateAt (P.layout c) (fun a j => (axes a)[j]?) i).memIdx p) →
            remaining.val = (P.layout c).localLen - i →
            ∃ step, grid_step remaining = ok step ∧
              match step with
              | none => i = (P.layout c).localLen
              | some (left, advance) => ∃ h : i < (P.layout c).localLen,
                  entries ⟨i, h⟩ = (fun a => (axes a)[(P.layout c).lo a +
                    (vals idx).getD ((P.layout c).perm.symm a) 0]?) ∧
                  left.val = (P.layout c).localLen - (i + 1) ∧
                  (advance = false → ∀ p : Fin N,
                    (stateAt (P.layout c) (fun a j => (axes a)[j]?) (i + 1)).memIdx p =
                      (vals idx).getD p 0) ∧
                  (advance = true → ∃ idx', advance_memory_indices shape idx = ok (.Ok false, idx') ∧
                    ∀ p : Fin N, (vals idx').getD p 0 =
                      (stateAt (P.layout c) (fun a j => (axes a)[j]?) (i + 1)).memIdx p) := by
  obtain ⟨o, ho, hspec⟩ := PencilSpec.Impl.Array.Layout.GatherAndGrid.validateAxisLengths_final
    P.globalShape axes expected actual hexpLen hactLen hexp hact
  refine ⟨o, ho, ?_⟩
  match o, hspec with
  | some _, ⟨hbad, rest⟩ =>
    exact ⟨by simp [PencilSpec.Algorithm.Array.LocalAccess.grid, hbad], rest⟩
  | none, hok =>
    refine ⟨_, by simp [PencilSpec.Algorithm.Array.LocalAccess.grid, hok]; rfl, ?_⟩
    intro shape hshape hext i idx remaining hi hidxLen hidx hrem
    subst hshape
    set L := P.layout c
    set v : Fin shape.length → ℕ → Option β := fun a j => (axes a)[j]?
    obtain ⟨step, hstep, hstepSpec⟩ := iterStep_final shape idx remaining L v (stateAt L v i)
      (by rw [hrem, stateAt_remaining L v i hi]) (funext fun p => (hext p).symm)
      (funext fun p => (hidx p).symm) hidxLen.symm (by
        intro h0
        have hlt : i < L.localLen := by omega
        obtain ⟨_, hb, hoff, -⟩ := iterStep_spec L v i hlt
        refine ⟨fun a ha => ?_, ?_⟩
        · have := hb ⟨a, ha⟩
          rw [hidx ⟨a, ha⟩, hext ⟨a, ha⟩]; exact this
        · have hfun : (fun a : Fin shape.length => (vals idx).getD a 0) = (stateAt L v i).memIdx :=
            funext fun p => hidx p
          have hfun' : (fun a : Fin shape.length => (vals shape).getD a 0) = L.memExt :=
            funext fun p => hext p
          rw [hfun, hfun', finColOff_eq_finColMajor, hoff, hrem, ← L.localLen_eq_memProd]
          omega)
    refine ⟨step, hstep, ?_⟩
    match step, hstepSpec with
    | none, hnone =>
      by_contra hne
      have hlt : i < L.localLen := by omega
      obtain ⟨-, -, -, ⟨next, hsome⟩, -⟩ := iterStep_spec L v i hlt
      rw [hnone] at hsome; exact absurd hsome (by simp)
    | some (left, false), ⟨hl0, hmap⟩ =>
      have hlt : i < L.localLen := by
        by_contra h; simp [iterStep, stateAt_remaining L v i hi, show L.localLen - i = 0 by omega] at hmap
      obtain ⟨-, -, -, ⟨next, hsome⟩, -⟩ := iterStep_spec L v i hlt
      have hsucc := stateAt_succ_of L v i hsome
      rw [hsome] at hmap
      simp only [Option.map_some, Option.some.injEq] at hmap
      have hrem' := stateAt_remaining L v (i + 1) (by omega)
      rw [hsucc, hmap] at hrem'
      refine ⟨hlt, ?_, (by simpa using hrem'), fun _ p => ?_, fun h => absurd h (by simp)⟩
      · funext a
        simp only [v, hidx]
      · rw [hsucc, hmap]; exact (hidx p).symm
    | some (left, true), ⟨idx', hami, _, hmap, _⟩ =>
      have hlt : i < L.localLen := by
        by_contra h; simp [iterStep, stateAt_remaining L v i hi, show L.localLen - i = 0 by omega] at hmap
      obtain ⟨-, -, -, ⟨next, hsome⟩, -⟩ := iterStep_spec L v i hlt
      have hsucc := stateAt_succ_of L v i hsome
      rw [hsome] at hmap
      simp only [Option.map_some, Option.some.injEq] at hmap
      have hrem' := stateAt_remaining L v (i + 1) (by omega)
      rw [hsucc, hmap] at hrem'
      refine ⟨hlt, ?_, (by simpa using hrem'), fun h => absurd h (by simp), fun _ => ⟨idx', hami, fun p => ?_⟩⟩
      · funext a
        simp only [v, hidx]
      · rw [hsucc, hmap]

end PencilSpec.Impl.Array.Layout.LocalGrid
