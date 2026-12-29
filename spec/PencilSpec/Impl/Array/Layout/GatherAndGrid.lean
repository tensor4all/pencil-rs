import Aeneas
import PencilSpec.Algorithm.Array.Collectives
import PencilSpec.Algorithm.Array.ArrayOps.GridAndGuards
import PencilSpec.Impl.LayoutKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Array.Layout.Arithmetic

/-!
# Gather metadata and local-grid kernels of `layout_kernel.rs`

- `advance_final`: `advance_last_axis_first`, the odometer of `build_gather_metadata`'s walk
  (`collectives.rs::advance_coordinates`), returns `Collectives.Gather.advance` (last axis
  fastest, every full axis wraps to zero) on every input, and `true` exactly when some axis did
  not wrap. No bound on the coordinates is needed.
- `blockCount_final`: `block_count` on one rank's local extents returns the box size and
  `Collectives.Gather.blockCount`, or `SizeOverflow` when either exceeds `usize::MAX`.
- `validateAxisLengths_final`: `first_length_mismatch` (`LocalGrid::from_pencil`) returns `None`
  exactly when `GridAndGuards.validateAxisLengths` holds, and otherwise the first axis whose
  coordinate slice has the wrong length.
-/

namespace PencilSpec.Impl.Array.Layout.GatherAndGrid

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Algorithm.Array.TransposeDistributed
open PencilSpec.Impl.LayoutKernel
open PencilSpec.Impl.RefinementCommon

private lemma vals_eq_ofFn (s : Slice Std.Usize) {N : ℕ} (f : Fin N → ℕ) (hlen : s.length = N)
    (h : ∀ a : Fin N, (s.val[a.val]!).val = f a) : vals s = List.ofFn f := by
  apply List.ext_getElem (by simp [hlen])
  intro i hi _
  rw [vals_getElem, List.getElem_ofFn, ← h, getElem_eq_getElem!]

open PencilSpec.Algorithm.Array.RegionWalk.Core in
/-- The counter after one zero-stride `advanceOuter` step, axis by axis: an axis after the first
one that can step is unchanged, that axis steps, and every axis before it wraps to zero. -/
private lemma advanceOuter_counter (n : ℕ) (ext cur : Fin n → ℕ) (o : ℕ) (i : Fin n) :
    (advanceOuter n ext (fun _ => 0) ⟨cur, o⟩).counter i =
      if ∃ j < i, cur j + 1 < ext j then cur i
      else if cur i + 1 < ext i then cur i + 1 else 0 := by
  induction n generalizing o with
  | zero => exact i.elim0
  | succ n ih =>
    by_cases h0 : cur 0 + 1 < ext 0
    · rw [advanceOuter, ite_taken h0]
      refine Fin.cases (by simp [h0]) (fun k => ?_) i
      simp only [Fin.cons_succ]
      rw [ite_taken ⟨0, Fin.succ_pos k, h0⟩]
    · rw [advanceOuter, ite_not_taken h0]
      refine Fin.cases (by simp [h0]) (fun k => ?_) i
      simp only [Fin.cons_succ, ih, Fin.exists_fin_succ, Fin.succ_lt_succ_iff, h0, and_false,
        false_or]

private lemma exists_lt_rev {n : ℕ} (a : Fin n) (P : Fin n → Prop) :
    (∃ j < a.rev, P j.rev) ↔ ∃ b, a < b ∧ P b :=
  ⟨fun ⟨j, hj, hp⟩ => ⟨j.rev, Fin.lt_rev_iff.1 hj, hp⟩,
    fun ⟨b, hb, hp⟩ => ⟨b.rev, Fin.rev_lt_rev.2 hb, by rwa [Fin.rev_rev]⟩⟩

/-- The loop state `(cs, axis)` of `advance_last_axis_first`: every axis from `axis` on could not
step and holds zero, and the axes before `axis` are untouched. -/
private def alfInv (grid : Slice Std.Usize) (C G : Fin grid.length → ℕ)
    (st : Slice Std.Usize × Std.Usize) : Prop :=
  st.1.length = grid.length ∧ st.2.val ≤ grid.length ∧
    (∀ a : Fin grid.length, st.2.val ≤ a.val → ¬ C a + 1 < G a) ∧
    ∀ a : Fin grid.length, (st.1.val[a.val]!).val = if a.val < st.2.val then C a else 0

/-- `advance_last_axis_first_loop` from `(coordinates, len)`: the flag says whether some axis can
step, and every axis follows the rule of `advanceOuter_counter` read from the last axis. -/
private lemma alf_loop_spec (coordinates grid : Slice Std.Usize)
    (hlen : coordinates.length = grid.length) (C G : Fin grid.length → ℕ)
    (hC : ∀ a, (coordinates.val[a.val]!).val = C a) (hG : ∀ a, (grid.val[a.val]!).val = G a) :
    advance_last_axis_first_loop coordinates grid (Slice.len coordinates) ⦃ r =>
      r.2.length = grid.length ∧ r.1 = decide (∃ a, C a + 1 < G a) ∧
      ∀ a, (r.2.val[a.val]!).val =
        if ∃ b, a < b ∧ C b + 1 < G b then C a else if C a + 1 < G a then C a + 1 else 0 ⦄ := by
  wp_loop advance_last_axis_first_loop
    measure (fun st : Slice Std.Usize × Std.Usize => st.2.val)
    inv (alfInv grid C G)
  · rintro ⟨cs, axis⟩ ⟨hcs, hax, hwrap, hval⟩
    dsimp only at hcs hax hwrap hval ⊢
    unfold advance_last_axis_first_loop.body
    by_cases hpos : axis > 0#usize
    · have hpos' : 0 < axis.val := by simpa using hpos
      simp only [hpos, ↓reduceIte]
      wp_bind (Usize.sub_spec (x := axis) (y := 1#usize) (by simp; omega)) => a1 ha1
      have ha1' : a1.val = axis.val - 1 := by simpa using ha1.1
      have hlt : a1.val < grid.length := by omega
      have hlt' : a1.val < cs.length := by omega
      obtain ⟨k, hkv⟩ : ∃ k : Fin grid.length, k.val = a1.val := ⟨⟨a1.val, hlt⟩, rfl⟩
      have hgk : (grid.val[a1.val]'hlt).val = G k := by rw [getElem_eq_getElem!, ← hG k, hkv]
      have hck : (cs.val[a1.val]'hlt').val = C k := by
        rw [getElem_eq_getElem!, ← hkv, hval k, ite_taken (by omega)]
      have hset (x : Std.Usize) (a : Fin grid.length) : ((cs.set a1 x).val[a.val]!).val =
          if a1.val = a.val then x.val else (cs.val[a.val]!).val := by
        rw [Slice.set_val_eq, getElem!_set_eq _ _ _ _ hlt']; split_ifs <;> rfl
      have hinv (hk : ¬ C k + 1 < G k) : alfInv grid C G (cs.set a1 0#usize, a1) := by
        dsimp only [alfInv]
        refine ⟨by simp [hcs], hlt.le, fun a ha => ?_, fun a => ?_⟩
        · rcases Nat.eq_or_lt_of_le ha with h | h
          · rwa [show a = k from Fin.ext (by omega)]
          · exact hwrap a (by omega)
        · rw [hset, hval a]
          by_cases h : a1.val = a.val
          · rw [ite_taken h, ite_not_taken (by omega)]; rfl
          · rw [ite_not_taken h]; split_ifs <;> first | rfl | omega
      wp_idx grid a1 as gi rfl
      by_cases hk : C k + 1 < G k
      · have hg : grid.val[a1.val] > 1#usize := by simp; omega
        simp only [hg, ↓reduceIte]
        wp_idx cs a1 as ci rfl
        wp_bind (Usize.sub_spec (x := grid.val[a1.val]) (y := 1#usize) (by simp; omega)) => g1 hg1
        have hg1' : g1.val = G k - 1 := by simp at hg1; omega
        have hc : cs.val[a1.val] < g1 := by simp; omega
        simp only [hc, ↓reduceIte]
        have := usize_val_le_max (grid.val[a1.val])
        wp_bind (Usize.add_spec (x := cs.val[a1.val]) (y := 1#usize) (by simp; omega)) => c1 hc1
        wp_upd cs a1 c1 as cs' rfl
        wp_ok
        refine ⟨by simp [hcs], (decide_eq_true ⟨k, hk⟩).symm, fun a => ?_⟩
        rw [hset]
        rcases lt_trichotomy a.val a1.val with h | h | h
        · rw [ite_not_taken (by omega), hval a, ite_taken (by omega),
            ite_taken ⟨k, Fin.lt_def.2 (by omega), hk⟩]
        · rw [show a = k from Fin.ext (by omega), ite_taken hkv.symm,
            ite_not_taken fun ⟨b, hb, hb'⟩ => hwrap b (by have := Fin.lt_def.1 hb; omega) hb',
            ite_taken hk]
          simp at hc1; omega
        · rw [ite_not_taken (by omega), hval a, ite_not_taken (by omega),
            ite_not_taken fun ⟨b, hb, hb'⟩ => hwrap b (by have := Fin.lt_def.1 hb; omega) hb',
            ite_not_taken (hwrap a (by omega))]
      · by_cases hg : grid.val[a1.val] > 1#usize
        · simp only [hg, ↓reduceIte]
          wp_idx cs a1 as ci rfl
          wp_bind (Usize.sub_spec (x := grid.val[a1.val]) (y := 1#usize) (by simp at hg; omega))
            => g1 hg1
          have hc : ¬ cs.val[a1.val] < g1 := by simp at hg1 ⊢; omega
          simp only [hc, ↓reduceIte]
          wp_upd cs a1 0#usize as cs' rfl
          wp_ok ⟨hinv hk, by omega⟩
        · simp only [hg, ↓reduceIte]
          wp_upd cs a1 0#usize as cs' rfl
          wp_ok ⟨hinv hk, by omega⟩
    · have h0 : axis.val = 0 := by simp at hpos; omega
      simp only [hpos, ↓reduceIte]
      have hnone (a : Fin grid.length) : ¬ C a + 1 < G a := hwrap a (by omega)
      wp_ok
      refine ⟨hcs, (decide_eq_false fun ⟨a, ha⟩ => hnone a ha).symm, fun a => ?_⟩
      rw [hval a, ite_not_taken (by omega), ite_not_taken fun ⟨b, _, hb⟩ => hnone b hb,
        ite_not_taken (hnone a)]
  · have hn : (Slice.len coordinates).val = grid.length := by rw [← hlen]; simp
    dsimp only [alfInv]
    refine ⟨hlen, hn.le, fun a h => absurd a.isLt (by omega), fun a => ?_⟩
    rw [ite_taken (by omega), hC]

open PencilSpec.Algorithm.Array.Collectives.Gather in
/-- `advance_last_axis_first` on every input: `LengthMismatch` (coordinates unchanged) for slices
of different lengths, else `Ok b` with the coordinates stepped by `advance` and
`b = ∃ a, c a + 1 < g a`. -/
theorem advance_final (coordinates grid : Slice Std.Usize) :
    ∃ res coordinates', advance_last_axis_first coordinates grid = ok (res, coordinates') ∧
      if coordinates.length ≠ grid.length then
        res = .Err .LengthMismatch ∧ coordinates' = coordinates
      else
        res = .Ok (decide (∃ a : Fin grid.length,
          (coordinates.val[a.val]!).val + 1 < (grid.val[a.val]!).val)) ∧
        vals coordinates' = List.ofFn (advance (fun a : Fin grid.length => (grid.val[a.val]!).val)
          (fun a => (coordinates.val[a.val]!).val)) := by
  by_cases h : coordinates.length = grid.length
  · obtain ⟨⟨b, cs'⟩, hloop, hl, hb, hv⟩ := wp_spec_to_exists
      (alf_loop_spec coordinates grid h _ _ (fun _ => rfl) (fun _ => rfl))
    refine ⟨.Ok b, cs', by simp [advance_last_axis_first, slice_len_eq_false h, hloop], ?_⟩
    rw [ite_not_taken (not_not.2 h)]
    refine ⟨congrArg _ hb, vals_eq_ofFn cs' _ hl fun a => ?_⟩
    rw [hv a, advance, lastFirst, advanceOuter_counter]
    simp only [lastFirst, Fin.rev_rev]
    exact if_congr (exists_lt_rev a _).symm rfl rfl
  · refine ⟨.Err .LengthMismatch, coordinates,
      by simp [advance_last_axis_first, slice_len_ne_true h], ?_⟩
    rw [ite_taken h]
    exact ⟨rfl, rfl⟩

open PencilSpec.Algorithm.Array.Collectives.Gather in
/-- `block_count` on the local extents of `p.box c` (from `Pencil::ranges_at`) and the extra
element count: `SizeOverflow` when the box size or `blockCount` exceeds `usize::MAX`, else both
values. -/
theorem blockCount_final {N M : ℕ} (p : Pencil N M) (c : Fin M → ℕ) (extra : ℕ)
    (localShape : Slice Std.Usize) (extraCount : Std.Usize)
    (hlen : localShape.length = N)
    (hshape : ∀ a : Fin N, (localShape.val[a.val]!).val = (p.box c).ext a)
    (hextra : extraCount.val = extra) :
    ∃ res, block_count localShape extraCount = ok res ∧
      if Usize.max < (p.box c).size ∨ Usize.max < blockCount p extra c then
        res = .Err .SizeOverflow
      else ∃ spatial count : Std.Usize, res = .Ok (spatial, count) ∧
        spatial.val = (p.box c).size ∧ count.val = blockCount p extra c := by
  have hprod : (vals localShape).prod = (p.box c).size := by
    rw [vals_eq_ofFn localShape _ hlen hshape, List.prod_ofFn]; rfl
  obtain ⟨r, hr, hspec⟩ := Arithmetic.checked_product_refines_spec localShape
  apply wp_spec_to_exists
  unfold block_count
  rw [hr, bind_ok]
  cases r with
  | Ok v =>
    obtain ⟨hle, hv⟩ := hspec
    wp_try_ok v
    wp_checked_mul hn | z hz
    · wp_ok; simp_all [blockCount]
    · have := usize_val_le_max z
      wp_ok; simp_all [blockCount]
  | Err e =>
    obtain ⟨hgt, rfl⟩ := hspec
    wp_try_err_mono (Std.Usize × Std.Usize) LayoutKernelError LayoutKernelError.SizeOverflow
    simp_all

private lemma flm_loop_spec (expected actual : Slice Std.Usize)
    (hlen : expected.length = actual.length) :
    first_length_mismatch_loop expected actual 0#usize ⦃ o =>
      match o with
      | none => ∀ b < expected.length, (expected.val[b]!).val = (actual.val[b]!).val
      | some axis => axis.val < expected.length ∧
          (expected.val[axis.val]!).val ≠ (actual.val[axis.val]!).val ∧
          ∀ b < axis.val, (expected.val[b]!).val = (actual.val[b]!).val ⦄ := by
  wp_slice_loop first_length_mismatch_loop body first_length_mismatch_loop.body
    measure (fun j : Std.Usize => expected.length - j.val)
    inv (fun j : Std.Usize => j.val ≤ expected.length ∧
      ∀ b < j.val, (expected.val[b]!).val = (actual.val[b]!).val)
    as j ⟨hj, hpre⟩ if hlt' | hge
  · wp_idx expected j as x rfl
    wp_idx actual j as y rfl
    rw [getElem_eq_getElem!, getElem_eq_getElem!]
    by_cases he : (expected.val[j.val]!).val = (actual.val[j.val]!).val
    · simp only [usize_bne_false he, Bool.false_eq_true, ↓reduceIte]
      wp_add_one_slice expected j hlt' as j1 hj1
      wp_ok
      refine ⟨⟨by omega, fun b hb => ?_⟩, by omega⟩
      rcases Nat.lt_or_ge b j.val with h | h
      · exact hpre b h
      · rwa [show b = j.val by omega]
    · simp only [usize_bne_true he, ↓reduceIte]
      wp_ok ⟨hlt', he, hpre⟩
  · wp_ok fun b hb => hpre b (by omega)

open PencilSpec.Algorithm.Array.ArrayOps.GridAndGuards in
/-- `first_length_mismatch` on the global shape and the coordinate slice lengths (both `N` long in
`LocalGrid::from_pencil`): `None` exactly when `validateAxisLengths` holds, else `Some` of the first
axis whose slice length differs from the global extent. -/
theorem validateAxisLengths_final {α : Type} {N : ℕ} (shape : Fin N → ℕ)
    (axes : Fin N → List α) (expected actual : Slice Std.Usize)
    (hexpLen : expected.length = N) (hactLen : actual.length = N)
    (hexp : ∀ a : Fin N, (expected.val[a.val]!).val = shape a)
    (hact : ∀ a : Fin N, (actual.val[a.val]!).val = (axes a).length) :
    ∃ o, first_length_mismatch expected actual = ok (.Ok o) ∧
      match o with
      | none => validateAxisLengths shape axes = true
      | some axis => validateAxisLengths shape axes = false ∧
          ∃ a : Fin N, axis.val = a.val ∧ (axes a).length ≠ shape a ∧
            ∀ b : Fin N, b < a → (axes b).length = shape b := by
  have hlen : expected.length = actual.length := by rw [hexpLen, hactLen]
  have heq (b : Fin N) : (expected.val[b.val]!).val = (actual.val[b.val]!).val ↔
      (axes b).length = shape b := by rw [hexp, hact, eq_comm]
  obtain ⟨o, hloop, ho⟩ := wp_spec_to_exists (flm_loop_spec expected actual hlen)
  refine ⟨o, by simp [first_length_mismatch, slice_len_eq_false hlen, hloop], ?_⟩
  cases o with
  | none =>
    simp only [validateAxisLengths, decide_eq_true_eq]
    exact fun a => (heq a).1 (ho a (hexpLen ▸ a.isLt))
  | some axis =>
    obtain ⟨hax, hne, hpre⟩ := ho
    let a : Fin N := ⟨axis.val, hexpLen ▸ hax⟩
    have hbad : (axes a).length ≠ shape a := fun h => hne ((heq a).2 h)
    refine ⟨by simpa [validateAxisLengths] using ⟨a, hbad⟩, a, rfl, hbad, fun b hb => ?_⟩
    exact (heq b).1 (hpre b.val hb)

end PencilSpec.Impl.Array.Layout.GatherAndGrid
