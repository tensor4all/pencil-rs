import Aeneas
import PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
import PencilSpec.Algorithm.Array.TransposeDistributed
import PencilSpec.Algorithm.Array.RegionWalk.Core
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.TransposeKernel
import PencilSpec.Impl.Array.Transpose.Shared

/-! Refinement of `build_region_walk` and `advance_region_outer` to `regionWalk` and `advanceOuter`,
including length-1 outer axes with any stride. Overflow errors after `build_region_walk` starts
writing its outputs are unreachable under the layout hypotheses; their partial output contents are
not described. -/
namespace PencilSpec.Impl.Array.Transpose.RegionWalk

open Aeneas Aeneas.Std Result
open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
  PencilSpec.Algorithm.Array.TransposeDistributed
open PencilSpec.Algorithm.Array.RegionWalk.Core
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.TransposeKernel
open Transpose.Shared

/-! ## The region walk: `build_region_walk` and `advance_region_outer` -/

/-! ### Part C helpers -/

/-! ### `build_region_walk` loops -/

private lemma pc_slice_len0 (a b : Slice Std.Usize) (ha : a.length = 0) (hb : b.length = 0) :
    a = b :=
  Slice.ext a b (by rw [List.eq_nil_of_length_eq_zero ha, List.eq_nil_of_length_eq_zero hb])

/-- `region_nonempty_inside`: `Ok` iff every axis lies in the local box and is nonempty. -/
private lemma pc_rni_spec (local_ranges region : Slice AxisRange)
    (hl : local_ranges.length = region.length) :
    region_nonempty_inside local_ranges region ⦃ r =>
      (r = .Ok () ∧ ∀ a < region.length, (starts local_ranges)[a]! ≤ (starts region)[a]! ∧
        (starts region)[a]! < (ends region)[a]! ∧ (ends region)[a]! ≤ (ends local_ranges)[a]!) ∨
      (r = .Err .PreparationFailed ∧ ∃ a < region.length, ¬((starts local_ranges)[a]! ≤
        (starts region)[a]! ∧ (starts region)[a]! < (ends region)[a]! ∧
        (ends region)[a]! ≤ (ends local_ranges)[a]!)) ⦄ := by
  wp_slice_loop region_nonempty_inside region_nonempty_inside_loop
    body region_nonempty_inside_loop.body
    measure (fun a : Std.Usize => region.length - a.val)
    inv (fun a : Std.Usize => ∀ b < a.val, (starts local_ranges)[b]! ≤ (starts region)[b]! ∧
        (starts region)[b]! < (ends region)[b]! ∧ (ends region)[b]! ≤ (ends local_ranges)[b]!)
    as a ha if hlt | hlt
  · have hll : a.val < local_ranges.length := by omega
    wp_idx local_ranges a as lo rfl
    wp_idx region a as rq rfl
    have hLS := starts_get local_ranges a.val hll
    have hLE := ends_get local_ranges a.val hll
    have hRS := starts_get region a.val hlt
    have hRE := ends_get region a.val hlt
    split
    · rename_i h1
      have h1' : (region.val[a.val]).start.val < (local_ranges.val[a.val]).start.val := by
        simpa using h1
      exact (WP.spec_ok _).2 (Or.inr ⟨rfl, a.val, hlt, fun h => by omega⟩)
    · rename_i h1
      have h1' : (local_ranges.val[a.val]).start.val ≤ (region.val[a.val]).start.val := by
        simpa using h1
      split
      · rename_i h2
        have h2' : (region.val[a.val]).«end».val ≤ (region.val[a.val]).start.val := by
          simpa using h2
        exact (WP.spec_ok _).2 (Or.inr ⟨rfl, a.val, hlt, fun h => by omega⟩)
      · rename_i h2
        have h2' : (region.val[a.val]).start.val < (region.val[a.val]).«end».val := by
          simpa using h2
        split
        · rename_i h3
          have h3' : (local_ranges.val[a.val]).«end».val < (region.val[a.val]).«end».val := by
            simpa using h3
          exact (WP.spec_ok _).2 (Or.inr ⟨rfl, a.val, hlt, fun h => by omega⟩)
        · rename_i h3
          have h3' : (region.val[a.val]).«end».val ≤ (local_ranges.val[a.val]).«end».val := by
            simpa using h3
          have := slice_len_le_max region
          wp_bind (Usize.add_spec (x := a) (y := 1#usize) (by simp; omega)) => a1 ha1
          wp_ok
          have ha1' : a1.val = a.val + 1 := by simpa using ha1
          refine ⟨fun b hb => ?_, by omega⟩
          rcases Nat.lt_or_ge b a.val with hb' | hb'
          · exact ha b hb'
          · obtain rfl : b = a.val := by omega
            omega
  · exact (WP.spec_ok _).2 (Or.inl ⟨rfl, fun b hb => ha b (by omega)⟩)

/-- `axes_below`: `Ok` iff every entry is below `bound`. -/
private lemma pc_ab_spec (axes : Slice Std.Usize) (bound : Std.Usize) :
    axes_below axes bound ⦃ r =>
      (r = .Ok () ∧ ∀ i < axes.length, (vals axes)[i]! < bound.val) ∨
      ((∃ e, r = .Err e) ∧ ∃ i < axes.length, bound.val ≤ (vals axes)[i]!) ⦄ := by
  refine WP.spec_mono (pa_axes_below_spec axes bound) ?_
  rintro r (⟨rfl, hnone⟩ | ⟨k, a, _, hsome, rfl⟩)
  · rw [firstAxisNotBelow, List.find?_range_eq_none] at hnone
    exact Or.inl ⟨rfl, fun i hi => by simpa using hnone i (by simpa using hi)⟩
  · rw [firstAxisNotBelow, List.find?_range_eq_some] at hsome
    exact Or.inr ⟨⟨_, rfl⟩, k, by simpa using hsome.2.1, by simpa using hsome.1⟩

private lemma pc_fill_spec (out : Slice Std.Usize) (value : Std.Usize) :
    fill out value ⦃ o => o.length = out.length ∧ ∀ i < out.length, (vals o)[i]! = value.val ⦄ := by
  refine WP.spec_mono (pa_fill_spec out value) (fun o ⟨hl, hv⟩ => ⟨hl, fun i hi => ?_⟩)
  rw [hv, getElem!_pos _ _ (by simp [hi]), List.getElem_replicate]

private lemma pc_wws_total (shape perm s : Slice Std.Usize) (h : perm.length = shape.length)
    (hab : ∀ i < perm.length, (vals perm)[i]! < s.length) :
    write_walk_strides shape perm s ⦃ r s' => s'.length = s.length ∧
      (r = .Ok () ∨ r = .Err .PreparationFailed) ⦄ := by
  wp_slice_loop write_walk_strides write_walk_strides_loop body write_walk_strides_loop.body
    measure (fun st : Slice Std.Usize × Std.Usize × Std.Usize => perm.length - st.2.2.val)
    inv (fun st => st.1.length = s.length)
    as ⟨o, run, pos⟩ hol if hlt | hlt
  · wp_idx perm pos as ax rfl
    have haxl : (perm.val[pos.val]).val < o.length := by
      rw [hol, ← vals_get perm pos.val hlt]; exact hab pos.val hlt
    wp_idx_mut o _ as ⟨_, back⟩ ⟨-, rfl⟩
    have ho1 : (o.set perm.val[pos.val] run).length = s.length := by simpa using hol
    wp_step_i perm pos as p1 hp1
    dsimp only
    split
    · have hps : pos.val < shape.length := by omega
      wp_idx shape pos as d rfl
      wp_checked_mul hov | v hv
      · wp_ok ⟨ho1, Or.inr rfl⟩
      · wp_ok ⟨ho1, by omega⟩
    · wp_ok ⟨ho1, by omega⟩
  · wp_ok ⟨hol, Or.inl rfl⟩

/-- `write_walk_strides` on a zeroed output and a permutation: the stride of axis `a` is the
product of the memory extents before its memory position. -/
private lemma pc_wws_exact {N : ℕ} (shape perm s : Slice Std.Usize) (P : Equiv.Perm (Fin N))
    (hperm : vals perm = permVals P) (hsh : shape.length = N) (hs : s.length = N)
    (hz : ∀ i < N, (vals s)[i]! = 0)
    (hfit : ∀ p, p + 1 < N → ((vals shape).take (p + 1)).prod ≤ Usize.max) :
    write_walk_strides shape perm s ⦃ r s' => r = .Ok () ∧ s'.length = N ∧
      ∀ a : Fin N, (vals s')[a.val]! = ((vals shape).take (P.symm a).val).prod ⦄ := by
  have hpl : perm.length = N := by rw [← vals_length, hperm]; simp [permVals]
  have hpv : ∀ p : Fin N, (vals perm)[p.val]! = (P p).val := fun p => by
    rw [hperm, permVals, list_ofFn_get! _ _ p.isLt]
  wp_slice_loop' write_walk_strides write_walk_strides_loop body write_walk_strides_loop.body
    measure (fun st : Slice Std.Usize × Std.Usize × Std.Usize => N - st.2.2.val)
    inv (fun st => st.1.length = N ∧ st.2.2.val ≤ N ∧
      (st.2.2.val < N → st.2.1.val = ((vals shape).take st.2.2.val).prod) ∧
      ∀ a : Fin N, (vals st.1)[a.val]! =
        if (P.symm a).val < st.2.2.val then ((vals shape).take (P.symm a).val).prod else 0)
    as ⟨o, run, pos⟩ ⟨hol, hpos, hrun, hent⟩ if hlt' | hge
  · have hlt : pos.val < N := by omega
    wp_idx perm pos as ax rfl
    have hax : (perm.val[pos.val]).val = (P ⟨pos.val, hlt⟩).val := by
      rw [← vals_get perm pos.val hlt']
      exact hpv ⟨pos.val, hlt⟩
    have haxl : (perm.val[pos.val]).val < o.length := by rw [hax, hol]; exact (P _).isLt
    wp_idx_mut o _ as ⟨_, back⟩ ⟨-, rfl⟩
    have hent' : ∀ a : Fin N, (vals (o.set perm.val[pos.val] run))[a.val]! =
        if (P.symm a).val < pos.val + 1 then ((vals shape).take (P.symm a).val).prod
        else 0 := by
      intro a
      rw [vals_set, getElem!_set_eq _ _ _ _ (by rw [vals_length]; exact haxl), hax]
      by_cases ha : a = P ⟨pos.val, hlt⟩
      · subst ha
        simp [hrun hlt]
      · have hne : (P ⟨pos.val, hlt⟩).val ≠ a.val := fun h => ha (Fin.ext h.symm)
        have hne' : (P.symm a).val ≠ pos.val := fun h =>
          ha (by rw [← P.apply_symm_apply a]; exact congrArg P (Fin.ext h))
        rw [ite_eq_right hne, hent a]
        split_ifs <;> first | rfl | omega
    wp_step_i perm pos as p1 hp1'
    dsimp only
    split
    · rename_i hnx
      have hnx' : pos.val + 1 < N := by rw [lt_slice_len_iff] at hnx; omega
      have hps : pos.val < shape.length := by omega
      wp_idx shape pos as d rfl
      have htake : ((vals shape).take (pos.val + 1)).prod =
          run.val * (shape.val[pos.val]).val := by
        rw [List.prod_take_succ _ _ (by rw [vals_length]; exact hps), hrun hlt, vals_getElem]
      wp_checked_mul hov | v hv
      · exact absurd (hfit pos.val hnx') (by omega)
      · wp_ok
        refine ⟨⟨by simpa using hol, by omega, fun _ => ?_, ?_⟩, by omega⟩
        · rw [hp1', htake]
          exact hv
        · rw [hp1']
          exact hent'
    · rename_i hnx
      have hnx' : ¬ pos.val + 1 < N := by rw [lt_slice_len_iff] at hnx; omega
      wp_ok
      refine ⟨⟨by simpa using hol, by omega, fun h => absurd h (by omega), ?_⟩, by omega⟩
      rw [hp1']
      exact hent'
  · refine (WP.spec_ok _).2 ⟨rfl, hol, fun a => ?_⟩
    rw [hent a, ite_eq_left (by have := (P.symm a).isLt; omega)]
  · refine ⟨hs, by simp, fun _ => by simp, fun a => ?_⟩
    rw [hz a.val a.isLt]
    simp

/-! ### `walk_summary` -/

private lemma pc_get_oob (l : List ℕ) (i : ℕ) (h : l.length ≤ i) : l[i]! = 0 := by
  rw [getElem!_neg l i (by omega)]
  rfl

private def pc_ext (region : Slice AxisRange) (b : ℕ) : ℕ :=
  (ends region)[b]! - (starts region)[b]!

private def pc_first (local_ranges region : Slice AxisRange) (b : ℕ) : ℕ :=
  (starts region)[b]! - (starts local_ranges)[b]!

/-- The walk's arithmetic fits: every axis is nonempty and starts inside the box, and the largest
offset and the run count fit `usize`. -/
private def pc_ws_ok (local_ranges region : Slice AxisRange) (stride : Slice Std.Usize) : Prop :=
  (∀ b < region.length, (starts local_ranges)[b]! ≤ (starts region)[b]! ∧
      (starts region)[b]! < (ends region)[b]!) ∧
    (∑ b ∈ Finset.range region.length, pc_first local_ranges region b * (vals stride)[b]!) +
      (∑ b ∈ Finset.range region.length, (pc_ext region b - 1) * (vals stride)[b]!) ≤
      Usize.max ∧
    ∏ b ∈ Finset.range region.length, pc_ext region b ≤ Usize.max

private def pc_ws_post (local_ranges region : Slice AxisRange)
    (stride extent_out : Slice Std.Usize) :
    core.result.Result RegionWalkSummary TransposeKernelError × Slice Std.Usize → Prop
  | (.Ok sm, e') => e'.length = extent_out.length ∧
      sm.start.val =
        ∑ b ∈ Finset.range region.length, pc_first local_ranges region b * (vals stride)[b]! ∧
      sm.max_offset.val = sm.start.val +
        ∑ b ∈ Finset.range region.length, (pc_ext region b - 1) * (vals stride)[b]! ∧
      sm.outer_len.val = ∏ b ∈ Finset.Ico 1 region.length, pc_ext region b ∧
      sm.run_len.val = pc_ext region 0 ∧ sm.run_stride.val = (vals stride)[0]! ∧
      ∀ b < region.length, (vals e')[b]! = pc_ext region b
  | (.Err err, e') => e'.length = extent_out.length ∧ err = .PreparationFailed ∧
      ¬ pc_ws_ok local_ranges region stride

private def pc_ws_inv (local_ranges region : Slice AxisRange)
    (stride extent_out : Slice Std.Usize) :
    Slice Std.Usize × Std.Usize × Std.Usize × Std.Usize × Std.Usize × Std.Usize × Std.Usize →
      Prop
  | (e1, start, span, outer, runLen, runStride, axis) =>
    e1.length = extent_out.length ∧ axis.val ≤ region.length ∧
    start.val = ∑ b ∈ Finset.range axis.val, pc_first local_ranges region b * (vals stride)[b]! ∧
    span.val = ∑ b ∈ Finset.range axis.val, (pc_ext region b - 1) * (vals stride)[b]! ∧
    outer.val = ∏ b ∈ Finset.Ico 1 axis.val, pc_ext region b ∧
    (axis.val = 0 → runLen.val = 0 ∧ runStride.val = 0) ∧
    (0 < axis.val → runLen.val = pc_ext region 0 ∧ runStride.val = (vals stride)[0]!) ∧
    ∀ b < axis.val, (vals e1)[b]! = pc_ext region b

private lemma pc_ws_spec (local_ranges region : Slice AxisRange)
    (stride extent_out : Slice Std.Usize)
    (hl : local_ranges.length = region.length) (hs : stride.length = region.length)
    (he : extent_out.length = region.length)
    (hrni : ∀ b < region.length,
      (starts local_ranges)[b]! ≤ (starts region)[b]! ∧ (starts region)[b]! < (ends region)[b]!) :
    walk_summary local_ranges region stride extent_out ⦃
      pc_ws_post local_ranges region stride extent_out ⦄ := by
  wp_slice_loop walk_summary walk_summary_loop body walk_summary_loop.body
    measure (fun st : Slice Std.Usize × Std.Usize × Std.Usize × Std.Usize × Std.Usize ×
      Std.Usize × Std.Usize => region.length - st.2.2.2.2.2.2.val)
    inv (pc_ws_inv local_ranges region stride extent_out)
    as ⟨e1, st, sp, ou, rl, rs, ax⟩ ⟨he1, hax, hst, hsp, hou, hr0, hr1, hent⟩ if hlt | hlt
  · have hll : ax.val < local_ranges.length := by omega
    have hsl : ax.val < stride.length := by omega
    have hel : ax.val < e1.length := by omega
    wp_idx region ax as rq rfl
    have hRS := starts_get region ax.val hlt
    have hRE := ends_get region ax.val hlt
    have hLS := starts_get local_ranges ax.val hll
    have hSV := vals_get stride ax.val hsl
    have hrb := hrni ax.val hlt
    have hok_le : pc_ws_ok local_ranges region stride →
        st.val + pc_first local_ranges region ax.val * (vals stride)[ax.val]! +
          (sp.val + (pc_ext region ax.val - 1) * (vals stride)[ax.val]!) ≤ Usize.max := by
      intro hok
      have hsub := Finset.range_mono (show ax.val + 1 ≤ region.length by omega)
      have h1 := Finset.sum_le_sum_of_subset
        (f := fun b => pc_first local_ranges region b * (vals stride)[b]!) hsub
      have h2 := Finset.sum_le_sum_of_subset
        (f := fun b => (pc_ext region b - 1) * (vals stride)[b]!) hsub
      simp only [Finset.sum_range_succ] at h1 h2
      have := hok.2.1
      omega
    wp_bind (Usize.sub_spec (show (region.val[ax.val]).start.val ≤ (region.val[ax.val]).«end».val by omega)) => len hc1
    have hX : pc_ext region ax.val = len.val := by have := hc1.1; unfold pc_ext; omega
    wp_idx local_ranges ax as lr rfl
    wp_bind (Usize.sub_spec (show (local_ranges.val[ax.val]).start.val ≤ (region.val[ax.val]).start.val by omega)) => fst hc2
    have hF : pc_first local_ranges region ax.val = fst.val := by have := hc2.1; unfold pc_first; omega
    wp_bind (Usize.sub_spec (x := len) (y := 1#usize) (by simp; omega)) => lst hc3
    have hlst : lst.val = len.val - 1 := by simpa using hc3.1
    rw [hF, hX, hSV, ← hlst] at hok_le
    wp_idx_mut e1 ax as ⟨x, back⟩ ⟨-, rfl⟩
    wp_idx stride ax as sv rfl
    have hlenS : (e1.set ax len).length = extent_out.length := by simpa using he1
    wp_checked_mul hc4 | t1 hc4b
    · exact (WP.spec_ok _).2 ⟨hlenS, rfl, fun hok => by have := hok_le hok; omega⟩
    · wp_checked_add hc5 | st' hc5b
      · exact (WP.spec_ok _).2 ⟨hlenS, rfl, fun hok => by have := hok_le hok; omega⟩
      · wp_checked_mul hc6 | t2 hc6b
        · exact (WP.spec_ok _).2 ⟨hlenS, rfl, fun hok => by have := hok_le hok; omega⟩
        · wp_checked_add hc7 | sp' hc7b
          · exact (WP.spec_ok _).2 ⟨hlenS, rfl, fun hok => by have := hok_le hok; omega⟩
          · have hst' : st'.val = ∑ b ∈ Finset.range (ax.val + 1),
                pc_first local_ranges region b * (vals stride)[b]! := by
              rw [Finset.sum_range_succ, ← hst, hF, hSV]; omega
            have hsp' : sp'.val = ∑ b ∈ Finset.range (ax.val + 1),
                (pc_ext region b - 1) * (vals stride)[b]! := by
              rw [Finset.sum_range_succ, ← hsp, hX, hSV, ← hlst]; omega
            have hent' : ∀ b < ax.val + 1,
                (vals (e1.set ax len))[b]! = pc_ext region b := by
              intro b hb
              rw [vals_set, getElem!_set_eq _ _ _ _ (by rw [vals_length]; exact hel)]
              split_ifs with hb'
              · rw [← hb', hX]
              · exact hent b (by omega)
            dsimp only
            split
            · rename_i hax0
              have hax0' : ax.val = 0 := by rw [hax0]; rfl
              wp_add_one_slice region ax hlt as a1 ha1'
              wp_ok
              refine ⟨⟨hlenS, by omega, ha1' ▸ hst', ha1' ▸ hsp', ?_, fun h => by omega,
                fun _ => ⟨hax0' ▸ hX.symm, hax0' ▸ hSV.symm⟩, ha1' ▸ hent'⟩, by omega⟩
              rw [hou, ha1', hax0']; simp
            · rename_i hax0
              have hax0' : ax.val ≠ 0 := fun h =>
                hax0 (UScalar.eq_of_val_eq (by simpa using h))
              have hprod : pc_ws_ok local_ranges region stride →
                  ou.val * len.val ≤ Usize.max := by
                intro hok
                rw [hou, ← hX, ← Finset.prod_Ico_succ_top (by omega)]
                refine le_trans (Nat.le_of_dvd (Finset.prod_pos fun b hb => ?_)
                  (Finset.prod_dvd_prod_of_subset _ _ _ fun b hb => ?_)) hok.2.2
                · have := hok.1 b (Finset.mem_range.1 hb); unfold pc_ext; omega
                · simp only [Finset.mem_Ico, Finset.mem_range] at hb ⊢; omega
              wp_checked_mul hc8 | ou' hc8b
              · exact (WP.spec_ok _).2 ⟨hlenS, rfl, fun hok => by
                  have := hprod hok; omega⟩
              · wp_add_one_slice region ax hlt as a1 ha1'
                wp_ok
                refine ⟨⟨hlenS, by omega, ha1' ▸ hst', ha1' ▸ hsp', ?_, fun h => by omega,
                  fun _ => hr1 (by omega), ha1' ▸ hent'⟩, by omega⟩
                rw [ha1', hc8b, hou, ← hX, Finset.prod_Ico_succ_top (by omega)]
  · have hax' : ax.val = region.length := by omega
    rw [hax'] at hst hsp hou hent
    wp_checked_add hc | mo hmo
    · exact (WP.spec_ok _).2 ⟨he1, rfl, fun hok => by have := hok.2.1; omega⟩
    · wp_ok
      refine ⟨he1, hst, by rw [hmo, hsp, hst], hou, ?_, ?_, hent⟩
      · rcases Nat.eq_zero_or_pos region.length with h0 | h0
        · rw [(hr0 (by omega)).1]
          unfold pc_ext
          rw [pc_get_oob _ _ (by rw [ends_length]; omega),
            pc_get_oob _ _ (by rw [starts_length]; omega)]
        · exact (hr1 (by omega)).1
      · rcases Nat.eq_zero_or_pos region.length with h0 | h0
        · rw [(hr0 (by omega)).2, pc_get_oob _ _ (by rw [vals_length]; omega)]
        · exact (hr1 (by omega)).2

theorem build_region_walk_length_mismatch (local_ranges : Slice AxisRange)
    (shape_memory perm_axes : Slice Std.Usize) (region : Slice AxisRange)
    (stride_out extent_out : Slice Std.Usize)
    (h : ¬(local_ranges.length = region.length ∧ shape_memory.length = region.length ∧
      perm_axes.length = region.length ∧ stride_out.length = region.length ∧
      extent_out.length = region.length)) :
    build_region_walk local_ranges shape_memory perm_axes region stride_out extent_out =
      ok (.Err .LengthMismatch, stride_out, extent_out) := by
  unfold build_region_walk
  simp only [slice_len_bne_iff, ne_eq]
  split_ifs <;> first | rfl | (exfalso; exact h ⟨by omega, by omega, by omega, by omega, by omega⟩)

/-- A region that is empty or leaves the local box on some axis, or a permutation entry out of
range, fails before either output is written. -/
theorem build_region_walk_preflight_fail (local_ranges : Slice AxisRange)
    (shape_memory perm_axes : Slice Std.Usize) (region : Slice AxisRange)
    (stride_out extent_out : Slice Std.Usize)
    (hl : local_ranges.length = region.length) (hs : shape_memory.length = region.length)
    (hp : perm_axes.length = region.length) (hso : stride_out.length = region.length)
    (heo : extent_out.length = region.length)
    (h : (∃ a < region.length, ¬((starts local_ranges)[a]! ≤ (starts region)[a]! ∧
        (starts region)[a]! < (ends region)[a]! ∧ (ends region)[a]! ≤ (ends local_ranges)[a]!)) ∨
      ∃ p < region.length, region.length ≤ (vals perm_axes)[p]!) :
    build_region_walk local_ranges shape_memory perm_axes region stride_out extent_out =
      ok (.Err .PreparationFailed, stride_out, extent_out) := by
  have hlen : (Slice.len region).val = region.length := by simp
  apply eq_ok_of_spec
  unfold build_region_walk
  simp only [slice_len_bne_iff, ne_eq, hl, hs, hp, hso, heo, not_true_eq_false, ↓reduceIte]
  wp_bind (pc_rni_spec local_ranges region hl) as r (⟨rfl, hall⟩ | ⟨rfl, -⟩)
  · wp_try_ok ()
    wp_bind (pc_ab_spec perm_axes (Slice.len region)) as r1 (⟨rfl, hall1⟩ | ⟨⟨e, rfl⟩, -⟩)
    · exfalso
      obtain ⟨p, hp', hle⟩ := h.resolve_left (fun ⟨a, ha, hn⟩ => hn (hall a ha))
      have := hall1 p (by omega)
      omega
    · exact (WP.spec_ok _).2 rfl
  · wp_try_err RegionWalkSummary TransposeKernelError _
    exact (WP.spec_ok _).2 rfl

/-- Panic freedom on every input; the outputs keep their lengths and the only errors are
`LengthMismatch` and `PreparationFailed`. -/
theorem build_region_walk_total (local_ranges : Slice AxisRange)
    (shape_memory perm_axes : Slice Std.Usize) (region : Slice AxisRange)
    (stride_out extent_out : Slice Std.Usize) :
    ∃ res s e, build_region_walk local_ranges shape_memory perm_axes region stride_out
        extent_out = ok (res, s, e) ∧
      s.length = stride_out.length ∧ e.length = extent_out.length ∧
      ∀ err, res = .Err err → err = .LengthMismatch ∨ err = .PreparationFailed := by
  by_cases hall : local_ranges.length = region.length ∧ shape_memory.length = region.length ∧
      perm_axes.length = region.length ∧ stride_out.length = region.length ∧
      extent_out.length = region.length
  · obtain ⟨hl, hs, hp, hso, heo⟩ := hall
    have hspec : build_region_walk local_ranges shape_memory perm_axes region stride_out
        extent_out ⦃ x => x.2.1.length = region.length ∧ x.2.2.length = region.length ∧
          ∀ err, x.1 = .Err err → err = .LengthMismatch ∨ err = .PreparationFailed ⦄ := by
      unfold build_region_walk
      simp only [slice_len_bne_iff, ne_eq, hl, hs, hp, hso, heo, not_true_eq_false, ↓reduceIte]
      wp_bind (pc_rni_spec local_ranges region hl) as r (⟨rfl, hrni⟩ | ⟨rfl, -⟩)
      · wp_try_ok ()
        wp_bind (pc_ab_spec perm_axes (Slice.len region)) as r1 (⟨rfl, hab⟩ | ⟨⟨e, rfl⟩, -⟩)
        · wp_bind (pc_fill_spec stride_out 0#usize) as s1 ⟨hs1, -⟩
          wp_bind (pc_wws_total shape_memory perm_axes s1 (by omega)
            (fun i hi => by have := hab i hi; simpa [hs1, hso] using this)) as ⟨r2, s2⟩ ⟨hs2, hr2 | hr2⟩ <;> subst hr2
          · wp_try_ok ()
            wp_bind (pc_ws_spec local_ranges region s2 extent_out hl (by omega) heo
              (fun b hb => ⟨(hrni b hb).1, (hrni b hb).2.1⟩)) as ⟨r3, e1⟩ hpost
            wp_ok
            cases r3 with
            | Ok sm =>
              obtain ⟨he1, -⟩ := hpost
              exact ⟨by omega, by omega, fun err h => by cases h⟩
            | Err err =>
              obtain ⟨he1, rfl, -⟩ := hpost
              exact ⟨by omega, by omega, fun err' h => by cases h; exact Or.inr rfl⟩
          · wp_try_err RegionWalkSummary TransposeKernelError _
            exact (WP.spec_ok _).2 ⟨by dsimp only; omega, heo,
              fun err h => by cases h; exact Or.inr rfl⟩
        · exact (WP.spec_ok _).2 ⟨hso, heo, fun err h => by cases h; exact Or.inr rfl⟩
      · wp_try_err RegionWalkSummary TransposeKernelError _
        exact (WP.spec_ok _).2 ⟨hso, heo, fun err h => by cases h; exact Or.inr rfl⟩
    obtain ⟨⟨res, s, e⟩, hr, hs', he', hpost⟩ := wp_spec_to_exists hspec
    exact ⟨res, s, e, hr, by dsimp only at hs'; omega, by dsimp only at he'; omega, hpost⟩
  · exact ⟨_, _, _, build_region_walk_length_mismatch _ _ _ _ _ _ hall, rfl, rfl,
      fun err h => Or.inl (by cases h; rfl)⟩

/-- **The walk.** For a preflighted region of a valid layout whose local length fits `usize`,
`build_region_walk` succeeds with exactly `Algorithm.Array.RegionWalk.Core.regionWalk`, and the walk's
largest offset stays inside the local block. -/
theorem build_region_walk_refines_regionWalk {n : ℕ} (local_ranges : Slice AxisRange)
    (shape_memory perm_axes : Slice Std.Usize) (region : Slice AxisRange)
    (stride_out extent_out : Slice Std.Usize) (L : Layout (n + 1)) (r : Region (n + 1))
    (hls : starts local_ranges = List.ofFn L.lo) (hle : ends local_ranges = List.ofFn L.hi)
    (hrs : starts region = List.ofFn r.lo) (hre : ends region = List.ofFn r.hi)
    (hperm : vals perm_axes = permVals L.perm) (hshape : vals shape_memory = List.ofFn L.memExt)
    (hso : stride_out.length = n + 1) (heo : extent_out.length = n + 1)
    (hpre : Preflight L r) (hmax : L.localLen ≤ Usize.max) :
    ∃ summary s e, build_region_walk local_ranges shape_memory perm_axes region stride_out
        extent_out = ok (.Ok summary, s, e) ∧
      summary.start.val = (regionWalk L r).start ∧
      summary.outer_len.val = (regionWalk L r).outerLen ∧
      summary.run_len.val = (regionWalk L r).runLen ∧
      summary.run_stride.val = (regionWalk L r).runStride ∧
      vals s = List.ofFn (regionWalk L r).stride ∧ vals e = List.ofFn (regionWalk L r).extent ∧
      summary.max_offset.val =
        (regionWalk L r).start + ∑ a, ((regionWalk L r).extent a - 1) * (regionWalk L r).stride a ∧
      summary.max_offset.val < L.localLen := by
  have hrl : region.length = n + 1 := by rw [← starts_length, hrs, List.length_ofFn]
  have hll : local_ranges.length = n + 1 := by rw [← starts_length, hls, List.length_ofFn]
  have hpl : perm_axes.length = n + 1 := by rw [← vals_length, hperm]; simp [permVals]
  have hsl : shape_memory.length = n + 1 := by rw [← vals_length, hshape, List.length_ofFn]
  have hLlo : ∀ a : Fin (n + 1), (starts local_ranges)[a.val]! = L.lo a := fun a => by
    rw [hls, list_ofFn_get! _ _ a.isLt]
  have hLhi : ∀ a : Fin (n + 1), (ends local_ranges)[a.val]! = L.hi a := fun a => by
    rw [hle, list_ofFn_get! _ _ a.isLt]
  have hRlo : ∀ a : Fin (n + 1), (starts region)[a.val]! = r.lo a := fun a => by
    rw [hrs, list_ofFn_get! _ _ a.isLt]
  have hRhi : ∀ a : Fin (n + 1), (ends region)[a.val]! = r.hi a := fun a => by
    rw [hre, list_ofFn_get! _ _ a.isLt]
  have hext : ∀ a, 0 < L.ext a := fun a => by
    have := hpre.lo_le a
    have := hpre.hi_le a
    have := hpre.nonempty a
    unfold Layout.ext
    omega
  have hfit : ∀ p, p + 1 < n + 1 → ((vals shape_memory).take (p + 1)).prod ≤ Usize.max := by
    intro p _
    refine le_trans ?_ hmax
    rw [Layout.localLen_eq_memProd, hshape, ← List.prod_ofFn,
      ← List.prod_take_mul_prod_drop (List.ofFn L.memExt) (p + 1)]
    refine Nat.le_mul_of_pos_right _ (List.prod_pos fun x hx => ?_)
    obtain ⟨i, rfl⟩ := List.mem_ofFn.1 (List.mem_of_mem_drop hx)
    exact hext (L.perm i)
  have hspec : build_region_walk local_ranges shape_memory perm_axes region stride_out
      extent_out ⦃ x => ∃ summary, x.1 = .Ok summary ∧
        summary.start.val = (regionWalk L r).start ∧
        summary.outer_len.val = (regionWalk L r).outerLen ∧
        summary.run_len.val = (regionWalk L r).runLen ∧
        summary.run_stride.val = (regionWalk L r).runStride ∧
        vals x.2.1 = List.ofFn (regionWalk L r).stride ∧
        vals x.2.2 = List.ofFn (regionWalk L r).extent ∧
        summary.max_offset.val = (regionWalk L r).start +
          ∑ a, ((regionWalk L r).extent a - 1) * (regionWalk L r).stride a ∧
        summary.max_offset.val < L.localLen ⦄ := by
    unfold build_region_walk
    simp only [slice_len_bne_iff, ne_eq, hll, hsl, hpl, hrl, hso, heo, not_true_eq_false, ↓reduceIte]
    wp_bind (pc_rni_spec local_ranges region (by omega)) as rr (⟨rfl, hrni⟩ | ⟨-, a, ha, hbad⟩)
    swap
    · exfalso
      apply hbad
      have h1 := hLlo ⟨a, by omega⟩
      have h2 := hRlo ⟨a, by omega⟩
      have h3 := hRhi ⟨a, by omega⟩
      have h4 := hLhi ⟨a, by omega⟩
      dsimp only at h1 h2 h3 h4
      rw [h1, h2, h3, h4]
      exact ⟨hpre.lo_le _, hpre.nonempty _, hpre.hi_le _⟩
    wp_try_ok ()
    wp_bind (pc_ab_spec perm_axes (Slice.len region)) as r1 (⟨rfl, -⟩ | ⟨-, p, hp', hbad⟩)
    swap
    · exfalso
      have h1 : (vals perm_axes)[p]! = (L.perm ⟨p, by omega⟩).val := by
        rw [hperm, permVals, list_ofFn_get! _ _ (by omega)]
      have h2 : (Slice.len region).val = region.length := by simp
      have := (L.perm ⟨p, by omega⟩).isLt
      omega
    wp_bind (pc_fill_spec stride_out 0#usize) as s1 ⟨hs1, hz⟩
    wp_bind
      (pc_wws_exact shape_memory perm_axes s1 L.perm hperm hsl (by omega)
      (fun i hi => by rw [hz i (by omega)]; simp) hfit)
      as ⟨r2, s2⟩ ⟨rfl, hs2, hst⟩
    wp_try_ok ()
    wp_bind
      (pc_ws_spec local_ranges region s2 extent_out (by omega) (by omega)
      (by omega) (fun b hb => ⟨(hrni b hb).1, (hrni b hb).2.1⟩))
      as ⟨r3, e1⟩ hpost
    have hstride : ∀ a : Fin (n + 1), (vals s2)[a.val]! = L.stride a := fun a => by
      rw [hst a, hshape, List.prod_take_ofFn]
      unfold Layout.stride
      simp only [Fin.lt_def, Layout.memExt]
    have hF : ∀ b : Fin (n + 1), pc_first local_ranges region b.val = r.lo b - L.lo b :=
      fun b => by unfold pc_first; rw [hRlo, hLlo]
    have hX : ∀ b : Fin (n + 1), pc_ext region b.val = r.ext b :=
      fun b => by unfold pc_ext; rw [hRhi, hRlo]; rfl
    have hsumF : ∑ b ∈ Finset.range region.length,
        pc_first local_ranges region b * (vals s2)[b]! = L.off r.lo := by
      rw [hrl, Finset.sum_range, Layout.off]
      exact Finset.sum_congr rfl fun b _ => by rw [hF, hstride]
    have hsumG : ∑ b ∈ Finset.range region.length, (pc_ext region b - 1) * (vals s2)[b]! =
        ∑ a, (r.ext a - 1) * L.stride a := by
      rw [hrl, Finset.sum_range]
      exact Finset.sum_congr rfl fun b _ => by rw [hX, hstride]
    have hprodX : ∏ b ∈ Finset.range region.length, pc_ext region b = ∏ a, r.ext a := by
      rw [hrl, Finset.prod_range]
      exact Finset.prod_congr rfl fun b _ => hX b
    have houter : ∏ b ∈ Finset.Ico 1 region.length, pc_ext region b =
        ∏ j : Fin n, r.ext j.succ := by
      rw [hrl, Finset.prod_Ico_eq_prod_range, Nat.add_sub_cancel, Finset.prod_range]
      refine Finset.prod_congr rfl fun j _ => ?_
      rw [← hX j.succ, Fin.val_succ, Nat.add_comm]
    have hoff : L.off r.lo + ∑ a, (r.ext a - 1) * L.stride a < L.localLen := by
      rw [← off_add L r.lo (fun a => r.ext a - 1) hpre.lo_le]
      apply Layout.off_lt_localLen
      intro a
      have := hpre.lo_le a
      have := hpre.hi_le a
      have := hpre.nonempty a
      simp only [Region.ext]
      constructor <;> omega
    have hok : pc_ws_ok local_ranges region s2 := by
      refine ⟨fun b hb => ?_, by rw [hsumF, hsumG]; omega, ?_⟩
      · have h1 := hLlo ⟨b, by omega⟩
        have h2 := hRlo ⟨b, by omega⟩
        have h3 := hRhi ⟨b, by omega⟩
        dsimp only at h1 h2 h3
        rw [h1, h2, h3]
        exact ⟨hpre.lo_le _, hpre.nonempty _⟩
      · rw [hprodX]
        refine le_trans (Finset.prod_le_prod fun a _ => ?_) hmax
        have := hpre.lo_le a
        have := hpre.hi_le a
        unfold Region.ext Layout.ext
        omega
    cases r3 with
    | Err err =>
      obtain ⟨-, -, hn⟩ := hpost
      exact absurd hok hn
    | Ok sm =>
      obtain ⟨he1, hstart, hmo, hout, hrun, hrs, hent⟩ := hpost
      wp_ok
      refine ⟨sm, rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · rw [hstart, hsumF]
        rfl
      · rw [hout, houter]
        rfl
      · rw [hrun]
        exact hX 0
      · rw [hrs]
        exact hstride 0
      · refine List.ext_getElem (by simp [hs2]) fun i h1 h2 => ?_
        have hi : i < n + 1 := by simpa using h2
        have := hstride ⟨i, hi⟩
        dsimp only at this
        rw [← getElem!_pos (vals s2) i h1, this, List.getElem_ofFn]
        rfl
      · refine List.ext_getElem (by simp only [vals_length, List.length_ofFn]; omega)
          fun i h1 h2 => ?_
        have hi : i < n + 1 := by simpa using h2
        have := hX ⟨i, hi⟩
        dsimp only at this
        rw [← getElem!_pos (vals e1) i h1, hent i (by omega), this, List.getElem_ofFn]
        rfl
      · rw [hmo, hstart, hsumF, hsumG]
        rfl
      · rw [hmo, hstart, hsumF, hsumG]
        exact hoff
  obtain ⟨⟨res, s, e⟩, hr, summary, rfl, h1, h2, h3, h4, h5, h6, h7, h8⟩ := wp_spec_to_exists hspec
  exact ⟨summary, s, e, hr, h1, h2, h3, h4, h5, h6, h7, h8⟩

/-- Zero spatial axes: an empty walk with one (empty) run. -/
theorem build_region_walk_zero_dim (local_ranges : Slice AxisRange)
    (shape_memory perm_axes : Slice Std.Usize) (region : Slice AxisRange)
    (stride_out extent_out : Slice Std.Usize) (hl : local_ranges.length = 0)
    (hs : shape_memory.length = 0) (hp : perm_axes.length = 0) (hr : region.length = 0)
    (hso : stride_out.length = 0) (heo : extent_out.length = 0) :
    build_region_walk local_ranges shape_memory perm_axes region stride_out extent_out =
      ok (.Ok (RegionWalkSummary.mk 0#usize 1#usize 0#usize 0#usize 0#usize), stride_out,
        extent_out) := by
  apply eq_ok_of_spec
  unfold build_region_walk
  simp only [slice_len_bne_iff, ne_eq, hl, hs, hp, hr, hso, heo, not_true_eq_false, ↓reduceIte]
  wp_bind (pc_rni_spec local_ranges region (by omega)) as r (⟨rfl, hrni⟩ | ⟨-, a, ha, -⟩)
  swap
  · omega
  wp_try_ok ()
  wp_bind (pc_ab_spec perm_axes (Slice.len region)) as r1 (⟨rfl, -⟩ | ⟨-, i, hi, -⟩)
  swap
  · omega
  wp_bind (pc_fill_spec stride_out 0#usize) as s1 ⟨hs1, -⟩
  have hperm : vals perm_axes = permVals (Equiv.refl (Fin 0)) := by
    rw [List.eq_nil_of_length_eq_zero (l := vals perm_axes) (by rw [vals_length]; exact hp)]
    rfl
  wp_bind
    (pc_wws_exact shape_memory perm_axes s1 (Equiv.refl (Fin 0)) hperm hs
    (by omega) (fun i hi => absurd hi (by omega)) (fun p hp => absurd hp (by omega)))
    as ⟨r2, s2⟩ ⟨rfl, hs2, -⟩
  wp_try_ok ()
  wp_bind
    (pc_ws_spec local_ranges region s2 extent_out (by omega) (by omega)
    (by omega) (fun b hb => ⟨(hrni b hb).1, (hrni b hb).2.1⟩))
    as ⟨r3, e1⟩ hpost
  have hok : pc_ws_ok local_ranges region s2 :=
    ⟨fun b hb => absurd hb (by omega), by simp [hr], by simpa [hr] using usize_val_le_max 1#usize⟩
  cases r3 with
  | Err err =>
    obtain ⟨-, -, hn⟩ := hpost
    exact absurd hok hn
  | Ok sm =>
    obtain ⟨he1, hstart, hmo, hout, hrun, hrs, -⟩ := hpost
    obtain rfl := pc_slice_len0 s2 stride_out hs2 hso
    obtain rfl := pc_slice_len0 e1 extent_out (by omega) heo
    obtain ⟨st, ol, rl, rs, mo⟩ := sm
    have h0 : (vals s2)[0]! = 0 := pc_get_oob _ _ (by rw [vals_length]; omega)
    have hx0 : pc_ext region 0 = 0 := by
      unfold pc_ext
      rw [pc_get_oob _ _ (by rw [ends_length]; omega),
        pc_get_oob _ _ (by rw [starts_length]; omega)]
    dsimp only at hstart hmo hout hrun hrs
    rw [hr, Finset.range_zero, Finset.sum_empty] at hstart hmo
    rw [hr, Finset.Ico_eq_empty_of_le (by omega), Finset.prod_empty] at hout
    rw [hx0] at hrun
    rw [h0] at hrs
    wp_ok
    simp only [Prod.mk.injEq, core.result.Result.Ok.injEq, RegionWalkSummary.mk.injEq, and_true]
    refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> apply UScalar.eq_of_val_eq <;> simp [*]

/-! ### `carry_outer` -/

private lemma pc_carry_spec (extent stride : Slice Std.Usize)
    (hs : stride.length = extent.length) (m : ℕ) :
    ∀ (k : ℕ) (counter : Slice Std.Usize) (offset axis : Std.Usize),
      axis.val = k → k + m = extent.length → counter.length = extent.length →
      ∑ j : Fin m, (vals counter)[j.val + k]! * (vals stride)[j.val + k]! ≤ offset.val →
      (advanceOuter m (fun j => (vals extent)[j.val + k]!) (fun j => (vals stride)[j.val + k]!)
        { counter := fun j => (vals counter)[j.val + k]!, offset := offset.val }).offset ≤
        Usize.max →
      carry_outer_loop extent stride counter offset axis ⦃ res c' =>
        ∃ v, res = .Ok v ∧ c'.length = counter.length ∧
          v.val = (advanceOuter m (fun j => (vals extent)[j.val + k]!)
            (fun j => (vals stride)[j.val + k]!)
            { counter := fun j => (vals counter)[j.val + k]!, offset := offset.val }).offset ∧
          (∀ j : Fin m, (vals c')[j.val + k]! =
            (advanceOuter m (fun j => (vals extent)[j.val + k]!)
              (fun j => (vals stride)[j.val + k]!)
              { counter := fun j => (vals counter)[j.val + k]!,
                offset := offset.val }).counter j) ∧
          ∀ i < k, (vals c')[i]! = (vals counter)[i]! ⦄ := by
  induction m with
  | zero =>
    intro k counter offset axis hax hk _ _ _
    unfold carry_outer_loop
    apply loop_step
    unfold carry_outer_loop.body
    have hge : ¬ axis < Slice.len extent := by rw [lt_slice_len_iff]; omega
    simp only [hge, ↓reduceIte, WP.spec_ok]
    exact ⟨offset, rfl, rfl, rfl, fun j => j.elim0, fun _ _ => rfl⟩
  | succ m ih =>
    intro k counter offset axis hax hk hcl hsum hmax
    subst hax
    have hkc : axis.val < counter.length := by omega
    have hks : axis.val < stride.length := by omega
    have hke : axis.val < extent.length := by omega
    have hidx : ∀ i : ℕ, i + 1 + axis.val = i + (axis.val + 1) := fun i => by omega
    have hC := vals_get counter axis.val hkc
    have hE := vals_get extent axis.val hke
    have hS := vals_get stride axis.val hks
    rw [Fin.sum_univ_succ] at hsum
    simp only [Fin.val_zero, Nat.zero_add, Fin.val_succ, hidx, hC, hS] at hsum
    unfold carry_outer_loop
    apply loop_step
    unfold carry_outer_loop.body
    simp only [show axis < Slice.len extent by rw [lt_slice_len_iff]; omega, ↓reduceIte]
    wp_idx counter axis as c rfl
    wp_bind (lift_spec _) as o rfl
    apply WP.spec_bind (Pₘ := fun next : Std.Usize =>
      next.val = (counter.val[axis.val]).val + 1 ∨
        (next.val = (extent.val[axis.val]).val ∧
          Usize.max < (counter.val[axis.val]).val + 1))
    · have hck := Usize.checked_add_bv_spec counter.val[axis.val] 1#usize
      cases h : Usize.checked_add counter.val[axis.val] 1#usize with
      | none =>
        rw [h] at hck
        apply WP.spec_mono (Slice.index_usize_spec extent axis hke)
        rintro x rfl
        exact Or.inr ⟨rfl, by simpa using hck⟩
      | some v =>
        rw [h] at hck
        exact (WP.spec_ok _).2 (Or.inl (by simpa using hck.2.1))
    rintro next hnext
    wp_idx extent axis as e1 rfl
    have hemax := usize_val_le_max (extent.val[axis.val])
    have hiff : next < extent.val[axis.val] ↔
        (counter.val[axis.val]).val + 1 < (extent.val[axis.val]).val := by
      change next.val < _ ↔ _
      omega
    by_cases hstep : (counter.val[axis.val]).val + 1 < (extent.val[axis.val]).val
    · have hA : advanceOuter (m + 1) (fun j => (vals extent)[j.val + axis.val]!)
          (fun j => (vals stride)[j.val + axis.val]!)
          { counter := fun j => (vals counter)[j.val + axis.val]!, offset := offset.val } =
          { counter := Fin.cons ((counter.val[axis.val]).val + 1)
              (fun j => (vals counter)[j.val + (axis.val + 1)]!),
            offset := offset.val + (stride.val[axis.val]).val } := by
        simp only [advanceOuter, Fin.val_zero, Nat.zero_add, Fin.val_succ, hidx, hC, hE, hS]
        exact ite_eq_left hstep
      rw [hA] at hmax ⊢
      have hnv : next.val = (counter.val[axis.val]).val + 1 := by omega
      simp only [hiff.2 hstep, ↓reduceIte]
      wp_idx stride axis as s1 rfl
      wp_checked_add hov | v hv
      · exact absurd hmax (by simpa using hov)
      · wp_upd counter axis next as c1 rfl
        wp_ok
        refine ⟨v, rfl, by simp, hv, fun j => ?_, fun i hi => ?_⟩
        · rw [vals_set, getElem!_set_eq _ _ _ _ (by rw [vals_length]; exact hkc)]
          refine Fin.cases ?_ (fun j => ?_) j
          · simp [hnv]
          · simp only [Fin.val_succ, Fin.cons_succ, hidx]
            rw [ite_eq_right (by omega)]
        · rw [vals_set, getElem!_set_eq _ _ _ _ (by rw [vals_length]; exact hkc),
            ite_eq_right (by omega)]
    · have hA : advanceOuter (m + 1) (fun j => (vals extent)[j.val + axis.val]!)
          (fun j => (vals stride)[j.val + axis.val]!)
          { counter := fun j => (vals counter)[j.val + axis.val]!, offset := offset.val } =
          { counter := Fin.cons 0 (advanceOuter m (fun j => (vals extent)[j.val + (axis.val + 1)]!)
              (fun j => (vals stride)[j.val + (axis.val + 1)]!)
              { counter := fun j => (vals counter)[j.val + (axis.val + 1)]!,
                offset := offset.val -
                  (counter.val[axis.val]).val * (stride.val[axis.val]).val }).counter,
            offset := (advanceOuter m (fun j => (vals extent)[j.val + (axis.val + 1)]!)
              (fun j => (vals stride)[j.val + (axis.val + 1)]!)
              { counter := fun j => (vals counter)[j.val + (axis.val + 1)]!,
                offset := offset.val -
                  (counter.val[axis.val]).val * (stride.val[axis.val]).val }).offset } := by
        simp only [advanceOuter, Fin.val_zero, Nat.zero_add, Fin.val_succ, hidx, hC, hE, hS]
        exact ite_eq_right hstep
      rw [hA] at hmax ⊢
      simp only [show ¬ next < extent.val[axis.val] from fun h => hstep (hiff.1 h),
        ↓reduceIte]
      wp_idx stride axis as s1 rfl
      have hoff := usize_val_le_max offset
      wp_checked_mul hov | d hd
      · exact absurd hov (by omega)
      · wp_checked_sub hlt | v1 hv1 hle1
        · exact absurd hlt (by omega)
        · rw [hd] at hv1
          wp_upd counter axis 0#usize as s' rfl
          have hlen := slice_len_le_max extent
          wp_bind (Usize.add_spec (x := axis) (y := 1#usize) (by simp; omega)) => axis1 hax1
          wp_ok
          have hpt : ∀ i : ℕ, (vals (counter.set axis 0#usize))[i + (axis.val + 1)]! =
              (vals counter)[i + (axis.val + 1)]! := fun i => by
            rw [vals_set, getElem!_set_eq _ _ _ _ (by rw [vals_length]; exact hkc),
              ite_eq_right (by omega)]
          have hih := ih (axis.val + 1) (counter.set axis 0#usize) v1 axis1 (by simpa using hax1)
            (by omega) (by simpa using hcl) (by simp only [hpt]; omega)
            (by simp only [hpt]; rw [hv1]; exact hmax)
          simp only [hpt, hv1] at hih
          apply WP.spec_mono hih
          rintro ⟨res, c'⟩ ⟨v, hres, hlen', hv, hcnt, hpre⟩
          refine ⟨v, hres, by simpa using hlen', hv, fun j => ?_, fun i hi => ?_⟩
          · refine Fin.cases ?_ (fun j => ?_) j
            · have h0 := hpre axis.val (by omega)
              rw [vals_set, getElem!_set_eq _ _ _ _ (by rw [vals_length]; exact hkc),
                ite_eq_left rfl] at h0
              simpa using h0
            · simp only [Fin.val_succ, Fin.cons_succ, hidx]
              exact hcnt j
          · rw [hpre i (by omega), vals_set,
              getElem!_set_eq _ _ _ _ (by rw [vals_length]; exact hkc), ite_eq_right (by omega)]

private lemma pc_aro_eq (extent stride counter : Slice Std.Usize) (offset : Std.Usize)
    (hs : stride.length = extent.length) (hc : counter.length = extent.length) :
    advance_region_outer extent stride counter offset =
      carry_outer extent stride counter offset := by
  simp [advance_region_outer, (slice_len_eq_iff stride extent).2 hs,
    (slice_len_eq_iff counter extent).2 hc]

private lemma pc_carry_total (extent stride counter : Slice Std.Usize) (offset axis : Std.Usize)
    (hs : stride.length = extent.length) (hc : counter.length = extent.length) :
    carry_outer_loop extent stride counter offset axis ⦃ _ c' => c'.length = counter.length ⦄ := by
  wp_slice_loop carry_outer_loop body carry_outer_loop.body
    measure (fun st : Slice Std.Usize × Std.Usize × Std.Usize =>
      extent.length - st.2.2.val)
    inv (fun st => st.1.length = counter.length)
    as ⟨c, o, a⟩ hcl if ha | ha
  · have hac : a.val < c.length := by omega
    have has : a.val < stride.length := by omega
    wp_idx c a as x rfl
    wp_bind (lift_spec _) as o' rfl
    apply WP.spec_bind (Pₘ := fun _ => True)
    · cases Usize.checked_add c.val[a.val] 1#usize with
      | none => exact WP.spec_mono (Slice.index_usize_spec extent a ha) (fun _ _ => trivial)
      | some v => exact (WP.spec_ok _).2 trivial
    rintro next -
    wp_idx extent a as e rfl
    split
    · wp_idx stride a as y rfl
      wp_bind (lift_spec _) as o1 rfl
      cases Usize.checked_add o stride.val[a.val] with
      | none => exact (WP.spec_ok _).2 hcl
      | some w =>
        wp_upd c a next as c1 rfl
        exact (WP.spec_ok _).2 (by simpa using hcl)
    · wp_idx stride a as y rfl
      wp_bind (lift_spec _) as o1 rfl
      cases Usize.checked_mul c.val[a.val] stride.val[a.val] with
      | none => exact (WP.spec_ok _).2 hcl
      | some d =>
        wp_bind (lift_spec _) as o2 rfl
        cases Usize.checked_sub o d with
        | none => exact (WP.spec_ok _).2 hcl
        | some w =>
          wp_upd c a 0#usize as c1 rfl
          have hlen := slice_len_le_max extent
          wp_add_one a as a1 ha1'
          wp_ok ⟨by simpa using hcl, by omega⟩
  · exact (WP.spec_ok _).2 hcl

/-- Every outer counter at its last value: all of them wrap and give back their offsets. -/
private lemma pc_all_wrap (n : ℕ) (ext stride c : Fin n → ℕ) (off : ℕ)
    (hlast : ∀ j, c j + 1 = ext j) (hle : ∑ j, c j * stride j ≤ off) :
    advanceOuter n ext stride { counter := c, offset := off } =
      { counter := fun _ => 0, offset := off - ∑ j, c j * stride j } := by
  induction n generalizing off with
  | zero =>
    simp only [advanceOuter, Finset.univ_eq_empty, Finset.sum_empty, Nat.sub_zero]
    congr 1
    funext j
    exact j.elim0
  | succ n ih =>
    rw [Fin.sum_univ_succ] at hle ⊢
    have h0 : ¬ c 0 + 1 < ext 0 := by have := hlast 0; omega
    simp only [advanceOuter, h0, ↓reduceIte]
    rw [ih (fun j => ext j.succ) (fun j => stride j.succ) (fun j => c j.succ) _
      (fun j => hlast j.succ) (by omega)]
    congr 1
    · funext j
      exact Fin.cases rfl (fun _ => rfl) j
    · dsimp only
      omega

theorem advance_region_outer_length_mismatch (extent stride counter : Slice Std.Usize)
    (offset : Std.Usize)
    (h : stride.length ≠ extent.length ∨ counter.length ≠ extent.length) :
    advance_region_outer extent stride counter offset = ok (.Err .LengthMismatch, counter) := by
  simp only [advance_region_outer, slice_len_bne_iff, ne_eq]
  rcases h with h | h <;> split_ifs <;> simp_all

/-- Panic freedom on every input; `counter` keeps its length. -/
theorem advance_region_outer_total (extent stride counter : Slice Std.Usize)
    (offset : Std.Usize) :
    ∃ res counter', advance_region_outer extent stride counter offset = ok (res, counter') ∧
      counter'.length = counter.length := by
  by_cases h1 : stride.length = extent.length
  · by_cases h2 : counter.length = extent.length
    · rw [pc_aro_eq _ _ _ _ h1 h2]
      obtain ⟨⟨res, c'⟩, hr, hl⟩ :=
        wp_spec_to_exists (pc_carry_total extent stride counter offset 1#usize h1 h2)
      exact ⟨res, c', hr, hl⟩
    · exact ⟨_, _, advance_region_outer_length_mismatch _ _ _ _ (Or.inr h2), rfl⟩
  · exact ⟨_, _, advance_region_outer_length_mismatch _ _ _ _ (Or.inl h1), rfl⟩

/-- `advance_region_outer` runs `advanceOuter` whenever the counters' offset is part of `offset`
and the advanced offset fits. -/
private lemma pc_aro_spec {n : ℕ} (extent stride counter : Slice Std.Usize) (offset : Std.Usize)
    (he : extent.length = n + 1) (hs : stride.length = n + 1) (hcl : counter.length = n + 1)
    (hle : ∑ j : Fin n, (vals counter)[j.val + 1]! * (vals stride)[j.val + 1]! ≤ offset.val)
    (hmax : (advanceOuter n (fun j => (vals extent)[j.val + 1]!)
      (fun j => (vals stride)[j.val + 1]!)
      { counter := fun j => (vals counter)[j.val + 1]!, offset := offset.val }).offset ≤
      Usize.max) :
    ∃ next counter', advance_region_outer extent stride counter offset =
        ok (.Ok next, counter') ∧
      counter'.length = n + 1 ∧
      next.val = (advanceOuter n (fun j => (vals extent)[j.val + 1]!)
        (fun j => (vals stride)[j.val + 1]!)
        { counter := fun j => (vals counter)[j.val + 1]!, offset := offset.val }).offset ∧
      (∀ j : Fin n, (vals counter')[j.val + 1]! =
        (advanceOuter n (fun j => (vals extent)[j.val + 1]!)
        (fun j => (vals stride)[j.val + 1]!)
        { counter := fun j => (vals counter)[j.val + 1]!, offset := offset.val }).counter j) ∧
      (vals counter')[0]! = (vals counter)[0]! := by
  have hs' : stride.length = extent.length := by omega
  have hc' : counter.length = extent.length := by omega
  rw [pc_aro_eq _ _ _ _ hs' hc']
  obtain ⟨⟨res, c'⟩, hr, v, rfl, hlen, hv, hcnt, hpre⟩ := wp_spec_to_exists
    (pc_carry_spec extent stride hs' n 1 counter offset 1#usize (by simp) (by omega) hc' hle hmax)
  exact ⟨v, c', hr, by omega, hv, hcnt, hpre 0 (by omega)⟩

/-- **One advance.** With in-range outer counters, a next run, the offset invariant
`offset = base + Σ counter * stride`, and the walk's largest offset inside `usize`,
`advance_region_outer` is `Algorithm.Array.RegionWalk.Core.advanceOuter` over axes `1 ..< n + 1` and leaves
`counter[0]` alone. A length-1 outer axis may have any stride. -/
theorem advance_region_outer_refines_advanceOuter {n : ℕ} (extent stride counter : Slice Std.Usize)
    (offset : Std.Usize) (base : ℕ) (he : extent.length = n + 1) (hs : stride.length = n + 1)
    (hcl : counter.length = n + 1)
    (hc : ∀ j : Fin n, (vals counter)[j.val + 1]! < (vals extent)[j.val + 1]!)
    (hnext : finColOff n (fun j => (vals extent)[j.val + 1]!) (fun j => (vals counter)[j.val + 1]!)
      + 1 < ∏ j : Fin n, (vals extent)[j.val + 1]!)
    (ho : offset.val = base + ∑ j : Fin n, (vals counter)[j.val + 1]! * (vals stride)[j.val + 1]!)
    (hbound : base + ∑ j : Fin n, ((vals extent)[j.val + 1]! - 1) * (vals stride)[j.val + 1]! ≤
      Usize.max) :
    ∃ next counter', advance_region_outer extent stride counter offset =
        ok (.Ok next, counter') ∧
      counter'.length = n + 1 ∧
      next.val = (advanceOuter n (fun j => (vals extent)[j.val + 1]!)
        (fun j => (vals stride)[j.val + 1]!)
        { counter := fun j => (vals counter)[j.val + 1]!, offset := offset.val }).offset ∧
      (∀ j : Fin n, (vals counter')[j.val + 1]! =
        (advanceOuter n (fun j => (vals extent)[j.val + 1]!)
        (fun j => (vals stride)[j.val + 1]!)
        { counter := fun j => (vals counter)[j.val + 1]!, offset := offset.val }).counter j) ∧
      (vals counter')[0]! = (vals counter)[0]! := by
  obtain ⟨hb, -, hsum⟩ := advanceOuter_spec n (fun j => (vals extent)[j.val + 1]!)
    (fun j => (vals stride)[j.val + 1]!)
    { counter := fun j => (vals counter)[j.val + 1]!, offset := offset.val } base hc hnext ho
  refine pc_aro_spec extent stride counter offset he hs hcl (by omega) ?_
  rw [hsum]
  refine le_trans (Nat.add_le_add_left (Finset.sum_le_sum fun j _ => ?_) base) hbound
  exact Nat.mul_le_mul_right _ (by have := hb j; omega)

/-- When every outer counter sits at its last value (or there is no outer axis), all of them
wrap: the counters return to `0` and the offset to `base`. -/
theorem advance_region_outer_all_wrap {n : ℕ} (extent stride counter : Slice Std.Usize)
    (offset : Std.Usize) (base : ℕ) (he : extent.length = n + 1) (hs : stride.length = n + 1)
    (hcl : counter.length = n + 1)
    (hlast : ∀ j : Fin n, (vals counter)[j.val + 1]! + 1 = (vals extent)[j.val + 1]!)
    (ho : offset.val = base + ∑ j : Fin n, (vals counter)[j.val + 1]! * (vals stride)[j.val + 1]!) :
    ∃ next counter', advance_region_outer extent stride counter offset =
        ok (.Ok next, counter') ∧
      next.val = base ∧ counter'.length = n + 1 ∧
      (∀ j : Fin n, (vals counter')[j.val + 1]! = 0) ∧
      (vals counter')[0]! = (vals counter)[0]! := by
  have hle : ∑ j : Fin n, (vals counter)[j.val + 1]! * (vals stride)[j.val + 1]! ≤ offset.val := by
    omega
  have hw := pc_all_wrap n _ (fun j => (vals stride)[j.val + 1]!) _ offset.val hlast hle
  obtain ⟨v, c', hr, hlen, hv, hcnt, h0⟩ := pc_aro_spec extent stride counter offset he hs hcl hle
    (by rw [hw]; exact (Nat.sub_le _ _).trans (usize_val_le_max offset))
  refine ⟨v, c', hr, ?_, hlen, fun j => by rw [hcnt j, hw], h0⟩
  rw [hv, hw]
  dsimp only
  omega

/-! ## Coverage finals (#445) -/

/-- `build_region_walk` on the pencil's own layout (`region_walk` passes the local ranges, memory
shape and permutation of a pencil, `N`-length outputs): the walk `regionWalk` when the region
passes the preflight, else `PreparationFailed` with the outputs unchanged. -/
theorem build_region_walk_final {n : ℕ} (local_ranges : Slice AxisRange)
    (shape_memory perm_axes : Slice Std.Usize) (region : Slice AxisRange)
    (stride_out extent_out : Slice Std.Usize) (L : Layout (n + 1)) (r : Region (n + 1))
    (hls : starts local_ranges = List.ofFn L.lo) (hle : ends local_ranges = List.ofFn L.hi)
    (hrs : starts region = List.ofFn r.lo) (hre : ends region = List.ofFn r.hi)
    (hperm : vals perm_axes = permVals L.perm) (hshape : vals shape_memory = List.ofFn L.memExt)
    (hso : stride_out.length = n + 1) (heo : extent_out.length = n + 1)
    (hmax : L.localLen ≤ Usize.max) :
    ∃ res s e, build_region_walk local_ranges shape_memory perm_axes region stride_out
        extent_out = ok (res, s, e) ∧
      (Preflight L r → ∃ summary, res = .Ok summary ∧
        summary.start.val = (regionWalk L r).start ∧
        summary.outer_len.val = (regionWalk L r).outerLen ∧
        summary.run_len.val = (regionWalk L r).runLen ∧
        summary.run_stride.val = (regionWalk L r).runStride ∧
        vals s = List.ofFn (regionWalk L r).stride ∧ vals e = List.ofFn (regionWalk L r).extent ∧
        summary.max_offset.val = (regionWalk L r).start +
          ∑ a, ((regionWalk L r).extent a - 1) * (regionWalk L r).stride a ∧
        summary.max_offset.val < L.localLen) ∧
      (¬ Preflight L r → res = .Err .PreparationFailed ∧ s = stride_out ∧ e = extent_out) := by
  by_cases hpre : Preflight L r
  · obtain ⟨summary, s, e, hrun, h⟩ := build_region_walk_refines_regionWalk local_ranges
      shape_memory perm_axes region stride_out extent_out L r hls hle hrs hre hperm hshape hso
      heo hpre hmax
    exact ⟨_, s, e, hrun, fun _ => ⟨summary, rfl, h⟩, fun h' => absurd hpre h'⟩
  · have hrl : region.length = n + 1 := by rw [← starts_length, hrs, List.length_ofFn]
    have hll : local_ranges.length = n + 1 := by rw [← starts_length, hls, List.length_ofFn]
    have hpl : perm_axes.length = n + 1 := by rw [← vals_length, hperm]; simp [permVals]
    have hsl : shape_memory.length = n + 1 := by rw [← vals_length, hshape, List.length_ofFn]
    have hbad : ∃ a < region.length, ¬((starts local_ranges)[a]! ≤ (starts region)[a]! ∧
        (starts region)[a]! < (ends region)[a]! ∧ (ends region)[a]! ≤ (ends local_ranges)[a]!) := by
      by_contra hall
      push_neg at hall
      have get (a : Fin (n + 1)) := hall a.val (by omega)
      simp only [hls, hle, hrs, hre, list_ofFn_get! _ _ (Fin.isLt _)] at get
      exact hpre ⟨fun a => (get a).1, fun a => (get a).2.2, fun a => (get a).2.1⟩
    exact ⟨_, _, _, build_region_walk_preflight_fail local_ranges shape_memory perm_axes region
      stride_out extent_out (by omega) (by omega) (by omega) (by omega) (by omega) (Or.inl hbad),
      fun h => absurd h hpre, fun _ => ⟨rfl, rfl, rfl⟩⟩

/-- One `advance_region` on a walk: `advance_region_outer` on the walk's extent and stride
slices is `Walk.advance` of the cursor held in the outer counters and the offset, under the
hypotheses of `advance_region_outer_refines_advanceOuter`. -/
theorem advance_region_outer_walk_advance {n : ℕ} (w : Walk n) (cur : Cursor n)
    (extent stride counter : Slice Std.Usize) (offset : Std.Usize) (base : ℕ)
    (he : vals extent = List.ofFn w.extent) (hs : vals stride = List.ofFn w.stride)
    (hcl : counter.length = n + 1)
    (hcnt : ∀ j : Fin n, (vals counter)[j.val + 1]! = cur.counter j)
    (hoff : offset.val = cur.offset)
    (hc : ∀ j, cur.counter j < w.outerExt j)
    (hnext : finColOff n w.outerExt cur.counter + 1 < w.outerLen)
    (ho : cur.offset = base + ∑ j, cur.counter j * w.outerStride j)
    (hbound : base + ∑ j, (w.outerExt j - 1) * w.outerStride j ≤ Usize.max) :
    ∃ next counter', advance_region_outer extent stride counter offset =
        ok (.Ok next, counter') ∧
      next.val = (w.advance cur).offset ∧
      (∀ j : Fin n, (vals counter')[j.val + 1]! = (w.advance cur).counter j) ∧
      (vals counter')[0]! = (vals counter)[0]! := by
  have hel : extent.length = n + 1 := by rw [← vals_length, he, List.length_ofFn]
  have hsl : stride.length = n + 1 := by rw [← vals_length, hs, List.length_ofFn]
  have hE : (fun j : Fin n => (vals extent)[j.val + 1]!) = w.outerExt := funext fun j => by
    rw [he, list_ofFn_get! _ _ (by omega)]; rfl
  have hS : (fun j : Fin n => (vals stride)[j.val + 1]!) = w.outerStride := funext fun j => by
    rw [hs, list_ofFn_get! _ _ (by omega)]; rfl
  have hC : (fun j : Fin n => (vals counter)[j.val + 1]!) = cur.counter := funext hcnt
  have hcur : ({ counter := fun j : Fin n => (vals counter)[j.val + 1]!, offset := offset.val } :
      Cursor n) = cur := by rw [hC, hoff]
  obtain ⟨next, c', hrun, -, hv, hcnt', h0⟩ := advance_region_outer_refines_advanceOuter extent
    stride counter offset base hel hsl hcl
    (fun j => by rw [congrFun hC j, congrFun hE j]; exact hc j)
    (by rw [hE, hC]; exact hnext)
    (by rw [hoff, ho]; exact congrArg (base + ·) (Finset.sum_congr rfl fun j _ => by
      rw [congrFun hC j, congrFun hS j]))
    (by
      calc base + ∑ j : Fin n, ((vals extent)[j.val + 1]! - 1) * (vals stride)[j.val + 1]! =
          base + ∑ j, (w.outerExt j - 1) * w.outerStride j := by simp only [← hE, ← hS]
        _ ≤ Usize.max := hbound)
  rw [hE, hS, hcur] at hv hcnt'
  exact ⟨next, c', hrun, hv, hcnt', h0⟩

end PencilSpec.Impl.Array.Transpose.RegionWalk
