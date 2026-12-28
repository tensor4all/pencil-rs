import Aeneas
import PencilSpec.Algorithm.Fft.DistributedFftRoute.StageRoute
import PencilSpec.Impl.FftRouteKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Fft.FftRoute.Axis

/-! Refinement of `move_to_front_perm` and `route_step_decomp` to the route planner. -/
namespace PencilSpec.Impl.Fft.FftRoute.Step

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Impl.RefinementCommon

/-! ## Route step -/

private lemma count_occurrences_spec (values : Slice Std.Usize) (value : Std.Usize) :
    count_occurrences values value ⦃ c => c.val = (vals values).count value.val ⦄ := by
  have hmax := Slice.length_ineq values
  have hvl : values.length = values.val.length := rfl
  wp_slice_loop count_occurrences count_occurrences_loop body count_occurrences_loop.body
    measure (fun st : Std.Usize × Std.Usize => values.length - st.2.val)
    inv (fun st => st.2.val ≤ values.length ∧
      st.1.val = ((vals values).take st.2.val).count value.val)
    as ⟨c, i⟩ ⟨hi, hc⟩ if hlt | hlt
  · wp_idx values i as x hx
    have htake := hx ▸ vals_take_succ values i.val hlt
    have hcle : ((vals values).take i.val).count value.val ≤ i.val :=
      List.count_le_length.trans (by simp)
    by_cases hxv : x = value
    · simp only [hxv, ↓reduceIte]
      have : c.val < Usize.max := by omega
      wp_add_one c as c1 hc1'
      wp_step_i values i as i1 hi1'
      wp_ok ⟨⟨by omega, by rw [hi1', htake, List.count_append, hc1', hc, hxv]; simp⟩, by omega⟩
    · simp only [hxv, ↓reduceIte, bind_ok]
      wp_step_i values i as i1 hi1'
      wp_ok ⟨⟨by omega, by
        rw [hi1', htake, List.count_append, hc]
        simp [show x.val ≠ value.val from fun h => hxv (UScalar.eq_of_val_eq h)]⟩, by omega⟩
  · wp_ok (by rw [hc, vals_take_eq_self values hlt])

private lemma length_filter_add_count (l : List ℕ) (a : ℕ) :
    (l.filter (· ≠ a)).length + l.count a = l.length := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    by_cases h : x = a
    · simp [h] at ih ⊢
      omega
    · simp [h] at ih ⊢
      omega

private lemma copy_others_spec (prev out : Slice Std.Usize) (axis : Std.Usize)
    (hlen : out.length = prev.length) (hcount : (vals prev).count axis.val = 1)
    (hhead : (vals out).take 1 = [axis.val]) :
    copy_others prev axis out ⦃ o => vals o = axis.val :: (vals prev).filter (· ≠ axis.val) ⦄ := by
  wp_loop copy_others copy_others_loop
    measure (fun st : Slice Std.Usize × Std.Usize × Std.Usize => prev.length - st.2.2.val)
    inv (fun st => st.2.2.val ≤ prev.length ∧ st.1.length = prev.length ∧
      st.2.1.val = 1 + (((vals prev).take st.2.2.val).filter (· ≠ axis.val)).length ∧
      (vals st.1).take st.2.1.val = axis.val :: ((vals prev).take st.2.2.val).filter (· ≠ axis.val))
  · rintro ⟨o, p, i⟩ ⟨hi, ho, hp, htk⟩
    dsimp only at hi ho hp htk ⊢
    unfold copy_others_loop.body
    have hfl := length_filter_add_count (vals prev) axis.val
    have hmax := Slice.length_ineq prev
    have hpl' : prev.length = prev.val.length := rfl
    have hol' : o.length = o.val.length := rfl
    wp_if_lt hlt | hlt
    · wp_idx prev i as x hx
      have htake := hx ▸ vals_take_succ prev i.val hlt
      have hsub : (((vals prev).take (i.val + 1)).filter (· ≠ axis.val)).length ≤
          ((vals prev).filter (· ≠ axis.val)).length :=
        ((List.take_sublist _ _).filter _).length_le
      rw [htake, List.filter_append] at hsub
      by_cases hxa : x.val = axis.val
      · have hf1 : List.filter (fun y => decide (y ≠ axis.val)) [x.val] = [] := by simp [hxa]
        simp only [usize_bne_false hxa, Bool.false_eq_true, ↓reduceIte, bind_ok]
        wp_step_i prev i as i1 hi1'
        wp_ok ⟨⟨by omega, ho, by rw [hi1', htake, List.filter_append, hf1, List.append_nil]; exact hp,
          by rw [hi1', htake, List.filter_append, hf1, List.append_nil]; exact htk⟩, by omega⟩
      · simp only [usize_bne_true hxa, ↓reduceIte]
        have hf1 : List.filter (fun y => decide (y ≠ axis.val)) [x.val] = [x.val] := by simp [hxa]
        have hpl : p.val < o.length := by
          rw [hf1, List.length_append, List.length_singleton] at hsub
          rw [hcount, vals_length] at hfl
          omega
        apply WP.spec_bind (Pₘ := fun r : Slice Std.Usize × Std.Usize =>
          r.1 = o.set p x ∧ r.2.val = p.val + 1)
        · wp_upd o p x as s hs
          wp_bind
            (Usize.add_spec (x := p) (y := 1#usize)
            (by have h2 : p.val < prev.length := ho ▸ hpl
                have h3 : prev.length ≤ Usize.max := hmax
                simp; omega))
            => p1 hp1
          exact (WP.spec_ok _).2 ⟨hs, by simpa using hp1⟩
        rintro ⟨s, p1⟩ ⟨hs, hp1'⟩
        dsimp only at hs hp1' ⊢
        wp_add_one i as i1 hi1'
        wp_ok
        have hpl' : p.val < (vals o).length := by simpa using hpl
        refine ⟨⟨by omega, by simp [hs, ho], ?_, ?_⟩, by omega⟩
        · rw [hi1', htake, List.filter_append, hf1, List.length_append, hp1', hp]
          simp only [List.length_singleton]
          omega
        · rw [hi1', htake, List.filter_append, hf1, hp1', hs]
          simp only [vals, Slice.set_val_eq, List.map_set] at htk hpl' ⊢
          rw [List.take_add_one, List.take_set_of_le (le_refl _), htk,
            List.getElem?_set_self hpl']
          rfl
    · wp_ok
      have hiv : i.val = (vals prev).length := by rw [vals_length]; omega
      rw [hiv, List.take_length] at hp htk
      rw [hcount] at hfl
      have hpo : (vals o).length ≤ p.val := by rw [vals_length] at hfl ⊢; omega
      rw [List.take_of_length_le hpo] at htk
      exact htk
  · refine ⟨by simp, by simpa using hlen, by simp, by simpa using hhead⟩

/-- `move_to_front_perm` on values. -/
theorem move_to_front_perm_spec (prev out : Slice Std.Usize) (axis : Std.Usize) :
    ∃ r out', move_to_front_perm prev axis out = ok (r, out') ∧
      if prev.length ≠ out.length then r = .Err .LengthMismatch ∧ out' = out
      else if (vals prev).count axis.val ≠ 1 then r = .Err .PreparationFailed ∧ out' = out
      else r = .Ok () ∧ vals out' = axis.val :: (vals prev).filter (· ≠ axis.val) := by
  apply wp_spec_to_exists2
  unfold move_to_front_perm
  by_cases hl : prev.length = out.length
  · simp only [slice_len_eq_false hl, Bool.false_eq_true, ↓reduceIte]
    wp_bind (count_occurrences_spec prev axis) => c hc
    by_cases h1 : (vals prev).count axis.val = 1
    · simp only [usize_bne_false (x := c) (y := 1#usize) (by simp [hc, h1]), Bool.false_eq_true, ↓reduceIte]
      have hpos : 0 < out.length := by
        have := List.count_le_length (a := axis.val) (l := vals prev)
        rw [h1, vals_length] at this; omega
      wp_upd out 0#usize axis as o1 ho1
      have hhead : (vals o1).take 1 = [axis.val] := by
        obtain ⟨y, ys, hys⟩ := List.exists_cons_of_length_pos hpos
        simp [ho1, vals, hys]
      wp_bind (copy_others_spec prev o1 axis (by simp [ho1, hl]) h1 hhead) => o2 ho2
      wp_ok (by simp [hl, h1, ho2])
    · simp only [usize_bne_true (x := c) (y := 1#usize) (by simpa [hc] using h1), ↓reduceIte, WP.spec_ok]
      simp [hl, h1]
  · simp only [slice_len_ne_true hl, ↓reduceIte, WP.spec_ok]; simp [hl]

theorem move_to_front_perm_refines_spec {N : ℕ} [NeZero N] (σ : Equiv.Perm (Fin N)) (a : Fin N)
    (prev out : Slice Std.Usize) (axis : Std.Usize)
    (hprev : vals prev = List.ofFn (fun i => (σ i).val)) (haxis : axis.val = a.val)
    (hout : out.length = prev.length) :
    ∃ out', move_to_front_perm prev axis out = ok (.Ok (), out') ∧
      vals out' = List.ofFn (fun i =>
        (PencilSpec.Algorithm.Fft.DistributedFftRoute.StageRoute.moveToFrontPerm σ a i).val) := by
  obtain ⟨r, out', hm, hpost⟩ := move_to_front_perm_spec prev out axis
  have hcount : (vals prev).count axis.val = 1 := by
    rw [hprev, haxis]
    apply List.count_eq_one_of_mem
    · exact List.nodup_ofFn.2 fun i j h => σ.injective (Fin.ext h)
    · exact List.mem_ofFn.2 ⟨σ.symm a, by simp⟩
  have hl : (prev.length ≠ out.length) = False := eq_false (by omega)
  have hc : ((vals prev).count axis.val ≠ 1) = False := eq_false (not_not.2 hcount)
  rw [ite_eq_right_of_eq_false _ _ hl, ite_eq_right_of_eq_false _ _ hc] at hpost
  obtain ⟨rfl, hv⟩ := hpost
  refine ⟨out', hm, ?_⟩
  have e1 : List.ofFn (fun i => (PencilSpec.Algorithm.Fft.DistributedFftRoute.StageRoute.moveToFrontPerm σ a i).val) =
      (List.ofFn (PencilSpec.Algorithm.Fft.DistributedFftRoute.StageRoute.moveToFrontPerm σ a)).map Fin.val :=
    List.map_ofFn.symm
  have e2 : List.ofFn (fun i => (σ i).val) = (List.ofFn σ).map Fin.val := List.map_ofFn.symm
  rw [e1, PencilSpec.Algorithm.Fft.DistributedFftRoute.StageRoute.moveToFrontPerm_spec, List.map_cons, hv, hprev,
    haxis, e2, List.filter_map]
  simp [Function.comp_def, Fin.val_inj]

private lemma all_below_spec (values : Slice Std.Usize) (bound : Std.Usize) :
    all_below values bound ⦃ b => (b = true ↔ ∀ x ∈ vals values, x < bound.val) ⦄ := by
  wp_slice_loop all_below all_below_loop body all_below_loop.body
    measure (fun i : Std.Usize => values.length - i.val)
    inv (fun i => i.val ≤ values.length ∧ ∀ x ∈ (vals values).take i.val, x < bound.val)
    as i ⟨hi, hpre⟩ if hlt | hlt
  · wp_idx values i as x hx
    have htake := hx ▸ vals_take_succ values i.val hlt
    by_cases hge : bound.val ≤ x.val
    · simp only [show x ≥ bound by simpa using hge, ↓reduceIte, WP.spec_ok,
        Bool.false_eq_true, false_iff, not_forall, not_lt]
      exact ⟨x.val, List.mem_of_mem_take (htake ▸ List.mem_append_right _ (List.mem_singleton_self _)), hge⟩
    · simp only [show ¬ x ≥ bound by simpa using hge, ↓reduceIte]
      wp_step_i values i as i1 hi1'
      wp_ok ⟨⟨by omega, fun y hy => by
        rw [hi1', htake] at hy
        rcases List.mem_append.1 hy with hy | hy
        · exact hpre y hy
        · rw [List.mem_singleton.1 hy]; omega⟩, by omega⟩
  · simp only [WP.spec_ok, true_iff]
    rwa [vals_take_eq_self values hlt] at hpre

lemma all_below_cases {β : Type} (s : Slice Std.Usize) (b : Std.Usize)
    (k : Bool → Result β) (P : β → Prop)
    (ht : (∀ a ∈ vals s, a < b.val) → (¬ ∃ a ∈ vals s, b.val ≤ a) → k true ⦃ P ⦄)
    (hf : (∃ a ∈ vals s, b.val ≤ a) → k false ⦃ P ⦄) :
    Std.bind (all_below s b) k ⦃ P ⦄ := by
  wp_bind (all_below_spec s b) => c hc
  by_cases hall : ∀ a ∈ vals s, a < b.val
  · rw [hc.2 hall]; exact ht hall fun ⟨a, ha, hle⟩ => absurd (hall a ha) (by omega)
  · have hex : ∃ a ∈ vals s, b.val ≤ a := by push Not at hall; exact hall
    have hcf : c = false := Bool.eq_false_iff.2 fun h => by
      obtain ⟨a, ha, hle⟩ := hex; exact absurd (hc.1 h a ha) (by omega)
    rw [hcf]; exact hf hex

private lemma find_slot_spec (values : Slice Std.Usize) (value : Std.Usize) :
    find_slot values value ⦃ o => o.map (·.val) = (vals values).idxOf? value.val ⦄ := by
  wp_slice_loop find_slot find_slot_loop body find_slot_loop.body
    measure (fun i : Std.Usize => values.length - i.val)
    inv (fun i => i.val ≤ values.length ∧ value.val ∉ (vals values).take i.val)
    as i ⟨hi, hpre⟩ if hlt | hlt
  · wp_idx values i as x hx
    have htake := hx ▸ vals_take_succ values i.val hlt
    by_cases heq : x.val = value.val
    · simp only [UScalar.eq_of_val_eq heq, ↓reduceIte, WP.spec_ok, Option.map_some]
      symm; rw [List.idxOf?, List.findIdx?_eq_some_iff_getElem]
      refine ⟨by rw [vals_length]; exact hlt, by simp [vals, ← hx, heq], fun j hj hb => hpre ?_⟩
      rw [← beq_iff_eq.1 hb, List.mem_iff_getElem]
      exact ⟨j, by rw [List.length_take, vals_length]; omega, by simp⟩
    · simp only [show ¬ x = value from fun h => heq (h ▸ rfl), ↓reduceIte]
      wp_step_i values i as i1 hi1'
      wp_ok ⟨⟨by omega, by
        rw [hi1', htake, List.mem_append, List.mem_singleton]
        exact fun h => h.elim hpre fun h => heq h.symm⟩, by omega⟩
  · simp only [WP.spec_ok, Option.map_none]
    rw [vals_take_eq_self values hlt] at hpre
    exact (List.idxOf?_eq_none_iff.2 hpre).symm

private lemma first_free_axis_spec (rank : Std.Usize) (decomp : Slice Std.Usize) :
    first_free_axis rank decomp ⦃ o =>
      o.map (·.val) = (List.range rank.val).find? (· ∉ vals decomp) ⦄ := by
  have hrmax := usize_val_le_max rank
  wp_usize_loop first_free_axis first_free_axis_loop body first_free_axis_loop.body
    measure (fun c : Std.Usize => rank.val - c.val)
    inv (fun c => c.val ≤ rank.val ∧ ∀ k < c.val, k ∈ vals decomp)
    as c ⟨hc, hpre⟩ if hlt | hlt
  · wp_bind (find_slot_spec decomp c) => o ho
    cases o with
    | none =>
      simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte, WP.spec_ok,
        Option.map_some]
      have hnot : c.val ∉ vals decomp := List.idxOf?_eq_none_iff.1 (by simpa using ho.symm)
      symm; rw [List.find?_range_eq_some]
      exact ⟨by simpa using hnot, List.mem_range.2 hlt, fun j hj => by simpa using hpre j hj⟩
    | some _ =>
      simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte]
      have hmem : c.val ∈ vals decomp := by
        by_contra h; rw [List.idxOf?_eq_none_iff.2 h] at ho; simp at ho
      have : c.val < Usize.max := by omega
      wp_add_one c as c1 hc1'
      wp_ok ⟨⟨by omega, fun k hk =>
        (Nat.lt_succ_iff_lt_or_eq.1 (by omega : k < c.val + 1)).elim (hpre k) (· ▸ hmem)⟩, by omega⟩
  · simp only [WP.spec_ok, Option.map_none]
    symm; rw [List.find?_range_eq_none]
    exact fun i hi => by simpa using hpre i (by omega)
  · exact ⟨by simp, by simp⟩
/-- `route_step_decomp` on values: `none` is `PreparationFailed`. -/
def stepDecomp (rank stage prevAxis axis : ℕ) (d : List ℕ) : Option (Bool × List ℕ) :=
  if rank ≤ axis ∨ ∃ x ∈ d, rank ≤ x then none
  else
    match d.idxOf? axis with
    | none => some (false, d)
    | some slot =>
      let repl := if stage = 0 then (List.range rank).find? (· ∉ d)
        else if prevAxis < rank ∧ prevAxis ∉ d then some prevAxis else none
      repl.map fun c => (true, d.set slot c)

private lemma stepDecomp_none_of_bad {r s p a : ℕ} {d : List ℕ} (h : r ≤ a ∨ ∃ x ∈ d, r ≤ x) :
    stepDecomp r s p a d = none := ite_eq_left h

private lemma stepDecomp_of_ok {r s p a : ℕ} {d : List ℕ} (ha : a < r) (hd : ∀ x ∈ d, x < r) :
    stepDecomp r s p a d = match d.idxOf? a with
      | none => some (false, d)
      | some slot => (if s = 0 then (List.range r).find? (· ∉ d)
          else if p < r ∧ p ∉ d then some p else none).map fun c => (true, d.set slot c) :=
  ite_eq_right fun h => h.elim (by omega) fun ⟨x, hx, hrx⟩ => absurd (hd x hx) (by omega)

theorem route_step_decomp_spec (rank stage_index axis prev_axis : Std.Usize)
    (decomp : Slice Std.Usize) :
    ∃ r d', route_step_decomp rank stage_index axis prev_axis decomp = ok (r, d') ∧
      match stepDecomp rank.val stage_index.val prev_axis.val axis.val (vals decomp) with
      | none => r = .Err .PreparationFailed ∧ d' = decomp
      | some (b, l) => r = .Ok b ∧ vals d' = l := by
  apply wp_spec_to_exists2
  unfold route_step_decomp
  by_cases hax : rank.val ≤ axis.val
  · simp only [show axis ≥ rank by simpa using hax, ↓reduceIte, WP.spec_ok,
      stepDecomp_none_of_bad (Or.inl hax), and_self]
  simp only [show ¬ axis ≥ rank by simpa using hax, ↓reduceIte]
  refine all_below_cases decomp rank _ _ (fun hall _ => ?_) (fun hex => ?_)
  swap
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, stepDecomp_none_of_bad (Or.inr hex), and_self]
  simp only [↓reduceIte, stepDecomp_of_ok (Nat.lt_of_not_le hax) hall]
  wp_bind (find_slot_spec decomp axis) => o ho
  rw [← ho]
  cases o with
  | none => wp_ok ⟨rfl, rfl⟩
  | some slot =>
    have hslot : slot.val < decomp.length := by
      have h := ho.symm
      rw [List.idxOf?, Option.map_some, List.findIdx?_eq_some_iff_getElem] at h
      obtain ⟨h, -⟩ := h; rwa [vals_length] at h
    have hset (c : Std.Usize) : vals (decomp.set slot c) = (vals decomp).set slot.val c.val := by
      simp only [vals, Slice.set_val_eq, List.map_set]
    simp only [Option.map_some]
    by_cases hs0 : stage_index.val = 0
    · simp only [(usize_eq_zero_iff stage_index).2 hs0, ↓reduceIte]
      wp_bind (first_free_axis_spec rank decomp) => o1 ho1
      rw [← ho1]
      cases o1 with
      | none => wp_ok ⟨rfl, rfl⟩
      | some c =>
        wp_upd decomp slot c as d1 hd1
        wp_ok ⟨rfl, by rw [hd1, hset]⟩
    · simp only [mt (usize_eq_zero_iff stage_index).1 hs0, ↓reduceIte, hs0]
      by_cases hpa : rank.val ≤ prev_axis.val
      · simp only [show prev_axis ≥ rank by simpa using hpa, ↓reduceIte, WP.spec_ok,
          show ¬ (prev_axis.val < rank.val ∧ prev_axis.val ∉ vals decomp) by omega,
          Option.map_none, and_self]
      simp only [show ¬ prev_axis ≥ rank by simpa using hpa, ↓reduceIte]
      wp_bind (find_slot_spec decomp prev_axis) => o1 ho1
      cases o1 with
      | none =>
        have hnm : prev_axis.val ∉ vals decomp := List.idxOf?_eq_none_iff.1 (by simpa using ho1.symm)
        simp only [core.option.Option.is_some, Option.isSome_none, Bool.false_eq_true, ↓reduceIte,
          show prev_axis.val < rank.val ∧ prev_axis.val ∉ vals decomp from ⟨by omega, hnm⟩]
        wp_upd decomp slot prev_axis as d1 hd1
        wp_ok ⟨rfl, by rw [hd1, hset]⟩
      | some _ =>
        have hm : prev_axis.val ∈ vals decomp := by
          by_contra h; rw [List.idxOf?_eq_none_iff.2 h] at ho1; simp at ho1
        simp only [core.option.Option.is_some, Option.isSome_some, ↓reduceIte, WP.spec_ok,
          show ¬ (prev_axis.val < rank.val ∧ prev_axis.val ∉ vals decomp) from fun h => h.2 hm,
          Option.map_none, and_self]

private lemma findIdx?_ofFn {M : ℕ} (f : Fin M → ℕ) (p : ℕ → Bool) :
    (List.ofFn f).findIdx? p = ((List.finRange M).find? fun t => p (f t)).map Fin.val := by
  induction M with
  | zero => simp
  | succ M ih =>
    rw [List.ofFn_succ, List.finRange_succ, List.findIdx?_cons, List.find?_cons,
      ih (fun i => f i.succ), List.find?_map]
    cases p (f 0) <;> simp [Option.map_map, Function.comp_def]

private lemma ofFn_update {N M : ℕ} (f : Fin M → Fin N) (s : Fin M) (c : Fin N) :
    List.ofFn (fun t => (Function.update f s c t).val) =
      (List.ofFn fun t => (f t).val).set s.val c.val := by
  apply List.ext_getElem (by simp)
  intro i h1 h2
  simp only [List.getElem_ofFn, List.getElem_set, Function.update_apply, Fin.ext_iff, eq_comm]
  split_ifs <;> rfl

open PencilSpec.Algorithm.Fft.DistributedFftRoute.StageRoute in
private lemma stepDecomp_routeStep {N M : ℕ} [NeZero N] (pd : Bool) (prev : Option (Fin N))
    (cur : StageLayout N M) (a : Fin N) (stage pv : ℕ)
    (hstage : stage = 0 ↔ prev = none) (hpv : ∀ p ∈ prev, pv = p.val) :
    stepDecomp N stage pv a.val (List.ofFn fun t => (cur.decomp t).val) =
      (routeStep pd prev cur a).map fun s =>
        (s.distributed, List.ofFn fun t => (s.output.decomp t).val) := by
  have hmemv : ∀ c : Fin N,
      (c.val ∈ List.ofFn fun t => (cur.decomp t).val) ↔ c ∈ List.ofFn cur.decomp :=
    fun c => by simp [List.mem_ofFn, Fin.ext_iff]
  have hidx : (List.ofFn fun t => (cur.decomp t).val).idxOf? a.val =
      ((List.finRange M).find? fun t => cur.decomp t = a).map Fin.val := by
    rw [List.idxOf?, findIdx?_ofFn]; congr
  rw [stepDecomp_of_ok a.isLt (fun x hx => by obtain ⟨t, rfl⟩ := List.mem_ofFn.1 hx; exact (cur.decomp t).isLt), hidx]
  unfold routeStep
  cases hslot : (List.finRange M).find? (fun t => cur.decomp t = a) with
  | none => rfl
  | some slot =>
    cases prev with
    | none =>
      have h0 : stage = 0 := hstage.2 rfl
      have hfree : (List.range N).find? (· ∉ List.ofFn fun t => (cur.decomp t).val) =
          (freeAxis cur.decomp).map Fin.val := by
        rw [freeAxis, ← List.map_coe_finRange_eq_range, List.find?_map]
        apply congrArg (Option.map Fin.val)
        apply congrArg (fun q => List.find? q (List.finRange N))
        funext c
        simp [Fin.val_inj]
      simp only [Option.map_some, h0, ↓reduceIte, hfree, Option.none_or]
      cases hf : freeAxis cur.decomp with
      | none => rfl
      | some c =>
        have hc : c ∉ List.ofFn cur.decomp := by simpa using List.find?_some hf
        simp [hc, ofFn_update]
    | some p =>
      have h0 : stage ≠ 0 := fun h => by simpa using hstage.1 h
      have hp : pv = p.val := hpv p rfl
      subst hp
      by_cases hm : p ∈ List.ofFn cur.decomp
      · simp [h0, hm, hmemv]
      · simp [h0, hm, hmemv, ofFn_update]
/-- Exact agreement with one `routeStep` of `buildRouteOrdered`: `stage_index = 0` is
`prev = none`, and `prev_axis` is the previous stage axis otherwise. -/
theorem route_step_decomp_refines_routeStep {N M : ℕ} [NeZero N] (pd : Bool)
    (prev : Option (Fin N)) (cur : PencilSpec.Algorithm.Fft.DistributedFftRoute.StageRoute.StageLayout N M)
    (a : Fin N) (rank stage_index axis prev_axis : Std.Usize) (decomp : Slice Std.Usize)
    (hrank : rank.val = N) (haxis : axis.val = a.val)
    (hstage : stage_index.val = 0 ↔ prev = none)
    (hprevAxis : ∀ p ∈ prev, prev_axis.val = p.val)
    (hdecomp : vals decomp = List.ofFn (fun t => (cur.decomp t).val)) :
    ∃ r d', route_step_decomp rank stage_index axis prev_axis decomp = ok (r, d') ∧
      match PencilSpec.Algorithm.Fft.DistributedFftRoute.StageRoute.routeStep pd prev cur a with
      | none => r = .Err .PreparationFailed ∧ d' = decomp
      | some s => r = .Ok s.distributed ∧ vals d' = List.ofFn (fun t => (s.output.decomp t).val) := by
  obtain ⟨r, d', hm, hpost⟩ := route_step_decomp_spec rank stage_index axis prev_axis decomp
  refine ⟨r, d', hm, ?_⟩
  rw [hdecomp, hrank, haxis, stepDecomp_routeStep pd prev cur a _ _ hstage hprevAxis] at hpost
  cases hs : PencilSpec.Algorithm.Fft.DistributedFftRoute.StageRoute.routeStep pd prev cur a with
  | none =>
    rw [hs] at hpost
    exact hpost
  | some s =>
    rw [hs] at hpost
    exact hpost

/-- Under the route invariants (`M < N`, injective decomposition, previous axis local) the
step succeeds and emits a valid stage. -/
theorem route_step_decomp_refines_spec {N M : ℕ} [NeZero N] (hMN : M < N) (pd : Bool)
    (prev : Option (Fin N)) (cur : PencilSpec.Algorithm.Fft.DistributedFftRoute.StageRoute.StageLayout N M)
    (a : Fin N) (rank stage_index axis prev_axis : Std.Usize) (decomp : Slice Std.Usize)
    (hinj : Function.Injective cur.decomp) (hlocal : ∀ p ∈ prev, ∀ t, cur.decomp t ≠ p)
    (hrank : rank.val = N) (haxis : axis.val = a.val)
    (hstage : stage_index.val = 0 ↔ prev = none)
    (hprevAxis : ∀ p ∈ prev, prev_axis.val = p.val)
    (hdecomp : vals decomp = List.ofFn (fun t => (cur.decomp t).val)) :
    ∃ s d', PencilSpec.Algorithm.Fft.DistributedFftRoute.StageRoute.routeStep pd prev cur a = some s ∧
      PencilSpec.Algorithm.Fft.DistributedFftRoute.StageRoute.StageValid pd s ∧
      route_step_decomp rank stage_index axis prev_axis decomp = ok (.Ok s.distributed, d') ∧
      vals d' = List.ofFn (fun t => (s.output.decomp t).val) := by
  obtain ⟨s, hs, -, -, hv⟩ :=
    PencilSpec.Algorithm.Fft.DistributedFftRoute.StageRoute.routeStep_valid hMN pd prev cur a hinj hlocal
  obtain ⟨r, d', hm, hpost⟩ := route_step_decomp_refines_routeStep pd prev cur a rank stage_index
    axis prev_axis decomp hrank haxis hstage hprevAxis hdecomp
  rw [hs] at hpost
  exact ⟨s, d', hs, hv, hpost.1 ▸ hm, hpost.2⟩

/-! ## Coverage finals (#445) -/

open PencilSpec.Algorithm.Fft.DistributedFftRoute.StageRoute in
/-- One iteration of `build_route_ordered` is `routeStep`: `route_step_decomp` decides the
outcome, the distributed flag and the new decomposition, and with `permute_dims`
`move_to_front_perm` writes the new permutation (the identity otherwise). -/
theorem routeStep_final {N M : ℕ} [NeZero N] (pd : Bool) (prev : Option (Fin N))
    (cur : StageLayout N M) (a : Fin N) (rank stage_index axis prev_axis : Std.Usize)
    (decomp prevAxes out : Slice Std.Usize)
    (hrank : rank.val = N) (haxis : axis.val = a.val)
    (hstage : stage_index.val = 0 ↔ prev = none)
    (hprevAxis : ∀ p ∈ prev, prev_axis.val = p.val)
    (hdecomp : vals decomp = List.ofFn (fun t => (cur.decomp t).val))
    (hperm : vals prevAxes = List.ofFn (fun i => (cur.perm i).val))
    (hout : out.length = prevAxes.length) :
    ∃ r d', route_step_decomp rank stage_index axis prev_axis decomp = ok (r, d') ∧
      match routeStep pd prev cur a with
      | none => r = .Err .PreparationFailed ∧ d' = decomp
      | some s => r = .Ok s.distributed ∧ vals d' = List.ofFn (fun t => (s.output.decomp t).val) ∧
          s.axis = a ∧ s.source = cur ∧
          if pd then ∃ out', move_to_front_perm prevAxes axis out = ok (.Ok (), out') ∧
              vals out' = List.ofFn (fun i => (s.output.perm i).val)
          else s.output.perm = Equiv.refl _ := by
  obtain ⟨r, d', hm, hpost⟩ := route_step_decomp_refines_routeStep pd prev cur a rank stage_index
    axis prev_axis decomp hrank haxis hstage hprevAxis hdecomp
  refine ⟨r, d', hm, ?_⟩
  have hshape : ∀ s, routeStep pd prev cur a = some s → s.axis = a ∧ s.source = cur ∧
      s.output.perm = if pd then moveToFrontPerm cur.perm a else Equiv.refl _ := by
    intro s hs
    unfold routeStep at hs
    cases pd <;> simp only [Bool.false_eq_true, ↓reduceIte] at hs <;>
      repeat' (first | (cases hs; done) | (cases hs; exact ⟨rfl, rfl, by simp⟩) | split at hs)
  cases hs : routeStep pd prev cur a with
  | none => rw [hs] at hpost; exact hpost
  | some s =>
    rw [hs] at hpost
    obtain ⟨hax, hsrc, hp⟩ := hshape s hs
    refine ⟨hpost.1, hpost.2, hax, hsrc, ?_⟩
    cases pd
    · simpa using hp
    · obtain ⟨out', hm', hv⟩ := move_to_front_perm_refines_spec cur.perm a prevAxes out axis hperm
        haxis hout
      simp only [↓reduceIte] at hp ⊢
      exact ⟨out', hm', by rw [hp]; exact hv⟩

open PencilSpec.Algorithm.Fft.DistributedFftRoute.StageRoute in
/-- At stage `0` (`index == 0` in `build_route_ordered`) a local stage axis keeps the
decomposition, and a decomposed one hands its slot to `freeAxis`, or fails without one. -/
theorem route_step_decomp_freeAxis_final {N M : ℕ} [NeZero N] (cur : StageLayout N M) (a : Fin N)
    (rank stage_index axis prev_axis : Std.Usize) (decomp : Slice Std.Usize)
    (hrank : rank.val = N) (haxis : axis.val = a.val) (hstage : stage_index.val = 0)
    (hdecomp : vals decomp = List.ofFn (fun t => (cur.decomp t).val)) :
    ∃ r d', route_step_decomp rank stage_index axis prev_axis decomp = ok (r, d') ∧
      match (List.finRange M).find? (fun t => cur.decomp t = a) with
      | none => r = .Ok false ∧ vals d' = vals decomp
      | some slot =>
        match freeAxis cur.decomp with
        | none => r = .Err .PreparationFailed ∧ d' = decomp
        | some c => r = .Ok true ∧
            vals d' = List.ofFn (fun t => (Function.update cur.decomp slot c t).val) := by
  obtain ⟨r, d', hm, hpost⟩ := route_step_decomp_refines_routeStep false none cur a rank stage_index
    axis prev_axis decomp hrank haxis (by simp [hstage]) (by simp) hdecomp
  refine ⟨r, d', hm, ?_⟩
  unfold routeStep at hpost
  cases hslot : (List.finRange M).find? (fun t => cur.decomp t = a) with
  | none => simp only [hslot] at hpost; exact ⟨hpost.1, hpost.2.trans hdecomp.symm⟩
  | some slot =>
    simp only [hslot, Option.none_or] at hpost
    cases hf : freeAxis cur.decomp with
    | none => simp only [hf] at hpost; exact hpost
    | some c =>
      have hc : c ∉ List.ofFn cur.decomp := by simpa using List.find?_some hf
      simp only [hf, hc, ↓reduceIte] at hpost
      exact hpost

end PencilSpec.Impl.Fft.FftRoute.Step
