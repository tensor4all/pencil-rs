import Aeneas
import PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold
import PencilSpec.Algorithm.Fft.R2rRequest
import PencilSpec.Impl.FftRouteKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Fft.FftRoute.Axis

/-! Refinement of `fold_dims`, `fold_strides` and `fold_len` to the route model. -/
namespace PencilSpec.Impl.Fft.FftRoute.Fold

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Impl.RefinementCommon
open FftRoute.Axis

/-! ## Stage folds -/

/-- Left-to-right checked `usize` product from `acc`; `none` at the first overflow. -/
def checkedProd (acc : ℕ) : List ℕ → Option ℕ
  | [] => some acc
  | x :: xs => if acc * x ≤ Usize.max then checkedProd (acc * x) xs else none

private lemma checkedProd_eq_mul_prod (l : List ℕ) (a p : ℕ) (h : checkedProd a l = some p) :
    p = a * l.prod := by
  induction l generalizing a with
  | nil => simp only [checkedProd, Option.some.injEq] at h; simp [h]
  | cons x xs ih =>
    simp only [checkedProd] at h
    split at h
    · rw [ih _ h, List.prod_cons, Nat.mul_assoc]
    · exact absurd h (by simp)

theorem checkedProd_eq_prod {l : List ℕ} {p : ℕ} (h : checkedProd 1 l = some p) : p = l.prod := by
  simpa using checkedProd_eq_mul_prod l 1 p h

private lemma checked_product_loop_spec (values : Slice Std.Usize) (e product index : Std.Usize)
    (he : e.val ≤ values.length) :
    checked_product_loop values e product index ⦃ r =>
      checkedProd product.val (((vals values).take e.val).drop index.val) = r.map (·.val) ⦄ := by
  have hmax := Slice.length_ineq values
  wp_usize_loop checked_product_loop body checked_product_loop.body
    measure (fun st : Std.Usize × Std.Usize => e.val - st.2.val)
    inv (fun st => checkedProd product.val (((vals values).take e.val).drop index.val) =
      checkedProd st.1.val (((vals values).take e.val).drop st.2.val))
    as ⟨p, i⟩ hinv if hlt | hge
  · have hil : i.val < values.length := by omega
    wp_idx values i as x hx
    have hdrop : ((vals values).take e.val).drop i.val =
        x.val :: ((vals values).take e.val).drop (i.val + 1) := by
      rw [List.drop_eq_getElem_cons (by rw [List.length_take, vals_length]; omega)]
      simp [hx, vals_getElem]
    wp_checked_mul' hchk | next hnext hle
    · wp_ok (by rw [hinv, hdrop]; simp [checkedProd, not_le.2 hchk])
    · wp_step_i values i as i1 hi1
      wp_ok ⟨by rw [hinv, hdrop]; simp [checkedProd, hle, hnext, hi1], by omega⟩
  · wp_ok (by rw [hinv, List.drop_of_length_le (by simp; omega), checkedProd]; rfl)
  · rfl

theorem fold_dims_spec (ms : Slice Std.Usize) (position extra : Std.Usize) :
    ∃ r, fold_dims ms position extra = ok r ∧
      if ms.length ≤ position.val then r = .Err .PreparationFailed
      else
        match checkedProd 1 ((vals ms).take position.val),
          checkedProd 1 ((vals ms).drop (position.val + 1)) with
        | some lead, some trail =>
          if trail * extra.val ≤ Usize.max then
            ∃ d, r = .Ok d ∧ d.val.map (·.val) =
              [lead, (vals ms)[position.val]!, trail * extra.val]
          else r = .Err .PreparationFailed
        | _, _ => r = .Err .PreparationFailed := by
  apply wp_spec_to_exists
  have hlen := Slice.length_ineq ms
  unfold fold_dims
  by_cases hpos : ms.length ≤ position.val
  · simp only [show position ≥ Slice.len ms by rw [ge_iff_le, UScalar.le_equiv, Slice.len_val]; exact hpos,
      ↓reduceIte, hpos, WP.spec_ok]
  · simp only [show ¬ position ≥ Slice.len ms by rw [ge_iff_le, UScalar.le_equiv, Slice.len_val]; exact hpos,
      ↓reduceIte, hpos]
    wp_bind (checked_product_loop_spec ms position 1#usize 0#usize (by omega)) => o ho
    rw [show checkedProd 1 ((vals ms).take position.val) = o.map (·.val) by simpa using ho]
    cases o with
    | none => simp only [Option.map_none, WP.spec_ok]
    | some lead =>
      simp only [Option.map_some]
      wp_step_i ms position as i1 hi1
      wp_bind (checked_product_loop_spec ms (Slice.len ms) 1#usize i1 (by simp)) => o1 ho1
      rw [show checkedProd 1 ((vals ms).drop (position.val + 1)) = o1.map (·.val) by
        simpa [hi1, vals_take_eq_self ms (le_refl _)] using ho1]
      cases o1 with
      | none => simp only [Option.map_none, WP.spec_ok]
      | some trail =>
        simp only [Option.map_some]
        wp_checked_mul' hchk | t1 ht1 hle
        · wp_ok (by simp [not_le.2 hchk])
        · simp only [hle, ↓reduceIte]
          have : position.val < ms.length := by omega
          wp_idx ms position as x hx
          apply (WP.spec_ok _).2
          exact ⟨_, rfl, by simp [hx, ht1, vals, this]⟩

private lemma prod_drop_ofFn : ∀ {N : ℕ} (f : Fin N → ℕ) (k : ℕ),
    ((List.ofFn f).drop k).prod = ∏ j : Fin N, if k ≤ j.val then f j else 1
  | 0, _, _ => by simp
  | _ + 1, f, 0 => by simp [List.prod_ofFn, Fin.prod_univ_succ]
  | _ + 1, f, k + 1 => by
    rw [List.ofFn_succ, List.drop_succ_cons, prod_drop_ofFn, Fin.prod_univ_succ]
    simp

/-- A successful `fold_dims` is `Algorithm.Fft.DistributedFftRoute.StageFold.foldDims`. -/
theorem fold_dims_refines_foldDims {N : ℕ} (ms : Fin N → ℕ) (p : Fin N) (memory : Slice Std.Usize)
    (position extra : Std.Usize) (hms : vals memory = List.ofFn ms) (hp : position.val = p.val)
    (d : Array Std.Usize 3#usize) (h : fold_dims memory position extra = ok (.Ok d)) :
    (d.val.map (·.val)) = [(PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold.foldDims ms p extra.val).1,
      (PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold.foldDims ms p extra.val).2.1,
      (PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold.foldDims ms p extra.val).2.2] := by
  obtain ⟨r, hr, hs⟩ := fold_dims_spec memory position extra
  rw [h] at hr
  cases Result.ok_injective hr
  have hlen : memory.length = N := by simpa using congrArg List.length hms
  simp only [hp, show ¬ memory.length ≤ p.val by omega, ↓reduceIte, hms] at hs
  split at hs
  · next lead trail hl ht =>
    split_ifs at hs
    obtain ⟨d', hd', hdv⟩ := hs
    cases hd'
    rw [hdv, checkedProd_eq_prod hl, checkedProd_eq_prod ht, List.prod_take_ofFn, prod_drop_ofFn,
      Finset.prod_filter]
    simp [PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold.foldDims,
      PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold.maskBelow,
      PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold.maskAbove]
  · cases hs

private lemma array3_eq (dims : Array Std.Usize 3#usize) : ∃ a b c, dims.val = [a, b, c] := by
  have hl : dims.val.length = 3 := dims.property
  rcases hv : dims.val with _ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨_, _⟩⟩⟩⟩ <;> simp_all

private lemma array3_idx {β : Type} (dims : Array Std.Usize 3#usize) (a b c : Std.Usize)
    (hd : dims.val = [a, b, c]) (i v : Std.Usize) (P : β → Prop) (k : Std.Usize → Result β)
    (hi : i.val < 3) (hv : [a, b, c][i.val] = v) (hk : k v ⦃ P ⦄) :
    Std.bind (Array.index_usize dims i) k ⦃ P ⦄ := by
  wp_bind (Array.index_usize_spec dims i (by simp [hd]; exact hi)) => x hx
  simpa [hx, hd, hv] using hk

local macro "wp_arr3" d:ident a:ident b:ident c:ident hd:ident i:term:max v:ident : tactic =>
  `(tactic| refine array3_idx $d $a $b $c $hd $i $v _ _ (by decide) rfl ?_)

theorem fold_strides_spec (dims : Array Std.Usize 3#usize) :
    ∃ r, fold_strides dims = ok r ∧
      if Isize.max < ((avals dims)[0]! : ℤ) ∨ Isize.max < ((avals dims)[1]! : ℤ) ∨
          Isize.max < ((avals dims)[0]! * (avals dims)[1]! : ℤ)
      then r = .Err .PreparationFailed
      else ∃ s, r = .Ok s ∧ s.val.map (fun x : Std.Isize => x.val) =
        ([1, ((avals dims)[0]! : ℤ), ((avals dims)[0]! * (avals dims)[1]! : ℤ)] : List ℤ) := by
  obtain ⟨B, hImax, hImin, hUmax, hIb, hUb, hB⟩ := platform
  have hmax := hcast_isize_max
  obtain ⟨a, b, c, hd⟩ := array3_eq dims
  apply wp_spec_to_exists
  unfold fold_strides
  wp_arr3 dims a b c hd 0#usize a
  simp only [avals, hd, lift, bind_ok]
  by_cases ha : Isize.max < (a.val : ℤ)
  · simp [show a > IScalar.hcast .Usize core.num.Isize.MAX by rw [gt_iff_lt, UScalar.lt_equiv]; omega, ha]
  · simp only [show ¬ a > IScalar.hcast .Usize core.num.Isize.MAX by rw [gt_iff_lt, UScalar.lt_equiv]; omega, ↓reduceIte]
    wp_arr3 dims a b c hd 1#usize b
    by_cases hb : Isize.max < (b.val : ℤ)
    · simp [show b > IScalar.hcast .Usize core.num.Isize.MAX by rw [gt_iff_lt, UScalar.lt_equiv]; omega, hb]
    · simp only [show ¬ b > IScalar.hcast .Usize core.num.Isize.MAX by rw [gt_iff_lt, UScalar.lt_equiv]; omega,
        ↓reduceIte]
      have hca := hcast_usize_isize a (by omega)
      have hcb := hcast_usize_isize b (by omega)
      have hchk := Isize.checked_mul_bv_spec (UScalar.hcast .Isize a) (UScalar.hcast .Isize b)
      rw [hca, hcb] at hchk
      have hab0 : (0 : ℤ) ≤ (a.val : ℤ) * b.val := Int.mul_nonneg (by omega) (by omega)
      simp only [Isize.checked_mul]
      cases hm : core.num.checked_mul_IScalar (UScalar.hcast .Isize a) (UScalar.hcast .Isize b) with
      | none =>
        rw [hm] at hchk
        simp [show Isize.max < (a.val : ℤ) * b.val by by_contra hc; exact hchk ⟨by omega, by omega⟩]
      | some z =>
        rw [hm] at hchk
        obtain ⟨-, hle, hz, -⟩ := hchk
        simp [ha, hb, not_lt.2 hle, hca, hz]

theorem fold_len_spec (dims : Array Std.Usize 3#usize) :
    ∃ r, fold_len dims = ok r ∧
      match checkedProd 1 (avals dims) with
      | some n => ∃ len, r = .Ok len ∧ len.val = n
      | none => r = .Err .PreparationFailed := by
  obtain ⟨a, b, c, hd⟩ := array3_eq dims
  apply wp_spec_to_exists
  unfold fold_len
  wp_arr3 dims a b c hd 0#usize a
  wp_arr3 dims a b c hd 1#usize b
  simp only [avals, hd, List.map_cons, List.map_nil, checkedProd, Nat.one_mul,
    usize_val_le_max a, ↓reduceIte]
  wp_checked_mul' hab | ab hab' hle
  · wp_ok (by simp [not_le.2 hab])
  · simp only [hle, ↓reduceIte]
    wp_arr3 dims a b c hd 2#usize c
    wp_checked_mul' habc | n hn hle2
    · rw [hab'] at habc; wp_ok (by simp [not_le.2 habc])
    · rw [hab'] at hn hle2; wp_ok (by simp [hle2, hn])

/-- `fold_len_spec`'s checked product is `Algorithm.Fft.R2rRequest.checkedFoldLen`, the
`Fold::len` failure that `r2rRequest_and_prepare_refines_r2rError` excludes. -/
theorem checkedProd_eq_checkedFoldLen (a b c : ℕ) (ha : a ≤ Usize.max) :
    checkedProd 1 [a, b, c] = PencilSpec.Algorithm.Fft.R2rRequest.checkedFoldLen Usize.max (a, b, c) := by
  simp only [checkedProd, Nat.one_mul, ha, ↓reduceIte,
    PencilSpec.Algorithm.Fft.R2rRequest.checkedFoldLen]
  by_cases h1 : a * b ≤ Usize.max <;> by_cases h2 : a * b * c ≤ Usize.max <;> simp [h1, h2]

theorem fold_len_zero_iff (dims : Array Std.Usize 3#usize) (len : Std.Usize)
    (h : fold_len dims = ok (.Ok len)) :
    len.val = 0 ↔ ∃ x ∈ dims.val, x.val = 0 := by
  obtain ⟨a, b, c, hd⟩ := array3_eq dims
  obtain ⟨r, hr, hs⟩ := fold_len_spec dims
  rw [h] at hr
  cases Result.ok_injective hr
  split at hs
  · next n hn =>
    obtain ⟨len', hl', hlen⟩ := hs
    cases hl'
    rw [hlen, checkedProd_eq_prod hn]
    simp [avals, hd]
  · cases hs

/-- Left to right, not zero first: `[usize::MAX, 2, 0]` overflows before the zero. -/
theorem fold_len_left_to_right (dims : Array Std.Usize 3#usize)
    (h : avals dims = [Usize.max, 2, 0]) :
    fold_len dims = ok (.Err .PreparationFailed) := by
  obtain ⟨B, hImax, hImin, hUmax, hIb, hUb, hB⟩ := platform
  obtain ⟨r, hr, hs⟩ := fold_len_spec dims
  rw [h] at hs
  simp only [checkedProd, Nat.one_mul, le_refl, ↓reduceIte,
    show ¬ Usize.max * 2 ≤ Usize.max by omega] at hs
  rw [hr, hs]

/-! ## Coverage finals (#445) -/

/-- `fold_dims` at a slot below `N` (as `Fold::new` passes it): `PreparationFailed` at the first
overflow of the checked products, else `foldDims`. -/
theorem fold_dims_final {N : ℕ} (ms : Fin N → ℕ) (p : Fin N) (memory : Slice Std.Usize)
    (position extra : Std.Usize) (hms : vals memory = List.ofFn ms) (hp : position.val = p.val) :
    ∃ r, fold_dims memory position extra = ok r ∧
      match checkedProd 1 ((vals memory).take position.val),
        checkedProd 1 ((vals memory).drop (position.val + 1)) with
      | some _, some trail =>
        if trail * extra.val ≤ Usize.max then
          ∃ d, r = .Ok d ∧ d.val.map (·.val) =
            [(PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold.foldDims ms p extra.val).1,
              (PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold.foldDims ms p extra.val).2.1,
              (PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold.foldDims ms p extra.val).2.2]
        else r = .Err .PreparationFailed
      | _, _ => r = .Err .PreparationFailed := by
  obtain ⟨r, hr, hs⟩ := fold_dims_spec memory position extra
  have hlen : memory.length = N := by simpa using congrArg List.length hms
  rw [ite_eq_right (by omega)] at hs
  refine ⟨r, hr, ?_⟩
  revert hs
  split
  · intro hs
    split_ifs at hs ⊢
    · obtain ⟨d, rfl, -⟩ := hs
      exact ⟨d, rfl, fold_dims_refines_foldDims ms p memory position extra hms hp d hr⟩
    · exact hs
  · exact id

/-- `fold_len` on every input: `checkedFoldLen` of the three dims, else `PreparationFailed`. -/
theorem fold_len_final (dims : Array Std.Usize 3#usize) :
    ∃ r, fold_len dims = ok r ∧
      match PencilSpec.Algorithm.Fft.R2rRequest.checkedFoldLen Usize.max
          ((avals dims)[0]!, (avals dims)[1]!, (avals dims)[2]!) with
      | some n => ∃ len, r = .Ok len ∧ len.val = n
      | none => r = .Err .PreparationFailed := by
  obtain ⟨a, b, c, hd⟩ := array3_eq dims
  obtain ⟨r, hr, hs⟩ := fold_len_spec dims
  have hav : avals dims = [a.val, b.val, c.val] := by simp [avals, hd]
  rw [hav, checkedProd_eq_checkedFoldLen _ _ _ (usize_val_le_max a)] at hs
  rw [hav]
  exact ⟨r, hr, hs⟩

/-- `Fold::is_empty`: whether any of the three fold extents is zero, which for the dims
`Fold::new` takes from `fold_dims` is `foldEmpty`. -/
theorem fold_is_empty_foldEmpty_final (dims : Array Std.Usize 3#usize) :
    ∃ b, fold_is_empty dims = ok b ∧ (b = true ↔ 0 ∈ avals dims) ∧
      ∀ {N : ℕ} (ms : Fin N → ℕ) (p : Fin N) (extra : ℕ),
        avals dims = [(PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold.foldDims ms p extra).1,
          (PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold.foldDims ms p extra).2.1,
          (PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold.foldDims ms p extra).2.2] →
        (b = true ↔ PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold.foldEmpty ms p extra) := by
  obtain ⟨a, b, c, hd⟩ := array3_eq dims
  have hav : avals dims = [a.val, b.val, c.val] := by simp [avals, hd]
  have hr : fold_is_empty dims = ok (a.val = 0 ∨ b.val = 0 ∨ c.val = 0 : Bool) := by
    apply eq_ok_of_spec
    unfold fold_is_empty
    wp_arr3 dims a b c hd 0#usize a
    by_cases ha : a.val = 0
    · simp [show a = 0#usize from UScalar.eq_of_val_eq ha]
    · simp only [show ¬ a = 0#usize from fun h => ha (by simp [h]), ↓reduceIte]
      wp_arr3 dims a b c hd 1#usize b
      by_cases hb : b.val = 0
      · simp [show b = 0#usize from UScalar.eq_of_val_eq hb, ha]
      · simp only [show ¬ b = 0#usize from fun h => hb (by simp [h]), ↓reduceIte]
        wp_arr3 dims a b c hd 2#usize c
        by_cases hc : c.val = 0
        · simp [show c = 0#usize from UScalar.eq_of_val_eq hc, ha, hb]
        · have hc' : ¬ c = 0#usize := fun h => hc (by simp [h])
          apply (WP.spec_ok _).2
          simp only [hc', decide_false, ha, hb, hc, or_self]
  refine ⟨_, hr, ?_, fun ms p extra hdims => ?_⟩
  · rw [hav]; simp only [decide_eq_true_eq, List.mem_cons, List.not_mem_nil, or_false]
    constructor <;> intro h <;> omega
  · rw [hav] at hdims
    simp only [List.cons.injEq, and_true] at hdims
    obtain ⟨h0, h1, h2⟩ := hdims
    simp [PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold.foldEmpty, ← h0, ← h1, ← h2]

end PencilSpec.Impl.Fft.FftRoute.Fold
