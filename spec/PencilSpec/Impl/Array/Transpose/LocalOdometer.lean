import Aeneas
import PencilSpec.Algorithm.Array.Transpose.FusedPlan
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.TransposeKernel
import PencilSpec.Impl.Array.Transpose.Shared
import PencilSpec.Impl.Array.Transpose.LocalCopy

/-! The fused two-offset odometer of the local transpose kernel (`advance_fused` in
`transpose_kernel.rs`) enumerates `Algorithm.Array.Transpose.FusedPlan.fusedOffsetPairs` in order;
`copy_runs`, `copy_tiles`, `fused_copy_block` and `fused_copy` are the ordered writes along it. -/
namespace PencilSpec.Impl.Array.Transpose.LocalOdometer

open Aeneas Aeneas.Std Result
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.TransposeKernel
open PencilSpec.Algorithm.Array.Transpose.FusedPlan
open PencilSpec.Impl.Array.Transpose.LocalCopy
open PencilSpec.Algorithm.Array.RegionWalk.Oblivious

/-! ## Mixed-radix positions of `fusedOffsetPairs` -/

section Radix

/-- Counters `cs` within the extents of `A`. -/
def Valid : List FusedAxis → List ℕ → Prop
  | [], [] => True
  | a :: A, c :: cs => c < a.ext ∧ Valid A cs
  | _, _ => False

/-- Index of the counters in `fusedOffsetPairs A`: the first axis varies fastest. -/
def idx : List FusedAxis → List ℕ → ℕ
  | a :: A, c :: cs => c + a.ext * idx A cs
  | _, _ => 0

/-- The `(source, destination)` offset of the counters. -/
def offs : List FusedAxis → List ℕ → ℕ × ℕ
  | a :: A, c :: cs => ((offs A cs).1 + c * a.srcStride, (offs A cs).2 + c * a.dstStride)
  | _, _ => (0, 0)

/-- The next counters in `fusedOffsetPairs` order, or `none` after the last. -/
def succ : List FusedAxis → List ℕ → Option (List ℕ)
  | a :: A, c :: cs => if c + 1 < a.ext then some ((c + 1) :: cs) else (succ A cs).map (0 :: ·)
  | _, _ => none

/-- Number of positions. -/
def total (A : List FusedAxis) : ℕ := (A.map (·.ext)).prod

lemma length_fusedOffsetPairs (A : List FusedAxis) : (fusedOffsetPairs A).length = total A := by
  induction A with
  | nil => simp [fusedOffsetPairs, total]
  | cons a A ih =>
    simp only [fusedOffsetPairs, total, List.map_cons, List.prod_cons, List.length_flatMap,
      List.length_map, List.length_range]
    rw [List.map_const', List.sum_replicate, ih, smul_eq_mul, total, Nat.mul_comm]

lemma flatMap_getElem? {α β : Type} (xs : List α) (f : α → List β) (e : ℕ)
    (hf : ∀ x ∈ xs, (f x).length = e) (i j : ℕ) (hj : j < e) :
    (xs.flatMap f)[j + e * i]? = xs[i]?.bind fun x => (f x)[j]? := by
  induction xs generalizing i with
  | nil => simp
  | cons x xs ih =>
    have hx := hf x List.mem_cons_self
    rw [List.flatMap_cons]
    cases i with
    | zero => simp [List.getElem?_append_left (show j < (f x).length by omega)]
    | succ i =>
      rw [List.getElem?_append_right (by rw [hx]; nlinarith),
        show j + e * (i + 1) - (f x).length = j + e * i by rw [hx]; ring_nf; omega,
        ih (fun y hy => hf y (List.mem_cons_of_mem _ hy))]
      simp

lemma fop_getElem? : ∀ (A : List FusedAxis) (cs : List ℕ), Valid A cs →
    (fusedOffsetPairs A)[idx A cs]? = some (offs A cs)
  | [], [], _ => by simp [fusedOffsetPairs, idx, offs]
  | a :: A, c :: cs, ⟨hc, hv⟩ => by
    simp only [fusedOffsetPairs, idx, offs]
    rw [flatMap_getElem? _ _ a.ext (fun x _ => by simp) _ _ hc, fop_getElem? A cs hv]
    simp [hc]

lemma idx_lt : ∀ (A : List FusedAxis) (cs : List ℕ), Valid A cs → idx A cs < total A
  | [], [], _ => by simp [idx, total]
  | a :: A, c :: cs, ⟨hc, hv⟩ => by
    have := idx_lt A cs hv
    simp only [idx, total, List.map_cons, List.prod_cons] at this ⊢
    nlinarith

lemma succ_some : ∀ (A : List FusedAxis) (cs cs' : List ℕ), Valid A cs → succ A cs = some cs' →
    Valid A cs' ∧ idx A cs' = idx A cs + 1
  | [], [], _, _, h => by simp [succ] at h
  | a :: A, c :: cs, cs', ⟨hc, hv⟩, h => by
    simp only [succ] at h
    split_ifs at h with hlt
    · cases h; exact ⟨⟨hlt, hv⟩, by simp only [idx]; omega⟩
    · obtain ⟨cs'', h'', rfl⟩ := Option.map_eq_some_iff.mp h
      obtain ⟨hv'', hi''⟩ := succ_some A cs cs'' hv h''
      refine ⟨⟨by omega, hv''⟩, ?_⟩
      simp only [idx, hi'']
      have : c = a.ext - 1 := by omega
      subst this
      rw [Nat.mul_add, Nat.mul_one]; omega
  | [], _ :: _, _, h, _ => h.elim
  | _ :: _, [], _, h, _ => h.elim

lemma succ_none : ∀ (A : List FusedAxis) (cs : List ℕ), Valid A cs → succ A cs = none →
    idx A cs + 1 = total A
  | [], [], _, _ => by simp [idx, total]
  | a :: A, c :: cs, ⟨hc, hv⟩, h => by
    simp only [succ] at h
    split_ifs at h with hlt
    have h' := succ_none A cs hv (Option.map_eq_none_iff.mp h)
    simp only [idx, total, List.map_cons, List.prod_cons] at h' ⊢
    have : c = a.ext - 1 := by omega
    subst this
    rw [← h', Nat.mul_add, Nat.mul_one]; omega
  | [], _ :: _, h, _ => h.elim
  | _ :: _, [], h, _ => h.elim

lemma valid_zeros : ∀ (A : List FusedAxis), (∀ a ∈ A, 0 < a.ext) →
    Valid A (List.replicate A.length 0) ∧ idx A (List.replicate A.length 0) = 0 ∧
      offs A (List.replicate A.length 0) = (0, 0)
  | [], _ => by simp [Valid, idx, offs]
  | a :: A, h => by
    obtain ⟨hv, hi, ho⟩ := valid_zeros A fun b hb => h b (List.mem_cons_of_mem _ hb)
    simp only [List.length_cons, List.replicate_succ, Valid, idx, offs, hi, ho]
    exact ⟨⟨h a List.mem_cons_self, hv⟩, by simp, by simp⟩

lemma valid_length : ∀ (A : List FusedAxis) (cs : List ℕ), Valid A cs → cs.length = A.length
  | [], [], _ => rfl
  | _ :: A, _ :: cs, ⟨_, hv⟩ => by simp [valid_length A cs hv]
  | [], _ :: _, h => h.elim
  | _ :: _, [], h => h.elim

end Radix

/-! ## `advance_fused` -/

section Advance

/-- The axes at plan positions `k ..< k + n` as the odometer sees them: the `skip` axis is held
at its first position. -/
def odoAxes (E S D : List ℕ) (skip k n : ℕ) : List FusedAxis :=
  (List.range' k n).map fun p => ⟨if p = skip then 1 else E[p]!, S[p]!, D[p]!⟩

/-- The counters at positions `k ..< k + n`. -/
def cnt (C : List ℕ) (k n : ℕ) : List ℕ := (List.range' k n).map fun p => C[p]!

lemma odoAxes_succ (E S D : List ℕ) (skip k n : ℕ) :
    odoAxes E S D skip k (n + 1) =
      ⟨if k = skip then 1 else E[k]!, S[k]!, D[k]!⟩ :: odoAxes E S D skip (k + 1) n := by
  simp [odoAxes, List.range'_succ]

lemma cnt_succ (C : List ℕ) (k n : ℕ) : cnt C k (n + 1) = C[k]! :: cnt C (k + 1) n := by
  simp [cnt, List.range'_succ]

lemma cnt_set_below (C : List ℕ) (j x k n : ℕ) (hj : j < k) (hjl : j < C.length) :
    cnt (C.set j x) k n = cnt C k n := by
  simp only [cnt]
  refine List.map_congr_left fun p hp => ?_
  have := (List.mem_range'_1.mp hp).1
  rw [getElem!_set_eq _ _ _ _ hjl, if_neg (by omega)]

lemma advance_loop_spec (rank skip : Std.Usize) (ext ss ds : Slice Std.Usize)
    (hE : ext.length = rank.val) (hS : ss.length = rank.val) (hD : ds.length = rank.val)
    (bs bd : ℕ) (n : ℕ) :
    ∀ (axis s d : Std.Usize) (C : Slice Std.Usize), C.length = rank.val → axis.val + n = rank.val →
      1 ≤ axis.val →
      Valid (odoAxes (vals ext) (vals ss) (vals ds) skip.val axis.val n) (cnt (vals C) axis.val n) →
      s.val = bs + (offs (odoAxes (vals ext) (vals ss) (vals ds) skip.val axis.val n)
        (cnt (vals C) axis.val n)).1 →
      d.val = bd + (offs (odoAxes (vals ext) (vals ss) (vals ds) skip.val axis.val n)
        (cnt (vals C) axis.val n)).2 →
      (∀ cs, Valid (odoAxes (vals ext) (vals ss) (vals ds) skip.val axis.val n) cs →
        bs + (offs (odoAxes (vals ext) (vals ss) (vals ds) skip.val axis.val n) cs).1 ≤ Usize.max ∧
        bd + (offs (odoAxes (vals ext) (vals ss) (vals ds) skip.val axis.val n) cs).2 ≤
          Usize.max) →
      advance_fused_loop rank ext ss ds skip C s d axis ⦃ res =>
        res.2.2.2.length = rank.val ∧ (∀ p < axis.val, (vals res.2.2.2)[p]! = (vals C)[p]!) ∧
        match succ (odoAxes (vals ext) (vals ss) (vals ds) skip.val axis.val n)
            (cnt (vals C) axis.val n) with
        | some cs' => res.1 = true ∧
            res.2.1.val = bs + (offs (odoAxes (vals ext) (vals ss) (vals ds) skip.val axis.val n) cs').1 ∧
            res.2.2.1.val = bd + (offs (odoAxes (vals ext) (vals ss) (vals ds) skip.val axis.val n) cs').2 ∧
            cnt (vals res.2.2.2) axis.val n = cs'
        | none => res.1 = false ∧ res.2.1.val = bs ∧ res.2.2.1.val = bd ∧
            cnt (vals res.2.2.2) axis.val n = List.replicate n 0 ⦄ := by
  induction n with
  | zero =>
    intro axis s d C hC hax _ _ hs hd _
    unfold advance_fused_loop
    apply loop_step
    unfold advance_fused_loop.body
    dsimp only
    rw [if_neg (show ¬ axis < rank by simp only [UScalar.lt_equiv]; omega)]
    simp only [odoAxes, cnt, List.range'_zero, List.map_nil, offs, succ, Nat.add_zero] at hs hd ⊢
    exact (WP.spec_ok _).2 ⟨hC, fun _ _ => rfl, rfl, hs, hd, rfl⟩
  | succ n ih =>
    intro axis s d C hC hax h1 hv hs hd hmax
    have hlt : axis.val < rank.val := by omega
    have hsm := slice_len_le_max C
    rw [odoAxes_succ, cnt_succ] at hv hs hd
    rw [odoAxes_succ] at hmax
    rw [odoAxes_succ, cnt_succ]
    obtain ⟨hc, hv'⟩ := hv
    simp only [offs] at hs hd
    unfold advance_fused_loop
    apply loop_step
    unfold advance_fused_loop.body
    dsimp only
    rw [if_pos (show axis < rank by simp only [UScalar.lt_equiv]; omega)]
    have hCl : axis.val < (vals C).length := by rw [vals_length]; omega
    have hEl : axis.val < ext.length := by omega
    have hSl : axis.val < ss.length := by omega
    have hDl : axis.val < ds.length := by omega
    -- shared facts for the carry into the next position
    have hnext : ∀ (C' : Slice Std.Usize) (s' d' : Std.Usize) (a1 : Std.Usize), C'.length = rank.val →
        a1.val = axis.val + 1 → cnt (vals C') (axis.val + 1) n = cnt (vals C) (axis.val + 1) n →
        s'.val = bs + (offs (odoAxes (vals ext) (vals ss) (vals ds) skip.val (axis.val + 1) n)
          (cnt (vals C) (axis.val + 1) n)).1 →
        d'.val = bd + (offs (odoAxes (vals ext) (vals ss) (vals ds) skip.val (axis.val + 1) n)
          (cnt (vals C) (axis.val + 1) n)).2 →
        (∀ p < axis.val + 1, (vals C')[p]! = if p = axis.val then 0 else (vals C)[p]!) →
        0 < (if axis.val = skip.val then 1 else (vals ext)[axis.val]!) →
        advance_fused_loop rank ext ss ds skip C' s' d' a1 ⦃ res =>
          res.2.2.2.length = rank.val ∧ (∀ p < axis.val, (vals res.2.2.2)[p]! = (vals C)[p]!) ∧
          match (succ (odoAxes (vals ext) (vals ss) (vals ds) skip.val (axis.val + 1) n)
              (cnt (vals C) (axis.val + 1) n)).map (0 :: ·) with
          | some cs' => res.1 = true ∧
              res.2.1.val = bs + (offs (⟨if axis.val = skip.val then 1 else (vals ext)[axis.val]!,
                (vals ss)[axis.val]!, (vals ds)[axis.val]!⟩ ::
                odoAxes (vals ext) (vals ss) (vals ds) skip.val (axis.val + 1) n) cs').1 ∧
              res.2.2.1.val = bd + (offs (⟨if axis.val = skip.val then 1 else (vals ext)[axis.val]!,
                (vals ss)[axis.val]!, (vals ds)[axis.val]!⟩ ::
                odoAxes (vals ext) (vals ss) (vals ds) skip.val (axis.val + 1) n) cs').2 ∧
              (vals res.2.2.2)[axis.val]! :: cnt (vals res.2.2.2) (axis.val + 1) n = cs'
          | none => res.1 = false ∧ res.2.1.val = bs ∧ res.2.2.1.val = bd ∧
              (vals res.2.2.2)[axis.val]! :: cnt (vals res.2.2.2) (axis.val + 1) n =
                List.replicate (n + 1) 0 ⦄ := by
      intro C' s' d' a1 hC' ha1 hcnt hs' hd' hbelow hpos
      have hih := ih a1 s' d' C' hC' (by omega) (by omega) (by rw [ha1, hcnt]; exact hv')
        (by rw [ha1, hcnt]; exact hs') (by rw [ha1, hcnt]; exact hd') (fun cs hcs => by
          rw [ha1] at hcs ⊢
          have := hmax (0 :: cs) ⟨hpos, hcs⟩
          simpa [offs] using this)
      apply WP.spec_mono hih
      rintro ⟨b, rs, rd, rC⟩ ⟨hrl, hrbelow, hr⟩
      rw [ha1, hcnt] at hr
      have hax : (vals rC)[axis.val]! = 0 := by
        rw [hrbelow axis.val (by omega), hbelow axis.val (by omega), if_pos rfl]
      refine ⟨hrl, fun p hp => by
        rw [hrbelow p (by omega), hbelow p (by omega), if_neg (by omega)], ?_⟩
      rw [ha1] at hrbelow
      cases hsc : succ (odoAxes (vals ext) (vals ss) (vals ds) skip.val (axis.val + 1) n)
          (cnt (vals C) (axis.val + 1) n) with
      | none =>
        rw [hsc] at hr
        obtain ⟨hb, hrs, hrd, hcnt'⟩ := hr
        exact ⟨hb, hrs, hrd, by rw [hax, hcnt', List.replicate_succ]⟩
      | some cs'' =>
        rw [hsc] at hr
        obtain ⟨hb, hrs, hrd, hcnt'⟩ := hr
        exact ⟨hb, by rw [hrs]; simp [offs], by rw [hrd]; simp [offs], by rw [hax, hcnt']⟩
    have hrank := usize_val_le_max rank
    have hCv : (vals C)[axis.val]! = (C.val[axis.val]'(by simp only [Slice.length] at hC; omega)).val :=
      vals_get C axis.val (by omega)
    by_cases hskip : axis.val = skip.val
    · have hc0 : (vals C)[axis.val]! = 0 := by rw [if_pos hskip] at hc; dsimp only at hc; omega
      rw [if_neg (show ¬ ((axis != skip) = true) by rw [usize_bne_iff]; omega)]
      have hsucc : succ (⟨if axis.val = skip.val then 1 else (vals ext)[axis.val]!,
          (vals ss)[axis.val]!, (vals ds)[axis.val]!⟩ ::
            odoAxes (vals ext) (vals ss) (vals ds) skip.val (axis.val + 1) n)
          ((vals C)[axis.val]! :: cnt (vals C) (axis.val + 1) n) =
          (succ (odoAxes (vals ext) (vals ss) (vals ds) skip.val (axis.val + 1) n)
            (cnt (vals C) (axis.val + 1) n)).map (0 :: ·) := by
        simp [succ, hskip]
      rw [hsucc]
      wp_add_one axis as a1 ha1
      apply (WP.spec_ok _).2
      dsimp only
      exact hnext C s d a1 hC ha1 rfl (by rw [hs, hc0]; simp) (by rw [hd, hc0]; simp)
        (fun p hp => by split_ifs with h; rw [h, hc0]; rfl) (by simp [hskip])
    · rw [if_pos (show (axis != skip) = true by rw [usize_bne_iff]; omega)]
      simp only [hskip, if_false] at hc hmax ⊢
      wp_bind (Slice.index_usize_spec C axis (by simp only [Slice.length] at hC ⊢; omega)) as cur hcur
      have hcurv : cur.val = (vals C)[axis.val]! := by rw [hCv, hcur]
      have hEv := vals_get ext axis.val hEl
      have hemax := usize_val_le_max (ext.val[axis.val]'(by simp only [Slice.length] at hEl; omega))
      wp_add_one cur as i hi
      wp_bind (Slice.index_usize_spec ext axis (by simp only [Slice.length] at hEl ⊢; omega)) as e he
      have hev : e.val = (vals ext)[axis.val]! := by rw [hEv, he]
      have hSv := vals_get ss axis.val hSl
      have hDv := vals_get ds axis.val hDl
      by_cases hinc : (vals C)[axis.val]! + 1 < (vals ext)[axis.val]!
      · rw [if_pos (show i < e by simp only [UScalar.lt_equiv]; omega)]
        obtain ⟨hmx1, hmx2⟩ := hmax (((vals C)[axis.val]! + 1) :: cnt (vals C) (axis.val + 1) n)
          ⟨hinc, hv'⟩
        simp only [offs, Nat.add_mul, Nat.one_mul] at hmx1 hmx2
        wp_bind (Slice.update_spec C axis i (by simp only [Slice.length] at hC ⊢; omega)) as C1 rfl
        wp_bind (Slice.index_usize_spec ss axis (by simp only [Slice.length] at hSl ⊢; omega)) as sv hsv
        have hsvv : sv.val = (vals ss)[axis.val]! := by rw [hSv, hsv]
        wp_bind (Usize.add_spec (x := s) (y := sv) (by rw [hs, hsvv]; omega)) as i3 hi3
        wp_bind (Slice.index_usize_spec ds axis (by simp only [Slice.length] at hDl ⊢; omega)) as dv hdv
        have hdvv : dv.val = (vals ds)[axis.val]! := by rw [hDv, hdv]
        wp_bind (Usize.add_spec (x := d) (y := dv) (by rw [hd, hdvv]; omega)) as i5 hi5
        wp_ok
        have hsucc : succ (⟨(vals ext)[axis.val]!, (vals ss)[axis.val]!, (vals ds)[axis.val]!⟩ ::
              odoAxes (vals ext) (vals ss) (vals ds) skip.val (axis.val + 1) n)
            ((vals C)[axis.val]! :: cnt (vals C) (axis.val + 1) n) =
            some (((vals C)[axis.val]! + 1) :: cnt (vals C) (axis.val + 1) n) := by
          simp only [succ]; rw [if_pos hinc]
        refine ⟨by simp [hC], fun p hp => ?_, ?_⟩
        · rw [vals_set, getElem!_set_eq _ _ _ _ hCl, if_neg (by omega)]
        · rw [hsucc]
          refine ⟨rfl, ?_, ?_, ?_⟩
          · rw [hi3, hs, hsvv]; simp only [offs]; ring
          · rw [hi5, hd, hdvv]; simp only [offs]; ring
          · rw [vals_set, cnt_succ, getElem!_set_eq _ _ _ _ hCl, if_pos rfl, hi, hcurv,
              cnt_set_below _ _ _ _ _ (by omega) hCl]
      · rw [if_neg (show ¬ (i < e) by simp only [UScalar.lt_equiv]; omega)]
        wp_bind (Slice.index_usize_spec ss axis (by simp only [Slice.length] at hSl ⊢; omega)) as sv hsv
        have hsvv : sv.val = (vals ss)[axis.val]! := by rw [hSv, hsv]
        wp_bind (Usize.mul_spec (x := cur) (y := sv) (by
          rw [hcurv, hsvv]; have := usize_val_le_max s; omega)) as i3 hi3
        wp_bind (Usize.sub_spec (x := s) (y := i3) (by rw [hi3, hs, hcurv, hsvv]; omega))
          as s1 ⟨hs1, -⟩
        wp_bind (Slice.index_usize_spec ds axis (by simp only [Slice.length] at hDl ⊢; omega)) as dv hdv
        have hdvv : dv.val = (vals ds)[axis.val]! := by rw [hDv, hdv]
        wp_bind (Usize.mul_spec (x := cur) (y := dv) (by
          rw [hcurv, hdvv]; have := usize_val_le_max d; omega)) as i5 hi5
        wp_bind (Usize.sub_spec (x := d) (y := i5) (by rw [hi5, hd, hcurv, hdvv]; omega))
          as d1 ⟨hd1, -⟩
        wp_bind (Slice.update_spec C axis 0#usize (by simp only [Slice.length] at hC ⊢; omega)) as C1 rfl
        wp_add_one axis as a1 ha1
        apply (WP.spec_ok _).2
        dsimp only
        have hsucc : succ (⟨(vals ext)[axis.val]!, (vals ss)[axis.val]!, (vals ds)[axis.val]!⟩ ::
              odoAxes (vals ext) (vals ss) (vals ds) skip.val (axis.val + 1) n)
            ((vals C)[axis.val]! :: cnt (vals C) (axis.val + 1) n) =
            (succ (odoAxes (vals ext) (vals ss) (vals ds) skip.val (axis.val + 1) n)
              (cnt (vals C) (axis.val + 1) n)).map (0 :: ·) := by
          simp only [succ]; rw [if_neg hinc]
        rw [hsucc]
        have := hnext (C.set axis 0#usize) s1 d1 a1 (by simp [hC]) ha1
          (by rw [vals_set]; exact cnt_set_below _ _ _ _ _ (by omega) hCl)
          (by rw [hs1, hi3, hs, hcurv, hsvv]; omega) (by rw [hd1, hi5, hd, hcurv, hdvv]; omega)
          (fun p hp => by
            rw [vals_set, getElem!_set_eq _ _ _ _ hCl]
            split_ifs <;> first | rfl | omega)
          (by simp only [hskip, if_false]; omega)
        simp only [hskip, if_false] at this
        exact this

lemma advance_fused_spec (rank skip : Std.Usize) (ext ss ds C : Slice Std.Usize)
    (hE : ext.length = rank.val) (hS : ss.length = rank.val) (hD : ds.length = rank.val)
    (hC : C.length = rank.val) (h1 : 1 ≤ rank.val) (bs bd : ℕ) (s d : Std.Usize)
    (hv : Valid (odoAxes (vals ext) (vals ss) (vals ds) skip.val 1 (rank.val - 1))
      (cnt (vals C) 1 (rank.val - 1)))
    (hs : s.val = bs + (offs (odoAxes (vals ext) (vals ss) (vals ds) skip.val 1 (rank.val - 1))
      (cnt (vals C) 1 (rank.val - 1))).1)
    (hd : d.val = bd + (offs (odoAxes (vals ext) (vals ss) (vals ds) skip.val 1 (rank.val - 1))
      (cnt (vals C) 1 (rank.val - 1))).2)
    (hmax : ∀ cs, Valid (odoAxes (vals ext) (vals ss) (vals ds) skip.val 1 (rank.val - 1)) cs →
      bs + (offs (odoAxes (vals ext) (vals ss) (vals ds) skip.val 1 (rank.val - 1)) cs).1 ≤ Usize.max ∧
      bd + (offs (odoAxes (vals ext) (vals ss) (vals ds) skip.val 1 (rank.val - 1)) cs).2 ≤
        Usize.max) :
    advance_fused rank ext ss ds skip C s d ⦃ res =>
      res.2.length = rank.val ∧ (vals res.2)[0]! = (vals C)[0]! ∧
      match succ (odoAxes (vals ext) (vals ss) (vals ds) skip.val 1 (rank.val - 1))
          (cnt (vals C) 1 (rank.val - 1)) with
      | some cs' => res.1.1 = true ∧
          res.1.2.1.val = bs + (offs (odoAxes (vals ext) (vals ss) (vals ds) skip.val 1 (rank.val - 1)) cs').1 ∧
          res.1.2.2.val = bd + (offs (odoAxes (vals ext) (vals ss) (vals ds) skip.val 1 (rank.val - 1)) cs').2 ∧
          cnt (vals res.2) 1 (rank.val - 1) = cs'
      | none => res.1.1 = false ∧ cnt (vals res.2) 1 (rank.val - 1) = List.replicate (rank.val - 1) 0 ⦄ := by
  unfold advance_fused
  apply WP.spec_bind (advance_loop_spec rank skip ext ss ds hE hS hD bs bd (rank.val - 1) 1#usize s d C
    hC (by simp; omega) (by simp) (by simpa using hv) (by simpa using hs) (by simpa using hd)
    (by simpa using hmax))
  rintro ⟨b, rs, rd, rC⟩ ⟨hrl, hbelow, hr⟩
  simp only [show (1#usize : Std.Usize).val = 1 by simp] at hr hbelow
  wp_ok
  refine ⟨hrl, hbelow 0 Nat.one_pos, ?_⟩
  cases hsc : succ (odoAxes (vals ext) (vals ss) (vals ds) skip.val 1 (rank.val - 1))
      (cnt (vals C) 1 (rank.val - 1)) with
  | none => rw [hsc] at hr; exact ⟨hr.1, hr.2.2.2⟩
  | some cs' => rw [hsc] at hr; exact hr

/-- Counters that are back at their start: zero at position `0` and at positions
`1 ..< 1 + n`. -/
lemma cnt_zero_get (C : List ℕ) (n : ℕ) (h0 : C[0]! = 0) (h : cnt C 1 n = List.replicate n 0) :
    ∀ p < 1 + n, C[p]! = 0 := by
  intro p hp
  rcases Nat.eq_zero_or_pos p with rfl | hp1
  · exact h0
  · have hpn : p - 1 < n := by omega
    have h1 := congrArg (fun l : List ℕ => l[p - 1]?) h
    simp only [cnt, List.getElem?_map, List.getElem?_range' hpn, List.getElem?_replicate, hpn,
      ite_true, Option.map_some, Option.some.injEq] at h1
    rwa [show 1 + 1 * (p - 1) = p by omega] at h1

/-- Writing zero counters back over zero counters leaves zero counters. -/
lemma vals_setSlice_zero (C C2 : Slice Std.Usize) (hC : ∀ p < C.length, (vals C)[p]! = 0)
    (hC2 : ∀ p < C2.length, (vals C2)[p]! = 0) :
    ∀ p < (C.val.setSlice! 0 C2.val).length,
      ((C.val.setSlice! 0 C2.val).map (·.val))[p]! = 0 := by
  intro p hp
  rw [List.length_setSlice!] at hp
  rw [List.map_setSlice!]
  by_cases hp2 : p < C2.val.length
  · rw [List.getElem!_setSlice!_middle _ _ _ _ ⟨Nat.zero_le _, by simpa using hp2,
      by simpa using hp⟩, Nat.sub_zero]
    exact hC2 p hp2
  · rw [List.getElem!_setSlice!_suffix _ _ _ _ (by simp; omega)]
    exact hC p hp

/-- The positions from counter index `p` on. -/
lemma fop_drop_step (A : List FusedAxis) (cs : List ℕ) (hv : Valid A cs) :
    (fusedOffsetPairs A).drop (idx A cs) = offs A cs :: (fusedOffsetPairs A).drop (idx A cs + 1) := by
  have h := fop_getElem? A cs hv
  have hlt : idx A cs < (fusedOffsetPairs A).length := by
    rw [length_fusedOffsetPairs]; exact idx_lt A cs hv
  rw [List.drop_eq_getElem_cons hlt]
  congr 1
  rw [List.getElem?_eq_getElem hlt] at h
  exact Option.some.inj h

lemma fop_drop_last (A : List FusedAxis) (cs : List ℕ) (hv : Valid A cs)
    (hlast : idx A cs + 1 = total A) : (fusedOffsetPairs A).drop (idx A cs + 1) = [] :=
  List.drop_of_length_le (by rw [length_fusedOffsetPairs, hlast])

lemma offs_mem (A : List FusedAxis) (cs : List ℕ) (hv : Valid A cs) :
    offs A cs ∈ fusedOffsetPairs A :=
  List.mem_of_getElem? (fop_getElem? A cs hv)

end Advance

/-! ## Runs and tiles at every odometer position -/

section Loops

variable {T : Type} {inst : core.clone.Clone T}

/-- The runs of `copy_runs` at one odometer position: `inner` runs of `run` elements. -/
def runsAt (run inner iss ids so do_ : ℕ) : List (ℕ × ℕ) :=
  (List.range inner).flatMap fun c => runWrites (so + c * iss) (do_ + c * ids) run

lemma runs_inner_spec (hclone : CloneFromValid inst) (src dst : Slice T)
    (run inner iss ids so do_ : Std.Usize) (hrun : 1 ≤ run.val)
    (hin : ∀ c < inner.val, ∀ k < run.val,
      so.val + c * iss.val + k < src.length ∧ do_.val + c * ids.val + k < dst.length) :
    copy_runs_loop0_loop0 inst src dst run inner iss ids so do_ 0#usize ⦃ d =>
      d.val = writeAll src.val dst.val (runsAt run.val inner.val iss.val ids.val so.val do_.val) ∧
        d.length = dst.length ⦄ := by
  have hsm := slice_len_le_max src
  have hdm := slice_len_le_max dst
  wp_loop copy_runs_loop0_loop0
    measure (fun st : Slice T × Std.Usize => inner.val - st.2.val)
    inv (fun st : Slice T × Std.Usize => st.1.length = dst.length ∧ st.2.val ≤ inner.val ∧
      st.1.val = writeAll src.val dst.val (runsAt run.val st.2.val iss.val ids.val so.val do_.val))
  · rintro ⟨d, c⟩ ⟨hl, hc, hv⟩
    dsimp only at hl hc hv ⊢
    unfold copy_runs_loop0_loop0.body
    by_cases hlt : c.val < inner.val
    · rw [if_pos (show c < inner by simp only [UScalar.lt_equiv]; omega)]
      have h0 := hin c.val hlt 0 hrun
      have hl1 := hin c.val hlt (run.val - 1) (by omega)
      simp only [Nat.add_zero, Slice.length] at h0 hl1 hsm hdm
      wp_bind (Usize.mul_spec (x := c) (y := iss) (by omega)) as i hi
      wp_bind (Usize.add_spec (x := so) (y := i) (by rw [hi]; omega)) as i1 hi1
      wp_bind (Usize.mul_spec (x := c) (y := ids) (by omega)) as i2 hi2
      wp_bind (Usize.add_spec (x := do_) (y := i2) (by rw [hi2]; omega)) as i3 hi3
      have hdl : d.val.length = dst.val.length := hl
      wp_bind (copy_run_spec hclone src d i1 i3 run (by rw [hi1, hi]; simp only [Slice.length]; omega)
        (by rw [hi3, hi2]; simp only [Slice.length]; omega)) as d1 hd1
      have := usize_val_le_max inner
      wp_add_one c as c1 hc1
      wp_ok
      refine ⟨⟨by simp [Slice.length, hd1, hl], by omega, ?_⟩, by omega⟩
      rw [hd1, hv, hc1, ← writeAll_append, runsAt, runsAt, List.range_succ, List.flatMap_append,
        hi1, hi, hi3, hi2]
      simp
    · rw [if_neg (show ¬ (c < inner) by simp only [UScalar.lt_equiv]; omega)]
      wp_ok
      exact ⟨by rw [hv, show c.val = inner.val by omega], hl⟩
  · exact ⟨rfl, Nat.zero_le _, by simp [runsAt]⟩

lemma runs_outer_spec (hclone : CloneFromValid inst) (rank : Std.Usize) (src dst : Slice T)
    (E S D C : Slice Std.Usize) (run inner iss ids : Std.Usize)
    (hE : E.length = rank.val) (hS : S.length = rank.val) (hD : D.length = rank.val)
    (hC : C.length = rank.val) (h1 : 1 ≤ rank.val) (base : ℕ) (hrun : 1 ≤ run.val)
    (hinner : 1 ≤ inner.val)
    (hb : ∀ p ∈ fusedOffsetPairs (odoAxes (vals E) (vals S) (vals D) 1 1 (rank.val - 1)),
      ∀ c < inner.val, ∀ k < run.val,
        base + p.1 + c * iss.val + k < src.length ∧ base + p.2 + c * ids.val + k < dst.length)
    (s d : Std.Usize)
    (hv : Valid (odoAxes (vals E) (vals S) (vals D) 1 1 (rank.val - 1)) (cnt (vals C) 1 (rank.val - 1)))
    (hs : s.val = base + (offs (odoAxes (vals E) (vals S) (vals D) 1 1 (rank.val - 1))
      (cnt (vals C) 1 (rank.val - 1))).1)
    (hd : d.val = base + (offs (odoAxes (vals E) (vals S) (vals D) 1 1 (rank.val - 1))
      (cnt (vals C) 1 (rank.val - 1))).2) :
    copy_runs_loop0 inst rank src dst E S D C run inner iss ids s d ⦃ res =>
      res.1.val = writeAll src.val dst.val
        (((fusedOffsetPairs (odoAxes (vals E) (vals S) (vals D) 1 1 (rank.val - 1))).drop
          (idx (odoAxes (vals E) (vals S) (vals D) 1 1 (rank.val - 1)) (cnt (vals C) 1 (rank.val - 1)))).flatMap
          fun p => runsAt run.val inner.val iss.val ids.val (base + p.1) (base + p.2)) ∧
      res.1.length = dst.length ∧ res.2.length = rank.val ∧ (vals res.2)[0]! = (vals C)[0]! ∧
      cnt (vals res.2) 1 (rank.val - 1) = List.replicate (rank.val - 1) 0 ⦄ := by
  set A := odoAxes (vals E) (vals S) (vals D) 1 1 (rank.val - 1) with hA
  set g : ℕ × ℕ → List (ℕ × ℕ) :=
    fun p => runsAt run.val inner.val iss.val ids.val (base + p.1) (base + p.2) with hg
  set target := writeAll src.val dst.val
    (((fusedOffsetPairs A).drop (idx A (cnt (vals C) 1 (rank.val - 1)))).flatMap g) with htarget
  have hmax : ∀ cs, Valid A cs → base + (offs A cs).1 ≤ Usize.max ∧ base + (offs A cs).2 ≤ Usize.max :=
    fun cs hcs => by
      have := hb _ (offs_mem A cs hcs) 0 hinner 0 hrun
      have h1 := slice_len_le_max src
      have h2 := slice_len_le_max dst
      simp only [Nat.zero_mul, Nat.add_zero] at this
      omega
  wp_loop copy_runs_loop0
    measure (fun st : Slice T × Slice Std.Usize × Std.Usize × Std.Usize =>
      total A - idx A (cnt (vals st.2.1) 1 (rank.val - 1)))
    inv (fun st : Slice T × Slice Std.Usize × Std.Usize × Std.Usize =>
      st.2.1.length = rank.val ∧ st.1.length = dst.length ∧ Valid A (cnt (vals st.2.1) 1 (rank.val - 1)) ∧
      st.2.2.1.val = base + (offs A (cnt (vals st.2.1) 1 (rank.val - 1))).1 ∧
      st.2.2.2.val = base + (offs A (cnt (vals st.2.1) 1 (rank.val - 1))).2 ∧
      writeAll src.val st.1.val
        (((fusedOffsetPairs A).drop (idx A (cnt (vals st.2.1) 1 (rank.val - 1)))).flatMap g) = target ∧
      (vals st.2.1)[0]! = (vals C)[0]!)
  · rintro ⟨dc, Cc, sc, dcc⟩ ⟨hCl, hdl, hvc, hsc, hdc, hw, hc0⟩
    dsimp only at hCl hdl hvc hsc hdc hw ⊢
    unfold copy_runs_loop0.body
    have hmem := offs_mem A _ hvc
    wp_bind (runs_inner_spec hclone src dc run inner iss ids sc dcc hrun (fun c hc k hk => by
      have := hb _ hmem c hc k hk
      rw [hsc, hdc, hdl]; exact this)) as d1 ⟨hd1, hd1l⟩
    wp_bind (advance_fused_spec rank 1#usize E S D Cc hE hS hD hCl h1 base base sc dcc hvc hsc hdc hmax)
      as ⟨⟨more, ns, nd⟩, C1⟩ ⟨hC1l, hC10, hadv⟩
    rw [show (1#usize : Std.Usize).val = 1 by simp, ← hA] at hadv
    have hstep := fop_drop_step A _ hvc
    cases hsucc : succ A (cnt (vals Cc) 1 (rank.val - 1)) with
    | none =>
      rw [hsucc] at hadv
      obtain ⟨hmore, hzero⟩ := hadv
      dsimp only at hmore hzero
      simp only [hmore, Bool.false_eq_true, ↓reduceIte]
      wp_ok
      refine ⟨?_, by rw [hd1l, hdl], hC1l, by rw [hC10, hc0], hzero⟩
      rw [← hw, hstep, fop_drop_last A _ hvc (succ_none A _ hvc hsucc), List.flatMap_cons,
        List.flatMap_nil, List.append_nil, hd1, hg]
      simp only [hsc, hdc]
    | some cs' =>
      rw [hsucc] at hadv
      obtain ⟨hmore, hns, hnd, hcnt⟩ := hadv
      dsimp only at hmore hns hnd hcnt
      simp only [hmore, ↓reduceIte]
      wp_ok
      obtain ⟨hv', hi'⟩ := succ_some A _ cs' hvc hsucc
      refine ⟨⟨hC1l, by rw [hd1l, hdl], by rw [hcnt]; exact hv', by rw [hcnt]; exact hns,
        by rw [hcnt]; exact hnd, ?_, by rw [hC10, hc0]⟩, ?_⟩
      · rw [hcnt, hi', ← hw, hstep, List.flatMap_cons, writeAll_append, hd1, hg]
        simp only [hsc, hdc]
      · rw [hcnt, hi']
        have := idx_lt A cs' hv'
        omega
  · exact ⟨hC, rfl, hv, hs, hd, rfl, rfl⟩

/-- The tile of `copy_tiles` at one odometer position. -/
def tilesAt (scs drs rows cols so do_ : ℕ) : List (ℕ × ℕ) :=
  tileWrites so do_ scs drs (obliviousVisit 0 rows 0 cols)

lemma tiles_loop_spec (hclone : CloneFromValid inst) (rank unit : Std.Usize) (src dst : Slice T)
    (stack E S D C : Slice Std.Usize) (cols scs rows drs : Std.Usize)
    (hE : E.length = rank.val) (hS : S.length = rank.val) (hD : D.length = rank.val)
    (hC : C.length = rank.val) (h1 : 1 ≤ rank.val) (base : ℕ)
    (hrows : 1 ≤ rows.val) (hcols : 1 ≤ cols.val) (hprod : rows.val * cols.val ≤ Usize.max)
    (hstack : cols.val ≤ 16 ∨ 240 ≤ stack.length)
    (hb : ∀ p ∈ fusedOffsetPairs (odoAxes (vals E) (vals S) (vals D) unit.val 1 (rank.val - 1)),
      ∀ r < rows.val, ∀ c < cols.val,
        base + p.1 + r + c * scs.val < src.length ∧ base + p.2 + r * drs.val + c < dst.length)
    (s d : Std.Usize)
    (hv : Valid (odoAxes (vals E) (vals S) (vals D) unit.val 1 (rank.val - 1))
      (cnt (vals C) 1 (rank.val - 1)))
    (hs : s.val = base + (offs (odoAxes (vals E) (vals S) (vals D) unit.val 1 (rank.val - 1))
      (cnt (vals C) 1 (rank.val - 1))).1)
    (hd : d.val = base + (offs (odoAxes (vals E) (vals S) (vals D) unit.val 1 (rank.val - 1))
      (cnt (vals C) 1 (rank.val - 1))).2) :
    copy_tiles_loop inst rank unit stack src dst E S D C cols scs rows drs s d ⦃ res =>
      res.2.1.val = writeAll src.val dst.val
        (((fusedOffsetPairs (odoAxes (vals E) (vals S) (vals D) unit.val 1 (rank.val - 1))).drop
          (idx (odoAxes (vals E) (vals S) (vals D) unit.val 1 (rank.val - 1))
            (cnt (vals C) 1 (rank.val - 1)))).flatMap
          fun p => tilesAt scs.val drs.val rows.val cols.val (base + p.1) (base + p.2)) ∧
      res.2.1.length = dst.length ∧ res.2.2.length = rank.val ∧ (vals res.2.2)[0]! = (vals C)[0]! ∧
      cnt (vals res.2.2) 1 (rank.val - 1) = List.replicate (rank.val - 1) 0 ⦄ := by
  set A := odoAxes (vals E) (vals S) (vals D) unit.val 1 (rank.val - 1) with hA
  set g : ℕ × ℕ → List (ℕ × ℕ) :=
    fun p => tilesAt scs.val drs.val rows.val cols.val (base + p.1) (base + p.2) with hg
  set target := writeAll src.val dst.val
    (((fusedOffsetPairs A).drop (idx A (cnt (vals C) 1 (rank.val - 1)))).flatMap g) with htarget
  have hmax : ∀ cs, Valid A cs → base + (offs A cs).1 ≤ Usize.max ∧ base + (offs A cs).2 ≤ Usize.max :=
    fun cs hcs => by
      have := hb _ (offs_mem A cs hcs) 0 hrows 0 hcols
      have h1 := slice_len_le_max src
      have h2 := slice_len_le_max dst
      simp only [Nat.zero_mul, Nat.add_zero] at this
      omega
  wp_loop copy_tiles_loop
    measure (fun st : Slice Std.Usize × Slice T × Slice Std.Usize × Std.Usize × Std.Usize =>
      total A - idx A (cnt (vals st.2.2.1) 1 (rank.val - 1)))
    inv (fun st : Slice Std.Usize × Slice T × Slice Std.Usize × Std.Usize × Std.Usize =>
      st.1.length = stack.length ∧ st.2.2.1.length = rank.val ∧ st.2.1.length = dst.length ∧
      Valid A (cnt (vals st.2.2.1) 1 (rank.val - 1)) ∧
      st.2.2.2.1.val = base + (offs A (cnt (vals st.2.2.1) 1 (rank.val - 1))).1 ∧
      st.2.2.2.2.val = base + (offs A (cnt (vals st.2.2.1) 1 (rank.val - 1))).2 ∧
      writeAll src.val st.2.1.val
        (((fusedOffsetPairs A).drop (idx A (cnt (vals st.2.2.1) 1 (rank.val - 1)))).flatMap g) = target ∧
      (vals st.2.2.1)[0]! = (vals C)[0]!)
  · rintro ⟨stc, dc, Cc, sc, dcc⟩ ⟨hstl, hCl, hdl, hvc, hsc, hdc, hw, hc0⟩
    dsimp only at hstl hCl hdl hvc hsc hdc hw ⊢
    unfold copy_tiles_loop.body
    have hmem := offs_mem A _ hvc
    wp_bind (copy_oblivious_spec hclone src dc sc dcc scs drs rows cols stc hrows hcols hprod
      (by rw [hstl]; exact hstack) (fun r hr c hc => by
        have := hb _ hmem r hr c hc
        rw [hsc, hdc, hdl]; exact this)) as ⟨d1, st1⟩ ⟨hd1, hst1⟩
    wp_bind (advance_fused_spec rank unit E S D Cc hE hS hD hCl h1 base base sc dcc hvc hsc hdc hmax)
      as ⟨⟨more, ns, nd⟩, C1⟩ ⟨hC1l, hC10, hadv⟩
    rw [← hA] at hadv
    have hstep := fop_drop_step A _ hvc
    have hd1l : d1.length = dst.length := by
      have := congrArg List.length hd1; simp only [length_writeAll] at this
      simp only [Slice.length] at hdl ⊢; omega
    cases hsucc : succ A (cnt (vals Cc) 1 (rank.val - 1)) with
    | none =>
      rw [hsucc] at hadv
      obtain ⟨hmore, hzero⟩ := hadv
      dsimp only at hmore hzero
      simp only [hmore, Bool.false_eq_true, ↓reduceIte]
      wp_ok
      refine ⟨?_, hd1l, hC1l, by rw [hC10, hc0], hzero⟩
      rw [← hw, hstep, fop_drop_last A _ hvc (succ_none A _ hvc hsucc), List.flatMap_cons,
        List.flatMap_nil, List.append_nil, hd1, hg]
      simp only [hsc, hdc, tilesAt]
    | some cs' =>
      rw [hsucc] at hadv
      obtain ⟨hmore, hns, hnd, hcnt⟩ := hadv
      dsimp only at hmore hns hnd hcnt
      simp only [hmore, ↓reduceIte]
      wp_ok
      obtain ⟨hv', hi'⟩ := succ_some A _ cs' hvc hsucc
      refine ⟨⟨by rw [hst1, hstl], hC1l, hd1l, by rw [hcnt]; exact hv', by rw [hcnt]; exact hns,
        by rw [hcnt]; exact hnd, ?_, by rw [hC10, hc0]⟩, ?_⟩
      · rw [hcnt, hi', ← hw, hstep, List.flatMap_cons, writeAll_append, hd1, hg]
        simp only [hsc, hdc, tilesAt]
      · rw [hcnt, hi']
        have := idx_lt A cs' hv'
        omega
  · exact ⟨rfl, hC, rfl, hv, hs, hd, rfl, rfl⟩

end Loops

/-! ## The block copies on the plan's slices -/

section Block

variable {T : Type} {inst : core.clone.Clone T}

lemma vals_of_slice (s s1 : Slice Std.Usize) (r : ℕ) (h : s1.val = s.val.slice 0 r) :
    vals s1 = (vals s).take r := by
  simp [vals, h, List.map_take]

lemma getElem!_take' (l : List ℕ) (r p : ℕ) (hp : p < r) : (l.take r)[p]! = l[p]! := by
  simp only [List.getElem!_eq_getElem?_getD, List.getElem?_take, hp, ↓reduceIte]

lemma odoAxes_take (E S D : List ℕ) (skip k n r : ℕ) (h : k + n ≤ r) :
    odoAxes (E.take r) (S.take r) (D.take r) skip k n = odoAxes E S D skip k n := by
  simp only [odoAxes]
  refine List.map_congr_left fun p hp => ?_
  have := List.mem_range'_1.mp hp
  rw [getElem!_take' _ _ _ (by omega), getElem!_take' _ _ _ (by omega), getElem!_take' _ _ _ (by omega)]

lemma cnt_take (C : List ℕ) (k n r : ℕ) (h : k + n ≤ r) : cnt (C.take r) k n = cnt C k n := by
  simp only [cnt]
  refine List.map_congr_left fun p hp => ?_
  have := List.mem_range'_1.mp hp
  rw [getElem!_take' _ _ _ (by omega)]

lemma odo_zero (E S D : List ℕ) (C : List ℕ) (skip n : ℕ) (hC : ∀ p, 1 ≤ p → p < 1 + n → C[p]! = 0)
    (hE : ∀ p, 1 ≤ p → p < 1 + n → p ≠ skip → 1 ≤ E[p]!) :
    Valid (odoAxes E S D skip 1 n) (cnt C 1 n) ∧ offs (odoAxes E S D skip 1 n) (cnt C 1 n) = (0, 0) ∧
      idx (odoAxes E S D skip 1 n) (cnt C 1 n) = 0 := by
  have hz : cnt C 1 n = List.replicate (odoAxes E S D skip 1 n).length 0 := by
    simp only [cnt, odoAxes, List.length_map, List.length_range']
    apply List.ext_getElem (by simp)
    intro i h1 h2
    simp only [List.getElem_map, List.getElem_range', List.getElem_replicate]
    simp only [List.length_map, List.length_range'] at h1
    exact hC _ (by omega) (by omega)
  obtain ⟨hv, hi, ho⟩ := valid_zeros (odoAxes E S D skip 1 n) (fun a ha => by
    simp only [odoAxes, List.mem_map, List.mem_range'_1] at ha
    obtain ⟨p, ⟨hp1, hp2⟩, rfl⟩ := ha
    by_cases hps : p = skip
    · simp [hps]
    · simp only [hps, if_false]; exact hE p hp1 hp2 hps)
  rw [hz]
  exact ⟨hv, ho, hi⟩

/-- `copy_runs` writes the leading-axis runs at every position of axis 1 and of the odometer
over the remaining axes. -/
lemma copy_runs_spec (hclone : CloneFromValid inst) (rank : Std.Usize) (E S D C : Slice Std.Usize)
    (src dst : Slice T) (base : Std.Usize) (h2 : 2 ≤ rank.val) (hE : rank.val ≤ E.length)
    (hS : rank.val ≤ S.length) (hD : rank.val ≤ D.length) (hC : rank.val ≤ C.length)
    (hz : ∀ p < C.length, (vals C)[p]! = 0) (hext : ∀ p < rank.val, 1 ≤ (vals E)[p]!)
    (hb : ∀ p ∈ fusedOffsetPairs (odoAxes (vals E) (vals S) (vals D) 1 1 (rank.val - 1)),
      ∀ c < (vals E)[1]!, ∀ k < (vals E)[0]!,
        base.val + p.1 + c * (vals S)[1]! + k < src.length ∧
          base.val + p.2 + c * (vals D)[1]! + k < dst.length) :
    copy_runs inst rank E S D C src dst base ⦃ res =>
      res.2.val = writeAll src.val dst.val
        ((fusedOffsetPairs (odoAxes (vals E) (vals S) (vals D) 1 1 (rank.val - 1))).flatMap
          fun p => runsAt (vals E)[0]! (vals E)[1]! (vals S)[1]! (vals D)[1]! (base.val + p.1)
            (base.val + p.2)) ∧
      res.2.length = dst.length ∧ res.1.length = C.length ∧ ∀ p < res.1.length, (vals res.1)[p]! = 0 ⦄ := by
  unfold copy_runs
  have hr := usize_val_le_max rank
  wp_bind (core.slice.index.SliceIndexRangeToUsizeSlice.index.step_spec ⟨rank⟩ E (by simpa using hE))
    as E1 ⟨hE1, hE1l⟩
  wp_bind (core.slice.index.SliceIndexRangeToUsizeSlice.index.step_spec ⟨rank⟩ S (by simpa using hS))
    as S1 ⟨hS1, hS1l⟩
  wp_bind (core.slice.index.SliceIndexRangeToUsizeSlice.index.step_spec ⟨rank⟩ D (by simpa using hD))
    as D1 ⟨hD1, hD1l⟩
  wp_bind (core.slice.index.SliceIndexRangeToUsizeSlice.index_mut.step_spec ⟨rank⟩ C (by simpa using hC))
    as ⟨C1, back⟩ ⟨hC1, hC1l, hback⟩
  simp only at hE1 hE1l hS1 hS1l hD1 hD1l hC1 hC1l hback
  rw [List.slice_zero_j] at hE1 hS1 hD1 hC1
  have vE := vals_of_slice E E1 rank.val (by simpa using hE1)
  have vS := vals_of_slice S S1 rank.val (by simpa using hS1)
  have vD := vals_of_slice D D1 rank.val (by simpa using hD1)
  have vC := vals_of_slice C C1 rank.val (by simpa using hC1)
  have hA : odoAxes (vals E1) (vals S1) (vals D1) 1 1 (rank.val - 1) =
      odoAxes (vals E) (vals S) (vals D) 1 1 (rank.val - 1) := by
    rw [vE, vS, vD, odoAxes_take _ _ _ _ _ _ _ (by omega)]
  wp_bind (Slice.index_usize_spec E1 0#usize (by have := hE1l; simp only [Slice.length] at this ⊢; simp; omega)) as run hrun
  wp_bind (Slice.index_usize_spec E1 1#usize (by have := hE1l; simp only [Slice.length] at this ⊢; simp; omega)) as inner hinner
  wp_bind (Slice.index_usize_spec S1 1#usize (by have := hS1l; simp only [Slice.length] at this ⊢; simp; omega)) as iss hiss
  wp_bind (Slice.index_usize_spec D1 1#usize (by have := hD1l; simp only [Slice.length] at this ⊢; simp; omega)) as ids hids
  have e0 : (0#usize : Std.Usize).val = 0 := by simp
  have e1 : (1#usize : Std.Usize).val = 1 := by simp
  have hrunv : run.val = (vals E)[0]! := by
    have := vals_get E1 (0#usize).val (by have := hE1l; simp only [Slice.length] at this ⊢; simp; omega)
    rw [hrun, ← this, e0, vE, getElem!_take' _ _ _ (by omega)]
  have hinnerv : inner.val = (vals E)[1]! := by
    have := vals_get E1 (1#usize).val (by have := hE1l; simp only [Slice.length] at this ⊢; simp; omega)
    rw [hinner, ← this, e1, vE, getElem!_take' _ _ _ (by omega)]
  have hissv : iss.val = (vals S)[1]! := by
    have := vals_get S1 (1#usize).val (by have := hS1l; simp only [Slice.length] at this ⊢; simp; omega)
    rw [hiss, ← this, e1, vS, getElem!_take' _ _ _ (by omega)]
  have hidsv : ids.val = (vals D)[1]! := by
    have := vals_get D1 (1#usize).val (by have := hD1l; simp only [Slice.length] at this ⊢; simp; omega)
    rw [hids, ← this, e1, vD, getElem!_take' _ _ _ (by omega)]
  obtain ⟨hv0, ho0, hi0⟩ := odo_zero (vals E1) (vals S1) (vals D1) (vals C1) 1 (rank.val - 1)
    (fun p hp1 hp2 => by
      rw [vC, getElem!_take' _ _ _ (by omega)]; exact hz p (by omega))
    (fun p hp1 hp2 _ => by rw [vE, getElem!_take' _ _ _ (by omega)]; exact hext p (by omega))
  have hcntC : cnt (vals C1) 1 (rank.val - 1) = cnt (vals C) 1 (rank.val - 1) := by
    rw [vC, cnt_take _ _ _ _ (by omega)]
  wp_bind (runs_outer_spec hclone rank src dst E1 S1 D1 C1 run inner iss ids hE1l hS1l hD1l hC1l
    (by omega) base.val (by rw [hrunv]; exact hext 0 (by omega))
    (by rw [hinnerv]; exact hext 1 (by omega))
    (by rw [hA, hrunv, hinnerv, hissv, hidsv]; exact hb) base base hv0
    (by rw [ho0]; simp) (by rw [ho0]; simp)) as ⟨d1, C2⟩ ⟨hd1, hd1l, hC2l, hC20, hC2z⟩
  wp_ok
  refine ⟨?_, hd1l, by simp [Slice.length, hback], fun p hp => ?_⟩
  · rw [hd1, hi0, List.drop_zero, hA, hrunv, hinnerv, hissv, hidsv]
  · have hz2 : ∀ q < C2.length, (vals C2)[q]! = 0 := fun q hq =>
      cnt_zero_get (vals C2) (rank.val - 1)
        (by rw [hC20, vC, getElem!_take' _ _ _ (by omega)]; exact hz 0 (by omega)) hC2z q
        (by rw [hC2l] at hq; omega)
    have := vals_setSlice_zero C C2 hz hz2 p (by simpa [Slice.length, hback] using hp)
    simpa [vals, hback] using this

/-- `copy_tiles` writes the 2D tile of axes `0` and `unit` at every odometer position of the
other axes. -/
lemma copy_tiles_spec (hclone : CloneFromValid inst) (rank unit : Std.Usize)
    (E S D C stack : Slice Std.Usize) (src dst : Slice T) (base : Std.Usize) (h2 : 2 ≤ rank.val)
    (hu1 : 1 ≤ unit.val) (hu : unit.val < rank.val) (hE : rank.val ≤ E.length)
    (hS : rank.val ≤ S.length) (hD : rank.val ≤ D.length) (hC : rank.val ≤ C.length)
    (hz : ∀ p < C.length, (vals C)[p]! = 0) (hext : ∀ p < rank.val, 1 ≤ (vals E)[p]!)
    (hprod : (vals E)[unit.val]! * (vals E)[0]! ≤ Usize.max)
    (hstack : (vals E)[0]! ≤ 16 ∨ 240 ≤ stack.length)
    (hb : ∀ p ∈ fusedOffsetPairs (odoAxes (vals E) (vals S) (vals D) unit.val 1 (rank.val - 1)),
      ∀ r < (vals E)[unit.val]!, ∀ c < (vals E)[0]!,
        base.val + p.1 + r + c * (vals S)[0]! < src.length ∧
          base.val + p.2 + r * (vals D)[unit.val]! + c < dst.length) :
    copy_tiles inst rank E S D unit C stack src dst base ⦃ res =>
      res.2.2.val = writeAll src.val dst.val
        ((fusedOffsetPairs (odoAxes (vals E) (vals S) (vals D) unit.val 1 (rank.val - 1))).flatMap
          fun p => tilesAt (vals S)[0]! (vals D)[unit.val]! (vals E)[unit.val]! (vals E)[0]!
            (base.val + p.1) (base.val + p.2)) ∧
      res.2.2.length = dst.length ∧ res.1.length = C.length ∧ ∀ p < res.1.length, (vals res.1)[p]! = 0 ⦄ := by
  unfold copy_tiles
  have hr := usize_val_le_max rank
  wp_bind (core.slice.index.SliceIndexRangeToUsizeSlice.index.step_spec ⟨rank⟩ E (by simpa using hE))
    as E1 ⟨hE1, hE1l⟩
  wp_bind (core.slice.index.SliceIndexRangeToUsizeSlice.index.step_spec ⟨rank⟩ S (by simpa using hS))
    as S1 ⟨hS1, hS1l⟩
  wp_bind (core.slice.index.SliceIndexRangeToUsizeSlice.index.step_spec ⟨rank⟩ D (by simpa using hD))
    as D1 ⟨hD1, hD1l⟩
  wp_bind (core.slice.index.SliceIndexRangeToUsizeSlice.index_mut.step_spec ⟨rank⟩ C (by simpa using hC))
    as ⟨C1, back⟩ ⟨hC1, hC1l, hback⟩
  simp only at hE1 hE1l hS1 hS1l hD1 hD1l hC1 hC1l hback
  rw [List.slice_zero_j] at hE1 hS1 hD1 hC1
  have vE := vals_of_slice E E1 rank.val (by simpa using hE1)
  have vS := vals_of_slice S S1 rank.val (by simpa using hS1)
  have vD := vals_of_slice D D1 rank.val (by simpa using hD1)
  have vC := vals_of_slice C C1 rank.val (by simpa using hC1)
  have hA : odoAxes (vals E1) (vals S1) (vals D1) unit.val 1 (rank.val - 1) =
      odoAxes (vals E) (vals S) (vals D) unit.val 1 (rank.val - 1) := by
    rw [vE, vS, vD, odoAxes_take _ _ _ _ _ _ _ (by omega)]
  have e0 : (0#usize : Std.Usize).val = 0 := by simp
  have hE1l' : E1.val.length = rank.val := hE1l
  have hS1l' : S1.val.length = rank.val := hS1l
  have hD1l' : D1.val.length = rank.val := hD1l
  wp_bind (Slice.index_usize_spec E1 0#usize (by simp only [Slice.length]; simp; omega)) as cols hcols
  wp_bind (Slice.index_usize_spec S1 0#usize (by simp only [Slice.length]; simp; omega)) as scs hscs
  wp_bind (Slice.index_usize_spec E1 unit (by simp only [Slice.length]; omega)) as rows hrows
  wp_bind (Slice.index_usize_spec D1 unit (by simp only [Slice.length]; omega)) as drs hdrs
  have hcolsv : cols.val = (vals E)[0]! := by
    have := vals_get E1 (0#usize).val (by simp only [Slice.length]; simp; omega)
    rw [hcols, ← this, e0, vE, getElem!_take' _ _ _ (by omega)]
  have hscsv : scs.val = (vals S)[0]! := by
    have := vals_get S1 (0#usize).val (by simp only [Slice.length]; simp; omega)
    rw [hscs, ← this, e0, vS, getElem!_take' _ _ _ (by omega)]
  have hrowsv : rows.val = (vals E)[unit.val]! := by
    have := vals_get E1 unit.val (by simp only [Slice.length]; omega)
    rw [hrows, ← this, vE, getElem!_take' _ _ _ (by omega)]
  have hdrsv : drs.val = (vals D)[unit.val]! := by
    have := vals_get D1 unit.val (by simp only [Slice.length]; omega)
    rw [hdrs, ← this, vD, getElem!_take' _ _ _ (by omega)]
  obtain ⟨hv0, ho0, hi0⟩ := odo_zero (vals E1) (vals S1) (vals D1) (vals C1) unit.val (rank.val - 1)
    (fun p hp1 hp2 => by rw [vC, getElem!_take' _ _ _ (by omega)]; exact hz p (by omega))
    (fun p hp1 hp2 _ => by rw [vE, getElem!_take' _ _ _ (by omega)]; exact hext p (by omega))
  wp_bind (tiles_loop_spec hclone rank unit src dst stack E1 S1 D1 C1 cols scs rows drs hE1l hS1l hD1l
    hC1l (by omega) base.val (by rw [hrowsv]; exact hext _ hu) (by rw [hcolsv]; exact hext 0 (by omega))
    (by rw [hrowsv, hcolsv]; exact hprod) (by rw [hcolsv]; exact hstack)
    (by rw [hA, hrowsv, hcolsv, hscsv, hdrsv]; exact hb) base base hv0
    (by rw [ho0]; simp) (by rw [ho0]; simp)) as ⟨st1, d1, C2⟩ ⟨hd1, hd1l, hC2l, hC20, hC2z⟩
  wp_ok
  refine ⟨?_, hd1l, by simp [Slice.length, hback], fun p hp => ?_⟩
  · rw [hd1, hi0, List.drop_zero, hA, hrowsv, hcolsv, hscsv, hdrsv]
  · have hz2 : ∀ q < C2.length, (vals C2)[q]! = 0 := fun q hq =>
      cnt_zero_get (vals C2) (rank.val - 1)
        (by rw [hC20, vC, getElem!_take' _ _ _ (by omega)]; exact hz 0 (by omega)) hC2z q
        (by rw [hC2l] at hq; omega)
    have := vals_setSlice_zero C C2 hz hz2 p (by simpa [Slice.length, hback] using hp)
    simpa [vals, hback] using this

/-- The writes of `fused_copy_block` for the plan lists `E S D` at block offset `base`: runs
when the leading axis is contiguous in the source, otherwise the tiles of axes `0` and `unit`. -/
def blockWrites (E S D : List ℕ) (rank unit base : ℕ) : List (ℕ × ℕ) :=
  if S[0]! = 1 then
    (fusedOffsetPairs (odoAxes E S D 1 1 (rank - 1))).flatMap
      fun p => runsAt E[0]! E[1]! S[1]! D[1]! (base + p.1) (base + p.2)
  else
    (fusedOffsetPairs (odoAxes E S D unit 1 (rank - 1))).flatMap
      fun p => tilesAt S[0]! D[unit]! E[unit]! E[0]! (base + p.1) (base + p.2)

lemma fused_copy_block_spec (hclone : CloneFromValid inst) (rank unit : Std.Usize)
    (E S D C : Slice Std.Usize) (src dst : Slice T) (base : Std.Usize) (h2 : 2 ≤ rank.val)
    (hE : rank.val ≤ E.length) (hS : rank.val ≤ S.length) (hD : rank.val ≤ D.length)
    (hC : rank.val ≤ C.length) (hz : ∀ p < C.length, (vals C)[p]! = 0)
    (hext : ∀ p < rank.val, 1 ≤ (vals E)[p]!)
    (hunit : (vals S)[0]! ≠ 1 → 1 ≤ unit.val ∧ unit.val < rank.val ∧
      (vals E)[unit.val]! * (vals E)[0]! ≤ Usize.max)
    (hbR : (vals S)[0]! = 1 →
      ∀ p ∈ fusedOffsetPairs (odoAxes (vals E) (vals S) (vals D) 1 1 (rank.val - 1)),
        ∀ c < (vals E)[1]!, ∀ k < (vals E)[0]!,
          base.val + p.1 + c * (vals S)[1]! + k < src.length ∧
            base.val + p.2 + c * (vals D)[1]! + k < dst.length)
    (hbT : (vals S)[0]! ≠ 1 →
      ∀ p ∈ fusedOffsetPairs (odoAxes (vals E) (vals S) (vals D) unit.val 1 (rank.val - 1)),
        ∀ r < (vals E)[unit.val]!, ∀ c < (vals E)[0]!,
          base.val + p.1 + r + c * (vals S)[0]! < src.length ∧
            base.val + p.2 + r * (vals D)[unit.val]! + c < dst.length) :
    fused_copy_block inst rank E S D (some unit) C src dst base ⦃ res =>
      res.2.val = writeAll src.val dst.val
        (blockWrites (vals E) (vals S) (vals D) rank.val unit.val base.val) ∧
      res.2.length = dst.length ∧ res.1.length = C.length ∧ ∀ p < res.1.length, (vals res.1)[p]! = 0 ⦄ := by
  unfold fused_copy_block
  have hleafv := oblivious_leaf_val
  have hE' : rank.val ≤ E.val.length := hE
  have hS' : rank.val ≤ S.val.length := hS
  wp_bind (Slice.index_usize_spec S 0#usize (by simp only [Slice.length]; first | omega | (simp; omega))) as i hi
  have hiv : i.val = (vals S)[0]! := by
    rw [hi, vals_get S _ (by simp only [Slice.length]; first | omega | (simp; omega))]; try simp
  by_cases hs1 : (vals S)[0]! = 1
  · rw [if_pos (by rw [usize_eq_iff, hiv, hs1]; simp)]
    apply WP.spec_mono (copy_runs_spec hclone rank E S D C src dst base h2 hE hS hD hC hz hext
      (hbR hs1))
    rintro ⟨C2, d1⟩ ⟨hd1, hd1l, hC2l, hC2z⟩
    exact ⟨by rw [hd1, blockWrites, if_pos hs1], hd1l, hC2l, hC2z⟩
  · rw [if_neg (by rw [usize_eq_iff, hiv]; intro h; apply hs1; simpa using h)]
    obtain ⟨hu1, hu, hprod⟩ := hunit hs1
    dsimp only
    wp_bind (Slice.index_usize_spec E 0#usize (by simp only [Slice.length]; first | omega | (simp; omega))) as i1 hi1
    have hi1v : i1.val = (vals E)[0]! := by
      rw [hi1, vals_get E _ (by simp only [Slice.length]; first | omega | (simp; omega))]; try simp
    have hpost : ∀ (st : Slice Std.Usize), (vals E)[0]! ≤ 16 ∨ 240 ≤ st.length →
        (do
          let (counter1, _, dst1) ← copy_tiles inst rank E S D unit C st src dst base
          ok (counter1, dst1)) ⦃ res =>
          res.2.val = writeAll src.val dst.val
            (blockWrites (vals E) (vals S) (vals D) rank.val unit.val base.val) ∧
          res.2.length = dst.length ∧ res.1.length = C.length ∧
          ∀ p < res.1.length, (vals res.1)[p]! = 0 ⦄ := fun st hst => by
      wp_bind (copy_tiles_spec hclone rank unit E S D C st src dst base h2 hu1 hu hE hS hD hC
        hz hext hprod hst (hbT hs1)) as ⟨C2, st2, d1⟩ ⟨hd1, hd1l, hC2l, hC2z⟩
      wp_ok
      exact ⟨by rw [hd1, blockWrites, if_neg hs1], hd1l, hC2l, hC2z⟩
    have hcond : i1 > OBLIVIOUS_LEAF ↔ 16 < (vals E)[0]! := by
      simp only [gt_iff_lt, UScalar.lt_equiv, hleafv, hi1v]
    by_cases hbig : 16 < (vals E)[0]!
    · rw [if_pos (hcond.2 hbig)]
      wp_bind (Array.to_slice_mut_spec (Array.repeat 240#usize 0#usize)) as ⟨s, back⟩ ⟨hsv, -⟩
      exact hpost s (Or.inr (by rw [Slice.length, hsv, Array.repeat_val, List.length_replicate]; rfl))
    · rw [if_neg (fun h => hbig (hcond.1 h))]
      wp_bind (Array.to_slice_mut_spec (Std.Array.empty Std.Usize)) as ⟨s, back⟩ -
      exact hpost s (Or.inl (by omega))

/-- The bounds that `fused_copy_block_spec` needs at block offset `base`. -/
def BlockBounds (E S D : List ℕ) (rank unit base srcLen dstLen : ℕ) : Prop :=
  (S[0]! = 1 → ∀ p ∈ fusedOffsetPairs (odoAxes E S D 1 1 (rank - 1)),
      ∀ c < E[1]!, ∀ k < E[0]!,
        base + p.1 + c * S[1]! + k < srcLen ∧ base + p.2 + c * D[1]! + k < dstLen) ∧
  (S[0]! ≠ 1 → ∀ p ∈ fusedOffsetPairs (odoAxes E S D unit 1 (rank - 1)),
      ∀ r < E[unit]!, ∀ c < E[0]!,
        base + p.1 + r + c * S[0]! < srcLen ∧ base + p.2 + r * D[unit]! + c < dstLen)

/-- The writes of `fused_copy`: one run over `required` elements when `rank <= 1`, otherwise
`blockWrites` for each of the `required / localLen` blocks. -/
def copyWrites (E S D : List ℕ) (localLen rank unit required : ℕ) : List (ℕ × ℕ) :=
  if required = 0 ∨ localLen = 0 then []
  else if rank ≤ 1 then runWrites 0 0 required
  else (List.range (required / localLen)).flatMap fun b => blockWrites E S D rank unit (b * localLen)

lemma fused_copy_spec (hclone : CloneFromValid inst) (localLen rank unit : Std.Usize)
    (unitOpt : Option Std.Usize) (hsome : 2 ≤ rank.val → unitOpt = some unit)
    (E S D C : Slice Std.Usize) (src dst : Slice T) (required : Std.Usize)
    (hE : rank.val ≤ E.length) (hS : rank.val ≤ S.length) (hD : rank.val ≤ D.length)
    (hC : rank.val ≤ C.length) (hz : ∀ p < C.length, (vals C)[p]! = 0)
    (hext : ∀ p < rank.val, 1 ≤ (vals E)[p]!)
    (hunit : 2 ≤ rank.val → (vals S)[0]! ≠ 1 → 1 ≤ unit.val ∧ unit.val < rank.val ∧
      (vals E)[unit.val]! * (vals E)[0]! ≤ Usize.max)
    (hrun : rank.val ≤ 1 → required.val ≤ src.length ∧ required.val ≤ dst.length)
    (hblocks : 2 ≤ rank.val → ∀ b < required.val / localLen.val,
      BlockBounds (vals E) (vals S) (vals D) rank.val unit.val (b * localLen.val) src.length dst.length) :
    fused_copy inst localLen rank E S D unitOpt C src dst required ⦃ res =>
      res.2.val = writeAll src.val dst.val
        (copyWrites (vals E) (vals S) (vals D) localLen.val rank.val unit.val required.val) ∧
      res.2.length = dst.length ⦄ := by
  unfold fused_copy
  by_cases hz0 : required.val = 0 ∨ localLen.val = 0
  · rw [if_pos (by rcases hz0 with h | h <;> simp [usize_eq_iff, h])]
    wp_ok
    exact ⟨by simp [copyWrites, hz0], rfl⟩
  rw [if_neg (by simp only [Bool.or_eq_true, decide_eq_true_eq, usize_eq_iff]; simp; omega)]
  by_cases hr1 : rank.val ≤ 1
  · rw [if_pos (show rank ≤ 1#usize by simp only [UScalar.le_equiv]; simp; omega)]
    obtain ⟨hs, hd⟩ := hrun hr1
    wp_bind (copy_run_spec hclone src dst 0#usize 0#usize required (by simpa using hs)
      (by simpa using hd)) as d1 hd1
    wp_ok
    refine ⟨by rw [hd1, copyWrites, if_neg hz0, if_pos hr1]; simp, ?_⟩
    have := congrArg List.length hd1; simp only [length_writeAll] at this
    simp only [Slice.length]; omega
  rw [if_neg (show ¬ (rank ≤ 1#usize) by simp only [UScalar.le_equiv]; simp; omega)]
  have h2 : 2 ≤ rank.val := by omega
  obtain rfl := hsome h2
  have hL : 0 < localLen.val := by omega
  set q := required.val / localLen.val with hq
  have hqL : q * localLen.val ≤ required.val := Nat.div_mul_le_self _ _
  have hrq : required.val < q * localLen.val + localLen.val := by
    have := Nat.div_add_mod required.val localLen.val
    have := Nat.mod_lt required.val hL
    rw [hq, Nat.mul_comm]; omega
  have hrm := usize_val_le_max required
  wp_loop fused_copy_loop
    measure (fun st : Slice Std.Usize × Slice T × Std.Usize => required.val - st.2.2.val)
    inv (fun st : Slice Std.Usize × Slice T × Std.Usize =>
      st.1.length = C.length ∧ (∀ p < st.1.length, (vals st.1)[p]! = 0) ∧
      st.2.1.length = dst.length ∧ ∃ b, st.2.2.val = b * localLen.val ∧ b ≤ q ∧
      st.2.1.val = writeAll src.val dst.val ((List.range b).flatMap
        fun b => blockWrites (vals E) (vals S) (vals D) rank.val unit.val (b * localLen.val)))
  · rintro ⟨Cc, dc, bs⟩ ⟨hCl, hCz, hdl, b, hbs, hb, hv⟩
    dsimp only at hCl hCz hdl hbs hb hv ⊢
    unfold fused_copy_loop.body
    have hbq : b * localLen.val ≤ q * localLen.val := Nat.mul_le_mul_right _ hb
    wp_bind (Usize.sub_spec (x := required) (y := bs) (by omega)) as i ⟨hi, -⟩
    by_cases hlt : b < q
    · have hnext : (b + 1) * localLen.val ≤ q * localLen.val := Nat.mul_le_mul_right _ hlt
      rw [Nat.add_mul, Nat.one_mul] at hnext
      rw [if_pos (show i ≥ localLen by simp only [ge_iff_le, UScalar.le_equiv]; omega)]
      obtain ⟨hbR, hbT⟩ := hblocks h2 b hlt
      wp_bind (fused_copy_block_spec hclone rank unit E S D Cc src dc bs h2 hE hS hD
        (by rw [hCl]; exact hC) hCz hext (hunit h2)
        (fun h p hp c hc k hk => by rw [hbs, hdl]; exact hbR h p hp c hc k hk)
        (fun h p hp r hr c hc => by rw [hbs, hdl]; exact hbT h p hp r hr c hc))
        as ⟨C1, d1⟩ ⟨hd1, hd1l, hC1l, hC1z⟩
      wp_bind (Usize.add_spec (x := bs) (y := localLen) (by omega)) as bs1 hbs1
      wp_ok
      refine ⟨⟨by rw [hC1l, hCl], hC1z, by rw [hd1l, hdl], b + 1, by rw [hbs1, hbs, Nat.add_mul,
        Nat.one_mul], hlt, ?_⟩, by omega⟩
      rw [hd1, hv, ← writeAll_append, List.range_succ, List.flatMap_append, hbs]
      simp
    · rw [if_neg (show ¬ (i ≥ localLen) by
        simp only [ge_iff_le, UScalar.le_equiv]
        have : q ≤ b := by omega
        have : q * localLen.val ≤ b * localLen.val := Nat.mul_le_mul_right _ this
        omega)]
      wp_ok
      refine ⟨?_, hdl⟩
      rw [hv, show b = q by omega, copyWrites, if_neg hz0, if_neg hr1]
  · exact ⟨rfl, hz, rfl, 0, by simp, Nat.zero_le _, by simp⟩

end Block

end PencilSpec.Impl.Array.Transpose.LocalOdometer
