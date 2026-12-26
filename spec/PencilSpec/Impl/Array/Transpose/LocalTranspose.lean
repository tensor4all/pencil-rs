import Aeneas
import PencilSpec.Spec.Io.IoPersistence
import PencilSpec.Spec.Array.ArrayConstruction
import PencilSpec.Spec.Array.Transpose
import PencilSpec.Algorithm.Array.ArrayLayout
import PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
import PencilSpec.Algorithm.Array.Transpose.FusedPlan
import PencilSpec.Algorithm.Array.TransposeDistributed
import PencilSpec.Algorithm.Array.TransposeExchange
import PencilSpec.Algorithm.Array.RegionWalk.Core
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.TransposeKernel
import PencilSpec.Impl.Array.Transpose.Shared

/-! Refinement of `local_transpose_offsets` to `Layout.off` of the decoded coordinate and to
`localIndex`. The `PreparationFailed` paths past its input checks are unreachable under the layout
hypotheses. -/
namespace PencilSpec.Impl.Array.Transpose.LocalTranspose

open Aeneas Aeneas.Std Result
open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
  PencilSpec.Algorithm.Array.Transpose.FusedPlan PencilSpec.Algorithm.Array.TransposeDistributed
open PencilSpec.Algorithm.Array.RegionWalk.Core
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.TransposeKernel
open Transpose.Shared

/-! ## The local transpose: `local_transpose_offsets` -/

section PartD

open PencilSpec.Algorithm.Array.ArrayLayout

/-! ### `local_shape_valid` -/

/-- Entry `i` fails one of `local_shape_valid`'s checks. -/
private def pd_bad (S P Q : List ℕ) (i : ℕ) : Prop :=
  S[i]! = 0 ∨ S.length ≤ P[i]! ∨ S.length ≤ Q[i]!

private lemma pd_lsv_spec (S P Q : Slice Std.Usize) (hP : P.length = S.length)
    (hQ : Q.length = S.length) :
    local_shape_valid S P Q ⦃ r => match r with
      | .Ok _ => ∀ i < S.length, ¬ pd_bad (vals S) (vals P) (vals Q) i
      | .Err e => e = .PreparationFailed ∧
          ∃ i < S.length, pd_bad (vals S) (vals P) (vals Q) i ⦄ := by
  wp_loop local_shape_valid local_shape_valid_loop
    measure (fun i : Std.Usize => S.length - i.val)
    inv (fun i : Std.Usize => i.val ≤ S.length ∧
      ∀ j < i.val, ¬ pd_bad (vals S) (vals P) (vals Q) j)
  · rintro i ⟨hle, hprev⟩
    unfold local_shape_valid_loop.body
    wp_if_lt hlt hlt' | hge
    · have hS := vals_get S i.val hlt'
      have hPv := vals_get P i.val (hP ▸ hlt')
      have hQv := vals_get Q i.val (hQ ▸ hlt')
      have hlP : i.val < P.length := hP ▸ hlt'
      have hlQ : i.val < Q.length := hQ ▸ hlt'
      wp_bind (Slice.index_usize_spec S i hlt') as x rfl
      by_cases h0 : S.val[i.val] = 0#usize
      · simp only [h0, ↓reduceIte, WP.spec_ok]
        exact ⟨trivial, i.val, hlt', Or.inl (by rw [hS, h0]; rfl)⟩
      simp only [h0, ↓reduceIte]
      wp_bind (Slice.index_usize_spec P i (hP ▸ hlt')) as y rfl
      by_cases hp : P.val[i.val] ≥ Slice.len S
      · simp only [hp, ↓reduceIte, WP.spec_ok]
        exact ⟨trivial, i.val, hlt', Or.inr (Or.inl (by rw [hPv, vals_length]; simpa using hp))⟩
      simp only [hp, ↓reduceIte]
      wp_bind (Slice.index_usize_spec Q i (hQ ▸ hlt')) as z rfl
      by_cases hq : Q.val[i.val] ≥ Slice.len S
      · simp only [hq, ↓reduceIte, WP.spec_ok]
        exact ⟨trivial, i.val, hlt', Or.inr (Or.inr (by rw [hQv, vals_length]; simpa using hq))⟩
      simp only [hq, ↓reduceIte]
      have := slice_len_le_max S
      wp_add_one i as i1 hi1'
      simp only [WP.spec_ok]
      refine ⟨⟨by omega, fun j hj => ?_⟩, by omega⟩
      rcases Nat.lt_or_ge j i.val with h | h
      · exact hprev j h
      obtain rfl : j = i.val := by omega
      have h0' : (S.val[i.val]).val ≠ 0 := fun e => h0 (UScalar.eq_of_val_eq (by simpa using e))
      have hp' : (P.val[i.val]).val < S.length := by simpa using hp
      have hq' : (Q.val[i.val]).val < S.length := by simpa using hq
      unfold pd_bad
      rw [hS, hPv, hQv, vals_length]
      omega
    · simp only [WP.spec_ok]
      exact fun j hj => hprev j (by omega)
  · exact ⟨by simp, fun j hj => absurd hj (Nat.not_lt_zero j)⟩

/-! ### `decode_logical` -/

private lemma pd_decode_spec (S out : Slice Std.Usize) (m : Std.Usize)
    (hlen : out.length = S.length) (hnz : ∀ i < S.length, (vals S)[i]! ≠ 0) :
    decode_logical m S out ⦃ o => o.length = out.length ∧
      vals o = colMajorDecode (vals S) m.val ⦄ := by
  wp_loop decode_logical decode_logical_loop
    measure (fun st : Slice Std.Usize × Std.Usize × Std.Usize => S.length - st.2.2.val)
    inv (fun st : Slice Std.Usize × Std.Usize × Std.Usize =>
      st.1.length = out.length ∧ st.2.2.val ≤ S.length ∧
      (vals st.1).take st.2.2.val ++ colMajorDecode ((vals S).drop st.2.2.val) st.2.1.val =
        colMajorDecode (vals S) m.val)
  · rintro ⟨o, r, k⟩ ⟨hol, hk, hinv⟩
    dsimp only at hol hk hinv ⊢
    unfold decode_logical_loop.body
    by_cases hlt : k < Slice.len S
    · have hlt' : k.val < S.length := by simpa using hlt
      simp only [hlt, ↓reduceIte]
      wp_bind (Slice.index_usize_spec S k hlt') as e rfl
      have he : (S.val[k.val]).val ≠ 0 := by rw [← vals_get]; exact hnz _ hlt'
      wp_bind (Usize.rem_spec r he) => i1 hi1
      wp_bind (Slice.update_spec o k i1 (by omega)) as o1 rfl
      wp_bind (Usize.div_spec r he) => r1 hr1
      have := slice_len_le_max S
      wp_add_one k as k1 hk1'
      simp only [WP.spec_ok]
      refine ⟨⟨by simp [hol], by omega, ?_⟩, by omega⟩
      rw [hk1', vals_set, hi1, list_take_set _ _ _ (by rw [vals_length]; omega), hr1,
        List.append_assoc, List.singleton_append, ← hinv, vals_drop S k.val hlt']
      rfl
    · have hge : S.length ≤ k.val := by simpa using hlt
      simp only [hlt, ↓reduceIte, WP.spec_ok]
      rw [List.take_of_length_le (by rw [vals_length]; omega),
        List.drop_of_length_le (by rw [vals_length]; omega)] at hinv
      exact ⟨hol, by simpa [colMajorDecode] using hinv⟩
  · simp

/-! ### `permuted_offset` -/

/-- The memory-order index vector that `permuted_offset` reads: entry `p` is `D[P[p]]`. -/
private def pd_pv (D P : List ℕ) : List ℕ := P.map (fun p => D[p]!)

private lemma pd_po_spec (E P G : Slice Std.Usize) (hP : P.length = E.length)
    (hidx : ∀ p < P.length, (vals P)[p]! < G.length) :
    permuted_offset E P G ⦃ r => List.Forall₂ (· < ·) (pd_pv (vals G) (vals P)) (vals E) →
      (vals E).prod ≤ Usize.max →
      ∃ o, r = .Ok o ∧ o.val = colMajorOffset (vals E) (pd_pv (vals G) (vals P)) ⦄ := by
  wp_loop permuted_offset permuted_offset_loop
    measure (fun st : Std.Usize × Std.Usize × Std.Usize => P.length - st.2.2.val)
    inv (fun st : Std.Usize × Std.Usize × Std.Usize => st.2.2.val ≤ P.length ∧
      (List.Forall₂ (· < ·) (pd_pv (vals G) (vals P)) (vals E) → (vals E).prod ≤ Usize.max →
        st.1.val = colMajorOffset ((vals E).take st.2.2.val)
          ((pd_pv (vals G) (vals P)).take st.2.2.val) ∧
        (st.2.2.val < P.length → st.2.1.val = ((vals E).take st.2.2.val).prod)))
  · rintro ⟨o, s, j⟩ ⟨hj, hinv⟩
    dsimp only at hj hinv ⊢
    unfold permuted_offset_loop.body
    have hVl : (pd_pv (vals G) (vals P)).length = P.length := by simp [pd_pv]
    by_cases hlt : j < Slice.len P
    · have hlt' : j.val < P.length := by simpa using hlt
      have hltE : j.val < E.length := hP ▸ hlt'
      have hPj := vals_get P j.val hlt'
      have hG : (P.val[j.val]).val < G.length := hPj ▸ hidx j.val hlt'
      have hVj : (pd_pv (vals G) (vals P))[j.val]'(by omega) = (G.val[(P.val[j.val]).val]).val := by
        have hPj' : (vals P)[j.val]'(by simpa using hlt') = (P.val[j.val]).val := by
          simp [vals]
        simp only [pd_pv, List.getElem_map, hPj', vals_get G _ hG]
      have hEj : (vals E)[j.val]'(by simpa using hltE) = (E.val[j.val]).val := by
        rw [← getElem!_pos, vals_get E _ hltE]
      -- Facts that hold under the success hypotheses.
      have hgood : List.Forall₂ (· < ·) (pd_pv (vals G) (vals P)) (vals E) →
          (vals E).prod ≤ Usize.max →
          (G.val[(P.val[j.val]).val]).val < (E.val[j.val]).val ∧
          colMajorOffset ((vals E).take (j.val + 1)) ((pd_pv (vals G) (vals P)).take (j.val + 1)) =
            o.val + (G.val[(P.val[j.val]).val]).val * s.val ∧
          colMajorOffset ((vals E).take (j.val + 1))
            ((pd_pv (vals G) (vals P)).take (j.val + 1)) ≤ Usize.max ∧
          ((vals E).take (j.val + 1)).prod = ((vals E).take j.val).prod * (E.val[j.val]).val ∧
          ((vals E).take (j.val + 1)).prod ≤ Usize.max := by
        intro hF hpm
        obtain ⟨ho, hs⟩ := hinv hF hpm
        have hlt2 := (List.forall₂_iff_get.1 hF).2 j.val (by omega) (by simpa using hltE)
        simp only [List.get_eq_getElem, hVj, hEj] at hlt2
        have hcmo := colMajorOffset_lt_prod _ _ hF
        have hnz : 0 ∉ vals E := fun h0 => by
          rw [List.prod_eq_zero h0] at hcmo; exact Nat.not_lt_zero _ hcmo
        have hstep : colMajorOffset ((vals E).take (j.val + 1))
            ((pd_pv (vals G) (vals P)).take (j.val + 1)) =
            o.val + (G.val[(P.val[j.val]).val]).val * s.val := by
          rw [list_take_succ _ _ (by simpa using hltE), list_take_succ _ _ (by omega),
            colMajorOffset_append _ _ _ _
              (by rw [List.length_take, List.length_take, vals_length, hVl, hP]),
            ho, hVj, hs hlt']
        have hprod : ((vals E).take (j.val + 1)).prod =
            ((vals E).take j.val).prod * (E.val[j.val]).val := by
          rw [list_take_succ _ _ (by simpa using hltE), List.prod_append, List.prod_singleton, hEj]
        have := colMajorOffset_take_le (vals E) (pd_pv (vals G) (vals P)) (j.val + 1)
        have := prod_take_le_of_no_zero (vals E) hnz (j.val + 1)
        exact ⟨hlt2, hstep, by omega, hprod, by omega⟩
      simp only [hlt, ↓reduceIte]
      wp_bind (Slice.index_usize_spec P j hlt') as x rfl
      wp_bind (Slice.index_usize_spec G (P.val[j.val]) hG) as idx rfl
      wp_bind (Slice.index_usize_spec E j hltE) as ext rfl
      by_cases hge : G.val[(P.val[j.val]).val] ≥ E.val[j.val]
      · simp only [hge, ↓reduceIte, WP.spec_ok]
        intro hF hpm
        have := (hgood hF hpm).1
        have : (E.val[j.val]).val ≤ (G.val[(P.val[j.val]).val]).val := by simpa using hge
        omega
      simp only [hge, ↓reduceIte]
      wp_checked_mul hc1 | v hv
      · simp only [WP.spec_ok]
        intro hF hpm; obtain ⟨_, h2, h3, _⟩ := hgood hF hpm; omega
      · wp_checked_add hc2 | w hw
        · simp only [WP.spec_ok]
          intro hF hpm; obtain ⟨_, h2, h3, _⟩ := hgood hF hpm; omega
        · wp_add_one_slice P j hlt' as j1 hj1'
          wp_if_lt hlt2 _hlt | _hge
          · wp_checked_mul hc3 | z hz
            · simp only [WP.spec_ok]
              intro hF hpm
              obtain ⟨_, _, _, h4, h5⟩ := hgood hF hpm
              rw [h4, ← (hinv hF hpm).2 hlt'] at h5; omega
            · simp only [WP.spec_ok]
              refine ⟨⟨by omega, fun hF hpm => ?_⟩, by omega⟩
              obtain ⟨_, h2, _, h4, _⟩ := hgood hF hpm
              exact ⟨by rw [hj1', h2, hw, hv], fun _ => by rw [hj1', h4, hz, (hinv hF hpm).2 hlt']⟩
          · simp only [WP.spec_ok]
            refine ⟨⟨by omega, fun hF hpm => ⟨?_, fun _ => by omega⟩⟩, by omega⟩
            obtain ⟨_, h2, _⟩ := hgood hF hpm; rw [hj1', h2, hw, hv]
    · have hge : P.length ≤ j.val := by simpa using hlt
      simp only [hlt, ↓reduceIte, WP.spec_ok]
      intro hF hpm
      refine ⟨o, rfl, ?_⟩
      rw [(hinv hF hpm).1, List.take_of_length_le (by rw [vals_length]; omega),
        List.take_of_length_le (by omega)]
  · exact ⟨by simp, fun _ _ => ⟨by simp [colMajorOffset], fun _ => by simp⟩⟩

/-! ### The whole kernel -/

/-- The success conditions of `local_transpose_offsets` on slice contents: every entry passes
`local_shape_valid`, both permuted index vectors are in bounds with a representable memory
extent product, and both block offsets fit in `usize`. -/
private def pd_good (lin len : ℕ) (S SP DP ES ED : List ℕ) : Prop :=
  (∀ i < S.length, ¬ pd_bad S SP DP i) ∧
  List.Forall₂ (· < ·) (pd_pv (colMajorDecode S (lin % len)) SP) ES ∧ ES.prod ≤ Usize.max ∧
  List.Forall₂ (· < ·) (pd_pv (colMajorDecode S (lin % len)) DP) ED ∧ ED.prod ≤ Usize.max ∧
  lin / len * len + colMajorOffset ES (pd_pv (colMajorDecode S (lin % len)) SP) ≤ Usize.max ∧
  lin / len * len + colMajorOffset ED (pd_pv (colMajorDecode S (lin % len)) DP) ≤ Usize.max

private lemma pd_main_spec (linear local_len : Std.Usize)
    (S SP DP ES ED scratch : Slice Std.Usize)
    (h1 : SP.length = S.length) (h2 : DP.length = S.length) (h3 : ES.length = S.length)
    (h4 : ED.length = S.length) (h5 : scratch.length = S.length) (hL : local_len.val ≠ 0) :
    local_transpose_offsets linear local_len S SP DP ES ED scratch ⦃ r =>
      r.2.length = scratch.length ∧
      ((∃ i < S.length, pd_bad (vals S) (vals SP) (vals DP) i) →
        r = (.Err .PreparationFailed, scratch)) ∧
      (pd_good linear.val local_len.val (vals S) (vals SP) (vals DP) (vals ES) (vals ED) →
        ∃ s d, r.1 = .Ok (s, d) ∧
          vals r.2 = colMajorDecode (vals S) (linear.val % local_len.val) ∧
          s.val = linear.val / local_len.val * local_len.val + colMajorOffset (vals ES)
            (pd_pv (colMajorDecode (vals S) (linear.val % local_len.val)) (vals SP)) ∧
          d.val = linear.val / local_len.val * local_len.val + colMajorOffset (vals ED)
            (pd_pv (colMajorDecode (vals S) (linear.val % local_len.val)) (vals DP))) ⦄ := by
  have hL' : local_len ≠ 0#usize := fun h => hL (by simp [h])
  unfold local_transpose_offsets
  simp only [slice_len_eq_false h1, slice_len_eq_false h2, slice_len_eq_false h3, slice_len_eq_false h4, slice_len_eq_false h5, hL',
    Bool.false_eq_true, ↓reduceIte]
  wp_bind (pd_lsv_spec S SP DP h1 h2) => r0 hr0
  cases r0 with
  | Err e =>
    obtain ⟨rfl, i, hi, hbad⟩ := hr0
    wp_try_err _ TransposeKernelError _
    simp only [WP.spec_ok]
    exact ⟨trivial, fun _ => rfl, fun hG => absurd hbad (hG.1 i (by rw [vals_length]; exact hi))⟩
  | Ok u =>
    have hnb : ¬ ∃ i < S.length, pd_bad (vals S) (vals SP) (vals DP) i :=
      fun ⟨i, hi, hb⟩ => hr0 i hi hb
    have hnz : ∀ i < S.length, (vals S)[i]! ≠ 0 := fun i hi h => hr0 i hi (Or.inl h)
    wp_try_ok u
    wp_bind (Usize.rem_spec linear hL) => i5 hi5
    wp_bind (pd_decode_spec S scratch i5 h5 hnz) as sc ⟨hlsc, hvsc⟩
    rw [hi5] at hvsc
    have hsp : ∀ p < SP.length, (vals SP)[p]! < sc.length := fun p hp => by
      have := hr0 p (by omega)
      unfold pd_bad at this
      rw [vals_length] at this
      omega
    have hdp : ∀ p < DP.length, (vals DP)[p]! < sc.length := fun p hp => by
      have := hr0 p (by omega)
      unfold pd_bad at this
      rw [vals_length] at this
      omega
    wp_bind (pd_po_spec ES SP sc (by omega) hsp) => r1 hr1
    rw [hvsc] at hr1
    cases r1 with
    | Err e =>
      wp_try_err _ TransposeKernelError _
      simp only [WP.spec_ok]
      refine ⟨hlsc, fun h => absurd h hnb, fun hG => ?_⟩
      obtain ⟨o, ho, -⟩ := hr1 hG.2.1 hG.2.2.1
      cases ho
    | Ok v =>
      wp_try_ok v
      wp_bind (pd_po_spec ED DP sc (by omega) hdp) => r2 hr2
      rw [hvsc] at hr2
      cases r2 with
      | Err e =>
        wp_try_err _ TransposeKernelError _
        simp only [WP.spec_ok]
        refine ⟨hlsc, fun h => absurd h hnb, fun hG => ?_⟩
        obtain ⟨o, ho, -⟩ := hr2 hG.2.2.2.1 hG.2.2.2.2.1
        cases ho
      | Ok w =>
        wp_try_ok w
        wp_bind (Usize.div_spec linear hL) => q hq
        have hqL : q.val * local_len.val ≤ linear.val := hq ▸ Nat.div_mul_le_self _ _
        wp_checked_mul hc | b hb
        · have := usize_val_le_max linear; omega
        · wp_checked_add hc1 | s1 hs1
          · simp only [WP.spec_ok]
            refine ⟨hlsc, fun h => absurd h hnb, fun hG => ?_⟩
            obtain ⟨o, ho, hov⟩ := hr1 hG.2.1 hG.2.2.1
            cases ho; have := hG.2.2.2.2.2.1; rw [hb, hq, hov] at hc1; omega
          · wp_checked_add hc2 | d1 hd1
            · simp only [WP.spec_ok]
              refine ⟨hlsc, fun h => absurd h hnb, fun hG => ?_⟩
              obtain ⟨o, ho, hov⟩ := hr2 hG.2.2.2.1 hG.2.2.2.2.1
              cases ho; have := hG.2.2.2.2.2.2; rw [hb, hq, hov] at hc2; omega
            · simp only [WP.spec_ok]
              refine ⟨hlsc, fun h => absurd h hnb, fun hG => ⟨s1, d1, rfl, hvsc, ?_, ?_⟩⟩
              · obtain ⟨o, ho, hov⟩ := hr1 hG.2.1 hG.2.2.1; cases ho; rw [hs1, hb, hq, hov]
              · obtain ⟨o, ho, hov⟩ := hr2 hG.2.2.2.1 hG.2.2.2.2.1; cases ho; rw [hd1, hb, hq, hov]

/-! ### Bridge to `Algorithm.Array.Transpose` -/

private lemma pd_pv_ofFn {N : ℕ} (f : Fin N → ℕ) (σ : Equiv.Perm (Fin N)) :
    pd_pv (List.ofFn f) (permVals σ) = List.ofFn (fun p => f (σ p)) := by
  unfold pd_pv permVals
  rw [List.map_ofFn]
  congr 1; funext p
  simp only [Function.comp_apply, List.getElem!_ofFn _ _ (σ p).isLt, Fin.eta]

private lemma pd_off {N : ℕ} (L : Layout N) (v : Fin N → ℕ) :
    L.off (fun a => L.lo a + v a) = finColOff N L.memExt (fun p => v (L.perm p)) := by
  rw [Layout.off_eq_finColMajor_mem, ← finColOff_eq_finColMajor]
  congr 1; funext p; simp [Layout.memIdx]

theorem local_transpose_offsets_length_mismatch (linear local_len : Std.Usize)
    (logical_shape source_perm dest_perm source_shape_memory dest_shape_memory
      scratch : Slice Std.Usize)
    (h : ¬(source_perm.length = logical_shape.length ∧ dest_perm.length = logical_shape.length ∧
      source_shape_memory.length = logical_shape.length ∧
      dest_shape_memory.length = logical_shape.length ∧ scratch.length = logical_shape.length)) :
    local_transpose_offsets linear local_len logical_shape source_perm dest_perm
      source_shape_memory dest_shape_memory scratch = ok (.Err .LengthMismatch, scratch) := by
  simp only [local_transpose_offsets, slice_len_bne_iff, ne_eq]
  split_ifs with h1 h2 h3 h4 h5 <;> first | rfl | exact absurd ⟨h1, h2, h3, h4, h5⟩ h

/-- A zero local length, a zero logical extent or a permutation entry out of range fails
before `scratch` is written. -/
theorem local_transpose_offsets_invalid (linear local_len : Std.Usize)
    (logical_shape source_perm dest_perm source_shape_memory dest_shape_memory
      scratch : Slice Std.Usize)
    (h1 : source_perm.length = logical_shape.length) (h2 : dest_perm.length = logical_shape.length)
    (h3 : source_shape_memory.length = logical_shape.length)
    (h4 : dest_shape_memory.length = logical_shape.length)
    (h5 : scratch.length = logical_shape.length)
    (h : local_len.val = 0 ∨ ∃ i < logical_shape.length, (vals logical_shape)[i]! = 0 ∨
      logical_shape.length ≤ (vals source_perm)[i]! ∨ logical_shape.length ≤ (vals dest_perm)[i]!) :
    local_transpose_offsets linear local_len logical_shape source_perm dest_perm
      source_shape_memory dest_shape_memory scratch = ok (.Err .PreparationFailed, scratch) := by
  by_cases hL : local_len.val = 0
  · have hL' : local_len = 0#usize := UScalar.eq_of_val_eq (by simpa using hL)
    simp [local_transpose_offsets, slice_len_eq_false h1, slice_len_eq_false h2, slice_len_eq_false h3, slice_len_eq_false h4,
      slice_len_eq_false h5, hL']
  have hbad : ∃ i < logical_shape.length,
      pd_bad (vals logical_shape) (vals source_perm) (vals dest_perm) i := by
    rcases h with h | ⟨i, hi, hb⟩
    · exact absurd h hL
    · exact ⟨i, hi, by unfold pd_bad; rw [vals_length]; exact hb⟩
  obtain ⟨r, hr, -, hp, -⟩ :=
    wp_spec_to_exists (pd_main_spec linear local_len _ _ _ _ _ _ h1 h2 h3 h4 h5 hL)
  rw [hr, hp hbad]

/-- Panic freedom on every input; `scratch` keeps its length. -/
theorem local_transpose_offsets_total (linear local_len : Std.Usize)
    (logical_shape source_perm dest_perm source_shape_memory dest_shape_memory
      scratch : Slice Std.Usize) :
    ∃ res scratch', local_transpose_offsets linear local_len logical_shape source_perm dest_perm
        source_shape_memory dest_shape_memory scratch = ok (res, scratch') ∧
      scratch'.length = scratch.length := by
  by_cases hl : source_perm.length = logical_shape.length ∧
      dest_perm.length = logical_shape.length ∧
      source_shape_memory.length = logical_shape.length ∧
      dest_shape_memory.length = logical_shape.length ∧ scratch.length = logical_shape.length
  · obtain ⟨h1, h2, h3, h4, h5⟩ := hl
    by_cases hL : local_len.val = 0
    · exact ⟨_, _, local_transpose_offsets_invalid linear local_len _ _ _ _ _ _ h1 h2 h3 h4 h5
        (Or.inl hL), rfl⟩
    obtain ⟨⟨res, sc⟩, hr, hlen, -⟩ :=
      wp_spec_to_exists (pd_main_spec linear local_len _ _ _ _ _ _ h1 h2 h3 h4 h5 hL)
    exact ⟨res, sc, hr, hlen⟩
  · exact ⟨_, _, local_transpose_offsets_length_mismatch linear local_len _ _ _ _ _ _ hl, rfl⟩

/-- **The local transpose offsets.** Under the plan invariants of two layouts over the same box,
element `linear` decodes to the local coordinate `coord` and maps to that coordinate's storage
offset in each layout, inside extra block `linear / local_len`. -/
theorem local_transpose_offsets_refines_spec {N : ℕ} (linear local_len : Std.Usize)
    (logical_shape source_perm dest_perm source_shape_memory dest_shape_memory
      scratch : Slice Std.Usize) (Ls Ld : Layout N) (extra : ℕ) (hbox : SameBox Ls Ld)
    (hshape : vals logical_shape = List.ofFn Ls.ext) (hlen : local_len.val = Ls.localLen)
    (hpos : 0 < Ls.localLen) (hlin : linear.val < Ls.localLen * extra)
    (hmax : Ls.localLen * extra ≤ Usize.max)
    (hsp : vals source_perm = permVals Ls.perm) (hdp : vals dest_perm = permVals Ld.perm)
    (hsm : vals source_shape_memory = List.ofFn Ls.memExt)
    (hdm : vals dest_shape_memory = List.ofFn Ld.memExt) (hscratch : scratch.length = N) :
    ∃ s d scratch', local_transpose_offsets linear local_len logical_shape source_perm dest_perm
        source_shape_memory dest_shape_memory scratch = ok (.Ok (s, d), scratch') ∧
      vals scratch' = List.ofFn (decodeCoord Ls (linear.val % Ls.localLen)) ∧
      s.val = linear.val / Ls.localLen * Ls.localLen +
        Ls.off (fun a => Ls.lo a + decodeCoord Ls (linear.val % Ls.localLen) a) ∧
      d.val = linear.val / Ls.localLen * Ls.localLen +
        Ld.off (fun a => Ld.lo a + decodeCoord Ls (linear.val % Ls.localLen) a) := by
  have hlenOf (s : Slice Std.Usize) (l : List ℕ) (h : vals s = l) : s.length = l.length := by
    rw [← vals_length, h]
  have hN : logical_shape.length = N := by rw [hlenOf _ _ hshape, List.length_ofFn]
  have h1 : source_perm.length = logical_shape.length := by
    rw [hlenOf _ _ hsp, hN, permVals, List.length_ofFn]
  have h2 : dest_perm.length = logical_shape.length := by
    rw [hlenOf _ _ hdp, hN, permVals, List.length_ofFn]
  have h3 : source_shape_memory.length = logical_shape.length := by
    rw [hlenOf _ _ hsm, hN, List.length_ofFn]
  have h4 : dest_shape_memory.length = logical_shape.length := by
    rw [hlenOf _ _ hdm, hN, List.length_ofFn]
  have h5 : scratch.length = logical_shape.length := by rw [hscratch, hN]
  have hL : local_len.val ≠ 0 := by omega
  have hext : ∀ a, 0 < Ls.ext a := Layout.ext_pos Ls hpos
  have hdl : ∀ a, decodeCoord Ls (linear.val % Ls.localLen) a < Ls.ext a :=
    finColDecode_lt N Ls.ext hext _ (Nat.mod_lt _ hpos)
  have hdec : colMajorDecode (vals logical_shape) (linear.val % local_len.val) =
      List.ofFn (decodeCoord Ls (linear.val % Ls.localLen)) := by
    rw [hshape, hlen, ← ofFn_finColDecode]; rfl
  have hVS : pd_pv (List.ofFn (decodeCoord Ls (linear.val % Ls.localLen))) (vals source_perm) =
      List.ofFn (fun p => decodeCoord Ls (linear.val % Ls.localLen) (Ls.perm p)) := by
    rw [hsp, pd_pv_ofFn]
  have hVD : pd_pv (List.ofFn (decodeCoord Ls (linear.val % Ls.localLen))) (vals dest_perm) =
      List.ofFn (fun p => decodeCoord Ls (linear.val % Ls.localLen) (Ld.perm p)) := by
    rw [hdp, pd_pv_ofFn]
  have hbS : ∀ p, decodeCoord Ls (linear.val % Ls.localLen) (Ls.perm p) < Ls.memExt p :=
    fun p => hdl _
  have hbD : ∀ p, decodeCoord Ls (linear.val % Ls.localLen) (Ld.perm p) < Ld.memExt p :=
    fun p => by rw [Layout.memExt, ← hbox.ext_eq]; exact hdl _
  have hcS : colMajorOffset (vals source_shape_memory)
      (List.ofFn fun p => decodeCoord Ls (linear.val % Ls.localLen) (Ls.perm p)) =
      Ls.off (fun a => Ls.lo a + decodeCoord Ls (linear.val % Ls.localLen) a) := by
    rw [hsm, ← finColOff_eq_colMajorOffset, pd_off]
  have hcD : colMajorOffset (vals dest_shape_memory)
      (List.ofFn fun p => decodeCoord Ls (linear.val % Ls.localLen) (Ld.perm p)) =
      Ld.off (fun a => Ld.lo a + decodeCoord Ls (linear.val % Ls.localLen) a) := by
    rw [hdm, ← finColOff_eq_colMajorOffset, pd_off]
  have hpS : (vals source_shape_memory).prod = Ls.localLen := by
    rw [hsm, List.prod_ofFn, ← Layout.localLen_eq_memProd]
  have hpD : (vals dest_shape_memory).prod = Ls.localLen := by
    rw [hdm, List.prod_ofFn, ← Layout.localLen_eq_memProd, ← hbox.localLen_eq]
  have hFS : List.Forall₂ (· < ·)
      (List.ofFn fun p => decodeCoord Ls (linear.val % Ls.localLen) (Ls.perm p))
      (vals source_shape_memory) := by
    rw [hsm]; exact (forall₂_ofFn _ _).mpr hbS
  have hFD : List.Forall₂ (· < ·)
      (List.ofFn fun p => decodeCoord Ls (linear.val % Ls.localLen) (Ld.perm p))
      (vals dest_shape_memory) := by
    rw [hdm]; exact (forall₂_ofFn _ _).mpr hbD
  have hltS := colMajorOffset_lt_prod _ _ hFS
  have hltD := colMajorOffset_lt_prod _ _ hFD
  rw [hcS, hpS] at hltS
  rw [hcD, hpD] at hltD
  have hextra : linear.val / Ls.localLen + 1 ≤ extra :=
    (Nat.div_lt_iff_lt_mul hpos).2 (by rwa [Nat.mul_comm])
  have hblk : linear.val / Ls.localLen * Ls.localLen + Ls.localLen ≤ Usize.max := by
    have := Nat.mul_le_mul_right Ls.localLen hextra
    rw [Nat.add_one_mul, Nat.mul_comm extra] at this
    omega
  have hgood : pd_good linear.val local_len.val (vals logical_shape) (vals source_perm)
      (vals dest_perm) (vals source_shape_memory) (vals dest_shape_memory) := by
    unfold pd_good
    rw [hdec, hVS, hVD, hcS, hcD, hpS, hpD, hlen]
    refine ⟨fun i hi => ?_, hFS, by omega, hFD, by omega, by omega, by omega⟩
    · rw [hshape, List.length_ofFn] at hi
      unfold pd_bad
      rw [hshape, hsp, hdp, List.length_ofFn, permVals, permVals, List.getElem!_ofFn _ _ hi,
        List.getElem!_ofFn _ _ hi, List.getElem!_ofFn _ _ hi]
      have := hext ⟨i, hi⟩
      have := (Ls.perm ⟨i, hi⟩).isLt
      have := (Ld.perm ⟨i, hi⟩).isLt
      omega
  obtain ⟨⟨res, sc⟩, hr, -, -, hp⟩ :=
    wp_spec_to_exists (pd_main_spec linear local_len _ _ _ _ _ _ h1 h2 h3 h4 h5 hL)
  obtain ⟨s, d, hres, hvsc, hs, hd⟩ := hp hgood
  dsimp only at hres hvsc
  subst hres
  refine ⟨s, d, sc, hr, ?_, ?_, ?_⟩
  · rw [hvsc, hdec]
  · rw [hs, hdec, hVS, hcS, hlen]
  · rw [hd, hdec, hVD, hcD, hlen]

/-- The same result as `Algorithm.Array.Transpose.LayoutAndLocal.localIndex`, the modeled `logical_offsets`. -/
theorem local_transpose_offsets_localIndex {N : ℕ} (linear local_len : Std.Usize)
    (logical_shape source_perm dest_perm source_shape_memory dest_shape_memory
      scratch : Slice Std.Usize) (Ls Ld : Layout N) (extra : ℕ) (hbox : SameBox Ls Ld)
    (hshape : vals logical_shape = List.ofFn Ls.ext) (hlen : local_len.val = Ls.localLen)
    (hpos : 0 < Ls.localLen) (hlin : linear.val < Ls.localLen * extra)
    (hmax : Ls.localLen * extra ≤ Usize.max)
    (hsp : vals source_perm = permVals Ls.perm) (hdp : vals dest_perm = permVals Ld.perm)
    (hsm : vals source_shape_memory = List.ofFn Ls.memExt)
    (hdm : vals dest_shape_memory = List.ofFn Ld.memExt) (hscratch : scratch.length = N) :
    ∃ s d scratch', local_transpose_offsets linear local_len logical_shape source_perm dest_perm
        source_shape_memory dest_shape_memory scratch = ok (.Ok (s, d), scratch') ∧
      s.val = localIndex Ls Ls extra linear.val ∧ d.val = localIndex Ls Ld extra linear.val := by
  obtain ⟨s, d, sc, hr, -, hs, hd⟩ := local_transpose_offsets_refines_spec linear local_len
    logical_shape source_perm dest_perm source_shape_memory dest_shape_memory scratch Ls Ld extra
    hbox hshape hlen hpos hlin hmax hsp hdp hsm hdm hscratch
  exact ⟨s, d, sc, hr, by rw [hs, pd_off, finColOff_eq_finColMajor]; rfl,
    by rw [hd, pd_off, finColOff_eq_finColMajor, localIndex, ← hbox.localLen_eq]⟩

end PartD

end PencilSpec.Impl.Array.Transpose.LocalTranspose
