import Aeneas
import PencilSpec.Algorithm.Array.ArrayLayout
import PencilSpec.Algorithm.Array.SpatialRemap.Routing
import PencilSpec.Algorithm.Array.SpatialRemap.Agreement
import PencilSpec.Impl.Array.Layout.Arithmetic
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.SpatialRemapKernel

/-! Refinement of the coordinate kernels of `spatial_remap_kernel.rs`. Every public kernel returns
an outer `ok` on all inputs and both `usize` widths.
- `sign_word`: the byte of the sign, injective on `i8`.
- `decode_local_logical`, `decode_global_coordinate`: `colMajorDecode` on acceptance, with `out`
  unchanged on every error.
- `local_source_offset`: `Layout.off` of an in-box coordinate whose memory extents multiply within
  `usize`. -/
namespace PencilSpec.Impl.Array.SpatialRemap.Coords

open Aeneas Aeneas.Std Result
open PencilSpec.Algorithm.Array.ArrayLayout
open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.SpatialRemapKernel

/-! ## Slice contents and reference predicates -/

/-- The checks `decode_local_logical` runs before it writes `out`. -/
def DecodeAccepts (idx len : ℕ) (shape : List ℕ) (outLen : ℕ) : Prop :=
  shape.length = outLen ∧ idx < len ∧ (∀ d ∈ shape, 0 < d) ∧ idx < shape.prod

/-- The pre-check of `local_source_offset`: equal lengths, `lo ≤ g < hi` on every axis, and
every memory position names an axis below the rank. -/
def BoxAccepts (g lo hi perm shapeMem : List ℕ) : Prop :=
  lo.length = g.length ∧ hi.length = g.length ∧ perm.length = g.length ∧
    shapeMem.length = g.length ∧
    ∀ i < g.length, lo[i]! ≤ g[i]! ∧ g[i]! < hi[i]! ∧ perm[i]! < g.length

/-- The local coordinates in memory order: position `pos` holds
`g[perm[pos]] - lo[perm[pos]]`. -/
def memCoords (g lo perm : List ℕ) : List ℕ := perm.map (fun a => g[a]! - lo[a]!)

/-! ## Private helpers -/

private lemma pa_foldl_div (shape : List ℕ) (idx : ℕ) :
    shape.foldl (· / ·) idx = idx / shape.prod := by
  induction shape generalizing idx with
  | nil => simp
  | cons d ds ih => simp [ih, Nat.div_div_eq_div_mul]

/-- `radix_fits` accepts exactly positive extents with `v` below their product. -/
private lemma pa_radix_fits_spec (v : Std.Usize) (S : Slice Std.Usize) :
    radix_fits v S ⦃ b => b = true ↔ ((∀ d ∈ vals S, 0 < d) ∧ v.val < (vals S).prod) ⦄ := by
  wp_slice_loop radix_fits radix_fits_loop body radix_fits_loop.body
    measure (fun st : Std.Usize × Std.Usize => S.length - st.2.val)
    inv (fun st : Std.Usize × Std.Usize =>
      st.2.val ≤ S.length ∧ (∀ d ∈ (vals S).take st.2.val, 0 < d) ∧
      st.1.val = v.val / ((vals S).take st.2.val).prod)
    as ⟨r, k⟩ ⟨hk, hpos, hr⟩ if hlt' | hge
  · wp_idx S k as e rfl
    have hget := vals_get S k.val hlt'
    by_cases h0 : S.val[k.val] = 0#usize
    · simp only [h0, ↓reduceIte, WP.spec_ok, Bool.false_eq_true, false_iff, not_and]
      intro hall
      have hmem : (vals S)[k.val]! ∈ vals S := by
        rw [getElem!_pos (vals S) k.val (by simpa using hlt')]
        exact List.getElem_mem _
      have := hall _ hmem
      rw [hget, h0] at this
      simp at this
    · have he : (S.val[k.val]).val ≠ 0 := fun e => h0 (UScalar.eq_of_val_eq (by simpa using e))
      simp only [h0, ↓reduceIte]
      wp_bind (Usize.div_spec r he) => r1 hr1
      wp_step_i S k as k1 hk1
      simp only [WP.spec_ok]
      have htake := list_take_succ (vals S) k.val (by simpa using hlt')
      rw [← getElem!_pos (vals S) k.val (by simpa using hlt'), hget] at htake
      refine ⟨⟨by omega, ?_, ?_⟩, by omega⟩
      · rw [hk1, htake]
        intro d hd
        rcases List.mem_append.1 hd with hd | hd
        · exact hpos d hd
        · rw [List.mem_singleton.1 hd]; omega
      · rw [hk1, htake, hr1, hr, List.prod_append, List.prod_singleton,
          Nat.div_div_eq_div_mul]
  · simp only [WP.spec_ok]
    rw [List.take_of_length_le (by rw [vals_length]; omega)] at hpos hr
    have hprod : 0 < (vals S).prod := List.prod_pos hpos
    have hrv : (r = 0#usize) ↔ r.val = 0 :=
      ⟨fun h => by rw [h]; rfl, fun h => UScalar.eq_of_val_eq (by simpa using h)⟩
    simp only [decide_eq_true_eq, hrv, hr, Nat.div_eq_zero_iff_lt hprod]
    exact ⟨fun h => ⟨hpos, h⟩, fun h => h.2⟩

/-- `write_digits` writes `colMajorDecode` when every extent is nonzero. -/
private lemma pa_write_digits_spec (S out : Slice Std.Usize) (m : Std.Usize)
    (hlen : out.length = S.length) (hnz : ∀ i < S.length, (vals S)[i]! ≠ 0) :
    write_digits m S out ⦃ o => vals o = colMajorDecode (vals S) m.val ⦄ := by
  wp_slice_loop write_digits write_digits_loop body write_digits_loop.body
    measure (fun st : Slice Std.Usize × Std.Usize × Std.Usize => S.length - st.2.2.val)
    inv (fun st : Slice Std.Usize × Std.Usize × Std.Usize =>
      st.1.length = out.length ∧ st.2.2.val ≤ S.length ∧
      (vals st.1).take st.2.2.val ++ colMajorDecode ((vals S).drop st.2.2.val) st.2.1.val =
        colMajorDecode (vals S) m.val)
    as ⟨o, r, k⟩ ⟨hol, hk, hinv⟩ if hlt' | hge
  · wp_idx S k as e rfl
    have he : (S.val[k.val]).val ≠ 0 := by rw [← vals_get]; exact hnz _ hlt'
    wp_bind (Usize.rem_spec r he) => i1 hi1
    wp_bind (Slice.update_spec o k i1 (by omega)) as s rfl
    wp_bind (Usize.div_spec r he) => r1 hr1
    wp_step_i S k as k1 hk1
    simp only [WP.spec_ok]
    refine ⟨⟨by simp [hol], by omega, ?_⟩, by omega⟩
    rw [hk1, vals_set, hi1, list_take_set _ _ _ (by rw [vals_length]; omega), hr1,
      List.append_assoc, List.singleton_append, ← hinv, vals_drop S k.val hlt']
    rfl
  · simp only [WP.spec_ok]
    rw [List.take_of_length_le (by rw [vals_length]; omega),
      List.drop_of_length_le (by rw [vals_length]; omega)] at hinv
    simpa [colMajorDecode] using hinv

/-! ## `sign_word` -/

theorem sign_word_spec (s : Std.I8) : ∃ w, sign_word s = ok w ∧ w.val = (s.val % 256).toNat := by
  refine ⟨UScalar.cast .U64 (IScalar.hcast .U8 s), by simp [sign_word, lift], ?_⟩
  simp only [UScalar.cast_val_eq, IScalar.hcast_val_eq]
  simp
  omega

theorem sign_word_injective (s₁ s₂ : Std.I8) (h : sign_word s₁ = sign_word s₂) : s₁ = s₂ := by
  obtain ⟨w₁, h₁, hv₁⟩ := sign_word_spec s₁
  obtain ⟨w₂, h₂, hv₂⟩ := sign_word_spec s₂
  obtain rfl := Result.ok_injective (h₁.symm.trans (h.trans h₂))
  have b₁ := s₁.hBounds; have b₂ := s₂.hBounds
  apply IScalar.eq_of_val_eq; simp at b₁ b₂; omega

/-! ## Coordinate decoding -/

/-- With positive extents, the residual of the radix division is zero exactly below the
product: the `rem == 0` check of `decode_local_logical` is the bound `idx < shape.prod`. -/
theorem radix_residual_zero_iff (shape : List ℕ) (idx : ℕ) (hpos : ∀ d ∈ shape, 0 < d) :
    shape.foldl (· / ·) idx = 0 ↔ idx < shape.prod := by
  rw [pa_foldl_div, Nat.div_eq_zero_iff_lt (List.prod_pos hpos)]

theorem decode_local_logical_refines_colMajorDecode (idx len : Std.Usize)
    (shape out : Slice Std.Usize) :
    ∃ r out', decode_local_logical idx len shape out = ok (r, out') ∧
      (DecodeAccepts idx.val len.val (vals shape) out.length →
        r = .Ok () ∧ vals out' = colMajorDecode (vals shape) idx.val) ∧
      (¬ DecodeAccepts idx.val len.val (vals shape) out.length →
        r = .Err .StructuralInconsistency ∧ out' = out) := by
  have key : decode_local_logical idx len shape out ⦃ p =>
      (DecodeAccepts idx.val len.val (vals shape) out.length →
        p.1 = .Ok () ∧ vals p.2 = colMajorDecode (vals shape) idx.val) ∧
      (¬ DecodeAccepts idx.val len.val (vals shape) out.length →
        p.1 = .Err .StructuralInconsistency ∧ p.2 = out) ⦄ := by
    unfold decode_local_logical
    by_cases hl : shape.length = out.length
    · simp only [slice_len_eq_false hl, Bool.false_eq_true, ↓reduceIte]
      by_cases hi : idx.val < len.val
      · have hi' : ¬ (idx ≥ len) := by scalar_tac
        simp only [hi', ↓reduceIte]
        wp_bind (pa_radix_fits_spec idx shape) => b hb
        cases b
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          have hna : ¬ DecodeAccepts idx.val len.val (vals shape) out.length :=
            fun ⟨_, _, hp, hlt⟩ => absurd (hb.2 ⟨hp, hlt⟩) (by simp)
          exact ⟨fun h => absurd h hna, fun _ => by simp⟩
        · simp only [↓reduceIte]
          obtain ⟨hp, hlt⟩ := hb.1 rfl
          have hacc : DecodeAccepts idx.val len.val (vals shape) out.length :=
            ⟨by simpa using hl, hi, hp, hlt⟩
          have hnz : ∀ i < shape.length, (vals shape)[i]! ≠ 0 := by
            intro i hi2
            have := hp _ (List.getElem_mem (l := vals shape) (n := i) (by simpa using hi2))
            rw [← getElem!_pos (vals shape) i (by simpa using hi2)] at this
            omega
          wp_bind (pa_write_digits_spec shape out idx hl.symm hnz) => o ho
          wp_ok ⟨fun _ => ⟨rfl, ho⟩, fun h => absurd hacc h⟩
      · have hi' : idx ≥ len := by scalar_tac
        simp only [hi', ↓reduceIte, WP.spec_ok]
        have hna : ¬ DecodeAccepts idx.val len.val (vals shape) out.length :=
          fun ⟨_, h, _⟩ => hi h
        exact ⟨fun h => absurd h hna, fun _ => by simp⟩
    · simp only [slice_len_ne_true hl, ↓reduceIte, WP.spec_ok]
      have hna : ¬ DecodeAccepts idx.val len.val (vals shape) out.length :=
        fun ⟨h, _⟩ => hl (by simpa using h)
      exact ⟨fun h => absurd h hna, fun _ => by simp⟩
  obtain ⟨⟨r, o⟩, h, hp⟩ := wp_spec_to_exists key
  exact ⟨r, o, h, hp⟩

/-- The decoded coordinate is in bounds and encodes back to the index. -/
theorem decode_local_logical_roundtrip (idx len : Std.Usize) (shape out out' : Slice Std.Usize)
    (h : decode_local_logical idx len shape out = ok (.Ok (), out')) :
    List.Forall₂ (· < ·) (vals out') (vals shape) ∧
      colMajorOffset (vals shape) (vals out') = idx.val ∧ idx.val < len.val := by
  obtain ⟨r, o, h', hacc, hrej⟩ := decode_local_logical_refines_colMajorDecode idx len shape out
  rw [h, Result.ok.injEq, Prod.mk.injEq] at h'
  obtain ⟨rfl, rfl⟩ := h'
  by_cases ha : DecodeAccepts idx.val len.val (vals shape) out.length
  · obtain ⟨-, hv⟩ := hacc ha
    obtain ⟨-, hlt, -, hprod⟩ := ha
    rw [hv]
    exact ⟨colMajorDecode_inBounds _ _ hprod, colMajorOffset_decode _ _ hprod, hlt⟩
  · exact absurd (hrej ha).1 (by simp)

theorem decode_global_coordinate_refines_colMajorDecode (gi : Std.U64) (len : Std.Usize)
    (shape out : Slice Std.Usize) :
    ∃ r out', decode_global_coordinate gi len shape out = ok (r, out') ∧
      (gi.val ≤ Usize.max ∧ DecodeAccepts gi.val len.val (vals shape) out.length →
        r = .Ok () ∧ vals out' = colMajorDecode (vals shape) gi.val) ∧
      (¬ (gi.val ≤ Usize.max ∧ DecodeAccepts gi.val len.val (vals shape) out.length) →
        r = .Err .StructuralInconsistency ∧ out' = out) := by
  have hmax : (UScalar.cast .U64 core.num.Usize.MAX).val = Usize.max := by
    rw [UScalar.cast_val_eq]
    apply Nat.mod_eq_of_lt
    rcases Usize.bounds_eq with h | h <;> simp [h, U32.max_eq, U64.max_eq]
  by_cases hg : gi.val ≤ Usize.max
  · have hgt : ¬ (gi > UScalar.cast .U64 core.num.Usize.MAX) := by
      scalar_tac
    obtain ⟨r, o, h, hacc, hrej⟩ := decode_local_logical_refines_colMajorDecode
      (UScalar.cast .Usize gi) len shape out
    have hc : (UScalar.cast .Usize gi).val = gi.val := by
      rw [UScalar.cast_val_eq]
      apply Nat.mod_eq_of_lt
      scalar_tac
    refine ⟨r, o, ?_, ?_, ?_⟩
    · simp only [decode_global_coordinate, lift, bind_ok, hgt, ↓reduceIte]
      exact h
    · rintro ⟨-, ha⟩
      rw [← hc]
      exact hacc (by rwa [hc])
    · intro hna
      exact hrej (fun ha => hna ⟨hg, by rwa [hc] at ha⟩)
  · have hgt : gi > UScalar.cast .U64 core.num.Usize.MAX := by
      scalar_tac
    refine ⟨.Err .StructuralInconsistency, out, ?_, fun h => absurd h.1 hg, fun _ => by simp⟩
    simp only [decode_global_coordinate, lift, bind_ok, hgt, ↓reduceIte]

/-! ## `local_source_offset` -/

/-- One axis of `inside_box_with_axes`' check. -/
private def pb_BoxStep (g lo hi perm : Slice Std.Usize) (i : ℕ) : Prop :=
  (vals lo)[i]! ≤ (vals g)[i]! ∧ (vals g)[i]! < (vals hi)[i]! ∧ (vals perm)[i]! < g.length

private lemma pb_box_loop_spec (g lo hi perm : Slice Std.Usize) (hlo : lo.length = g.length)
    (hhi : hi.length = g.length) (hpe : perm.length = g.length) :
    inside_box_with_axes_loop g lo hi perm (Slice.len g) 0#usize
      ⦃ b => (b = true ↔ ∀ i < g.length, pb_BoxStep g lo hi perm i) ⦄ := by
  wp_slice_loop inside_box_with_axes_loop body inside_box_with_axes_loop.body
    measure (fun i : Std.Usize => g.length - i.val)
    inv (fun i : Std.Usize => i.val ≤ g.length ∧ ∀ j < i.val, pb_BoxStep g lo hi perm j)
    as i ⟨hle, hprev⟩ if hlt' | hge
  · have hll : i.val < lo.val.length := by rw [← Slice.length, hlo]; exact hlt'
    have hhl : i.val < hi.val.length := by rw [← Slice.length, hhi]; exact hlt'
    have hpl : i.val < perm.val.length := by rw [← Slice.length, hpe]; exact hlt'
    have hg := vals_get g i.val hlt'
    have hl := vals_get lo i.val hll
    have hh := vals_get hi i.val hhl
    have hp := vals_get perm i.val hpl
    wp_idx g i as x rfl
    wp_idx lo i as y rfl
    by_cases h1 : g.val[i.val] < lo.val[i.val]
    · simp only [h1, ↓reduceIte, WP.spec_ok, Bool.false_eq_true, false_iff, not_forall]
      refine ⟨i.val, hlt', fun h => ?_⟩
      have := h.1
      rw [hl, hg] at this
      have h1' : (g.val[i.val]).val < (lo.val[i.val]).val := h1
      omega
    · simp only [h1, ↓reduceIte]
      wp_idx hi i as z rfl
      by_cases h2 : g.val[i.val] ≥ hi.val[i.val]
      · simp only [h2, ↓reduceIte, WP.spec_ok, Bool.false_eq_true, false_iff, not_forall]
        refine ⟨i.val, hlt', fun h => ?_⟩
        have := h.2.1
        rw [hh, hg] at this
        have h2' : (hi.val[i.val]).val ≤ (g.val[i.val]).val := h2
        omega
      · simp only [h2, ↓reduceIte]
        wp_idx perm i as w rfl
        by_cases h3 : perm.val[i.val] ≥ Slice.len g
        · simp only [h3, ↓reduceIte, WP.spec_ok, Bool.false_eq_true, false_iff, not_forall]
          refine ⟨i.val, hlt', fun h => ?_⟩
          have := h.2.2
          rw [hp] at this
          have h3' : g.length ≤ (perm.val[i.val]).val := by simpa using h3
          omega
        · simp only [h3, ↓reduceIte]
          wp_add_one_slice g i hlt' as j hj'
          have hok : pb_BoxStep g lo hi perm i.val := by
            have h1' : ¬ (g.val[i.val]).val < (lo.val[i.val]).val := h1
            have h2' : ¬ (hi.val[i.val]).val ≤ (g.val[i.val]).val := h2
            have h3' : ¬ g.length ≤ (perm.val[i.val]).val := by simpa using h3
            unfold pb_BoxStep
            rw [hg, hl, hh, hp]
            omega
          simp only [WP.spec_ok]
          refine ⟨⟨by omega, fun b hb => ?_⟩, by omega⟩
          rcases Nat.lt_or_ge b i.val with h | h
          · exact hprev b h
          · exact (show b = i.val by omega) ▸ hok
  · simp only [WP.spec_ok, true_iff]
    intro b hb
    exact hprev b (by omega)

private lemma pb_memCoords_length (gl lol pl : List ℕ) :
    (memCoords gl lol pl).length = pl.length := by
  simp [memCoords]

private lemma pb_memCoords_get (gl lol pl : List ℕ) (b : ℕ) (hb : b < pl.length) :
    (memCoords gl lol pl)[b]! = gl[pl[b]!]! - lol[pl[b]!]! := by
  rw [getElem!_pos (memCoords gl lol pl) b (by rw [pb_memCoords_length]; exact hb),
    getElem!_pos pl b hb]
  simp [memCoords]

private lemma pb_take_succ (l : List ℕ) (b : ℕ) (hb : b < l.length) :
    l.take (b + 1) = l.take b ++ [l[b]!] := by
  rw [list_take_succ l b hb, getElem_eq_getElem! l b hb]

private lemma pb_forall2_iff (C S : List ℕ) (h : C.length = S.length) :
    List.Forall₂ (· < ·) C S ↔ ∀ b < C.length, C[b]! < S[b]! := by
  rw [List.forall₂_iff_get]
  constructor
  · rintro ⟨_, hf⟩ b hb
    rw [getElem!_pos C b hb, getElem!_pos S b (h ▸ hb)]
    exact hf b hb (h ▸ hb)
  · intro hf
    refine ⟨h, fun b h1 h2 => ?_⟩
    have := hf b h1
    rwa [getElem!_pos C b h1, getElem!_pos S b h2] at this

private lemma pb_prod_pos {C S : List ℕ} (hF : List.Forall₂ (· < ·) C S) : 0 < S.prod := by
  induction hF with
  | nil => simp
  | cons hab _ ih =>
    rw [List.prod_cons]
    exact Nat.mul_pos (by omega) ih

private lemma pb_overflow_bound (C S : List ℕ) (hF : List.Forall₂ (· < ·) C S) (k : ℕ) :
    colMajorOffset (S.take k) (C.take k) < S.prod ∧ (S.take k).prod ≤ S.prod := by
  have hle : (S.take k).prod ≤ S.prod := by
    rw [← List.prod_take_mul_prod_drop S k]
    exact Nat.le_mul_of_pos_right _ (pb_prod_pos (List.forall₂_drop k hF))
  exact ⟨lt_of_lt_of_le (colMajorOffset_lt_prod _ _ (List.forall₂_take k hF)) hle, hle⟩

private def pb_MoPost (g lo perm shapeMem : Slice Std.Usize) :
    core.result.Result Std.Usize SpatialRemapKernelError → Prop
  | .Ok off => List.Forall₂ (· < ·) (memCoords (vals g) (vals lo) (vals perm)) (vals shapeMem) ∧
      off.val = colMajorOffset (vals shapeMem) (memCoords (vals g) (vals lo) (vals perm))
  | .Err .StructuralInconsistency =>
      ¬ List.Forall₂ (· < ·) (memCoords (vals g) (vals lo) (vals perm)) (vals shapeMem)
  | .Err .SizeOverflow =>
      List.Forall₂ (· < ·) (memCoords (vals g) (vals lo) (vals perm)) (vals shapeMem) →
        Usize.max < (vals shapeMem).prod
  | .Err _ => False

private def pb_MoInv (g lo perm shapeMem : Slice Std.Usize)
    (st : Std.Usize × Std.Usize × Std.Usize) : Prop :=
  st.2.2.val ≤ perm.length ∧
    (∀ b < st.2.2.val, (memCoords (vals g) (vals lo) (vals perm))[b]! < (vals shapeMem)[b]!) ∧
    st.1.val = colMajorOffset ((vals shapeMem).take st.2.2.val)
      ((memCoords (vals g) (vals lo) (vals perm)).take st.2.2.val) ∧
    (st.2.2.val < perm.length → st.2.1.val = ((vals shapeMem).take st.2.2.val).prod)

private lemma pb_mo_loop_spec (g lo hi perm shapeMem : Slice Std.Usize)
    (hbox : BoxAccepts (vals g) (vals lo) (vals hi) (vals perm) (vals shapeMem)) :
    memory_offset_loop g lo perm shapeMem 0#usize 1#usize 0#usize
      ⦃ pb_MoPost g lo perm shapeMem ⦄ := by
  obtain ⟨hlo, -, hpe, hsm, hall⟩ := hbox
  simp only [vals_length] at hlo hpe hsm hall
  have hCl : (memCoords (vals g) (vals lo) (vals perm)).length = perm.length := by
    rw [pb_memCoords_length, vals_length]
  have hSl : (vals shapeMem).length = perm.length := by rw [vals_length]; omega
  wp_slice_loop' memory_offset_loop body memory_offset_loop.body
    measure (fun st : Std.Usize × Std.Usize × Std.Usize => perm.length - st.2.2.val)
    inv (pb_MoInv g lo perm shapeMem)
    as ⟨o, s, j⟩ ⟨hle, hprev, ho, hs⟩ if hlt' | hge
  · have hs' := hs hlt'
    wp_idx perm j as ax rfl
    have hp := vals_get perm j.val hlt'
    have hax : (perm.val[j.val]).val < g.length := by
      have := (hall j.val (by omega)).2.2
      rwa [hp] at this
    have haxl : (perm.val[j.val]).val < lo.val.length := by
      rw [← Slice.length, hlo]; exact hax
    wp_bind (Slice.index_usize_spec g _ hax) as x rfl
    wp_bind (Slice.index_usize_spec lo _ haxl) as y rfl
    have hlog : (lo.val[(perm.val[j.val]).val]).val ≤ (g.val[(perm.val[j.val]).val]).val := by
      have := (hall _ hax).1
      rwa [vals_get lo _ haxl, vals_get g _ hax] at this
    wp_bind (Usize.sub_spec hlog) as c ⟨hcv, -⟩
    have hC : (memCoords (vals g) (vals lo) (vals perm))[j.val]! = c.val := by
      rw [pb_memCoords_get _ _ _ _ (by rw [vals_length]; exact hlt'), hp,
        vals_get g _ hax, vals_get lo _ haxl, hcv]
    have hjs : j.val < shapeMem.val.length := by rw [← Slice.length]; omega
    wp_idx shapeMem j as e rfl
    have hS := vals_get shapeMem j.val hjs
    by_cases hge : c ≥ shapeMem.val[j.val]
    · simp only [hge, ↓reduceIte, WP.spec_ok, pb_MoPost]
      intro hF
      have := (pb_forall2_iff _ _ (by omega)).1 hF j.val (by omega)
      rw [hC, hS] at this
      have hge' : (shapeMem.val[j.val]).val ≤ c.val := hge
      omega
    · have hin : c.val < (shapeMem.val[j.val]).val := by
        have := hge; simp only [ge_iff_le, not_le] at this; exact this
      simp only [hge, ↓reduceIte]
      have hts := pb_take_succ (vals shapeMem) j.val (by omega)
      have htc := pb_take_succ (memCoords (vals g) (vals lo) (vals perm)) j.val (by omega)
      have hprodS : ((vals shapeMem).take (j.val + 1)).prod =
          s.val * (shapeMem.val[j.val]).val := by
        rw [hts, List.prod_append, List.prod_singleton, hS, hs']
      have hoffS : colMajorOffset ((vals shapeMem).take (j.val + 1))
          ((memCoords (vals g) (vals lo) (vals perm)).take (j.val + 1)) =
          o.val + c.val * s.val := by
        rw [hts, htc, colMajorOffset_append _ _ _ _ (by simp [hCl, hSl]), ho, hC, hs']
      have hbd (hF : List.Forall₂ (· < ·) (memCoords (vals g) (vals lo) (vals perm))
          (vals shapeMem)) :
          o.val + c.val * s.val < (vals shapeMem).prod ∧
            s.val * (shapeMem.val[j.val]).val ≤ (vals shapeMem).prod := by
        have := pb_overflow_bound _ _ hF (j.val + 1)
        rw [hoffS, hprodS] at this
        exact this
      wp_checked_mul hc1 | v hv
      · simp only [WP.spec_ok, pb_MoPost]
        intro hF
        have := hbd hF
        have : c.val * s.val ≤ o.val + c.val * s.val := Nat.le_add_left _ _
        omega
      · wp_checked_add hc2 | w hw
        · rw [hv] at hc2
          simp only [WP.spec_ok, pb_MoPost]
          intro hF; have := hbd hF; omega
        · wp_add_one_slice perm j hlt' as j1 hj1'
          have hoffW : w.val = colMajorOffset ((vals shapeMem).take j1.val)
              ((memCoords (vals g) (vals lo) (vals perm)).take j1.val) := by
            rw [hj1', hoffS, hw, hv]
          have hprevW : ∀ b < j1.val,
              (memCoords (vals g) (vals lo) (vals perm))[b]! < (vals shapeMem)[b]! := by
            intro b hb
            rcases Nat.lt_or_ge b j.val with h | h
            · exact hprev b h
            · rw [show b = j.val by omega, hC, hS]; exact hin
          wp_if_lt hlt2 _hlt | _hge
          · wp_checked_mul hc3 | z hz
            · simp only [WP.spec_ok, pb_MoPost]
              intro hF; have := hbd hF; omega
            · simp only [WP.spec_ok, pb_MoInv]
              refine ⟨⟨by omega, hprevW, hoffW, fun _ => ?_⟩, by omega⟩
              rw [hj1', hprodS, hz]
          · simp only [WP.spec_ok, pb_MoInv]
            exact ⟨⟨by omega, hprevW, hoffW, fun h => by omega⟩, by omega⟩
  · simp only [WP.spec_ok, pb_MoPost]
    have hj : j.val = perm.length := by omega
    refine ⟨(pb_forall2_iff _ _ (by omega)).2 fun b hb => hprev b (by omega), ?_⟩
    rw [ho, List.take_of_length_le (by omega), List.take_of_length_le (by omega)]
  · refine ⟨by simp, by simp, by simp [colMajorOffset], fun _ => by simp⟩

private lemma pb_box_iff (g lo hi perm shapeMem : Slice Std.Usize) (hlo : lo.length = g.length)
    (hhi : hi.length = g.length) (hpe : perm.length = g.length)
    (hsm : shapeMem.length = g.length) :
    BoxAccepts (vals g) (vals lo) (vals hi) (vals perm) (vals shapeMem) ↔
      ∀ i < g.length, pb_BoxStep g lo hi perm i := by
  unfold BoxAccepts pb_BoxStep
  simp only [vals_length, hlo, hhi, hpe, hsm, true_and]

private def pb_Post (g lo hi perm shapeMem : Slice Std.Usize)
    (r : core.result.Result Std.Usize SpatialRemapKernelError) : Prop :=
  (BoxAccepts (vals g) (vals lo) (vals hi) (vals perm) (vals shapeMem) ∧
      pb_MoPost g lo perm shapeMem r) ∨
    (¬ BoxAccepts (vals g) (vals lo) (vals hi) (vals perm) (vals shapeMem) ∧
      r = .Err .StructuralInconsistency)

private lemma pb_main (g lo hi perm shapeMem : Slice Std.Usize) :
    ∃ r, local_source_offset g lo hi perm shapeMem = ok r ∧ pb_Post g lo hi perm shapeMem r := by
  unfold local_source_offset
  by_cases h1 : lo.length = g.length
  swap
  · refine ⟨_, by simp only [slice_len_ne_true h1, ↓reduceIte], Or.inr ⟨fun hb => h1 ?_, rfl⟩⟩
    simpa [vals_length] using hb.1
  simp only [slice_len_eq_false h1, Bool.false_eq_true, ↓reduceIte]
  by_cases h2 : hi.length = g.length
  swap
  · refine ⟨_, by simp only [slice_len_ne_true h2, ↓reduceIte], Or.inr ⟨fun hb => h2 ?_, rfl⟩⟩
    simpa [vals_length] using hb.2.1
  simp only [slice_len_eq_false h2, Bool.false_eq_true, ↓reduceIte]
  by_cases h3 : perm.length = g.length
  swap
  · refine ⟨_, by simp only [slice_len_ne_true h3, ↓reduceIte], Or.inr ⟨fun hb => h3 ?_, rfl⟩⟩
    simpa [vals_length] using hb.2.2.1
  simp only [slice_len_eq_false h3, Bool.false_eq_true, ↓reduceIte]
  by_cases h4 : shapeMem.length = g.length
  swap
  · refine ⟨_, by simp only [slice_len_ne_true h4, ↓reduceIte], Or.inr ⟨fun hb => h4 ?_, rfl⟩⟩
    simpa [vals_length] using hb.2.2.2.1
  simp only [slice_len_eq_false h4, Bool.false_eq_true, ↓reduceIte]
  obtain ⟨b, hb, hbiff⟩ := wp_spec_to_exists (pb_box_loop_spec g lo hi perm h1 h2 h3)
  have hbox := pb_box_iff g lo hi perm shapeMem h1 h2 h3 h4
  unfold inside_box_with_axes
  simp only [hb, bind_ok]
  cases b
  · refine ⟨_, by simp only [Bool.false_eq_true, ↓reduceIte], Or.inr ⟨fun h => ?_, rfl⟩⟩
    exact Bool.false_ne_true (hbiff.2 (hbox.1 h))
  · obtain ⟨r, hr, hp⟩ :=
      wp_spec_to_exists (pb_mo_loop_spec g lo hi perm shapeMem (hbox.2 (hbiff.1 rfl)))
    exact ⟨r, by simp only [↓reduceIte, memory_offset, hr], Or.inl ⟨hbox.2 (hbiff.1 rfl), hp⟩⟩

theorem local_source_offset_total (g lo hi perm shapeMem : Slice Std.Usize) :
    ∃ r, local_source_offset g lo hi perm shapeMem = ok r :=
  let ⟨r, hr, _⟩ := pb_main g lo hi perm shapeMem; ⟨r, hr⟩

theorem local_source_offset_structural (g lo hi perm shapeMem : Slice Std.Usize)
    (h : ¬ BoxAccepts (vals g) (vals lo) (vals hi) (vals perm) (vals shapeMem)) :
    local_source_offset g lo hi perm shapeMem = ok (.Err .StructuralInconsistency) := by
  obtain ⟨r, hr, ⟨hb, -⟩ | ⟨-, rfl⟩⟩ := pb_main g lo hi perm shapeMem
  · exact absurd hb h
  · exact hr

theorem local_source_offset_sound (g lo hi perm shapeMem : Slice Std.Usize) (v : Std.Usize)
    (h : local_source_offset g lo hi perm shapeMem = ok (.Ok v)) :
    BoxAccepts (vals g) (vals lo) (vals hi) (vals perm) (vals shapeMem) ∧
      List.Forall₂ (· < ·) (memCoords (vals g) (vals lo) (vals perm)) (vals shapeMem) ∧
      v.val = colMajorOffset (vals shapeMem) (memCoords (vals g) (vals lo) (vals perm)) := by
  obtain ⟨r, hr, ⟨hb, hm⟩ | ⟨-, rfl⟩⟩ := pb_main g lo hi perm shapeMem
  · obtain rfl := Result.ok_injective (hr.symm.trans h); exact ⟨hb, hm.1, hm.2⟩
  · cases Result.ok_injective (hr.symm.trans h)

theorem local_source_offset_complete (g lo hi perm shapeMem : Slice Std.Usize)
    (hbox : BoxAccepts (vals g) (vals lo) (vals hi) (vals perm) (vals shapeMem))
    (hb : List.Forall₂ (· < ·) (memCoords (vals g) (vals lo) (vals perm)) (vals shapeMem))
    (hprod : (vals shapeMem).prod ≤ Usize.max) :
    ∃ v, local_source_offset g lo hi perm shapeMem = ok (.Ok v) ∧
      v.val = colMajorOffset (vals shapeMem) (memCoords (vals g) (vals lo) (vals perm)) := by
  obtain ⟨r, hr, ⟨-, hm⟩ | ⟨hn, -⟩⟩ := pb_main g lo hi perm shapeMem
  · rcases r with v | (_ | _ | _ | _)
    · exact ⟨v, hr, hm.2⟩
    · exact absurd hb hm
    · exact absurd (hm hb) (by omega)
    · exact hm.elim
    · exact hm.elim
  · exact absurd hbox hn

theorem local_source_offset_err (g lo hi perm shapeMem : Slice Std.Usize)
    (e : SpatialRemapKernelError) (h : local_source_offset g lo hi perm shapeMem = ok (.Err e)) :
    e = .StructuralInconsistency ∨ e = .SizeOverflow := by
  obtain ⟨r, hr, ⟨-, hm⟩ | ⟨-, rfl⟩⟩ := pb_main g lo hi perm shapeMem
  · obtain rfl := Result.ok_injective (hr.symm.trans h)
    cases e <;> simp only [pb_MoPost] at hm
    · exact Or.inl rfl
    · exact Or.inr rfl
  · cases Result.ok_injective (hr.symm.trans h); exact Or.inl rfl

theorem local_source_offset_refines_layout {N : ℕ} (L : Layout N)
    (gc : Fin N → ℕ) (g lo hi perm shapeMem : Slice Std.Usize)
    (hg : vals g = List.ofFn gc) (hlo : vals lo = List.ofFn L.lo) (hhi : vals hi = List.ofFn L.hi)
    (hperm : vals perm = List.ofFn (fun p => (L.perm p).val))
    (hmem : vals shapeMem = List.ofFn L.memExt)
    (hbox : L.inBox gc) (hprod : L.localLen ≤ Usize.max) :
    ∃ v, local_source_offset g lo hi perm shapeMem = ok (.Ok v) ∧ v.val = L.off gc := by
  have hcoords : memCoords (vals g) (vals lo) (vals perm) = List.ofFn (L.memIdx gc) := by
    rw [hg, hlo, hperm, memCoords, List.map_ofFn]
    exact congrArg List.ofFn (funext fun p => by
      simp only [Function.comp_apply, list_ofFn_get! _ _ (L.perm p).isLt]; rfl)
  have hB : BoxAccepts (vals g) (vals lo) (vals hi) (vals perm) (vals shapeMem) := by
    rw [hg, hlo, hhi, hperm, hmem]
    refine ⟨by simp, by simp, by simp, by simp, fun i hi => ?_⟩
    rw [List.length_ofFn] at hi
    simp only [List.length_ofFn, list_ofFn_get! _ _ hi]
    exact ⟨(hbox ⟨i, hi⟩).1, (hbox ⟨i, hi⟩).2, (L.perm ⟨i, hi⟩).isLt⟩
  have hF : List.Forall₂ (· < ·) (memCoords (vals g) (vals lo) (vals perm)) (vals shapeMem) := by
    rw [hcoords, hmem]
    exact (forall₂_ofFn _ _).mpr (L.memIdx_lt_memExt hbox)
  have hP : (vals shapeMem).prod ≤ Usize.max := by
    rw [hmem, List.prod_ofFn]
    unfold Layout.memExt
    rw [Equiv.prod_comp L.perm L.ext]; exact hprod
  obtain ⟨v, hv, hvv⟩ := local_source_offset_complete g lo hi perm shapeMem hB hF hP
  exact ⟨v, hv, by rw [hvv, hcoords, hmem, ← finColOff_eq_colMajorOffset,
    finColOff_eq_finColMajor,
    Layout.off_eq_finColMajor_mem]⟩

/-! ## Coverage finals (#445) -/

/-- `sign_word` on every input is `Agreement.signWord`. -/
theorem sign_word_final (s : Std.I8) :
    ∃ w, sign_word s = ok w ∧
      w.val = PencilSpec.Algorithm.Array.SpatialRemap.Agreement.signWord s.val := by
  obtain ⟨w, hw, hv⟩ := sign_word_spec s
  exact ⟨w, hw, by rw [hv]; rfl⟩

/-- Both decoders on every input: `colMajorDecode` when the checks pass, else
`StructuralInconsistency` with `out` unchanged. -/
theorem decode_colMajorDecode_final :
    (∀ (idx len : Std.Usize) (shape out : Slice Std.Usize),
      ∃ r out', decode_local_logical idx len shape out = ok (r, out') ∧
        (DecodeAccepts idx.val len.val (vals shape) out.length →
          r = .Ok () ∧ vals out' = colMajorDecode (vals shape) idx.val) ∧
        (¬ DecodeAccepts idx.val len.val (vals shape) out.length →
          r = .Err .StructuralInconsistency ∧ out' = out)) ∧
    (∀ (gi : Std.U64) (len : Std.Usize) (shape out : Slice Std.Usize),
      ∃ r out', decode_global_coordinate gi len shape out = ok (r, out') ∧
        (gi.val ≤ Usize.max ∧ DecodeAccepts gi.val len.val (vals shape) out.length →
          r = .Ok () ∧ vals out' = colMajorDecode (vals shape) gi.val) ∧
        (¬ (gi.val ≤ Usize.max ∧ DecodeAccepts gi.val len.val (vals shape) out.length) →
          r = .Err .StructuralInconsistency ∧ out' = out)) :=
  ⟨decode_local_logical_refines_colMajorDecode, decode_global_coordinate_refines_colMajorDecode⟩

open PencilSpec.Algorithm.Array.SpatialRemap.Routing in
/-- `column_major_offset` of an in-box global coordinate in the source global shape is its
`requestIndex`, for a global shape whose size fits `usize`. -/
theorem column_major_offset_requestIndex {N M : ℕ}
    (p : PencilSpec.Algorithm.Array.TransposeDistributed.Pencil N M) (g : Global p)
    (shape indices : Slice Std.Usize) (hs : vals shape = List.ofFn p.globalShape)
    (hi : vals indices = List.ofFn g.val) (hfit : ∏ a, p.globalShape a ≤ Usize.max) :
    ∃ off, PencilSpec.Impl.LayoutKernel.column_major_offset shape indices = ok (.Ok off) ∧
      off.val = requestIndex p g := by
  have hls : shape.length = N := by rw [← vals_length, hs, List.length_ofFn]
  have hli : indices.length = N := by rw [← vals_length, hi, List.length_ofFn]
  obtain ⟨off, h, hoff⟩ := Layout.Arithmetic.column_major_offset_complete_of_prod shape indices
    (hls.trans hli.symm)
    (fun a ha => by
      rw [hs, hi, List.getD_eq_getElem _ _ (by simp; omega),
        List.getD_eq_getElem _ _ (by simp; omega), List.getElem_ofFn, List.getElem_ofFn]
      exact g.prop ⟨a, by omega⟩)
    (by rw [hs, List.prod_ofFn]; exact hfit)
  exact ⟨off, h, by rw [hoff, hs, hi, ← finColOff_eq_colMajorOffset]; rfl⟩

open PencilSpec.Algorithm.Array.SpatialRemap.Routing in
/-- `local_source_offset` of an owned coordinate, with the owner's box bounds, permutation and
memory extents, is its `localSlot`, for a local block whose size fits `usize`. -/
theorem local_source_offset_localSlot {N M ranks : ℕ}
    (p : PencilSpec.Algorithm.Array.TransposeDistributed.Pencil N M) (order : RankOrder p ranks)
    (r : Fin ranks) (gl : Local p order r) (g lo hi perm shapeMem : Slice Std.Usize)
    (hg : vals g = List.ofFn gl.val.val) (hlo : vals lo = List.ofFn (p.layout (order r).val).lo)
    (hhi : vals hi = List.ofFn (p.layout (order r).val).hi)
    (hperm : vals perm = List.ofFn (fun q => ((p.layout (order r).val).perm q).val))
    (hmem : vals shapeMem = List.ofFn (p.layout (order r).val).memExt)
    (hprod : localLen p order r ≤ Usize.max) :
    ∃ v, local_source_offset g lo hi perm shapeMem = ok (.Ok v) ∧
      v.val = (localSlot p order r gl).val :=
  local_source_offset_refines_layout (p.layout (order r).val) gl.val.val g lo hi perm shapeMem
    hg hlo hhi hperm hmem gl.prop.2 hprod

open PencilSpec.Algorithm.Array.SpatialRemap.Routing in
/-- `local_source_offset` of any decoded global coordinate `g`, with rank `r`'s box bounds,
permutation and memory extents: `Ok` with `g`'s `localSlot` when `r` owns `g`, else
`StructuralInconsistency` (the error `incoming_source_offsets` maps to `WrongOwner`), for a local
block whose size fits `usize`. -/
theorem local_source_offset_final {N M ranks : ℕ}
    (p : PencilSpec.Algorithm.Array.TransposeDistributed.Pencil N M) (order : RankOrder p ranks)
    (r : Fin ranks) (g : Global p) (gs lo hi perm shapeMem : Slice Std.Usize)
    (hg : vals gs = List.ofFn g.val) (hlo : vals lo = List.ofFn (p.layout (order r).val).lo)
    (hhi : vals hi = List.ofFn (p.layout (order r).val).hi)
    (hperm : vals perm = List.ofFn (fun q => ((p.layout (order r).val).perm q).val))
    (hmem : vals shapeMem = List.ofFn (p.layout (order r).val).memExt)
    (hprod : localLen p order r ≤ Usize.max) :
    (∀ h : p.Owns g.val (order r).val, ∃ v, local_source_offset gs lo hi perm shapeMem =
      ok (.Ok v) ∧ v.val = (localSlot p order r ⟨g, h⟩).val) ∧
    (¬ p.Owns g.val (order r).val →
      local_source_offset gs lo hi perm shapeMem = ok (.Err .StructuralInconsistency)) := by
  refine ⟨fun h => local_source_offset_localSlot p order r ⟨g, h⟩ gs lo hi perm shapeMem hg hlo
    hhi hperm hmem hprod, fun h => local_source_offset_structural gs lo hi perm shapeMem
      fun hb => h ⟨(order r).prop, fun a => ?_⟩⟩
  obtain ⟨-, -, -, -, hall⟩ := hb
  have := hall a.val (by rw [vals_length, ← vals_length, hg, List.length_ofFn]; exact a.isLt)
  rw [hg, hlo, hhi, list_ofFn_get_fin, list_ofFn_get_fin, list_ofFn_get_fin] at this
  exact ⟨this.1, this.2.1⟩

end PencilSpec.Impl.Array.SpatialRemap.Coords
