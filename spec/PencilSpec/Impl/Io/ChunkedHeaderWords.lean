import Aeneas
import PencilSpec.Algorithm.Io.IoChunkedRaw
import PencilSpec.Algorithm.Io.Agreement
import PencilSpec.Impl.MpiProtocolKernel
import PencilSpec.Impl.Io.IoCommon
import PencilSpec.Impl.Io.ChunkedRefinement
import PencilSpec.Impl.Io.MpiOptionsAndCatalogRefinement
import PencilSpec.Impl.RefinementCommon

/-! The word writers of `chunked_header_table` (`crates/pencil-io/src/mpi_protocol_kernel.rs`,
#445 8c): `put_usize_words`, `put_rank_coords`, `chunked_axis_range`, `chunked_rank_ranges` and
`chunked_rank_records`, each stated as extending a little-endian word image in order (`Wrote`). -/
namespace PencilSpec.Impl.Io.ChunkedHeaderWords

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Spec.Io.IoPersistence PencilSpec.Algorithm.Io.IoChunkedRaw
open PencilSpec.Algorithm.Array.ArrayLayout PencilSpec.Algorithm.Io.Agreement
open PencilSpec.Impl.MpiProtocolKernel PencilSpec.Impl.Io.IoCommon PencilSpec.Impl.RefinementCommon

/-! ## Writing a word image in order -/

/-- `cur` is as long as the image of `W` and starts with the image of the first `k` words. -/
def Wrote (cur : Slice Std.U8) (W : List ℕ) (k : ℕ) : Prop :=
  cur.length = 8 * W.length ∧ (toBytes cur).take (8 * k) = ((W.take k).map le64).flatten

private theorem flatten_le64_length (W : List ℕ) : ((W.map le64).flatten).length = 8 * W.length := by
  induction W with
  | nil => rfl
  | cons w W ih => simp only [List.map_cons, List.flatten_cons, List.length_append, le64_length, ih,
      List.length_cons]; ring

theorem wrote_all {cur : Slice Std.U8} {W : List ℕ} (h : Wrote cur W W.length) :
    toBytes cur = (W.map le64).flatten := by
  obtain ⟨hl, hp⟩ := h
  rwa [List.take_of_length_le (by rw [toBytes_length, hl]), List.take_of_length_le le_rfl] at hp

theorem put_word_wrote (cur : Slice Std.U8) (o : Std.Usize) (v : Std.U64) (W : List ℕ) (k : ℕ)
    (h : Wrote cur W k) (hk : k < W.length) (ho : o.val = 8 * k) (hv : v.val = W[k]!) :
    put_word_at cur o v ⦃ cur' => Wrote cur' W (k + 1) ⦄ := by
  obtain ⟨hl, hp⟩ := h
  have hfit : o.val + 8 ≤ cur.length := by rw [hl, ho]; omega
  obtain ⟨b', hb, hbv⟩ := MpiOptionsAndCatalogRefinement.put_word_at_spec cur o v hfit
  rw [hb]
  apply (WP.spec_ok _).2
  have hw : (core.num.U64.to_le_bytes v).val.length = 8 := by simp
  have hbl : b'.length = cur.length := by simp [Slice.length, hbv]
  refine ⟨by rw [hbl, hl], ?_⟩
  rw [show 8 * (k + 1) = o.val + 8 by rw [ho]; ring,
    MpiOptionsAndCatalogRefinement.toBytes_take, hbv,
    MpiOptionsAndCatalogRefinement.take_setSlice _ _ _ 8 hw (by simpa [Slice.length] using hfit),
    List.map_append, MpiOptionsAndCatalogRefinement.le64_to_le_bytes,
    ← MpiOptionsAndCatalogRefinement.toBytes_take, ho, hp, hv, List.take_add_one,
    List.getElem?_eq_getElem hk, Option.toList_some, List.map_append, List.flatten_append]
  simp [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hk]

theorem wrote_zero (cur : Slice Std.U8) (W : List ℕ) (h : cur.length = 8 * W.length) :
    Wrote cur W 0 := ⟨h, by simp⟩

/-! ## Rank callback specification -/

/-- A `ChunkedRanks` source that streams each rank `r < ranks`'s coordinates `coordsOf r`
(length `m`) and decomposed-axis partition ranges `partsOf r j` (`j < m`). -/
def ValidRankSource {R : Type} (inst : ChunkedRanks R) (ranks m : ℕ)
    (coordsOf : ℕ → List ℕ) (partsOf : ℕ → ℕ → ℕ × ℕ) : Prop :=
  ∀ (s : R) (r : Std.Usize), r.val < ranks →
    ∃ s', inst.load_rank s r = ok (true, s') ∧
      (∀ j : Std.Usize, j.val < m →
        ∃ c, inst.coord s' j = ok c ∧ c.val = (coordsOf r.val)[j.val]!) ∧
      (∀ j : Std.Usize, j.val < m →
        ∃ st en, inst.part s' j = ok (some (st, en)) ∧ (st.val, en.val) = partsOf r.val j.val)

/-! ## `put_usize_words` and `put_rank_coords` -/

theorem put_usize_words_wrote (bytes : Slice Std.U8) (pos : Std.Usize) (values : Slice Std.Usize)
    (W : List ℕ) (k : ℕ) (h : Wrote bytes W k) (hpos : pos.val = 8 * k)
    (hk : k + values.length ≤ W.length)
    (hW : ∀ i < values.length, W[k + i]! = (vals values)[i]!) :
    put_usize_words bytes pos values ⦃ b' => Wrote b' W (k + values.length) ⦄ := by
  unfold put_usize_words put_usize_words_loop
  apply loop.spec_decr_nat (fun st : Slice Std.U8 × Std.Usize => values.length - st.2.val)
    (fun st => st.2.val ≤ values.length ∧ Wrote st.1 W (k + st.2.val))
  · rintro ⟨b, i⟩ ⟨hi, hb⟩
    dsimp only at *
    unfold put_usize_words_loop.body
    have hbl : b.length ≤ Usize.max := slice_len_le_max b
    by_cases hlt : i.val < values.length
    · simp only [Slice.len, show i < Slice.len values by scalar_tac, ↓reduceIte]
      have hb8 : 8 * (k + values.length) ≤ b.length := by rw [hb.1]; omega
      step; step; step; step
      apply WP.spec_bind (put_word_wrote b i3 i5 W (k + i.val) hb (by omega) (by scalar_tac) ?_)
      · intro b1 hb1
        step
        refine ⟨by scalar_tac, ?_, by scalar_tac⟩
        rwa [show k + i6.val = k + i.val + 1 by scalar_tac]
      · rw [i5_post, cast_u64_val, i4_post, hW i.val hlt, vals_get _ _ hlt]
    · simp only [Slice.len, show ¬ i < Slice.len values by scalar_tac, ↓reduceIte, WP.spec_ok]
      rwa [show values.length = i.val by omega]
  · exact ⟨by simp, by simpa using h⟩

theorem put_rank_coords_wrote {R : Type} (inst : ChunkedRanks R) (bytes : Slice Std.U8)
    (pos : Std.Usize) (source : R) (m : Std.Usize) (coords : List ℕ) (W : List ℕ) (k : ℕ)
    (h : Wrote bytes W k) (hpos : pos.val = 8 * k) (hk : k + m.val ≤ W.length)
    (hc : ∀ j : Std.Usize, j.val < m.val → ∃ c, inst.coord source j = ok c ∧ c.val = coords[j.val]!)
    (hW : ∀ j < m.val, W[k + j]! = coords[j]!) :
    put_rank_coords inst bytes pos source m ⦃ b' => Wrote b' W (k + m.val) ⦄ := by
  unfold put_rank_coords put_rank_coords_loop
  apply loop.spec_decr_nat (fun st : Slice Std.U8 × Std.Usize => m.val - st.2.val)
    (fun st => st.2.val ≤ m.val ∧ Wrote st.1 W (k + st.2.val))
  · rintro ⟨b, j⟩ ⟨hj, hb⟩
    dsimp only at *
    unfold put_rank_coords_loop.body
    have hbl : b.length ≤ Usize.max := slice_len_le_max b
    by_cases hlt : j.val < m.val
    · simp only [show j < m by scalar_tac, ↓reduceIte]
      have hb8 : 8 * (k + m.val) ≤ b.length := by rw [hb.1]; omega
      step as ⟨i, hi⟩
      step as ⟨i1, hi1⟩
      obtain ⟨c, hcj, hcv⟩ := hc j hlt
      simp only [hcj, bind_ok]
      step as ⟨i3, hi3⟩
      apply WP.spec_bind (put_word_wrote b i1 i3 W (k + j.val) hb (by omega) (by scalar_tac) ?_)
      · intro b1 hb1
        step as ⟨j1, hj1⟩
        refine ⟨by scalar_tac, ?_, by scalar_tac⟩
        rwa [show k + j1.val = k + j.val + 1 by scalar_tac]
      · rw [hi3, cast_u64_val, hcv, hW j.val hlt]
    · simp only [show ¬ j < m by scalar_tac, ↓reduceIte, WP.spec_ok]
      rwa [show m.val = j.val by omega]
  · exact ⟨by simp, by simpa using h⟩

/-! ## `chunked_axis_range` -/

/-- The range `chunked_axis_range` returns for spatial `axis` of one rank whose decomposed-axis
partition bounds are `parts`. -/
def axisRange (global decomp : List ℕ) (parts : ℕ → ℕ × ℕ) (axis : ℕ) : ℕ × ℕ :=
  if axis ∈ decomp then parts (decomp.idxOf axis) else (0, global[axis]!)

private theorem idxOf_eq_of_first {l : List ℕ} {a j : ℕ} (hj : j < l.length) (h : l[j] = a)
    (hn : a ∉ l.take j) : l.idxOf a = j := by
  induction l generalizing j with
  | nil => simp at hj
  | cons b l ih =>
    cases j with
    | zero => simp only [List.getElem_cons_zero] at h; subst h; simp
    | succ j =>
      simp only [List.take_succ_cons, List.mem_cons, not_or] at hn
      rw [List.idxOf_cons_ne _ (fun e => hn.1 e.symm)]
      simp only [List.getElem_cons_succ] at h
      rw [ih (by simpa using hj) h hn.2]

theorem chunked_axis_range_spec {R : Type} (inst : ChunkedRanks R) (global decomp : Slice Std.Usize)
    (source : R) (parts : ℕ → ℕ × ℕ) (axis : Std.Usize) (ha : axis.val < global.length)
    (hp : ∀ j : Std.Usize, j.val < decomp.length →
      ∃ st en, inst.part source j = ok (some (st, en)) ∧ (st.val, en.val) = parts j.val) :
    chunked_axis_range inst global decomp source axis ⦃ r =>
      ∃ st en, r = some (st, en) ∧
        (st.val, en.val) = axisRange (vals global) (vals decomp) parts axis.val ⦄ := by
  unfold chunked_axis_range chunked_axis_range_loop
  apply loop.spec_decr_nat (fun j : Std.Usize => decomp.length - j.val)
    (fun j => j.val ≤ decomp.length ∧ axis.val ∉ (vals decomp).take j.val)
  · rintro j ⟨hj, hn⟩
    unfold chunked_axis_range_loop.body
    by_cases hlt : j.val < decomp.length
    · simp only [Slice.len, show j < Slice.len decomp by scalar_tac, ↓reduceIte]
      step as ⟨i1, i1_post⟩
      by_cases heq : i1 = axis
      · simp only [heq, ↓reduceIte]
        obtain ⟨st, en, hpj, hpv⟩ := hp j hlt
        simp only [hpj, bind_ok, WP.spec_ok]
        have hda : (decomp.val[j.val]'hlt).val = axis.val := by rw [← i1_post, heq]
        have hmem : axis.val ∈ vals decomp := by
          rw [← hda]; exact List.mem_map.2 ⟨_, List.getElem_mem _, rfl⟩
        have hidx : (vals decomp).idxOf axis.val = j.val :=
          idxOf_eq_of_first (by simpa using hlt) (by simp [vals, hda]) hn
        exact ⟨st, en, rfl, by simp [axisRange, hmem, hidx, hpv]⟩
      · simp only [heq, ↓reduceIte]
        step as ⟨j1, j1_post⟩
        refine ⟨by scalar_tac, ?_, by scalar_tac⟩
        rw [j1_post, vals_take_succ _ _ hlt]
        simp only [List.mem_append, List.mem_singleton, not_or]
        exact ⟨hn, fun e => heq (by rw [i1_post]; exact UScalar.eq_of_val_eq e.symm)⟩
    · simp only [Slice.len, show ¬ j < Slice.len decomp by scalar_tac, ↓reduceIte]
      step as ⟨i1, i1_post⟩
      have hnot : axis.val ∉ vals decomp := by rwa [vals_take_eq_self _ (by omega)] at hn
      refine ⟨0#usize, i1, rfl, ?_⟩
      simp only [axisRange, hnot, ↓reduceIte, Prod.mk.injEq]
      rw [i1_post, vals_get _ _ ha]
      exact ⟨rfl, rfl⟩
  · exact ⟨by simp, by simp⟩

/-! ## `chunked_rank_ranges` -/

/-- The `start, end` words of every axis range of one rank. -/
def rangeWords (global decomp : List ℕ) (parts : ℕ → ℕ × ℕ) : List ℕ :=
  (List.range global.length).flatMap fun a =>
    [(axisRange global decomp parts a).1, (axisRange global decomp parts a).2]

/-- The length of every axis range of one rank, as `Range::len` counts it. -/
def rangeLens (global decomp : List ℕ) (parts : ℕ → ℕ × ℕ) : List ℕ :=
  (List.range global.length).map fun a =>
    (axisRange global decomp parts a).2 - (axisRange global decomp parts a).1

private theorem pairs_length (f g : ℕ → ℕ) (n : ℕ) :
    ((List.range n).flatMap fun a => [f a, g a]).length = 2 * n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [List.range_succ, List.flatMap_append, List.length_append, ih]; simp; ring

private theorem pairs_get (f g : ℕ → ℕ) (n a : ℕ) (ha : a < n) :
    ((List.range n).flatMap fun a => [f a, g a])[2 * a]! = f a ∧
      ((List.range n).flatMap fun a => [f a, g a])[2 * a + 1]! = g a := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [List.range_succ, List.flatMap_append]
    have hl := pairs_length f g n
    by_cases h : a < n
    · obtain ⟨h1, h2⟩ := ih h
      simp only [List.getElem!_eq_getElem?_getD] at h1 h2 ⊢
      rw [List.getElem?_append_left (by omega), List.getElem?_append_left (by omega)]
      exact ⟨h1, h2⟩
    · have : a = n := by omega
      subst this
      simp only [List.getElem!_eq_getElem?_getD]
      rw [List.getElem?_append_right (by omega), List.getElem?_append_right (by omega), hl]
      simp

theorem rangeWords_length (global decomp : List ℕ) (parts : ℕ → ℕ × ℕ) :
    (rangeWords global decomp parts).length = 2 * global.length := pairs_length _ _ _

private theorem checkedPrefixProduct_append (cap acc : ℕ) (l1 l2 : List ℕ) :
    checkedPrefixProduct cap acc (l1 ++ l2) =
      (checkedPrefixProduct cap acc l1).bind fun c => checkedPrefixProduct cap c l2 := by
  induction l1 generalizing acc with
  | nil => rfl
  | cons d ds ih =>
    simp only [List.cons_append, checkedPrefixProduct]
    split_ifs
    · exact ih _
    · rfl

private theorem saturating_sub_val (x y : Std.Usize) :
    (core.num.Usize.saturating_sub x y).val = x.val - y.val := by
  have hx := usize_val_le_max x
  rw [usize_max_eq] at hx
  simp only [core.num.Usize.saturating_sub, UScalar.saturating_sub, UScalar.val,
    BitVec.toNat_ofNat]
  have : max 0 (x.bv.toNat - y.bv.toNat) = x.bv.toNat - y.bv.toNat := by omega
  rw [this, Nat.mod_eq_of_lt]
  have := Nat.one_le_two_pow (n := System.Platform.numBits)
  change x.val - y.val < _
  simp only [UScalarTy.numBits] at hx ⊢
  omega

theorem chunked_rank_ranges_wrote {R : Type} (inst : ChunkedRanks R) (bytes : Slice Std.U8)
    (pos : Std.Usize) (global decomp : Slice Std.Usize) (source : R) (parts : ℕ → ℕ × ℕ)
    (x : Std.Usize) (W : List ℕ) (k : ℕ)
    (h : Wrote bytes W k) (hpos : pos.val = 8 * k) (hk : k + 2 * global.length ≤ W.length)
    (hW : ∀ i < 2 * global.length, W[k + i]! = (rangeWords (vals global) (vals decomp) parts)[i]!)
    (hp : ∀ j : Std.Usize, j.val < decomp.length →
      ∃ st en, inst.part source j = ok (some (st, en)) ∧ (st.val, en.val) = parts j.val) :
    chunked_rank_ranges inst bytes pos global decomp source x ⦃ r =>
      r.1.map (·.val) = checkedPrefixProduct Usize.max x.val
        (rangeLens (vals global) (vals decomp) parts) ∧
      (r.1.isSome → Wrote r.2 W (k + 2 * global.length)) ⦄ := by
  set lens := rangeLens (vals global) (vals decomp) parts with hlens
  have hll : lens.length = global.length := by simp [lens, rangeLens]
  unfold chunked_rank_ranges chunked_rank_ranges_loop
  apply loop.spec_decr_nat
    (fun st : Slice Std.U8 × Std.Usize × Std.Usize => global.length - st.2.2.val)
    (fun st => st.2.2.val ≤ global.length ∧ Wrote st.1 W (k + 2 * st.2.2.val) ∧
      checkedPrefixProduct Usize.max x.val (lens.take st.2.2.val) = some st.2.1.val)
  · rintro ⟨b, c, a⟩ ⟨ha, hb, hc⟩
    dsimp only at *
    unfold chunked_rank_ranges_loop.body
    have hbl : b.length ≤ Usize.max := slice_len_le_max b
    have hb8 : 8 * W.length = b.length := hb.1.symm
    by_cases hlt : a.val < global.length
    · simp only [Slice.len, show a < Slice.len global by scalar_tac, ↓reduceIte]
      apply WP.spec_bind (chunked_axis_range_spec inst global decomp source parts a hlt hp)
      rintro o ⟨st, en, rfl, hr⟩
      have hr1 : st.val = (axisRange (vals global) (vals decomp) parts a.val).1 := by rw [← hr]
      have hr2 : en.val = (axisRange (vals global) (vals decomp) parts a.val).2 := by rw [← hr]
      obtain ⟨hw1, hw2⟩ := pairs_get (fun a => (axisRange (vals global) (vals decomp) parts a).1)
        (fun a => (axisRange (vals global) (vals decomp) parts a).2)
        (vals global).length a.val (by simpa using hlt)
      dsimp only
      step as ⟨i1, i1_post⟩
      step as ⟨i2, i2_post⟩
      step as ⟨i3, i3_post⟩
      apply WP.spec_bind (put_word_wrote b i2 i3 W (k + 2 * a.val) hb (by omega) (by scalar_tac) ?_)
      · intro b1 hb1
        step as ⟨i4, i4_post⟩
        step as ⟨i5, i5_post⟩
        step as ⟨i6, i6_post⟩
        apply WP.spec_bind (put_word_wrote b1 i5 i6 W (k + 2 * a.val + 1) hb1 (by omega)
          (by scalar_tac) ?_)
        · intro b2 hb2
          apply WP.spec_bind (lift_spec _)
          rintro len rfl
          have hlen : (core.num.Usize.saturating_sub en st).val = lens[a.val]! := by
            rw [saturating_sub_val, hlens, rangeLens, List.getElem!_eq_getElem?_getD,
              List.getElem?_map, vals_length, List.getElem?_range hlt, Option.map_some,
              Option.getD_some, ← hr1, ← hr2]
          have htake : lens.take (a.val + 1) = lens.take a.val ++ [lens[a.val]!] := by
            rw [List.take_add_one, List.getElem?_eq_getElem (by omega)]
            simp [List.getElem!_eq_getElem?_getD,
              List.getElem?_eq_getElem (show a.val < lens.length by omega)]
          wp_checked_mul' hn | z hz hle
          · apply (WP.spec_ok _).2
            refine ⟨?_, by simp⟩
            rw [← List.take_append_drop (a.val + 1) lens, checkedPrefixProduct_append, htake,
              checkedPrefixProduct_append, hc]
            simp only [Option.bind_some, Option.map_none, checkedPrefixProduct, ← hlen]
            rw [ite_eq_right (by omega)]
            rfl
          · step as ⟨a1, ha1⟩
            refine ⟨by scalar_tac, ?_, ?_, by scalar_tac⟩
            · rwa [show k + 2 * a1.val = k + 2 * a.val + 1 + 1 by scalar_tac]
            · rw [show a1.val = a.val + 1 by scalar_tac, htake, checkedPrefixProduct_append, hc]
              simp only [Option.bind_some, checkedPrefixProduct, ← hlen]
              rw [ite_eq_left hle, hz]
        · rw [i6_post, cast_u64_val, hr2, show k + 2 * a.val + 1 = k + (2 * a.val + 1) by ring,
            hW _ (by omega), rangeWords]
          exact hw2.symm
      · rw [i3_post, cast_u64_val, hr1, hW _ (by omega), rangeWords]
        exact hw1.symm
    · simp only [Slice.len, show ¬ a < Slice.len global by scalar_tac, ↓reduceIte, WP.spec_ok]
      have hag : a.val = global.length := by omega
      rw [hag, List.take_of_length_le (by omega)] at hc
      refine ⟨by simp [hc], fun _ => ?_⟩
      rwa [← hag]
  · exact ⟨by simp, by simpa using h, by simp [checkedPrefixProduct]⟩

/-! ## `chunked_rank_records` -/

/-- The record of one rank: its `m` coordinates, its axis ranges, its count and its offset. -/
def recordWords (global decomp coords : List ℕ) (parts : ℕ → ℕ × ℕ) (m count offset : ℕ) :
    List ℕ :=
  coords.take m ++ rangeWords global decomp parts ++ [count, offset]

/-- The records of every rank, with the counts and offsets of `counts` and `offsets`. -/
def recordsWords (global decomp : List ℕ) (coordsOf : ℕ → List ℕ) (partsOf : ℕ → ℕ → ℕ × ℕ)
    (m : ℕ) (counts offsets : List ℕ) : List ℕ :=
  (List.range counts.length).flatMap fun r =>
    recordWords global decomp (coordsOf r) (partsOf r) m counts[r]! offsets[r]!

private theorem flatMap_range_length (F : ℕ → List ℕ) (R n : ℕ) (hF : ∀ r < n, (F r).length = R) :
    ((List.range n).flatMap F).length = n * R := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.flatMap_append, List.length_append, ih (fun r h => hF r (by omega))]
    simp [hF n (by omega)]; ring

private theorem flatMap_range_get (F : ℕ → List ℕ) (R n r i : ℕ) (hF : ∀ r < n, (F r).length = R)
    (hr : r < n) (hi : i < R) : ((List.range n).flatMap F)[r * R + i]! = (F r)[i]! := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [List.range_succ, List.flatMap_append]
    have hl := flatMap_range_length F R n (fun r h => hF r (by omega))
    simp only [List.getElem!_eq_getElem?_getD]
    by_cases h : r < n
    · rw [List.getElem?_append_left (by rw [hl]; nlinarith)]
      simpa [List.getElem!_eq_getElem?_getD] using ih (fun r h => hF r (by omega)) h
    · have : r = n := by omega
      subst this
      rw [List.getElem?_append_right (by rw [hl]; omega), hl]
      simp

theorem recordWords_length (global decomp coords : List ℕ) (parts : ℕ → ℕ × ℕ)
    (m count offset : ℕ) (hc : m ≤ coords.length) :
    (recordWords global decomp coords parts m count offset).length =
      m + 2 * global.length + 2 := by
  simp only [recordWords, List.length_append, List.length_take, rangeWords_length,
    List.length_cons, List.length_nil]
  omega

theorem recordsWords_get (global decomp : List ℕ) (coordsOf : ℕ → List ℕ)
    (partsOf : ℕ → ℕ → ℕ × ℕ) (m : ℕ) (counts offsets : List ℕ) (r i : ℕ)
    (hc : ∀ r < counts.length, m ≤ (coordsOf r).length)
    (hr : r < counts.length) (hi : i < m + 2 * global.length + 2) :
    (recordsWords global decomp coordsOf partsOf m counts offsets)[
        r * (m + 2 * global.length + 2) + i]! =
      (recordWords global decomp (coordsOf r) (partsOf r) m counts[r]! offsets[r]!)[i]! :=
  flatMap_range_get _ _ _ r i (fun r' h => recordWords_length _ _ _ _ _ _ _ (hc r' h)) hr hi

theorem recordsWords_length (global decomp : List ℕ) (coordsOf : ℕ → List ℕ)
    (partsOf : ℕ → ℕ → ℕ × ℕ) (m : ℕ) (counts offsets : List ℕ)
    (hc : ∀ r < counts.length, m ≤ (coordsOf r).length) :
    (recordsWords global decomp coordsOf partsOf m counts offsets).length =
      counts.length * (m + 2 * global.length + 2) :=
  flatMap_range_length _ _ _ (fun r' h => recordWords_length _ _ _ _ _ _ _ (hc r' h))

private theorem finalOffset_take_succ (start width : ℕ) (l : List ℕ) (r : ℕ) (hr : r < l.length) :
    chunkedFinalOffset start width (l.take (r + 1)) =
      chunkedRankStep (chunkedFinalOffset start width (l.take r)) l[r] width := by
  rw [List.take_add_one, List.getElem?_eq_getElem hr, Option.toList_some, chunkedFinalOffset,
    List.foldl_append]
  rfl

private theorem rankOffsets_get (start width : ℕ) (l : List ℕ) (r : ℕ) (hr : r < l.length) :
    (chunkedRankOffsets start width l)[r]! = chunkedFinalOffset start width (l.take r) := by
  rw [chunkedRankOffsets_getElem _ _ _ _ hr, chunkedFinalOffset_eq]

private theorem finalOffset_take_le (start width : ℕ) (l : List ℕ) (r : ℕ) :
    chunkedFinalOffset start width (l.take r) ≤ chunkedFinalOffset start width l := by
  rw [chunkedFinalOffset_eq, chunkedFinalOffset_eq]
  have := List.sum_take_add_sum_drop l r
  have : (l.take r).sum ≤ l.sum := by omega
  have := Nat.mul_le_mul_right width this
  omega

theorem chunked_rank_records_wrote {R : Type} (inst : ChunkedRanks R) (bytes : Slice Std.U8)
    (pos : Std.Usize) (global decomp : Slice Std.Usize) (ranks my_rank x width header_len : Std.Usize)
    (source : R) (coordsOf : ℕ → List ℕ) (partsOf : ℕ → ℕ → ℕ × ℕ) (cnts : List ℕ)
    (W : List ℕ) (k : ℕ)
    (hsrc : ValidRankSource inst ranks.val decomp.length coordsOf partsOf)
    (hcl : ∀ r < ranks.val, decomp.length ≤ (coordsOf r).length)
    (hcnl : cnts.length = ranks.val) (hmy : my_rank.val < ranks.val)
    (H : ∀ r < ranks.val, checkedPrefixProduct Usize.max x.val
      (rangeLens (vals global) (vals decomp) (partsOf r)) = some cnts[r]!)
    (h : Wrote bytes W k) (hpos : pos.val = 8 * k)
    (hk : k + ranks.val * (decomp.length + 2 * global.length + 2) ≤ W.length)
    (hW : ∀ i < ranks.val * (decomp.length + 2 * global.length + 2),
      W[k + i]! = (recordsWords (vals global) (vals decomp) coordsOf partsOf
        decomp.length cnts (chunkedRankOffsets header_len.val width.val cnts))[i]!) :
    chunked_rank_records inst bytes pos global decomp ranks my_rank x width header_len source
      ⦃ r => (r.1.map fun t => t.1.val) =
          (if chunkedFinalOffset header_len.val width.val cnts ≤ Usize.max
           then some (chunkedFinalOffset header_len.val width.val cnts) else none) ∧
        ∀ last mc mo, r.1 = some (last, mc, mo) →
          Wrote r.2.1 W (k + ranks.val * (decomp.length + 2 * global.length + 2)) ∧
          mc.val = cnts[my_rank.val]! ∧
          mo.val = (chunkedRankOffsets header_len.val width.val cnts)[my_rank.val]! ⦄ := by
  unfold chunked_rank_records chunked_rank_records_loop
  apply loop.spec_decr_nat
    (fun st : Slice Std.U8 × R × Std.Usize × Std.Usize × Std.Usize × Std.Usize × Std.Usize =>
      ranks.val - st.2.2.2.2.2.2.val)
    (fun st => st.2.2.2.2.2.2.val ≤ ranks.val ∧
      Wrote st.1 W (k + st.2.2.2.2.2.2.val * (decomp.length + 2 * global.length + 2)) ∧
      st.2.2.1.val = 8 * (k + st.2.2.2.2.2.2.val * (decomp.length + 2 * global.length + 2)) ∧
      st.2.2.2.1.val = chunkedFinalOffset header_len.val width.val
        (cnts.take st.2.2.2.2.2.2.val) ∧
      (my_rank.val < st.2.2.2.2.2.2.val →
        st.2.2.2.2.1.val = cnts[my_rank.val]! ∧
        st.2.2.2.2.2.1.val = (chunkedRankOffsets header_len.val width.val cnts)[my_rank.val]!))
  · rintro ⟨b, src, ps, off, mc, mo, rk⟩ ⟨hr, hb, hps, hoff, hmine⟩
    dsimp only at *
    unfold chunked_rank_records_loop.body
    have hbl : b.length ≤ Usize.max := slice_len_le_max b
    have hb8 : 8 * W.length = b.length := hb.1.symm
    by_cases hlt : rk.val < ranks.val
    · simp only [show rk < ranks by scalar_tac, ↓reduceIte]
      have hRle : (rk.val + 1) * (decomp.length + 2 * global.length + 2) ≤
          ranks.val * (decomp.length + 2 * global.length + 2) :=
        Nat.mul_le_mul_right _ (by omega)
      have hget := fun i (hi : i < decomp.length + 2 * global.length + 2) =>
        recordsWords_get (vals global) (vals decomp) coordsOf partsOf decomp.length cnts
          (chunkedRankOffsets header_len.val width.val cnts) rk.val i (by rw [hcnl]; exact hcl)
          (by rw [hcnl]; exact hlt) (by simpa using hi)
      simp only [vals_length] at hget
      have hrw : ∀ i < decomp.length + 2 * global.length + 2,
          W[k + rk.val * (decomp.length + 2 * global.length + 2) + i]! =
          (recordWords (vals global) (vals decomp) (coordsOf rk.val) (partsOf rk.val)
            decomp.length cnts[rk.val]!
            (chunkedFinalOffset header_len.val width.val (cnts.take rk.val)))[i]! := by
        intro i hi
        rw [add_assoc, hW _ (by rw [add_mul, one_mul] at hRle; omega), hget i hi,
          rankOffsets_get _ _ _ _ (by rw [hcnl]; exact hlt)]
      rw [add_mul, one_mul] at hRle
      have htl : ((coordsOf rk.val).take decomp.length).length = decomp.length := by
        rw [List.length_take]; exact Nat.min_eq_left (hcl rk.val hlt)
      obtain ⟨src1, hload, hcoord, hpart⟩ := hsrc src rk hlt
      simp only [hload, bind_ok]
      apply WP.spec_bind (put_rank_coords_wrote inst b ps src1 (Slice.len decomp) (coordsOf rk.val)
        W (k + rk.val * (decomp.length + 2 * global.length + 2)) hb hps
        (by simp only [Slice.len_val]; omega) (by simpa using hcoord) ?_)
      · intro b1 hb1
        simp only [Slice.len_val] at hb1
        step as ⟨i, hi⟩
        step as ⟨pos1, pos1_post⟩
        have hpos1 : pos1.val = 8 * (k + rk.val * (decomp.length + 2 * global.length + 2) +
            decomp.length) := by
          rw [pos1_post, hps, hi, Slice.len_val]; ring
        apply WP.spec_bind (chunked_rank_ranges_wrote inst b1 pos1 global decomp src1
          (partsOf rk.val) x W (k + rk.val * (decomp.length + 2 * global.length + 2) +
            decomp.length) hb1 hpos1 (by omega) ?_ hpart)
        · rintro ⟨o, b2⟩ ⟨ho, hb2⟩
          rw [H rk.val hlt] at ho
          cases o with
          | none => simp at ho
          | some count =>
            simp only [Option.map_some, Option.some.injEq] at ho
            have hb2' := hb2 rfl
            step as ⟨i2, i2_post⟩
            step as ⟨pos2, pos2_post⟩
            step as ⟨i3, i3_post⟩
            have hpos2 : pos2.val = 8 * (k + rk.val * (decomp.length + 2 * global.length + 2) +
                decomp.length + 2 * global.length) := by
              rw [pos2_post, hpos1, i2_post]; simp [Slice.length]; ring
            apply WP.spec_bind (put_word_wrote b2 pos2 i3 W
              (k + rk.val * (decomp.length + 2 * global.length + 2) + decomp.length +
                2 * global.length) hb2' (by omega) hpos2 ?_)
            · intro b3 hb3
              step as ⟨i4, i4_post⟩
              step as ⟨i5, i5_post⟩
              apply WP.spec_bind (put_word_wrote b3 i4 i5 W
                (k + rk.val * (decomp.length + 2 * global.length + 2) + decomp.length +
                  2 * global.length + 1) hb3 (by omega) (by rw [i4_post, hpos2]; ring) ?_)
              · intro b4 hb4
                step as ⟨pos3, pos3_post⟩
                have hmine_step : ∀ (mc1 mo1 : Std.Usize),
                    (if rk = my_rank then (count, off) else (mc, mo)) = (mc1, mo1) →
                    (my_rank.val < rk.val + 1 →
                      mc1.val = cnts[my_rank.val]! ∧
                      mo1.val = (chunkedRankOffsets header_len.val width.val cnts)[my_rank.val]!) := by
                  intro mc1 mo1 hpair hmlt
                  by_cases hmeq : rk = my_rank
                  · simp only [hmeq, ↓reduceIte, Prod.mk.injEq] at hpair
                    rcases hpair with ⟨rfl, rfl⟩
                    have hrk : rk.val = my_rank.val := congrArg (·.val) hmeq
                    refine ⟨by rw [ho, hrk], ?_⟩
                    rw [hoff, hrk, rankOffsets_get _ _ _ _ (by rw [hcnl]; exact hmy)]
                  · simp only [hmeq, ↓reduceIte, Prod.mk.injEq] at hpair
                    rcases hpair with ⟨rfl, rfl⟩
                    have hne : rk.val ≠ my_rank.val := fun e => hmeq (UScalar.eq_of_val_eq e)
                    exact hmine (by omega)
                have hlet : (if rk = my_rank then ok (count, off) else ok (mc, mo)) =
                    ok (if rk = my_rank then (count, off) else (mc, mo)) := by
                  split_ifs <;> rfl
                rw [hlet, bind_ok, uncurry_apply_pair]
                set mc1 := (if rk = my_rank then (count, off) else (mc, mo)).1 with hmc1
                set mo1 := (if rk = my_rank then (count, off) else (mc, mo)).2 with hmo1
                have hstep := finalOffset_take_succ header_len.val width.val cnts rk.val
                  (by rw [hcnl]; exact hlt)
                obtain ⟨r, hr_eq, hrv⟩ := ChunkedRefinement.chunked_rank_step_spec off count width
                rw [hr_eq, bind_ok]
                cases r with
                | Ok next =>
                  have hfit : chunkedRankStep off.val count.val width.val ≤ Usize.max := by
                    by_contra hc; simp [resultVal, hc] at hrv
                  simp only [resultVal, hfit, ↓reduceIte, core.result.Result.Ok.injEq] at hrv
                  step as ⟨rank1, rank1_post⟩
                  have hcnt : cnts[rk.val] = count.val := by
                    rw [ho, List.getElem!_eq_getElem?_getD,
                      List.getElem?_eq_getElem (by omega)]; rfl
                  refine ⟨by scalar_tac, ?_, ?_, ?_, ?_, by scalar_tac⟩
                  · rw [show k + rank1.val * (decomp.length + 2 * global.length + 2) =
                      k + rk.val * (decomp.length + 2 * global.length + 2) + decomp.length +
                        2 * global.length + 1 + 1 by rw [rank1_post]; ring]
                    exact hb4
                  · rw [pos3_post, hpos2, rank1_post]; ring
                  · rw [hrv, rank1_post, hstep, hoff, hcnt]
                  · intro hmlt
                    exact hmine_step mc1 mo1 rfl (by rw [rank1_post] at hmlt; exact hmlt)
                | Err e =>
                  have hfit : ¬ chunkedRankStep off.val count.val width.val ≤ Usize.max := by
                    intro hc; simp [resultVal, hc] at hrv
                  apply (WP.spec_ok _).2
                  refine ⟨?_, by simp⟩
                  have hle := finalOffset_take_le header_len.val width.val cnts (rk.val + 1)
                  have hcnt : cnts[rk.val] = count.val := by
                    rw [ho, List.getElem!_eq_getElem?_getD,
                      List.getElem?_eq_getElem (by omega)]; rfl
                  rw [hstep, ← hoff, hcnt] at hle
                  simp only [Option.map_none]
                  rw [ite_eq_right (by intro h; exact hfit (by omega))]
              · rw [i5_post, cast_u64_val, show k + rk.val * (decomp.length + 2 * global.length + 2) +
                  decomp.length + 2 * global.length + 1 = k + rk.val *
                  (decomp.length + 2 * global.length + 2) + (decomp.length + 2 * global.length + 1)
                  by ring, hrw _ (by omega), recordWords,
                  List.getElem!_eq_getElem?_getD, List.getElem?_append_right (by
                    simp only [List.length_append, rangeWords_length, vals_length, htl]; omega)]
                simp only [List.length_append, rangeWords_length, vals_length, htl, hoff]
                rw [show decomp.length + 2 * global.length + 1 - (decomp.length + 2 * global.length)
                  = 1 by omega]
                rfl
            · rw [i3_post, cast_u64_val, show k + rk.val * (decomp.length + 2 * global.length + 2) +
                decomp.length + 2 * global.length = k + rk.val *
                (decomp.length + 2 * global.length + 2) + (decomp.length + 2 * global.length)
                by ring, hrw _ (by omega), recordWords,
                List.getElem!_eq_getElem?_getD, List.getElem?_append_right (by
                  simp only [List.length_append, rangeWords_length, vals_length, htl]; omega)]
              simp only [List.length_append, rangeWords_length, vals_length, htl]
              rw [Nat.sub_self]
              simp [ho]
        · intro i hi
          rw [show k + rk.val * (decomp.length + 2 * global.length + 2) + decomp.length + i =
            k + rk.val * (decomp.length + 2 * global.length + 2) + (decomp.length + i) by ring,
            hrw _ (by omega), recordWords, List.getElem!_eq_getElem?_getD,
            List.append_assoc, List.getElem?_append_right (by rw [htl]; omega), htl,
            Nat.add_sub_cancel_left, List.getElem?_append_left (by
              rw [rangeWords_length, vals_length]; exact hi), ← List.getElem!_eq_getElem?_getD]
      · intro j hj
        simp only [Slice.len_val] at hj
        rw [hrw j (by omega), recordWords, List.append_assoc, List.getElem!_eq_getElem?_getD,
          List.getElem?_append_left (by rw [htl]; exact hj),
          List.getElem?_take, ite_eq_left hj, ← List.getElem!_eq_getElem?_getD]
    · simp only [show ¬ rk < ranks by scalar_tac, ↓reduceIte, WP.spec_ok]
      have hr' : rk.val = ranks.val := by omega
      rw [hr', ← hcnl, List.take_of_length_le le_rfl] at hoff
      rw [hr'] at hb hmine
      refine ⟨?_, ?_⟩
      · simp only [Option.map_some]
        rw [← hoff, ite_eq_left (usize_val_le_max off)]
      · rintro last mc' mo' hsome
        simp only [Option.some.injEq, Prod.mk.injEq] at hsome
        rcases hsome with ⟨rfl, rfl, rfl⟩
        exact ⟨hb, hmine hmy⟩
  · exact ⟨by simp, by simpa using h, by simpa using hpos, by simp [chunkedFinalOffset],
      fun h => by simp at h⟩

end PencilSpec.Impl.Io.ChunkedHeaderWords
