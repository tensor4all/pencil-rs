import Aeneas
import PencilSpec.Algorithm.Io.IoChunkedRaw
import PencilSpec.Algorithm.Io.Agreement
import PencilSpec.Impl.MpiProtocolKernel
import PencilSpec.Impl.Io.IoCommon
import PencilSpec.Impl.Io.ChunkedRefinement
import PencilSpec.Impl.Io.MpiOptionsAndCatalogRefinement
import PencilSpec.Impl.RefinementCommon

/-! The word writers of `chunked_header_table` (`crates/pencil-io/src/mpi_protocol_kernel.rs`,
#445 8c): `put_usize_words`, `chunked_axis_range`, `chunked_rank_ranges` and `chunked_rank_records`,
each stated as extending a little-endian word image in order (`Wrote`). -/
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

/-! ## `put_usize_words` -/

theorem put_usize_words_wrote (bytes : Slice Std.U8) (pos : Std.Usize) (values : Slice Std.Usize)
    (start len : Std.Usize) (W : List ℕ) (k : ℕ) (h : Wrote bytes W k) (hpos : pos.val = 8 * k)
    (hv : start.val + len.val ≤ values.length) (hk : k + len.val ≤ W.length)
    (hW : ∀ i < len.val, W[k + i]! = (vals values)[start.val + i]!) :
    put_usize_words bytes pos values start len ⦃ b' => Wrote b' W (k + len.val) ⦄ := by
  unfold put_usize_words put_usize_words_loop
  apply loop.spec_decr_nat (fun st : Slice Std.U8 × Std.Usize => len.val - st.2.val)
    (fun st => st.2.val ≤ len.val ∧ Wrote st.1 W (k + st.2.val))
  · rintro ⟨b, i⟩ ⟨hi, hb⟩
    dsimp only at *
    unfold put_usize_words_loop.body
    have hbl : b.length ≤ Usize.max := slice_len_le_max b
    by_cases hlt : i.val < len.val
    · simp only [show i < len by scalar_tac, ↓reduceIte]
      have hb8 : 8 * (k + len.val) ≤ b.length := by rw [hb.1]; omega
      step; step; step; step; step
      apply WP.spec_bind (put_word_wrote b i2 i5 W (k + i.val) hb (by omega) (by scalar_tac) ?_)
      · intro b1 hb1
        step
        refine ⟨by scalar_tac, ?_, by scalar_tac⟩
        rwa [show k + i6.val = k + i.val + 1 by scalar_tac]
      · rw [i5_post, cast_u64_val, i4_post, hW i.val hlt, ← i3_post, vals_get _ _ (by scalar_tac)]
    · simp only [show ¬ i < len by scalar_tac, ↓reduceIte, WP.spec_ok]
      rwa [show len.val = i.val by omega]
  · exact ⟨by simp, by simpa using h⟩

/-! ## `chunked_axis_range` -/

/-- The range `chunked_axis_range` returns for spatial `axis` of the rank whose partition words
start at `base`. -/
def axisRange (global decomp parts : List ℕ) (base axis : ℕ) : ℕ × ℕ :=
  if axis ∈ decomp then
    (parts[base + 2 * decomp.idxOf axis]!, parts[base + 2 * decomp.idxOf axis + 1]!)
  else (0, global[axis]!)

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

theorem chunked_axis_range_spec (global decomp parts : Slice Std.Usize) (base axis : Std.Usize)
    (ha : axis.val < global.length) (hp : base.val + 2 * decomp.length ≤ parts.length) :
    chunked_axis_range global decomp parts base axis ⦃ r =>
      (r.1.val, r.2.val) = axisRange (vals global) (vals decomp) (vals parts) base.val axis.val ⦄ := by
  unfold chunked_axis_range chunked_axis_range_loop
  apply loop.spec_decr_nat (fun j : Std.Usize => decomp.length - j.val)
    (fun j => j.val ≤ decomp.length ∧ axis.val ∉ (vals decomp).take j.val)
  · rintro j ⟨hj, hn⟩
    unfold chunked_axis_range_loop.body
    have hpl : parts.length ≤ Usize.max := slice_len_le_max parts
    by_cases hlt : j.val < decomp.length
    · simp only [Slice.len, show j < Slice.len decomp by scalar_tac, ↓reduceIte]
      step*
      · have hda : (decomp.val[j.val]'hlt).val = axis.val := by rw [← i1_post, ‹i1 = axis›]
        have hmem : axis.val ∈ vals decomp := by
          rw [← hda]; exact List.mem_map.2 ⟨_, List.getElem_mem _, rfl⟩
        have hidx : (vals decomp).idxOf axis.val = j.val :=
          idxOf_eq_of_first (by simpa using hlt) (by simp [vals, hda]) hn
        simp only [axisRange, hmem, ↓reduceIte, hidx, Prod.mk.injEq]
        constructor
        · rw [i4_post, show base.val + 2 * j.val = i3.val by scalar_tac,
            vals_get _ _ (by scalar_tac)]
        · rw [i7_post, show base.val + 2 * j.val + 1 = i6.val by scalar_tac,
            vals_get _ _ (by scalar_tac)]
      · refine ⟨by scalar_tac, ?_, by scalar_tac⟩
        rw [j1_post, vals_take_succ _ _ hlt]
        simp only [List.mem_append, List.mem_singleton, not_or]
        exact ⟨hn, fun e => ‹¬i1 = axis› (by rw [i1_post]; exact UScalar.eq_of_val_eq e.symm)⟩
    · simp only [Slice.len, show ¬ j < Slice.len decomp by scalar_tac, ↓reduceIte]
      step*
      have hnot : axis.val ∉ vals decomp := by
        rwa [vals_take_eq_self _ (by omega)] at hn
      simp only [axisRange, hnot, ↓reduceIte, Prod.mk.injEq]
      rw [i1_post, vals_get _ _ ha]
      exact ⟨rfl, rfl⟩
  · exact ⟨by simp, by simp⟩

/-! ## `chunked_rank_ranges` -/

/-- The `start, end` words of every axis range of one rank. -/
def rangeWords (global decomp parts : List ℕ) (base : ℕ) : List ℕ :=
  (List.range global.length).flatMap fun a =>
    [(axisRange global decomp parts base a).1, (axisRange global decomp parts base a).2]

/-- The length of every axis range of one rank, as `Range::len` counts it. -/
def rangeLens (global decomp parts : List ℕ) (base : ℕ) : List ℕ :=
  (List.range global.length).map fun a =>
    (axisRange global decomp parts base a).2 - (axisRange global decomp parts base a).1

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

theorem rangeWords_length (global decomp parts : List ℕ) (base : ℕ) :
    (rangeWords global decomp parts base).length = 2 * global.length := pairs_length _ _ _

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

theorem chunked_rank_ranges_wrote (bytes : Slice Std.U8) (pos : Std.Usize)
    (global decomp parts : Slice Std.Usize) (base x : Std.Usize) (W : List ℕ) (k : ℕ)
    (h : Wrote bytes W k) (hpos : pos.val = 8 * k) (hk : k + 2 * global.length ≤ W.length)
    (hW : ∀ i < 2 * global.length,
      W[k + i]! = (rangeWords (vals global) (vals decomp) (vals parts) base.val)[i]!)
    (hp : base.val + 2 * decomp.length ≤ parts.length) :
    chunked_rank_ranges bytes pos global decomp parts base x ⦃ r =>
      r.1.map (·.val) = checkedPrefixProduct Usize.max x.val
        (rangeLens (vals global) (vals decomp) (vals parts) base.val) ∧
      (r.1.isSome → Wrote r.2 W (k + 2 * global.length)) ⦄ := by
  set lens := rangeLens (vals global) (vals decomp) (vals parts) base.val with hlens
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
      apply WP.spec_bind (chunked_axis_range_spec global decomp parts base a hlt hp)
      rintro ⟨st, en⟩ hr
      have hr1 : st.val = (axisRange (vals global) (vals decomp) (vals parts) base.val a.val).1 := by
        rw [← hr]
      have hr2 : en.val = (axisRange (vals global) (vals decomp) (vals parts) base.val a.val).2 := by
        rw [← hr]
      obtain ⟨hw1, hw2⟩ := pairs_get (fun a => (axisRange (vals global) (vals decomp)
        (vals parts) base.val a).1) (fun a => (axisRange (vals global) (vals decomp)
        (vals parts) base.val a).2) (vals global).length a.val (by simpa using hlt)
      step; step; step
      apply WP.spec_bind (put_word_wrote b i2 i3 W (k + 2 * a.val) hb (by omega) (by scalar_tac) ?_)
      · intro b1 hb1
        step; step; step
        apply WP.spec_bind (put_word_wrote b1 i5 i6 W (k + 2 * a.val + 1) hb1 (by omega)
          (by scalar_tac) ?_)
        · intro b2 hb2
          apply WP.spec_bind (lift_spec _)
          rintro len rfl
          have hlen : (core.num.Usize.saturating_sub en st).val = lens[a.val]! := by
            rw [saturating_sub_val, hlens, rangeLens, List.getElem!_eq_getElem?_getD,
              List.getElem?_map, vals_length, List.getElem?_range hlt, Option.map_some, Option.getD_some, ← hr1,
              ← hr2]
          have htake : lens.take (a.val + 1) = lens.take a.val ++ [lens[a.val]!] := by
            rw [List.take_add_one, List.getElem?_eq_getElem (by omega)]
            simp [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem (show a.val < lens.length by omega)]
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

/-- The record of rank `r`: its `m` coordinates, its axis ranges, its count and its offset. -/
def recordWords (global decomp coords parts : List ℕ) (m r count offset : ℕ) : List ℕ :=
  (coords.drop (r * m)).take m ++ rangeWords global decomp parts (2 * r * m) ++ [count, offset]

/-- The records of every rank, with the counts and offsets of `counts` and `offsets`. -/
def recordsWords (global decomp coords parts : List ℕ) (m : ℕ) (counts offsets : List ℕ) :
    List ℕ :=
  (List.range counts.length).flatMap fun r =>
    recordWords global decomp coords parts m r counts[r]! offsets[r]!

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

theorem recordWords_length (global decomp coords parts : List ℕ) (m r count offset : ℕ)
    (hc : (r + 1) * m ≤ coords.length) :
    (recordWords global decomp coords parts m r count offset).length =
      m + 2 * global.length + 2 := by
  simp only [recordWords, List.length_append, List.length_take, List.length_drop,
    rangeWords_length, List.length_cons, List.length_nil]
  have : min m (coords.length - r * m) = m := by
    rw [min_eq_left]; rw [add_mul, one_mul] at hc; omega
  omega

theorem recordsWords_get (global decomp coords parts : List ℕ) (m : ℕ)
    (counts offsets : List ℕ) (r i : ℕ) (hc : counts.length * m ≤ coords.length)
    (hr : r < counts.length) (hi : i < m + 2 * global.length + 2) :
    (recordsWords global decomp coords parts m counts offsets)[
        r * (m + 2 * global.length + 2) + i]! =
      (recordWords global decomp coords parts m r counts[r]! offsets[r]!)[i]! :=
  flatMap_range_get _ _ _ r i (fun _ h => recordWords_length _ _ _ _ _ _ _ _
    (le_trans (Nat.mul_le_mul_right m h) hc)) hr hi

theorem recordsWords_length (global decomp coords parts : List ℕ) (m : ℕ)
    (counts offsets : List ℕ) (hc : counts.length * m ≤ coords.length) :
    (recordsWords global decomp coords parts m counts offsets).length =
      counts.length * (m + 2 * global.length + 2) :=
  flatMap_range_length _ _ _ (fun _ h => recordWords_length _ _ _ _ _ _ _ _
    (le_trans (Nat.mul_le_mul_right m h) hc))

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

private theorem take_set_succ (l : List ℕ) (r x : ℕ) (hr : r < l.length) :
    (l.set r x).take (r + 1) = l.take r ++ [x] := by
  apply List.ext_getElem
  · simp; omega
  · intro j h1 h2
    simp only [List.length_take, List.length_set] at h1
    rw [List.getElem_take, List.getElem_append]
    by_cases hj : j < r
    · rw [dite_eq_left (by simp; omega), List.getElem_take, List.getElem_set_ne (by omega)]
    · rw [dite_eq_right (by simp; omega)]
      have : j = r := by omega
      subst this; simp

theorem chunked_rank_records_wrote (bytes : Slice Std.U8) (pos : Std.Usize)
    (global decomp coords parts : Slice Std.Usize) (x width header_len : Std.Usize)
    (counts offsets : Slice Std.Usize) (cnts : List ℕ) (W : List ℕ) (k : ℕ)
    (hcl : coords.length = counts.length * decomp.length)
    (hpl : parts.length = 2 * coords.length) (hol : offsets.length = counts.length)
    (hcnl : cnts.length = counts.length)
    (H : ∀ r < counts.length, checkedPrefixProduct Usize.max x.val
      (rangeLens (vals global) (vals decomp) (vals parts) (2 * r * decomp.length)) = some cnts[r]!)
    (h : Wrote bytes W k) (hpos : pos.val = 8 * k)
    (hk : k + counts.length * (decomp.length + 2 * global.length + 2) ≤ W.length)
    (hW : ∀ i < counts.length * (decomp.length + 2 * global.length + 2),
      W[k + i]! = (recordsWords (vals global) (vals decomp) (vals coords) (vals parts)
        decomp.length cnts (chunkedRankOffsets header_len.val width.val cnts))[i]!) :
    chunked_rank_records bytes pos global decomp coords parts x width header_len counts offsets
      ⦃ r => r.1.map (·.val) = (if chunkedFinalOffset header_len.val width.val cnts ≤ Usize.max
          then some (chunkedFinalOffset header_len.val width.val cnts) else none) ∧
        (r.1.isSome → Wrote r.2.1 W (k + counts.length * (decomp.length + 2 * global.length + 2)) ∧
          vals r.2.2.1 = cnts ∧
          vals r.2.2.2 = chunkedRankOffsets header_len.val width.val cnts) ⦄ := by
  have hofl : (chunkedRankOffsets header_len.val width.val cnts).length = counts.length := by
    rw [chunkedRankOffsets_length, hcnl]
  have hcoords : counts.length * decomp.length ≤ (vals coords).length := by simp [hcl]
  unfold chunked_rank_records chunked_rank_records_loop
  apply loop.spec_decr_nat
    (fun st : Slice Std.U8 × Slice Std.Usize × Slice Std.Usize × Std.Usize × Std.Usize ×
      Std.Usize => counts.length - st.2.2.2.2.2.val)
    (fun st => st.2.2.2.2.2.val ≤ counts.length ∧
      Wrote st.1 W (k + st.2.2.2.2.2.val * (decomp.length + 2 * global.length + 2)) ∧
      st.2.2.2.1.val = 8 * (k + st.2.2.2.2.2.val * (decomp.length + 2 * global.length + 2)) ∧
      st.2.2.2.2.1.val = chunkedFinalOffset header_len.val width.val
        (cnts.take st.2.2.2.2.2.val) ∧
      st.2.1.length = counts.length ∧
      (vals st.2.1).take st.2.2.2.2.2.val = cnts.take st.2.2.2.2.2.val ∧
      st.2.2.1.length = counts.length ∧ (vals st.2.2.1).take st.2.2.2.2.2.val =
        (chunkedRankOffsets header_len.val width.val cnts).take st.2.2.2.2.2.val)
  · rintro ⟨b, cs, os, ps, off, rk⟩ ⟨hr, hb, hps, hoff, hcsl, hcs, hosl, hos⟩
    dsimp only at *
    unfold chunked_rank_records_loop.body
    have hbl : b.length ≤ Usize.max := slice_len_le_max b
    have hb8 : 8 * W.length = b.length := hb.1.symm
    by_cases hlt : rk.val < counts.length
    · simp only [Slice.len, show rk < Slice.len cs by scalar_tac, ↓reduceIte]
      have hrm : (rk.val + 1) * decomp.length ≤ counts.length * decomp.length :=
        Nat.mul_le_mul_right _ (by omega)
      have hRle : (rk.val + 1) * (decomp.length + 2 * global.length + 2) ≤
          counts.length * (decomp.length + 2 * global.length + 2) :=
        Nat.mul_le_mul_right _ (by omega)
      have hget := fun i (hi : i < decomp.length + 2 * global.length + 2) =>
        recordsWords_get (vals global) (vals decomp) (vals coords) (vals parts) decomp.length cnts
          (chunkedRankOffsets header_len.val width.val cnts) rk.val i (by rw [hcnl]; exact hcoords)
          (by rw [hcnl]; exact hlt) (by simpa using hi)
      simp only [vals_length] at hget
      have hrw : ∀ i < decomp.length + 2 * global.length + 2,
          W[k + rk.val * (decomp.length + 2 * global.length + 2) + i]! =
          (recordWords (vals global) (vals decomp) (vals coords) (vals parts) decomp.length rk.val
            cnts[rk.val]! (chunkedFinalOffset header_len.val width.val (cnts.take rk.val)))[i]! := by
        intro i hi
        rw [add_assoc, hW _ (by rw [add_mul, one_mul] at hRle; omega), hget i hi,
          rankOffsets_get _ _ _ _ (by rw [hcnl]; exact hlt)]
      have hrl := recordWords_length (vals global) (vals decomp) (vals coords) (vals parts)
        decomp.length rk.val cnts[rk.val]! (chunkedFinalOffset header_len.val width.val
        (cnts.take rk.val)) (le_trans hrm hcoords)
      simp only [vals_length] at hrl
      rw [add_mul, one_mul] at hrm hRle
      have htl : (((vals coords).drop (rk.val * decomp.length)).take decomp.length).length =
          decomp.length := by
        rw [List.length_take, List.length_drop, vals_length, hcl]; omega
      step
      have hi1 : i1.val = rk.val * decomp.length := by rw [i1_post]; simp [Slice.length]
      apply WP.spec_bind (put_usize_words_wrote b ps coords i1 (Slice.len decomp) W
        (k + rk.val * (decomp.length + 2 * global.length + 2)) hb
        (by omega) (by rw [hi1]; simp only [Slice.len_val]; rw [hcl]; omega)
        (by simp only [Slice.len_val]; omega) ?_)
      · intro b1 hb1
        simp only [Slice.len_val] at hb1
        have hpmax : parts.length ≤ Usize.max := slice_len_le_max parts
        have h2rm : 2 * rk.val * decomp.length ≤ Usize.max := by
          rw [hpl, hcl] at hpmax
          rw [Nat.mul_assoc]; omega
        step; step; step
        have hb4' : i3.val * (Slice.len decomp).val ≤ Usize.max := by
          rw [i3_post, Slice.len_val]; exact h2rm
        simp only [Slice.len] at hb4'
        step
        have hi4 : i4.val = 2 * rk.val * decomp.length := by
          rw [i4_post, i3_post]; simp [Slice.length]
        have hpos1 : pos1.val = 8 * (k + rk.val * (decomp.length + 2 * global.length + 2) +
            decomp.length) := by
          rw [pos1_post, hps, i2_post]; simp; ring
        apply WP.spec_bind (chunked_rank_ranges_wrote b1 pos1 global decomp parts i4 x W
          (k + rk.val * (decomp.length + 2 * global.length + 2) + decomp.length) hb1 hpos1
          (by omega) ?_ (by rw [hi4, hpl, hcl, Nat.mul_assoc]; omega))
        · rintro ⟨o, b2⟩ ⟨ho, hb2⟩
          dsimp only at ho hb2
          rw [hi4, H rk.val hlt] at ho
          cases o with
          | none => simp at ho
          | some count =>
            simp only [Option.map_some, Option.some.injEq] at ho
            have hb2' := hb2 rfl
            step as ⟨i6, i6_post⟩
            step as ⟨pos2, pos2_post⟩
            have hpos2 : pos2.val = 8 * (k + rk.val * (decomp.length + 2 * global.length + 2) +
                decomp.length + 2 * global.length) := by
              rw [pos2_post, hpos1, i6_post]; simp; ring
            step
            apply WP.spec_bind (put_word_wrote b2 pos2 i7 W _ hb2' (by omega) hpos2 ?_)
            · intro b3 hb3
              step; step
              apply WP.spec_bind (put_word_wrote b3 i8 i9 W _ hb3 (by omega) (by
                rw [i8_post, hpos2]; ring) ?_)
              · intro b4 hb4
                step as ⟨pos3, pos3_post⟩
                step
                step
                obtain ⟨rs, hrs, hrv⟩ := ChunkedRefinement.chunked_rank_step_spec off count width
                apply wp_bind_ok hrs
                have hstep := finalOffset_take_succ header_len.val width.val cnts rk.val
                  (by omega)
                rcases rs with next | err
                · have hfit : chunkedRankStep off.val count.val width.val ≤ Usize.max := by
                    by_contra hc; simp [resultVal, hc] at hrv
                  have hrv' : next.val = chunkedRankStep off.val count.val width.val := by
                    simpa [resultVal, hfit] using hrv
                  step as ⟨rank1, rank1_post⟩
                  rw [index_mut_back_post, index_mut_back1_post]
                  have hcnt : cnts[rk.val] = count.val := by
                    rw [ho, List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem (by omega)]; rfl
                  refine ⟨by scalar_tac, ?_, ?_, ?_, ?_, ?_, ?_, ?_, by scalar_tac⟩
                  · rw [show k + rank1.val * (decomp.length + 2 * global.length + 2) =
                      k + rk.val * (decomp.length + 2 * global.length + 2) + decomp.length +
                        2 * global.length + 1 + 1 by rw [rank1_post]; ring]
                    exact hb4
                  · rw [pos3_post, hpos2, rank1_post]; ring
                  · rw [hrv', rank1_post, hstep, hoff, hcnt]
                  · simp [hcsl]
                  · rw [vals_set, rank1_post, take_set_succ _ _ _ (by rw [vals_length, hcsl]; exact hlt),
                      List.take_add_one, List.getElem?_eq_getElem (by omega), hcs, hcnt]
                    rfl
                  · simp [hosl]
                  · rw [vals_set, rank1_post, take_set_succ _ _ _ (by rw [vals_length, hosl]; exact hlt),
                      List.take_add_one, List.getElem?_eq_getElem (by omega), hos, hoff,
                      ← rankOffsets_get _ _ _ _ (by omega), List.getElem!_eq_getElem?_getD,
                      List.getElem?_eq_getElem (by omega)]
                    rfl
                · have hfit : ¬ chunkedRankStep off.val count.val width.val ≤ Usize.max := by
                    intro hc; simp [resultVal, hc] at hrv
                  apply (WP.spec_ok _).2
                  refine ⟨?_, by simp⟩
                  have hle := finalOffset_take_le header_len.val width.val cnts (rk.val + 1)
                  have hcnt : cnts[rk.val] = count.val := by
                    rw [ho, List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem (by omega)]; rfl
                  rw [hstep, ← hoff, hcnt] at hle
                  simp only [Option.map_none]
                  rw [ite_eq_right (by intro h; exact hfit (by omega))]
              · rw [i9_post, cast_u64_val, show k + rk.val * (decomp.length + 2 * global.length + 2) +
                  decomp.length + 2 * global.length + 1 = k + rk.val *
                  (decomp.length + 2 * global.length + 2) + (decomp.length + 2 * global.length + 1)
                  by ring, hrw _ (by omega), recordWords,
                  List.getElem!_eq_getElem?_getD, List.getElem?_append_right (by
                    simp only [List.length_append, rangeWords_length, vals_length, htl]; omega)]
                simp only [List.length_append, rangeWords_length, vals_length, htl, hoff]
                rw [show decomp.length + 2 * global.length + 1 - (decomp.length + 2 * global.length)
                  = 1 by omega]
                rfl
            · rw [i7_post, cast_u64_val, show k + rk.val * (decomp.length + 2 * global.length +
                2) + decomp.length + 2 * global.length = k + rk.val *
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
            hrw _ (by omega), recordWords, hi4, List.getElem!_eq_getElem?_getD,
            List.append_assoc, List.getElem?_append_right (by rw [htl]; omega), htl,
            Nat.add_sub_cancel_left, List.getElem?_append_left (by
              rw [rangeWords_length, vals_length]; exact hi), ← List.getElem!_eq_getElem?_getD]
      · intro i hi
        simp only [Slice.len_val] at hi
        rw [hrw i (by omega), recordWords, List.append_assoc, List.getElem!_eq_getElem?_getD,
          List.getElem?_append_left (by rw [htl]; exact hi),
          List.getElem?_take, ite_eq_left hi, List.getElem?_drop, hi1, List.getElem!_eq_getElem?_getD]
    · simp only [Slice.len, show ¬ rk < Slice.len cs by scalar_tac, ↓reduceIte, WP.spec_ok]
      have hr' : rk.val = counts.length := by omega
      rw [hr', ← hcnl, List.take_of_length_le le_rfl] at hoff
      rw [hr'] at hb hcs hos
      rw [vals_take_eq_self _ (by omega), ← hcnl, List.take_of_length_le le_rfl] at hcs
      rw [vals_take_eq_self _ (by omega), List.take_of_length_le (by omega)] at hos
      refine ⟨?_, fun _ => ⟨hb, hcs, hos⟩⟩
      simp only [Option.map_some]
      rw [← hoff, ite_eq_left (usize_val_le_max off)]
  · exact ⟨by simp, by simpa using h, by simpa using hpos, by simp [chunkedFinalOffset],
      rfl, by simp, hol, by simp⟩

end PencilSpec.Impl.Io.ChunkedHeaderWords
