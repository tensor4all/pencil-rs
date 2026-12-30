import Aeneas
import PencilSpec.Algorithm.Array.TransposePreflight
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.TransposeKernel

/-! Refinement of the execution descriptor kernels of `transpose_kernel.rs` to
`TransposePreflight.ExecCall.{words, header}`: `execute_descriptor_len` is the word count,
`execute_descriptor_word` each word (with `shape_word`, `name_word` and the little-endian packing
of the type names) and `execute_header` the header of `begin_execute_agreement`. -/
namespace PencilSpec.Impl.Array.Transpose.ExecDescriptor

open Aeneas Aeneas.Std Result
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.TransposeKernel
open PencilSpec.Algorithm.Array.TransposePreflight

/-! ## The execution descriptor -/

/-- Eight bytes from `first` as one little-endian word, zero past the end. -/
def packWord (b : List ℕ) (first : ℕ) : ℕ := ∑ j ∈ Finset.range 8, b.getD (first + j) 0 * 256 ^ j

/-- The words of a type name: its byte length, then its bytes packed eight per little-endian word,
the last one zero-padded (`u64::from_le_bytes` of each `chunks(8)`). -/
def nameWords (b : List ℕ) : List ℕ :=
  b.length :: (List.range ((b.length + 7) / 8)).map fun k => packWord b (8 * k)

/-- The byte values of a name. -/
def bytes (s : Slice Std.U8) : List ℕ := s.val.map (·.val)

lemma bytes_length (s : Slice Std.U8) : (bytes s).length = s.length := by simp [bytes, Slice.length]

private lemma u64_or_val (x y : Std.U64) : (x ||| y).val = x.val ||| y.val := by
  show (UScalar.or x y).bv.toNat = x.bv.toNat ||| y.bv.toNat
  simp only [UScalar.or, BitVec.toNat_or]

private lemma or_shift_eq_add (b w j : ℕ) (hw : w < 2 ^ (8 * j)) :
    w ||| (b <<< (8 * j)) = w + b * 2 ^ (8 * j) := by
  rw [Nat.lor_comm, ← Nat.shiftLeft_add_eq_or_of_lt hw, Nat.shiftLeft_eq]; ring

private lemma u8_lt (x : Std.U8) : x.val < 256 := by
  have := x.hBounds; simp [UScalar.max] at this ⊢; scalar_tac

theorem name_word_loop_spec (nm : Slice Std.U8) (first rest : Std.Usize)
    (hrest : first.val + rest.val = nm.length) :
    ∃ w, name_word_loop nm first rest 0#u64 0#usize = ok w ∧
      w.val = packWord (bytes nm) first.val := by
  apply wp_spec_to_exists
  wp_loop name_word_loop measure (fun st : Std.U64 × Std.Usize => 8 - st.2.val)
    inv (fun st : Std.U64 × Std.Usize => st.2.val ≤ 8 ∧ st.2.val ≤ rest.val ∧
      st.1.val = ∑ j ∈ Finset.range st.2.val, (bytes nm).getD (first.val + j) 0 * 256 ^ j ∧
      st.1.val < 2 ^ (8 * st.2.val))
  · rintro ⟨w, j⟩ ⟨hj8, hjr, hw, hwlt⟩
    dsimp only at hj8 hjr hw hwlt
    unfold name_word_loop.body
    refine wp_if_usize_lt (fun _ h8 => ?_) (fun _ h8 => ?_)
    · refine wp_if_usize_lt (fun _ hr => ?_) (fun _ hr => ?_)
      · have h8' : j.val < 8 := by simpa using h8
        have hfj : first.val + j.val ≤ Usize.max := by
          have := slice_len_le_max nm; omega
        wp_bind (Usize.add_spec hfj) as i hi
        have hi' : i.val < nm.length := by rw [hi]; omega
        wp_idx nm i as x rfl
        wp_bind (lift_spec _) as c rfl
        have hc : (UScalar.cast .U64 (nm.val[i.val]'hi')).val = (nm.val[i.val]'hi').val := by
          have := u8_lt (nm.val[i.val]'hi'); simp [UScalar.cast_val_eq]; omega
        have hm : (8#usize : Std.Usize).val * j.val ≤ Usize.max := by
          have := usize_max_ge; simp only [UScalar.ofNatCore_val_eq]; omega
        wp_bind (Usize.mul_spec hm) as k hk
        wp_bind (UScalar.ShiftLeft_spec _ _ _ (by simp at hk ⊢; omega) rfl) as sh hsh
        wp_bind (lift_spec _) as w1 hw1e
        wp_bind (add_one_val_spec j (by have := usize_max_ge; omega)) => j1 hj1
        simp only [WP.spec_ok]
        have hb := u8_lt (nm.val[i.val]'hi')
        have hkv : k.val = 8 * j.val := by simpa using hk
        have hshv : sh.val = (nm.val[i.val]'hi').val * 2 ^ (8 * j.val) := by
          rw [hsh.1, hc, hkv, Nat.shiftLeft_eq, show UScalar.size .U64 = 2 ^ 64 by
            simp [U64.size, U64.numBits]]
          apply Nat.mod_eq_of_lt
          calc (nm.val[i.val]'hi').val * 2 ^ (8 * j.val) < 256 * 2 ^ (8 * j.val) :=
                Nat.mul_lt_mul_of_pos_right hb (by positivity)
            _ ≤ 256 * 2 ^ 56 := Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by norm_num)
                (by omega))
            _ = 2 ^ 64 := by norm_num
        have hw1 : w1.val = w.val + (nm.val[i.val]'hi').val * 2 ^ (8 * j.val) := by
          have := or_shift_eq_add (nm.val[i.val]'hi').val w.val j.val hwlt
          rw [Nat.shiftLeft_eq] at this
          rw [hw1e, u64_or_val, hshv, this]
        have hget : (bytes nm).getD (first.val + j.val) 0 = (nm.val[i.val]'hi').val := by
          simp [bytes, ← hi, List.getElem?_eq_getElem hi']
        refine ⟨⟨by omega, by omega, ?_, ?_⟩, by omega⟩
        · rw [hw1, hj1, Finset.sum_range_succ, hw, hget]; norm_num [pow_mul]
        · rw [hw1, hj1]
          have : (nm.val[i.val]'hi').val * 2 ^ (8 * j.val) ≤ 255 * 2 ^ (8 * j.val) :=
            Nat.mul_le_mul_right _ (by omega)
          rw [show 8 * (j.val + 1) = 8 * j.val + 8 by ring, pow_add]; omega
      · simp only [WP.spec_ok]
        rw [hw]
        unfold packWord
        have hjr' : rest.val ≤ j.val := by simpa using hr
        rw [← Finset.sum_range_add_sum_Ico _ (show j.val ≤ 8 by omega)]
        rw [Finset.sum_eq_zero (s := Finset.Ico j.val 8) fun x hx => by
          simp only [Finset.mem_Ico] at hx
          simp [bytes, List.getD_eq_getElem?_getD, List.getElem?_eq_none (show
            nm.val.length ≤ first.val + x by simp [Slice.length] at hrest; omega)]]
        simp
    · simp only [WP.spec_ok]
      have : j.val = 8 := by simp at h8; omega
      rw [hw, this]; rfl
  · simp

lemma cast_u64_usize_val (x : Std.Usize) : (UScalar.cast .U64 x).val = x.val := cast_u64_val x

theorem name_word_spec (nm : Slice Std.U8) (at' : Std.Usize)
    (hat : at'.val < (nameWords (bytes nm)).length) :
    ∃ w, name_word nm at' = ok w ∧ w.val = (nameWords (bytes nm))[at'.val]! := by
  have hlen := bytes_length nm
  simp only [nameWords, List.length_cons, List.length_map, List.length_range, hlen] at hat
  unfold name_word
  by_cases h0 : at' = 0#usize
  · subst h0
    exact ⟨UScalar.cast .U64 (Slice.len nm), by simp, by
      rw [cast_u64_usize_val]; simp [nameWords, hlen]⟩
  · have h0' : at'.val ≠ 0 := fun h => h0 (UScalar.eq_of_val_eq (by simpa using h))
    simp only [h0, ite_false]
    have hfirst : (at'.val - 1) * 8 < nm.length := by omega
    have hs1 : (1#usize : Std.Usize).val ≤ at'.val := by simp; omega
    obtain ⟨i, hi, hiv⟩ := wp_spec_to_exists (Usize.sub_spec hs1)
    simp only [UScalar.ofNatCore_val_eq] at hiv
    have hm8 : i.val * (8#usize : Std.Usize).val ≤ Usize.max := by
      have := slice_len_le_max nm; simp; omega
    obtain ⟨f, hf, hfv⟩ := wp_spec_to_exists (Usize.mul_spec hm8)
    simp only [UScalar.ofNatCore_val_eq, hiv] at hfv
    have hsl : f.val ≤ (Slice.len nm).val := by rw [Slice.len_val]; omega
    obtain ⟨r, hr, hrv⟩ := wp_spec_to_exists (Usize.sub_spec hsl)
    rw [Slice.len_val] at hrv
    obtain ⟨w, hw, hwv⟩ := name_word_loop_spec nm f r (by omega)
    refine ⟨w, by simp [hi, hf, hr, hw], ?_⟩
    rw [hwv, hfv]
    obtain ⟨k, hk⟩ : ∃ k, at'.val = k + 1 := ⟨at'.val - 1, by omega⟩
    rw [hk, Nat.add_sub_cancel]
    simp only [nameWords, List.getElem!_cons_succ]
    rw [List.getElem!_eq_getElem?_getD, List.getElem?_map, List.getElem?_range (by
      rw [hlen]; omega)]
    rw [Option.map_some, Option.getD_some, Nat.mul_comm]

theorem shape_word_spec (shape : Slice Std.Usize) (at' : Std.Usize) (hat : at'.val ≤ shape.length) :
    ∃ w, shape_word shape at' = ok w ∧ w.val = (shape.length :: vals shape)[at'.val]! := by
  unfold shape_word
  by_cases h0 : at' = 0#usize
  · subst h0; exact ⟨UScalar.cast .U64 (Slice.len shape), by simp, by
      rw [cast_u64_usize_val]; simp⟩
  · have h0' : at'.val ≠ 0 := fun h => h0 (UScalar.eq_of_val_eq (by simpa using h))
    simp only [h0, ite_false]
    have hs1 : (1#usize : Std.Usize).val ≤ at'.val := by simp; omega
    obtain ⟨i, hi, hiv⟩ := wp_spec_to_exists (Usize.sub_spec hs1)
    simp only [UScalar.ofNatCore_val_eq] at hiv
    have hil : i.val < shape.length := by omega
    refine ⟨UScalar.cast .U64 (shape.val[i.val]'hil), by simp [hi, slice_index_ok shape i hil], ?_⟩
    obtain ⟨k, hk⟩ : ∃ k, at'.val = k + 1 := ⟨at'.val - 1, by omega⟩
    rw [hk, List.getElem!_cons_succ, cast_u64_usize_val, vals_get shape k (by omega)]
    congr 2; omega

theorem name_word_count_spec (b : Std.Usize) :
    ∃ c, name_word_count b = ok c ∧ c.val = 1 + (b.val + 7) / 8 := by
  unfold name_word_count
  have hb := usize_val_le_max b
  have hmax := usize_max_ge
  obtain ⟨q, hq, hqv⟩ := UScalar.div_spec b (y := 8#usize) (by simp)
  have hqv' : q.val = b.val / 8 := by simpa using hqv
  have h1 : (1#usize : Std.Usize).val + q.val ≤ Usize.max := by simp; omega
  obtain ⟨q1, hq1, hq1v⟩ := wp_spec_to_exists (Usize.add_spec h1)
  have hm : core.num.Usize.is_multiple_of b 8#usize = ok (b.val % 8 == 0) := by
    simp [core.num.Usize.is_multiple_of, UScalar.is_multiple_of]
  by_cases h8 : b.val % 8 = 0
  · have h2 : q1.val + (0#usize : Std.Usize).val ≤ Usize.max := by simp; omega
    obtain ⟨c, hc, hcv⟩ := wp_spec_to_exists (Usize.add_spec h2)
    exact ⟨c, by simp [hq, hq1, hm, h8, hc], by simp at hcv hq1v; omega⟩
  · have h2 : q1.val + (1#usize : Std.Usize).val ≤ Usize.max := by simp at hq1v ⊢; omega
    obtain ⟨c, hc, hcv⟩ := wp_spec_to_exists (Usize.add_spec h2)
    exact ⟨c, by simp [hq, hq1, hm, h8, hc], by simp at hcv hq1v; omega⟩

/-- The execution call whose words `execute_descriptor_word` produces: the element words are the
size, the alignment and the words of the element and output type names. -/
def execCall (op : Std.U64) (n m : Std.Usize) (plan : Slice Std.U64) (se de : Slice Std.Usize)
    (size align : Std.Usize) (en on : Slice Std.U8) : ExecCall where
  operation := op.val
  dims := (n.val, m.val)
  plan := plan.val.map (·.val)
  srcExtra := vals se
  dstExtra := vals de
  element := [size.val, align.val] ++ nameWords (bytes en) ++ nameWords (bytes on)

private lemma getElem!_app_left (xs ys : List ℕ) (i : ℕ) (h : i < xs.length) :
    (xs ++ ys)[i]! = xs[i]! := by
  simp [List.getElem!_eq_getElem?_getD, List.getElem?_append_left h]

private lemma getElem!_app_right (xs ys : List ℕ) (i : ℕ) (h : xs.length ≤ i) :
    (xs ++ ys)[i]! = ys[i - xs.length]! := by
  simp [List.getElem!_eq_getElem?_getD, List.getElem?_append_right h]

lemma execCall_words (op : Std.U64) (n m : Std.Usize) (plan : Slice Std.U64)
    (se de : Slice Std.Usize) (size align : Std.Usize) (en on : Slice Std.U8) :
    (execCall op n m plan se de size align en on).words =
      [2, op.val, n.val, m.val] ++ (plan.val.map (·.val) ++ ((se.length :: vals se) ++
        ((de.length :: vals de) ++ ([size.val, align.val] ++ (nameWords (bytes en) ++
          nameWords (bytes on)))))) := by
  simp [ExecCall.words, execCall, vals, Slice.length]

lemma nameWords_length (b : List ℕ) : (nameWords b).length = 1 + (b.length + 7) / 8 := by
  simp [nameWords]; omega

lemma execCall_length (op : Std.U64) (n m : Std.Usize) (plan : Slice Std.U64)
    (se de : Slice Std.Usize) (size align : Std.Usize) (en on : Slice Std.U8) :
    (execCall op n m plan se de size align en on).words.length =
      4 + plan.length + (1 + se.length) + (1 + de.length) + 2 + (1 + (en.length + 7) / 8) +
        (1 + (on.length + 7) / 8) := by
  rw [execCall_words]
  simp only [List.length_append, List.length_cons, List.length_map, List.length_nil,
    nameWords_length, bytes_length]
  simp [vals, Slice.length]; omega

theorem execute_descriptor_len_spec (op : Std.U64) (n m : Std.Usize) (plan : Slice Std.U64)
    (se de : Slice Std.Usize) (size align : Std.Usize) (en on : Slice Std.U8)
    (hbound : (execCall op n m plan se de size align en on).words.length ≤ Usize.max) :
    ∃ len, execute_descriptor_len (Slice.len plan) (Slice.len se) (Slice.len de) (Slice.len en)
        (Slice.len on) = ok len ∧ len.val = (execCall op n m plan se de size align en on).words.length := by
  rw [execCall_length] at hbound ⊢
  obtain ⟨ce, hce, hcev⟩ := name_word_count_spec (Slice.len en)
  obtain ⟨co, hco, hcov⟩ := name_word_count_spec (Slice.len on)
  simp only [Slice.len_val] at hcev hcov
  unfold execute_descriptor_len
  have lp := Slice.len_val plan
  have ls := Slice.len_val se
  have ld := Slice.len_val de
  have k1 : (1#usize : Std.Usize).val = 1 := rfl
  have k2 : (2#usize : Std.Usize).val = 2 := rfl
  have k4 : (4#usize : Std.Usize).val = 4 := rfl
  have b1 : (4#usize : Std.Usize).val + (Slice.len plan).val ≤ Usize.max := by omega
  obtain ⟨x1, h1, v1⟩ := wp_spec_to_exists (Usize.add_spec b1)
  have b2 : (1#usize : Std.Usize).val + (Slice.len se).val ≤ Usize.max := by omega
  obtain ⟨x2, h2, v2⟩ := wp_spec_to_exists (Usize.add_spec b2)
  have b3 : x1.val + x2.val ≤ Usize.max := by omega
  obtain ⟨x3, h3, v3⟩ := wp_spec_to_exists (Usize.add_spec b3)
  have b4 : (1#usize : Std.Usize).val + (Slice.len de).val ≤ Usize.max := by omega
  obtain ⟨x4, h4, v4⟩ := wp_spec_to_exists (Usize.add_spec b4)
  have b5 : x3.val + x4.val ≤ Usize.max := by omega
  obtain ⟨x5, h5, v5⟩ := wp_spec_to_exists (Usize.add_spec b5)
  have b6 : x5.val + (2#usize : Std.Usize).val ≤ Usize.max := by omega
  obtain ⟨x6, h6, v6⟩ := wp_spec_to_exists (Usize.add_spec b6)
  have b7 : x6.val + ce.val ≤ Usize.max := by omega
  obtain ⟨x7, h7, v7⟩ := wp_spec_to_exists (Usize.add_spec b7)
  have b8 : x7.val + co.val ≤ Usize.max := by omega
  obtain ⟨x8, h8, v8⟩ := wp_spec_to_exists (Usize.add_spec b8)
  exact ⟨x8, by simp [h1, h2, h3, h4, h5, h6, h7, h8, hce, hco], by omega⟩

/-- `omega` after reading slice lengths and the small literals as naturals. -/
local macro "len_omega" : tactic =>
  `(tactic| ((try simp only [Slice.len_val, Slice.length, vals, List.length_map,
    List.length_cons, List.length_nil, List.length_append, UScalar.ofNatCore_val_eq, Nat.add_eq,
    Nat.add_zero, Nat.zero_add] at *); omega))

private lemma usize_ne_of_val {x : Std.Usize} {k : ℕ} (y : Std.Usize) (hy : y.val = k)
    (h : x.val ≠ k) : ¬ x = y := fun e => h (by rw [e, hy])

theorem execute_descriptor_word_spec (index : Std.Usize) (op : Std.U64) (n m : Std.Usize)
    (plan : Slice Std.U64) (se de : Slice Std.Usize) (size align : Std.Usize)
    (en on : Slice Std.U8)
    (hbound : (execCall op n m plan se de size align en on).words.length ≤ Usize.max)
    (hi : index.val < (execCall op n m plan se de size align en on).words.length) :
    ∃ w, execute_descriptor_word index op n m plan se de size align en on = ok w ∧
      w.val = (execCall op n m plan se de size align en on).words[index.val]! := by
  have hlen := execCall_length op n m plan se de size align en on
  rw [execCall_words]
  rw [hlen] at hi hbound
  clear hlen
  have lp := Slice.len_val plan
  have ls := Slice.len_val se
  have ld := Slice.len_val de
  have le := Slice.len_val en
  have lo := Slice.len_val on
  unfold execute_descriptor_word
  by_cases h0 : index.val = 0
  · have : index = 0#usize := UScalar.eq_of_val_eq (by simpa using h0)
    subst this
    exact ⟨DESCRIPTOR_SCHEMA, by simp, by simp [DESCRIPTOR_SCHEMA]⟩
  rw [ite_eq_right (usize_ne_of_val _ rfl h0)]
  by_cases h1 : index.val = 1
  · have : index = 1#usize := UScalar.eq_of_val_eq (by simpa using h1)
    subst this
    exact ⟨op, by simp, by simp⟩
  rw [ite_eq_right (usize_ne_of_val _ rfl h1)]
  by_cases h2 : index.val = 2
  · have : index = 2#usize := UScalar.eq_of_val_eq (by simpa using h2)
    subst this
    exact ⟨UScalar.cast .U64 n, by simp, by rw [cast_u64_usize_val]; simp⟩
  rw [ite_eq_right (usize_ne_of_val _ rfl h2)]
  by_cases h3 : index.val = 3
  · have : index = 3#usize := UScalar.eq_of_val_eq (by simpa using h3)
    subst this
    exact ⟨UScalar.cast .U64 m, by simp, by rw [cast_u64_usize_val]; simp⟩
  rw [ite_eq_right (usize_ne_of_val _ rfl h3)]
  rw [getElem!_app_right _ _ _ (by simp; omega)]
  simp only [List.length_cons, List.length_nil]
  have s4 : (4#usize : Std.Usize).val ≤ index.val := by len_omega
  obtain ⟨a0, ha0, va0⟩ := wp_spec_to_exists (Usize.sub_spec s4)
  simp only [UScalar.ofNatCore_val_eq] at va0
  simp only [ha0, bind_ok]
  by_cases hp : a0.val < plan.length
  · rw [ite_eq_left (show a0 < Slice.len plan by rw [UScalar.lt_equiv, lp]; exact hp)]
    refine ⟨plan.val[a0.val]'hp, slice_index_ok plan a0 hp, ?_⟩
    rw [getElem!_app_left _ _ _ (by len_omega)]
    simp [List.getElem!_eq_getElem?_getD, va0.1, List.getElem?_eq_getElem (show index.val - 4 <
      plan.val.length by len_omega)]
  rw [ite_eq_right (show ¬ a0 < Slice.len plan by rw [UScalar.lt_equiv, lp]; exact hp)]
  rw [getElem!_app_right _ _ _ (by len_omega)]
  have s1 : (Slice.len plan).val ≤ a0.val := by len_omega
  obtain ⟨a1, ha1, va1⟩ := wp_spec_to_exists (Usize.sub_spec s1)
  simp only [ha1, bind_ok]
  by_cases hs : a1.val ≤ se.length
  · rw [ite_eq_left (show a1 ≤ Slice.len se by rw [UScalar.le_equiv, ls]; exact hs)]
    obtain ⟨w, hw, hwv⟩ := shape_word_spec se a1 hs
    refine ⟨w, hw, ?_⟩
    rw [getElem!_app_left _ _ _ (by len_omega), hwv]
    congr 1; len_omega
  rw [ite_eq_right (show ¬ a1 ≤ Slice.len se by rw [UScalar.le_equiv, ls]; exact hs)]
  rw [getElem!_app_right _ _ _ (by len_omega)]
  have b2 : (Slice.len se).val + (1#usize : Std.Usize).val ≤ Usize.max := by
    have := slice_len_le_max se; len_omega
  obtain ⟨c2, hc2, vc2⟩ := wp_spec_to_exists (Usize.add_spec b2)
  have s2 : c2.val ≤ a1.val := by len_omega
  obtain ⟨a2, ha2, va2⟩ := wp_spec_to_exists (Usize.sub_spec s2)
  simp only [hc2, ha2, bind_ok]
  by_cases hd : a2.val ≤ de.length
  · rw [ite_eq_left (show a2 ≤ Slice.len de by rw [UScalar.le_equiv, ld]; exact hd)]
    obtain ⟨w, hw, hwv⟩ := shape_word_spec de a2 hd
    refine ⟨w, hw, ?_⟩
    rw [getElem!_app_left _ _ _ (by len_omega), hwv]
    congr 1; len_omega
  rw [ite_eq_right (show ¬ a2 ≤ Slice.len de by rw [UScalar.le_equiv, ld]; exact hd)]
  rw [getElem!_app_right _ _ _ (by len_omega)]
  have b3 : (Slice.len de).val + (1#usize : Std.Usize).val ≤ Usize.max := by
    have := slice_len_le_max de; len_omega
  obtain ⟨c3, hc3, vc3⟩ := wp_spec_to_exists (Usize.add_spec b3)
  have s3 : c3.val ≤ a2.val := by len_omega
  obtain ⟨a3, ha3, va3⟩ := wp_spec_to_exists (Usize.sub_spec s3)
  simp only [hc3, ha3, bind_ok]
  have hidx : index.val - 4 - plan.length - (se.length + 1) - (de.length + 1) = a3.val := by
    len_omega
  by_cases z0 : a3.val = 0
  · rw [ite_eq_left (UScalar.eq_of_val_eq (by simpa using z0))]
    refine ⟨UScalar.cast .U64 size, rfl, ?_⟩
    rw [cast_u64_usize_val, getElem!_app_left _ _ _ (by simp; len_omega)]
    have : index.val - 4 - plan.val.length - (se.val.length + 1) - (de.val.length + 1) = 0 := by
      len_omega
    simp [vals, this]
  rw [ite_eq_right (usize_ne_of_val _ rfl z0)]
  by_cases z1 : a3.val = 1
  · rw [ite_eq_left (UScalar.eq_of_val_eq (by simpa using z1))]
    refine ⟨UScalar.cast .U64 align, rfl, ?_⟩
    rw [cast_u64_usize_val, getElem!_app_left _ _ _ (by simp; len_omega)]
    have : index.val - 4 - plan.val.length - (se.val.length + 1) - (de.val.length + 1) = 1 := by
      len_omega
    simp [vals, this]
  rw [ite_eq_right (usize_ne_of_val _ rfl z1)]
  rw [getElem!_app_right _ _ _ (by simp; len_omega)]
  have s4' : (2#usize : Std.Usize).val ≤ a3.val := by len_omega
  obtain ⟨a4, ha4, va4⟩ := wp_spec_to_exists (Usize.sub_spec s4')
  obtain ⟨ce, hce, vce⟩ := name_word_count_spec (Slice.len en)
  simp only [ha4, hce, bind_ok]
  have hidx4 : index.val - 4 - plan.length - (se.length + 1) - (de.length + 1) - 2 = a4.val := by
    len_omega
  by_cases he : a4.val < ce.val
  · rw [ite_eq_left (show a4 < ce by rw [UScalar.lt_equiv]; exact he)]
    obtain ⟨w, hw, hwv⟩ := name_word_spec en a4 (by rw [nameWords_length, bytes_length]; rw [le] at vce; len_omega)
    refine ⟨w, hw, ?_⟩
    rw [getElem!_app_left _ _ _ (by rw [nameWords_length, bytes_length]; rw [le] at vce; len_omega), hwv]
    congr 1; len_omega
  rw [ite_eq_right (show ¬ a4 < ce by rw [UScalar.lt_equiv]; exact he)]
  rw [getElem!_app_right _ _ _ (by rw [nameWords_length, bytes_length]; rw [le] at vce; len_omega)]
  have s5 : ce.val ≤ a4.val := by omega
  obtain ⟨a5, ha5, va5⟩ := wp_spec_to_exists (Usize.sub_spec s5)
  simp only [ha5, bind_ok]
  obtain ⟨w, hw, hwv⟩ := name_word_spec on a5 (by
    rw [nameWords_length, bytes_length]; rw [le] at vce; len_omega)
  refine ⟨w, hw, ?_⟩
  rw [hwv, nameWords_length, bytes_length]
  congr 1; rw [le] at vce; len_omega

theorem execute_header_spec (op : Std.U64) (n m len : Std.Usize) (c : ExecCall)
    (hop : c.operation = op.val) (hdims : c.dims = (n.val, m.val))
    (hlen : len.val = c.words.length) :
    ∃ h, execute_header op n m len = ok h ∧
      ∀ i : Fin 5, (h.val[i.val]!).val = c.header i := by
  refine ⟨Array.make 5#usize [DESCRIPTOR_SCHEMA, op, UScalar.cast .U64 n, UScalar.cast .U64 m,
    UScalar.cast .U64 len], by simp [execute_header, lift], fun i => ?_⟩
  fin_cases i <;> simp [ExecCall.header, Array.make, DESCRIPTOR_SCHEMA, cast_u64_usize_val, hop,
    hdims, hlen]

/-! ## Coverage finals (#445, 6b) -/

/-- The execution descriptor: `execute_descriptor_len` is the length of
`TransposePreflight.ExecCall.words` and `execute_descriptor_word` is each of its words, for the
call whose element words are the size, the alignment and the two packed type names. -/
theorem execute_descriptor_final (op : Std.U64) (n m : Std.Usize) (plan : Slice Std.U64)
    (se de : Slice Std.Usize) (size align : Std.Usize) (en on : Slice Std.U8)
    (hbound : (execCall op n m plan se de size align en on).words.length ≤ Usize.max) :
    ∃ len, execute_descriptor_len (Slice.len plan) (Slice.len se) (Slice.len de) (Slice.len en)
        (Slice.len on) = ok len ∧
      len.val = (execCall op n m plan se de size align en on).words.length ∧
      ∀ index : Std.Usize, index.val < len.val → ∃ w,
        execute_descriptor_word index op n m plan se de size align en on = ok w ∧
        w.val = (execCall op n m plan se de size align en on).words[index.val]! := by
  obtain ⟨len, hlen, hv⟩ := execute_descriptor_len_spec op n m plan se de size align en on hbound
  exact ⟨len, hlen, hv, fun index hi =>
    execute_descriptor_word_spec index op n m plan se de size align en on hbound (by omega)⟩

/-- The execution header: `execute_header` of `execute_descriptor_len`'s length is
`TransposePreflight.ExecCall.header`. -/
theorem execute_header_final (op : Std.U64) (n m : Std.Usize) (plan : Slice Std.U64)
    (se de : Slice Std.Usize) (size align : Std.Usize) (en on : Slice Std.U8)
    (hbound : (execCall op n m plan se de size align en on).words.length ≤ Usize.max) :
    ∃ len h, execute_descriptor_len (Slice.len plan) (Slice.len se) (Slice.len de)
        (Slice.len en) (Slice.len on) = ok len ∧ execute_header op n m len = ok h ∧
      ∀ i : Fin 5, (h.val[i.val]!).val = (execCall op n m plan se de size align en on).header i := by
  obtain ⟨len, hlen, hv⟩ := execute_descriptor_len_spec op n m plan se de size align en on hbound
  obtain ⟨h, hh, hval⟩ := execute_header_spec op n m len _ rfl rfl hv
  exact ⟨len, h, hlen, hh, hval⟩


end PencilSpec.Impl.Array.Transpose.ExecDescriptor
