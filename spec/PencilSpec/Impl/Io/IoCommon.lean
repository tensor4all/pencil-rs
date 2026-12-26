import Aeneas
import PencilSpec.Spec.Io.IoPersistence
import PencilSpec.Algorithm.Io.IoFormat
import PencilSpec.Impl.MpiProtocolKernel
import PencilSpec.Impl.RefinementCommon

/-!
# Shared parts of the I/O refinements
Little-endian words, byte strings and kernel results, with the `MpiProtocolKernel` constants and
the zero-start product loop that several refinements use.
-/

namespace PencilSpec.Impl.Io.IoCommon

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Spec.Io.IoPersistence PencilSpec.Algorithm.Io.IoFormat
open PencilSpec.Impl.MpiProtocolKernel PencilSpec.Impl.RefinementCommon

/-! ## Little-endian wire words -/

def leValue : List ℕ → ℕ
  | [] => 0
  | b :: bs => b + 256 * leValue bs

def wordAt (bytes : List Std.U8) (offset : ℕ) : ℕ :=
  leValue ((List.range 8).map fun i => (bytes[offset + i]!).val)

theorem fromLEBytes_toNat (l : List Byte) :
    (BitVec.fromLEBytes l).toNat = leValue (l.map BitVec.toNat) := by
  induction l with
  | nil => simp [BitVec.fromLEBytes, leValue]
  | cons b l ih =>
    have hb : b.toNat < 2 ^ 8 := b.isLt
    have hl : (BitVec.fromLEBytes l).toNat < 2 ^ (8 * l.length) := (BitVec.fromLEBytes l).isLt
    rw [BitVec.fromLEBytes, BitVec.toNat_or, BitVec.toNat_shiftLeft, BitVec.toNat_setWidth,
      BitVec.toNat_setWidth, ih] at *
    simp only [List.length_cons, List.map_cons, leValue]
    set x := leValue (List.map BitVec.toNat l)
    have hw : 2 ^ 8 ≤ 2 ^ (8 * (l.length + 1)) := Nat.pow_le_pow_right (by norm_num) (by omega)
    have hx : x < 2 ^ (8 * (l.length + 1)) :=
      lt_of_lt_of_le hl (Nat.pow_le_pow_right (by norm_num) (by omega))
    have hs : x <<< 8 < 2 ^ (8 * (l.length + 1)) := by
      rw [Nat.shiftLeft_eq, show 8 * (l.length + 1) = 8 * l.length + 8 by ring, pow_add]
      exact Nat.mul_lt_mul_of_pos_right hl (by norm_num)
    rw [Nat.mod_eq_of_lt (lt_of_lt_of_le hb hw), Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hs,
      Nat.or_comm, ← Nat.shiftLeft_add_eq_or_of_lt hb, Nat.shiftLeft_eq]
    ring

theorem from_le_bytes_val (a : Array Std.U8 8#usize) :
    (core.num.U64.from_le_bytes a).val = leValue (a.val.map (·.val)) := by
  simp only [core.num.U64.from_le_bytes, UScalar.val, BitVec.toNat_cast, fromLEBytes_toNat,
    List.map_map]
  rfl

theorem le_word_spec (bytes : Slice Std.U8) (o : Std.Usize) (h : o.val + 8 ≤ bytes.length) :
    ∃ w, le_word bytes o = ok w ∧ w.val = wordAt bytes.val o.val := by
  apply wp_spec_to_exists
  unfold le_word
  step*
  rw [from_le_bytes_val]
  have hl : o.val + 8 ≤ bytes.val.length := h
  simp only [wordAt, Array.make, last_post, i_post, i1_post, i2_post, i3_post, i4_post, i5_post,
    i6_post, i7_post, i8_post, i9_post, i10_post, i11_post, i12_post, i13_post]
  simp (disch := omega) [List.range_succ]

theorem put_word_spec (bytes : Slice Std.U8) (o : Std.Usize) (value : Std.U64)
    (h : o.val + 8 ≤ bytes.length) :
    ∃ b', put_word bytes o value = ok b' ∧ b'.length = bytes.length ∧
      ∀ j, b'.val[j]! = if o.val ≤ j ∧ j < o.val + 8
        then (core.num.U64.to_le_bytes value).val[j - o.val]! else bytes.val[j]! := by
  apply wp_spec_to_exists
  unfold put_word
  step* <;> try (subst_vars; simp only [Slice.set_length] at *; scalar_tac)
  subst_vars
  refine ⟨by simp only [Slice.set_length], fun j => ?_⟩
  have hl : o.val + 8 ≤ bytes.val.length := h
  have hw : (core.num.U64.to_le_bytes value).val.length = 8 := by simp
  simp only [Slice.set_val_eq]
  rw [getElem!_set_eq _ _ _ _ (by simp; omega), getElem!_set_eq _ _ _ _ (by simp; omega),
    getElem!_set_eq _ _ _ _ (by simp; omega), getElem!_set_eq _ _ _ _ (by simp; omega),
    getElem!_set_eq _ _ _ _ (by simp; omega), getElem!_set_eq _ _ _ _ (by simp; omega),
    getElem!_set_eq _ _ _ _ (by simp; omega), getElem!_set_eq _ _ _ _ (by omega)]
  have hword : (core.num.U64.to_le_bytes value).val = word.val := by
    rw [word_post]; simp [core.num.U64.to_le_bytes, Array.from_val]
  rw [hword]
  simp only [i1_post, i4_post, i6_post, i8_post, i10_post, i12_post, i14_post]
  split_ifs <;> first | omega | (subst_vars; simp [List.getElem!_eq_getElem?_getD])

private theorem leValue_range8 (l : List Std.U8) (hl : l.length = 8) :
    leValue ((List.range 8).map fun i => (l[i]!).val) = leValue (l.map (·.val)) := by
  rcases l with _|⟨a0,_|⟨a1,_|⟨a2,_|⟨a3,_|⟨a4,_|⟨a5,_|⟨a6,_|⟨a7,_|⟨a8,l⟩⟩⟩⟩⟩⟩⟩⟩⟩ <;>
    simp_all [List.range_succ]

private theorem to_le_bytes_leValue (value : Std.U64) :
    leValue ((core.num.U64.to_le_bytes value).val.map (·.val)) = value.val := by
  have h : (core.num.U64.to_le_bytes value).val = value.bv.toLEBytes.map (@UScalar.mk .U8) := by
    simp [core.num.U64.to_le_bytes, Array.from_val]
  rw [h, List.map_map]
  have hc : ((·.val) ∘ (@UScalar.mk .U8)) = BitVec.toNat := rfl
  rw [hc, ← fromLEBytes_toNat, BitVec.fromLEBytes_toLEBytes (by decide)]
  rw [BitVec.toNat_cast]; rfl

theorem wordAt_written (b bytes : List Std.U8) (o : ℕ) (value : Std.U64)
    (hb : ∀ j, b[j]! = if o ≤ j ∧ j < o + 8
      then (core.num.U64.to_le_bytes value).val[j - o]! else bytes[j]!) :
    wordAt b o = value.val ∧ ∀ p, p + 8 ≤ o ∨ o + 8 ≤ p → wordAt b p = wordAt bytes p := by
  refine ⟨?_, fun p hp => ?_⟩
  · have hl : (core.num.U64.to_le_bytes value).val.length = 8 := by simp
    rw [← to_le_bytes_leValue, ← leValue_range8 _ hl]
    simp only [wordAt, hb]
    simp [List.range_succ]
  · simp only [wordAt, hb]
    simp only [List.range_succ, List.range_zero, List.nil_append, List.map_cons, List.map_nil,
      List.map_append]
    simp (disch := omega) only [ite_not_taken]

@[step]
theorem le_word_step (bytes : Slice Std.U8) (o : Std.Usize) (h : o.val + 8 ≤ bytes.length) :
    le_word bytes o ⦃ w => w.val = wordAt bytes.val o.val ⦄ := by
  obtain ⟨w, hw, hv⟩ := le_word_spec bytes o h
  rw [hw]; exact (WP.spec_ok w).2 hv

@[step]
theorem put_word_step (bytes : Slice Std.U8) (o : Std.Usize) (value : Std.U64)
    (h : o.val + 8 ≤ bytes.length) :
    put_word bytes o value ⦃ b' => b'.length = bytes.length ∧
      ∀ j, b'.val[j]! = if o.val ≤ j ∧ j < o.val + 8
        then (core.num.U64.to_le_bytes value).val[j - o.val]! else bytes.val[j]! ⦄ := by
  obtain ⟨w, hw, hv⟩ := put_word_spec bytes o value h
  rw [hw]; exact (WP.spec_ok w).2 hv

scoped macro "slice_back_eq" s2:ident b:ident l:term:max : tactic =>
  `(tactic| rw [$s2:ident, $b:ident, Array.from_slice_val _ _ $l])

scoped macro "prove_magic_bytes" c:ident : tactic =>
  `(tactic| (unfold $c; simp only [Array.make_val, List.map_cons, List.map_nil]; rfl))

/-! ## Kernel values -/

def toBytes (s : Slice Std.U8) : Bytes := s.val.map fun b => UInt8.ofNat b.val

theorem toBytes_length (s : Slice Std.U8) : (toBytes s).length = s.length := by
  simp [toBytes]

theorem ofNat_eq_zero (b : Std.U8) : UInt8.ofNat b.val = 0 ↔ b = 0#u8 := by
  rw [← UInt8.toNat_inj, UScalar.eq_equiv]
  simp

theorem ofNat_inj (b c : Std.U8) : UInt8.ofNat b.val = UInt8.ofNat c.val ↔ b = c := by
  rw [← UInt8.toNat_inj, UScalar.eq_equiv]
  simp

def resultVal {α β ε : Type} (f : α → β) : core.result.Result α ε → core.result.Result β ε
  | .Ok a => .Ok (f a)
  | .Err e => .Err e

theorem max_rank_val : MAX_PROTOCOL_RANK.val = 1024 := by unfold MAX_PROTOCOL_RANK; rfl

theorem max_header_bytes_eq : MAX_HEADER_BYTES = ok 1048576#u64 := by unfold MAX_HEADER_BYTES; rfl

theorem checked_product_loop_spec (values : Slice Std.Usize) (start : Std.Usize) :
    checked_product_loop values start 0#usize ⦃ r =>
      r.map (·.val) = checkedPrefixProduct Usize.max start.val (values.val.map (·.val)) ⦄ := by
  wp_slice_loop checked_product_loop body checked_product_loop.body
    measure (fun st : Std.Usize × Std.Usize => values.length - st.2.val)
    inv (fun st => st.2.val ≤ values.length ∧
      checkedPrefixProduct Usize.max start.val (values.val.map (·.val)) =
        checkedPrefixProduct Usize.max st.1.val ((values.val.map (·.val)).drop st.2.val))
    as ⟨p, a⟩ ⟨ha, hp⟩ if hlt | hge
  · wp_idx values a as x hx
    have hdrop := hx ▸ slice_map_drop values (·.val) a.val hlt
    wp_checked_mul' hchk | next hnext hle
    · wp_ok (by rw [hp, hdrop]; simp [checkedPrefixProduct, not_le.2 hchk])
    · wp_step_i values a as a1 ha1'
      wp_ok ⟨⟨by omega, by rw [hp, hdrop]; simp [checkedPrefixProduct, hle, ha1', hnext]⟩, by omega⟩
  · wp_ok (by rw [hp, slice_map_drop_eq_nil values _ hge]; simp [checkedPrefixProduct])

end PencilSpec.Impl.Io.IoCommon
