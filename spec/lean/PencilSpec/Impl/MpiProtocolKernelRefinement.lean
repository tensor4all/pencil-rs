import Aeneas
import PencilSpec.Spec.IoPersistence
import PencilSpec.Algorithm.IoFormat
import PencilSpec.Algorithm.IoSession.NamedScan
import PencilSpec.Impl.FormatKernelRefinement
import PencilSpec.Impl.MpiProtocolKernel

/-!
# Rust-to-Algorithm-to-Spec refinement for the `pencil-io` MPI protocol kernel

Connects the Aeneas extraction of `crates/pencil-io/src/mpi_protocol_kernel.rs` to
`Spec.IoPersistence`, `Algorithm.IoFormat` and `Algorithm.IoSession.NamedScan`. Unless a
theorem takes `System.Platform.numBits = 64`, it holds for both 32-bit and 64-bit `usize`,
and every `*_spec` theorem proves the outer Aeneas `ok` (no panic, no overflow) with the exact
result. `wordAt bytes o` is the little-endian `u64` stored at byte `o`.
- Wire words: `read_u64_le_spec`, `write_u64_le_spec` (`OutOfBounds` leaves `bytes`
  unchanged) and `read_write_u64_le_roundTrip`.
- Named MPI report and container: `encode_named_report_spec`, `decode_named_report_spec`,
  `decode_encode_named_report_roundTrip`, `named_container_header_spec`,
  `valid_named_container_header_spec`, `valid_named_container_header_self`.
- MPI v1 header: the prefix readers, `v1_header_checks_refines_spec` (lengths, magic and
  version bytes, payload tail against `Spec.IoPersistence.MpiFileContract`).
- MPI subarray limits: `mpi_subarray_limits_refines_ioFormat`, the guards of
  `Algorithm.IoFormat.buildMpiLayout`.
- Named MPI records: `named_record_refines_namedScan` bundles `NamedScan.recordLayout`,
  `checkRecord` (64-bit `usize` only), the scalar bridge `named_scalar_status_bridge` to
  `FormatKernelRefinement.scalar_tables_refines_public`, and the `scanRoot_terminates`
  progress bound. `check_named_record_refines_acceptRecord` (64-bit `usize` only) and
  `parse_named_record_header_refines_validHeader` are separate theorems.
- Collection payload limits: `check_mpi_global_payload_refines_spec` and the 64-bit overflow
  witness `check_mpi_global_payload_overflow_witness`.
-/

namespace PencilSpec.Impl.MpiProtocolKernelRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Spec.IoPersistence PencilSpec.Algorithm.IoFormat PencilSpec.Algorithm.IoSession
open PencilSpec.Impl.MpiProtocolKernel

/-! ## WP and scalar helpers -/

private theorem wp_spec_to_exists {α : Type} {m : Result α} {P : α → Prop} (h : m ⦃ P ⦄) :
    ∃ v, m = ok v ∧ P v := by
  cases hm : m with
  | ret v =>
    rw [hm] at h
    exact ⟨v, rfl, (WP.spec_ok v).1 h⟩
  | vis e k =>
    rw [hm, WP.spec_vis] at h
    exact False.elim h
  | div =>
    rw [hm, WP.spec_div] at h
    exact False.elim h

private theorem eq_ok_of_spec {α : Type} {m : Result α} {x : α} (h : m ⦃ r => r = x ⦄) : m = ok x := by
  obtain ⟨v, hv, rfl⟩ := wp_spec_to_exists h
  exact hv

def leValue : List ℕ → ℕ
  | [] => 0
  | b :: bs => b + 256 * leValue bs

def wordAt (bytes : List Std.U8) (offset : ℕ) : ℕ :=
  leValue ((List.range 8).map fun i => (bytes[offset + i]!).val)

private theorem fromLEBytes_toNat (l : List Byte) :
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

private theorem from_le_bytes_val (a : Array Std.U8 8#usize) :
    (core.num.U64.from_le_bytes a).val = leValue (a.val.map (·.val)) := by
  simp only [core.num.U64.from_le_bytes, UScalar.val, BitVec.toNat_cast, fromLEBytes_toNat,
    List.map_map]
  rfl

private theorem le_word_spec (bytes : Slice Std.U8) (o : Std.Usize) (h : o.val + 8 ≤ bytes.length) :
    ∃ w, le_word bytes o = ok w ∧ w.val = wordAt bytes.val o.val := by
  apply wp_spec_to_exists
  unfold le_word
  step*
  rw [from_le_bytes_val]
  have hl : o.val + 8 ≤ bytes.val.length := h
  simp only [wordAt, Array.make, last_post, i_post, i1_post, i2_post, i3_post, i4_post, i5_post,
    i6_post, i7_post, i8_post, i9_post, i10_post, i11_post, i12_post, i13_post]
  simp (disch := omega) [List.range_succ]

private theorem getElem!_set_eq {α : Type} [Inhabited α] (l : List α) (i j : ℕ) (x : α)
    (hi : i < l.length) : (l.set i x)[j]! = if i = j then x else l[j]! := by
  simp only [List.getElem!_eq_getElem?_getD, List.getElem?_set, hi, ↓reduceIte]
  split <;> rfl

private theorem put_word_spec (bytes : Slice Std.U8) (o : Std.Usize) (value : Std.U64)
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

private theorem ite_not_taken {α : Type} {c : Prop} [Decidable c] {a b : α} (h : ¬ c) :
    (if c then a else b) = b := by simp [h]

private theorem ite_taken {α : Type} {c : Prop} [Decidable c] {a b : α} (h : c) :
    (if c then a else b) = a := by simp [h]

private theorem wordAt_written (b bytes : List Std.U8) (o : ℕ) (value : Std.U64)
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

@[local step]
private theorem le_word_step (bytes : Slice Std.U8) (o : Std.Usize) (h : o.val + 8 ≤ bytes.length) :
    le_word bytes o ⦃ w => w.val = wordAt bytes.val o.val ⦄ := by
  obtain ⟨w, hw, hv⟩ := le_word_spec bytes o h
  rw [hw]; exact (WP.spec_ok w).2 hv

@[local step]
private theorem put_word_step (bytes : Slice Std.U8) (o : Std.Usize) (value : Std.U64)
    (h : o.val + 8 ≤ bytes.length) :
    put_word bytes o value ⦃ b' => b'.length = bytes.length ∧
      ∀ j, b'.val[j]! = if o.val ≤ j ∧ j < o.val + 8
        then (core.num.U64.to_le_bytes value).val[j - o.val]! else bytes.val[j]! ⦄ := by
  obtain ⟨w, hw, hv⟩ := put_word_spec bytes o value h
  rw [hw]; exact (WP.spec_ok w).2 hv

theorem encode_named_report_spec (fields : Array Std.U64 5#usize) :
    encode_named_report fields ⦃ r => ∀ k < 5, wordAt r.val (8 * k) = (fields.val[k]!).val ⦄ := by
  unfold encode_named_report
  step*
  have l0 : s.val.length = 40 := by rw [s_post]; simp
  have l1 : s1.val.length = 40 := s1_post.trans l0
  have e2 : s2.val = s1.val := by
    rw [s2_post, to_slice_mut_back_post, Array.from_slice_val _ _ l1]
  have l3 : s3.val.length = 40 := s3_post.trans (by simp [Slice.length, e2, l1])
  have e4 : s4.val = s3.val := by
    rw [s4_post, to_slice_mut_back1_post, Array.from_slice_val _ _ l3]
  have l5 : s5.val.length = 40 := s5_post.trans (by simp [Slice.length, e4, l3])
  have e6 : s6.val = s5.val := by
    rw [s6_post, to_slice_mut_back2_post, Array.from_slice_val _ _ l5]
  have l7 : s7.val.length = 40 := s7_post.trans (by simp [Slice.length, e6, l5])
  have e8 : s8.val = s7.val := by
    rw [s8_post, to_slice_mut_back3_post, Array.from_slice_val _ _ l7]
  have l9 : s9.val.length = 40 := s9_post.trans (by simp [Slice.length, e8, l7])
  rw [to_slice_mut_back4_post, Array.from_slice_val _ _ l9]
  have w1 := wordAt_written _ _ _ _ s1_post1
  have w3 := wordAt_written _ _ _ _ s3_post1
  have w5 := wordAt_written _ _ _ _ s5_post1
  have w7 := wordAt_written _ _ _ _ s7_post1
  have w9 := wordAt_written _ _ _ _ s9_post1
  rw [e2] at w3; rw [e4] at w5; rw [e6] at w7; rw [e8] at w9
  intro k hk
  rcases k with _ | _ | _ | _ | _ | k
  · rw [w9.2 0 (by omega), w7.2 0 (by omega), w5.2 0 (by omega), w3.2 0 (by omega), w1.1]
    simp [i_post]
  · rw [w9.2 8 (by omega), w7.2 8 (by omega), w5.2 8 (by omega), w3.1]
    simp [i1_post]
  · rw [w9.2 16 (by omega), w7.2 16 (by omega), w5.1]
    simp [i2_post]
  · rw [w9.2 24 (by omega), w7.1]
    simp [i3_post]
  · rw [w9.1]
    simp [i4_post]
  · omega

private theorem word_fits_eq (bytes : Slice Std.U8) (o : Std.Usize) :
    word_fits bytes o = ok (decide (o.val + 8 ≤ bytes.length)) := by
  have hl : bytes.length = bytes.val.length := rfl
  unfold word_fits
  dsimp only
  split
  · rename_i h
    have hs := Usize.sub_spec (x := Slice.len bytes) (y := o) (by scalar_tac)
    obtain ⟨d, hd, hv⟩ := wp_spec_to_exists hs
    rw [hd]
    simp only [bind_ok, ok.injEq, decide_eq_decide]
    scalar_tac
  · rename_i h
    simp only [ok.injEq, false_eq_decide_iff]
    scalar_tac

theorem read_u64_le_spec (bytes : Slice Std.U8) (o : Std.Usize) :
    ∃ r, read_u64_le bytes o = ok r ∧
      r.map (·.val) = if o.val + 8 ≤ bytes.length then some (wordAt bytes.val o.val) else none := by
  apply wp_spec_to_exists
  unfold read_u64_le
  rw [word_fits_eq]
  by_cases h : o.val + 8 ≤ bytes.length
  · simp only [h, decide_true, ↓reduceIte]
    step*
    simp [*]
  · simp [h]

/-- `write_u64_le` writes the little-endian bytes of `value` at `offset` when the word fits
and otherwise returns `OutOfBounds` with `bytes` unchanged. -/
theorem write_u64_le_spec (bytes : Slice Std.U8) (o : Std.Usize) (value : Std.U64) :
    ∃ r b', write_u64_le bytes o value = ok (r, b') ∧
      if o.val + 8 ≤ bytes.length then
        r = .Ok () ∧ b'.length = bytes.length ∧
        ∀ j, b'.val[j]! = if o.val ≤ j ∧ j < o.val + 8
          then (core.num.U64.to_le_bytes value).val[j - o.val]! else bytes.val[j]!
      else r = .Err .OutOfBounds ∧ b' = bytes := by
  unfold write_u64_le
  rw [word_fits_eq]
  by_cases h : o.val + 8 ≤ bytes.length
  · obtain ⟨b', hb, hl, hp⟩ := put_word_spec bytes o value h
    refine ⟨.Ok (), b', by simp [h, hb], ?_⟩
    simp only [h, ↓reduceIte, true_and]; exact ⟨hl, hp⟩
  · refine ⟨.Err .OutOfBounds, bytes, by simp [h], ?_⟩
    simp [h]

theorem read_write_u64_le_roundTrip (bytes : Slice Std.U8) (o : Std.Usize) (value : Std.U64)
    (h : o.val + 8 ≤ bytes.length) :
    ∃ b', write_u64_le bytes o value = ok (.Ok (), b') ∧ read_u64_le b' o = ok (some value) ∧
      b'.length = bytes.length ∧ ∀ j, j < o.val ∨ o.val + 8 ≤ j → b'.val[j]! = bytes.val[j]! := by
  obtain ⟨r, b', hw, hs⟩ := write_u64_le_spec bytes o value
  simp only [h, ↓reduceIte] at hs
  obtain ⟨rfl, hl, hp⟩ := hs
  refine ⟨b', hw, ?_, hl, fun j hj => by rw [hp j, ite_not_taken (by omega)]⟩
  obtain ⟨x, hx, hv⟩ := read_u64_le_spec b' o
  rw [hx]
  simp only [hl, h, ↓reduceIte] at hv
  cases x with
  | none => simp at hv
  | some x =>
    simp only [Option.map_some, Option.some.injEq] at hv
    rw [(wordAt_written _ _ _ _ hp).1] at hv
    rw [UScalar.eq_of_val_eq hv]

theorem decode_named_report_spec (report : Array Std.U8 40#usize) :
    decode_named_report report ⦃ out => ∀ k < 5, (out.val[k]!).val = wordAt report.val (8 * k) ⦄ := by
  unfold decode_named_report
  step*
  intro k hk
  rcases k with _ | _ | _ | _ | _ | k
  · simp [*]
  · simp [*]
  · simp [*]
  · simp [*]
  · simp [*]
  · omega

theorem decode_encode_named_report_roundTrip (fields : Array Std.U64 5#usize) :
    (do let report ← encode_named_report fields; decode_named_report report) = ok fields := by
  obtain ⟨r, hr, hw⟩ := wp_spec_to_exists (encode_named_report_spec fields)
  obtain ⟨out, ho, hv⟩ := wp_spec_to_exists (decode_named_report_spec r)
  rw [hr, bind_ok, ho]
  congr 1
  apply Aeneas.Std.Array.ext
  have l1 : out.val.length = 5 := by simp
  have l2 : fields.val.length = 5 := by simp
  apply List.ext_getElem (by rw [l1, l2])
  intro k h1 h2
  have e := (hv k (by omega)).trans (hw k (by omega))
  simp only [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem h1,
    List.getElem?_eq_getElem h2, Option.getD_some] at e
  exact UScalar.eq_of_val_eq e

/-- `b"PENCILIO"`, `b"PIONAM04"` and `b"PIOREC04"`. -/
def v1Magic : List ℕ := [80, 69, 78, 67, 73, 76, 73, 79]
def namedMagic : List ℕ := [80, 73, 79, 78, 65, 77, 48, 52]
def recordMagic : List ℕ := [80, 73, 79, 82, 69, 67, 48, 52]

private theorem leValue_inj : ∀ (a b : List ℕ), a.length = b.length → (∀ x ∈ a, x < 256) →
    (∀ x ∈ b, x < 256) → leValue a = leValue b → a = b
  | [], [], _, _, _, _ => rfl
  | x :: a, y :: b, hl, ha, hb, h => by
    simp only [leValue] at h
    have hx := ha x (by simp)
    have hy := hb y (by simp)
    have hxy : x = y := by omega
    have hab : leValue a = leValue b := by omega
    rw [hxy, leValue_inj a b (by simpa using hl) (fun z hz => ha z (by simp [hz]))
      (fun z hz => hb z (by simp [hz])) hab]

private theorem wordAt_eq_take (bytes : List Std.U8) (o : ℕ) (h : o + 8 ≤ bytes.length) :
    wordAt bytes o = leValue (((bytes.drop o).take 8).map (·.val)) := by
  unfold wordAt
  congr 1
  apply List.ext_getElem (by simp; omega)
  intro i h1 h2
  simp at h1
  simp [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem (show o + i < bytes.length by omega)]

private theorem wordAt_eq_magic_iff (bytes : List Std.U8) (o : ℕ) (m : List ℕ) (hm : m.length = 8)
    (hm' : ∀ x ∈ m, x < 256) (h : o + 8 ≤ bytes.length) :
    wordAt bytes o = leValue m ↔ ((bytes.drop o).take 8).map (·.val) = m := by
  rw [wordAt_eq_take bytes o h]
  refine ⟨leValue_inj _ _ (by simp [hm]; omega) (fun x hx => ?_) hm', fun e => by rw [e]⟩
  simp only [List.mem_map] at hx
  obtain ⟨y, _, rfl⟩ := hx
  exact y.hBounds

private theorem magic_word_val {i : Std.U64} {a : Array Std.U8 8#usize}
    (h : i.bv = BitVec.cast (by simp) (BitVec.fromLEBytes (a.val.map U8.bv))) :
    i.val = leValue (a.val.map (·.val)) := by
  rw [← from_le_bytes_val]
  congr 1
  exact U64.bv_eq_imp_eq _ _ h

private theorem v1_magic_bytes : V1_MAGIC.val.map (·.val) = v1Magic := by
  unfold V1_MAGIC
  simp only [Array.make_val, List.map_cons, List.map_nil]
  rfl

private theorem u64_bne_iff (x y : Std.U64) : (x != y) = true ↔ x.val ≠ y.val := by
  simp only [bne_iff_ne, ne_eq]
  exact ⟨fun h e => h (UScalar.eq_of_val_eq e), fun h e => h (e ▸ rfl)⟩

private theorem v1_magic_iff (bytes : List Std.U8) (h : 8 ≤ bytes.length) :
    wordAt bytes 0 = leValue v1Magic ↔ (bytes.take 8).map (·.val) = v1Magic := by
  rw [wordAt_eq_magic_iff bytes 0 v1Magic rfl (by decide) h, List.drop_zero]

theorem check_v1_magic_and_version_spec (pfx : Array Std.U8 96#usize) :
    check_v1_magic_and_version pfx = ok
      (if (pfx.val.take 8).map (·.val) ≠ v1Magic then .Err .InvalidMagic
        else if wordAt pfx.val 8 ≠ 4 then .Err .InvalidVersion else .Ok ()) := by
  apply eq_ok_of_spec
  unfold check_v1_magic_and_version
  step*
  · rename_i hne
    have hm : i1.val = leValue v1Magic := by rw [magic_word_val i1_post, v1_magic_bytes]
    rw [u64_bne_iff, i_post, hm, s_post, Array.val_to_slice] at hne
    have h0 : ¬ (pfx.val.take 8).map (·.val) = v1Magic := by
      rw [← v1_magic_iff pfx.val (by simp)]; simpa using hne
    simp only [h0, ne_eq, not_false_eq_true, ↓reduceIte]
  all_goals
    have heq := ‹¬(i != i1) = true›
    have hm : i1.val = leValue v1Magic := by rw [magic_word_val i1_post, v1_magic_bytes]
    rw [u64_bne_iff, not_not, i_post, hm, s_post, Array.val_to_slice] at heq
    have hmag : (pfx.val.take 8).map (·.val) = v1Magic := by
      rw [← v1_magic_iff pfx.val (by simp)]; simpa using heq
    have h4 : FORMAT_VERSION.val = 4 := by simp [FORMAT_VERSION]
    simp only [hmag, ne_eq, not_true_eq_false, ↓reduceIte]
  · have hv := ‹(i2 != FORMAT_VERSION) = true›
    rw [u64_bne_iff, i2_post, h4, s1_post, Array.val_to_slice] at hv
    simp only [hv, not_false_eq_true, ↓reduceIte]
  · have hv := ‹¬(i2 != FORMAT_VERSION) = true›
    rw [u64_bne_iff, not_not, i2_post, h4, s1_post, Array.val_to_slice] at hv
    simp only [hv, not_true_eq_false, ↓reduceIte]

theorem read_v1_commit_word_spec (pfx : Array Std.U8 96#usize) :
    ∃ w, read_v1_commit_word pfx = ok w ∧ w.val = wordAt pfx.val 24 := by
  apply wp_spec_to_exists
  unfold read_v1_commit_word
  step*

theorem read_v1_prefix_fields_spec (pfx : Array Std.U8 96#usize) :
    ∃ f, read_v1_prefix_fields pfx = ok f ∧
      f.header_len.val = wordAt pfx.val 16 ∧ f.n.val = wordAt pfx.val 32 ∧
      f.type_code.val = wordAt pfx.val 40 ∧ f.width.val = wordAt pfx.val 48 ∧
      f.extra_rank.val = wordAt pfx.val 56 ∧ f.payload_offset.val = wordAt pfx.val 64 ∧
      f.payload_bytes.val = wordAt pfx.val 72 ∧ f.grid_rank.val = wordAt pfx.val 80 := by
  apply wp_spec_to_exists
  unfold read_v1_prefix_fields
  step*

theorem check_v1_reserved_spec (pfx : Array Std.U8 96#usize) :
    check_v1_reserved pfx = ok (decide (wordAt pfx.val 88 = 0)) := by
  apply eq_ok_of_spec
  unfold check_v1_reserved
  step*


private theorem u64_max_eq : U64.max = 2 ^ 64 - 1 := by simp [U64.max, U64.numBits]

/-- The v1 header length rule on natural numbers. -/
def v1ExpectedSpec (n e g : ℕ) : core.result.Result ℕ MpiProtocolKernelError :=
  if 2 ^ 64 - 1 < n + e + g + n then .Err .InvalidHeaderDimensions
  else if 2 ^ 64 - 1 < (n + e + g + n) * 8 + 96 then .Err .InvalidHeaderLength
  else .Ok ((n + e + g + n) * 8 + 96)

def resultVal {α β : Type} (f : α → β) : core.result.Result α MpiProtocolKernelError →
    core.result.Result β MpiProtocolKernelError
  | .Ok a => .Ok (f a)
  | .Err e => .Err e

theorem v1_expected_header_len_spec (n e g : Std.U64) :
    ∃ r, v1_expected_header_len n e g = ok r ∧
      resultVal (·.val) r = v1ExpectedSpec n.val e.val g.val := by
  apply wp_spec_to_exists
  unfold v1_expected_header_len
  step*
  all_goals
    subst_vars
    have h96 : V1_PREFIX_BYTES.val = 96 := by simp [V1_PREFIX_BYTES]
    simp only [u64_max_eq, h96] at *
    unfold v1ExpectedSpec
    split_ifs <;> simp_all [resultVal] <;> omega

private theorem usize_max_eq : Usize.max = 2 ^ System.Platform.numBits - 1 := by
  simp [Usize.max, Usize.numBits]

private theorem bmod_small (x : ℕ) (h : x ≤ 2147483647) : (x : ℤ).bmod 4294967296 = x := by
  rw [Int.bmod_def]
  push_cast
  have h1 : (x : ℤ) % 4294967296 = x := Int.emod_eq_of_lt (by omega) (by omega)
  rw [h1]
  split_ifs <;> omega

private theorem i32_rmax : (I32.rMax % 2 ^ System.Platform.numBits).toNat = 2147483647 := by
  simp only [I32.rMax]
  cases System.Platform.numBits_eq with
  | inl h => rw [h]; decide
  | inr h => rw [h]; decide

private theorem max_rank_val : MAX_PROTOCOL_RANK.val = 1024 := by unfold MAX_PROTOCOL_RANK; rfl

private theorem max_header_bytes_eq : MAX_HEADER_BYTES = ok 1048576#u64 := by
  unfold MAX_HEADER_BYTES
  rfl

private theorem v1_prefix_val : V1_PREFIX_BYTES.val = 96 := by unfold V1_PREFIX_BYTES; rfl

/-- The declared v1 header length rule: a length that does not fit `usize` is
`InvalidHeader`; then the prefix, maximum and file-size bounds. -/
def v1DeclaredSpec (declared fileSize : ℕ) : core.result.Result ℕ MpiProtocolKernelError :=
  if Usize.max < declared then .Err .InvalidHeader
  else if declared < 96 ∨ 1024 * 1024 < declared ∨ fileSize < declared then
    .Err .InvalidHeaderLength
  else .Ok declared

theorem v1_declared_header_len_spec (declared file_size : Std.U64) :
    ∃ r, v1_declared_header_len declared file_size = ok r ∧
      resultVal (·.val) r = v1DeclaredSpec declared.val file_size.val := by
  apply wp_spec_to_exists
  unfold v1_declared_header_len
  simp only [max_header_bytes_eq]
  step*
  all_goals
    subst_vars
    unfold v1DeclaredSpec
    split_ifs <;> simp_all [resultVal, v1_prefix_val] <;> first
      | scalar_tac
      | (apply Nat.mod_eq_of_lt
         have := Nat.one_le_two_pow (n := System.Platform.numBits)
         rw [usize_max_eq] at *
         omega)

theorem check_payload_tail_spec (payload_offset payload_bytes file_size : Std.U64) :
    check_payload_tail payload_offset payload_bytes file_size =
      ok (decide (payload_offset.val + payload_bytes.val = file_size.val)) := by
  apply eq_ok_of_spec
  unfold check_payload_tail
  step*

theorem checked_local_byte_count_spec (elements width limit : Std.Usize) :
    ∃ r, checked_local_byte_count elements width limit = ok r ∧
      resultVal (·.val) r = if elements.val * width.val ≤ limit.val
        then .Ok (elements.val * width.val) else .Err .LocalByteLimit := by
  apply wp_spec_to_exists
  unfold checked_local_byte_count
  step*
  all_goals
    subst_vars
    split_ifs <;> simp_all [resultVal]
  all_goals scalar_tac

theorem mpi_subarray_rank_spec (spatial_rank extra_rank : Std.Usize) :
    ∃ r, mpi_subarray_rank spatial_rank extra_rank = ok r ∧
      resultVal (·.val) r = if spatial_rank.val + extra_rank.val + 1 ≤ 1024
        then .Ok (spatial_rank.val + extra_rank.val + 1) else .Err .RankLimit := by
  apply wp_spec_to_exists
  unfold mpi_subarray_rank
  step*
  all_goals
    subst_vars
    split_ifs <;> simp_all [resultVal, max_rank_val]
  all_goals scalar_tac

theorem checked_mpi_c_int_spec (value : Std.Usize) :
    ∃ r, checked_mpi_c_int value = ok r ∧
      resultVal (·.val) r = if value.val ≤ 2 ^ 31 - 1
        then .Ok (value.val : ℤ) else .Err .IntOverflow := by
  apply wp_spec_to_exists
  unfold checked_mpi_c_int
  step*
  all_goals
    subst_vars
    split_ifs <;> simp_all [resultVal, i32_rmax]
  all_goals first | omega | exact bmod_small _ ‹_›

private theorem named_magic_bytes : NAMED_MAGIC.val.map (·.val) = namedMagic := by
  unfold NAMED_MAGIC
  simp only [Array.make_val, List.map_cons, List.map_nil]
  rfl

private theorem named_magic_iff (bytes : List Std.U8) (h : 8 ≤ bytes.length) :
    wordAt bytes 0 = leValue namedMagic ↔ (bytes.take 8).map (·.val) = namedMagic := by
  rw [wordAt_eq_magic_iff bytes 0 namedMagic rfl (by decide) h, List.drop_zero]

private theorem wordAt_zeros (n o : ℕ) (h : o + 8 ≤ n) : wordAt (List.replicate n 0#u8) o = 0 := by
  simp [wordAt, List.range_succ, List.getElem!_eq_getElem?_getD, leValue,
    List.getElem?_replicate, show o + 7 < n by omega, show o + 6 < n by omega,
    show o + 5 < n by omega, show o + 4 < n by omega, show o + 3 < n by omega,
    show o + 2 < n by omega, show o + 1 < n by omega, show o < n by omega]

theorem named_container_header_spec :
    ∃ h, named_container_header = ok h ∧ (h.val.take 8).map (·.val) = namedMagic ∧
      wordAt h.val 8 = 4 ∧ wordAt h.val 16 = 32 ∧ wordAt h.val 24 = 0 := by
  apply wp_spec_to_exists
  unfold named_container_header
  step*
  have l0 : s.val.length = 32 := by rw [s_post]; simp
  have l1 : s1.val.length = 32 := s1_post.trans l0
  have e2 : s2.val = s1.val := by
    rw [s2_post, to_slice_mut_back_post, Array.from_slice_val _ _ l1]
  have l3 : s3.val.length = 32 := s3_post.trans (by simp [Slice.length, e2, l1])
  have e4 : s4.val = s3.val := by
    rw [s4_post, to_slice_mut_back1_post, Array.from_slice_val _ _ l3]
  have l5 : s5.val.length = 32 := s5_post.trans (by simp [Slice.length, e4, l3])
  rw [to_slice_mut_back2_post, Array.from_slice_val _ _ l5]
  have w1 := wordAt_written _ _ _ _ s1_post1
  have w3 := wordAt_written _ _ _ _ s3_post1
  have w5 := wordAt_written _ _ _ _ s5_post1
  rw [e2] at w3; rw [e4] at w5
  have hm : i.val = leValue namedMagic := by rw [magic_word_val i_post, named_magic_bytes]
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [← named_magic_iff _ (by omega), w5.2 0 (by omega), w3.2 0 (by omega), w1.1, hm]
  · rw [w5.2 8 (by omega), w3.1]; unfold FORMAT_VERSION; rfl
  · rw [w5.1]; unfold NAMED_CONTAINER_BYTES; rfl
  · rw [w5.2 24 (by omega), w3.2 24 (by omega), w1.2 24 (by omega), s_post]
    simpa using wordAt_zeros 32 24 (by omega)

private theorem u64_eq_iff (x y : Std.U64) : x = y ↔ x.val = y.val :=
  ⟨fun h => h ▸ rfl, fun h => UScalar.eq_of_val_eq h⟩

theorem valid_named_container_header_spec (h : Array Std.U8 32#usize) :
    valid_named_container_header h = ok (decide ((h.val.take 8).map (·.val) = namedMagic ∧
      wordAt h.val 8 = 4 ∧ wordAt h.val 16 = 32 ∧ wordAt h.val 24 = 0)) := by
  apply eq_ok_of_spec
  unfold valid_named_container_header
  have hm := named_magic_iff h.val (by simp)
  have hv : FORMAT_VERSION.val = 4 := by unfold FORMAT_VERSION; rfl
  have hc : NAMED_CONTAINER_BYTES.val = 32 := by unfold NAMED_CONTAINER_BYTES; rfl
  step*
  all_goals
    have hm1 : i1.val = leValue namedMagic := by rw [magic_word_val i1_post, named_magic_bytes]
    simp_all [u64_eq_iff]

theorem valid_named_container_header_self :
    (do let h ← named_container_header; valid_named_container_header h) = ok true := by
  obtain ⟨h, hh, h1, h2, h3, h4⟩ := named_container_header_spec
  rw [hh, bind_ok, valid_named_container_header_spec]
  simp [h1, h2, h3, h4]

private theorem cast_to_usize_val (x : Std.U64) (h : x.val ≤ Usize.max) :
    (UScalar.cast .Usize x).val = x.val := by
  rw [UScalar.cast_val_eq]
  apply Nat.mod_eq_of_lt
  have := Nat.one_le_two_pow (n := System.Platform.numBits)
  rw [usize_max_eq] at h
  simp; omega
private theorem cast_to_u64_val (x : Std.Usize) : (UScalar.cast .U64 x).val = x.val := by
  rw [UScalar.cast_val_eq]
  apply Nat.mod_eq_of_lt
  have h1 : x.val < 2 ^ System.Platform.numBits := x.hBounds
  cases System.Platform.numBits_eq with
  | inl h => rw [h] at h1; simp; omega
  | inr h => rw [h] at h1; simp; omega
private theorem i64_max_val : (IScalar.hcast .U64 core.num.I64.MAX).val = 2 ^ 63 - 1 := by
  simp [core.num.I64.MAX, I64.rMax]

private theorem usize_le_max (x : Std.Usize) : x.val ≤ Usize.max := by
  have h : x.val < 2 ^ System.Platform.numBits := x.hBounds
  rw [usize_max_eq]
  omega

private theorem usize_max_le : Usize.max ≤ 2 ^ 64 - 1 := by
  rw [usize_max_eq]
  cases System.Platform.numBits_eq with
  | inl h => rw [h]; norm_num
  | inr h => rw [h]

private theorem usize_max_ge : 2 ^ 32 - 1 ≤ Usize.max := by
  rw [usize_max_eq]
  cases System.Platform.numBits_eq with
  | inl h => rw [h]
  | inr h => rw [h]; norm_num

private theorem record_magic_bytes : RECORD_MAGIC.val.map (·.val) = recordMagic := by
  unfold RECORD_MAGIC
  simp only [Array.make_val, List.map_cons, List.map_nil]
  rfl

private theorem record_magic_iff (bytes : List Std.U8) (h : 8 ≤ bytes.length) :
    wordAt bytes 0 = leValue recordMagic ↔ (bytes.take 8).map (·.val) = recordMagic := by
  rw [wordAt_eq_magic_iff bytes 0 recordMagic rfl (by decide) h, List.drop_zero]

/-- A named MPI record header on natural numbers: magic, version and reserved words, the
name and metadata bounds, an end offset within the file and `i64`, and the exact total.
The result is `(name, metadata, payload, end, body)`. -/
def parseHeaderSpec (rh : List Std.U8) (cursor fileSize : ℕ) : Option (ℕ × ℕ × ℕ × ℕ × ℕ) :=
  let nl := wordAt rh 16
  let ml := wordAt rh 24
  let pl := wordAt rh 32
  let total := wordAt rh 40
  if (rh.take 8).map (·.val) = recordMagic ∧ wordAt rh 8 = 4 ∧ wordAt rh 64 = 0 ∧ 0 < nl ∧
      nl ≤ 1024 ∧ ml ≤ 1024 * 1024 ∧ cursor + total ≤ fileSize ∧ cursor + total < 2 ^ 63 ∧
      total = 72 + nl + ml + pl + 8
  then some (nl, ml, pl, cursor + total, nl + ml) else none

def headerTuple (h : NamedRecordHeader) : ℕ × ℕ × ℕ × ℕ × ℕ :=
  (h.name_len.val, h.metadata_len.val, h.payload_len.val, h.end_offset.val, h.body_len.val)

theorem parse_named_record_header_spec (rh : Array Std.U8 72#usize) (cursor file_size : Std.Usize) :
    ∃ r, parse_named_record_header rh cursor file_size = ok r ∧
      r.map headerTuple = parseHeaderSpec rh.val cursor.val file_size.val := by
  apply wp_spec_to_exists
  unfold parse_named_record_header
  simp only [max_header_bytes_eq, show lift (Array.to_slice rh) = ok rh.to_slice from rfl,
    show lift (core.num.U64.from_le_bytes RECORD_MAGIC) = ok (core.num.U64.from_le_bytes RECORD_MAGIC)
      from rfl, bind_ok]
  have hm := record_magic_iff rh.val (by simp)
  have hv : FORMAT_VERSION.val = 4 := by unfold FORMAT_VERSION; rfl
  have hn : MAX_NAME.val = 1024 := by unfold MAX_NAME; rfl
  have hr : NAMED_RECORD_HEADER_BYTES.val = 72 := by unfold NAMED_RECORD_HEADER_BYTES; rfl
  have hm1 : (core.num.U64.from_le_bytes RECORD_MAGIC).val = leValue recordMagic := by
    rw [from_le_bytes_val, record_magic_bytes]
  have hb1 : file_size.val ≤ Usize.max := usize_le_max file_size
  have hM : 2 ^ 32 - 1 ≤ Usize.max := usize_max_ge
  have hM' : Usize.max ≤ 2 ^ 64 - 1 := usize_max_le
  step*
  all_goals
    simp_all only [u64_bne_iff, not_not, ne_eq, UScalar.lt_equiv,
      cast_to_u64_val, i64_max_val, Array.val_to_slice, u64_max_eq]
  all_goals
    unfold parseHeaderSpec
    dsimp only
    split_ifs <;> simp_all [headerTuple, -UScalar.cast_val_eq] <;>
      (try simp (disch := omega) only [cast_to_usize_val]) <;> omega


/-- With the stored header words as the candidate's fields, `parse_named_record_header`
accepts exactly `NamedScan.validHeader` and returns its lengths and end offset. -/
theorem parse_named_record_header_refines_validHeader (rh : Array Std.U8 72#usize)
    (cursor file_size : Std.Usize) (a : PencilSpec.Algorithm.IoSession.NamedScan.Candidate)
    (hmv : a.magicVersionOk =
      decide ((rh.val.take 8).map (·.val) = recordMagic ∧ wordAt rh.val 8 = 4))
    (hres : a.reserved = wordAt rh.val 64) (hname : a.fields.name.length = wordAt rh.val 16)
    (hml : a.metadataLen = wordAt rh.val 24) (hpl : a.payload = wordAt rh.val 32)
    (htot : a.total = wordAt rh.val 40) :
    ∃ r, parse_named_record_header rh cursor file_size = ok r ∧
      (r.isSome ↔ PencilSpec.Algorithm.IoSession.NamedScan.validHeader file_size.val cursor.val a) ∧
      ∀ h, r = some h → headerTuple h =
        (a.fields.name.length, a.metadataLen, a.payload, cursor.val + a.total,
          a.fields.name.length + a.metadataLen) := by
  obtain ⟨r, hr, hv⟩ := parse_named_record_header_spec rh cursor file_size
  refine ⟨r, hr, ?_, fun h hh => ?_⟩
  · have : r.isSome = (parseHeaderSpec rh.val cursor.val file_size.val).isSome := by
      rw [← hv, Option.isSome_map]
    rw [this, parseHeaderSpec]
    simp only [PencilSpec.Algorithm.IoSession.NamedScan.validHeader, hmv, hres, hname, hml, hpl,
      htot, PencilSpec.Spec.IoSession.PublicNamedKeyMax, decide_eq_true_eq, and_assoc]
    split_ifs with hc
    · simp only [Option.isSome_some, true_iff]
      exact hc
    · simp only [Option.isSome_none, Bool.false_eq_true, false_iff]
      exact hc
  · rw [hh, Option.map_some] at hv
    unfold parseHeaderSpec at hv
    dsimp only at hv
    split_ifs at hv
    simp only [Option.some.injEq] at hv
    rw [hv, hname, hml, hpl, htot]

/-! ## Collection payload limits -/

private lemma lift_wp {α : Type} (x : α) : lift x ⦃ y => x = y ⦄ := by
  simp [lift, WP.spec_ok]

private lemma u64_val_le (x : Std.U64) : x.val ≤ 2 ^ 64 - 1 := by
  have h : x.val < 2 ^ 64 := by simpa using x.hBounds
  omega

private lemma usize_lt_two_pow_64 (x : Std.Usize) : x.val < 2 ^ 64 := by
  have h1 : x.val < 2 ^ System.Platform.numBits := x.hBounds
  cases System.Platform.numBits_eq with
  | inl h32 => rw [h32] at h1; omega
  | inr h64 => rw [h64] at h1; omega

/-- The `collections.rs` global payload rule on natural numbers. -/
def globalPayloadSpec (kind : GlobalPayloadKind) (global extra : List ℕ) (width wordMax : ℕ) :
    core.result.Result Unit MpiProtocolKernelError :=
  let cap := match kind with | .Named => wordMax | .Write | .Read => 2 ^ 64 - 1
  match checkedPrefix cap 1 (global ++ extra) with
  | none => .Err .GlobalElementLimit
  | some elements =>
    if 2 ^ 64 - 1 < elements * width then .Err .GlobalPayloadLimit
    else match kind with
      | .Read => .Ok ()
      | .Write | .Named =>
        if elements ≤ wordMax ∧ elements * width ≤ wordMax then .Ok () else .Err .GlobalPayloadLimit

private theorem checkedPrefix_append (cap a : ℕ) (xs ys : List ℕ) :
    checkedPrefix cap a (xs ++ ys) = (checkedPrefix cap a xs).bind (fun b => checkedPrefix cap b ys) := by
  induction xs generalizing a with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.cons_append, checkedPrefix]
    split
    · exact ih _
    · rfl

private theorem checked_prefix_u64_spec (start : Std.U64) (values : Slice Std.Usize) (cap : Std.U64) :
    checked_prefix_u64 start values cap ⦃ r =>
      r.map (·.val) = checkedPrefix cap.val start.val (values.val.map (·.val)) ⦄ := by
  unfold checked_prefix_u64 checked_prefix_u64_loop
  apply loop.spec_decr_nat (measure := fun st : Std.U64 × Std.Usize => values.length - st.2.val)
    (inv := fun st => st.2.val ≤ values.length ∧
      checkedPrefix cap.val start.val (values.val.map (·.val)) =
        checkedPrefix cap.val st.1.val ((values.val.map (·.val)).drop st.2.val))
  · rintro ⟨p, a⟩ ⟨ha, hp⟩
    dsimp only at ha hp ⊢
    unfold checked_prefix_u64_loop.body
    by_cases hlt : a.val < values.length
    · have hlt' : a < Slice.len values := by simpa using hlt
      simp only [hlt', ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec values a hlt)
      intro x hx
      apply WP.spec_bind (lift_wp _)
      intro y hy
      apply WP.spec_bind (lift_wp _)
      intro o ho
      have hyv : y.val = x.val := by rw [← hy, cast_to_u64_val]
      have hchk := U64.checked_mul_bv_spec p y
      rw [ho, hyv, u64_max_eq] at hchk
      have hlen : a.val < (values.val.map (·.val)).length := by simpa using hlt
      have hdrop : (values.val.map (·.val)).drop a.val =
          x.val :: (values.val.map (·.val)).drop (a.val + 1) := by
        rw [List.drop_eq_getElem_cons hlen, List.getElem_map, hx]
      have hcap := u64_val_le cap
      cases o with
      | none =>
        simp only [WP.spec_ok]
        rw [hp, hdrop]
        simp only [checkedPrefix, Option.map_none]
        rw [ite_eq_right (fun h => by omega)]
      | some next =>
        obtain ⟨_, hnext, _⟩ := hchk
        by_cases hgt : cap.val < next.val
        · have hgt' : next > cap := hgt
          simp only [hgt', ↓reduceIte, WP.spec_ok, Option.map_none]
          rw [hp, hdrop]
          simp only [checkedPrefix]
          rw [ite_eq_right (fun h => by omega)]
        · have hgt' : ¬ next > cap := hgt
          simp only [hgt', ↓reduceIte]
          apply WP.spec_bind (Usize.add_spec (x := a) (y := 1#usize)
            (by have h1 := Slice.length_ineq values; have h2 : a.val < values.val.length := hlt
                simp; omega))
          intro a1 ha1
          simp only [WP.spec_ok]
          have ha1' : a1.val = a.val + 1 := by simpa using ha1
          refine ⟨⟨by omega, ?_⟩, by omega⟩
          rw [hp, hdrop]
          simp only [checkedPrefix, ← hnext, show next.val ≤ cap.val by omega, ↓reduceIte]
          rw [ha1']
    · have hge : ¬ a < Slice.len values := by simpa using hlt
      simp only [hge, ↓reduceIte, WP.spec_ok]
      have hall : (values.val.map (·.val)).drop a.val = [] :=
        List.drop_of_length_le (by simp at *; omega)
      rw [hp, hall]
      simp [checkedPrefix]
  · exact ⟨by simp, by simp⟩

private lemma prefix_pair {β : Type} (global extra : Slice Std.Usize) (cap : Std.U64) (e : β)
    (k : Std.U64 → Result β) (K : ℕ → β) (hk : ∀ z : Std.U64, k z = ok (K z.val)) :
    (do
      let o ← checked_prefix_u64 1#u64 global cap
      match o with
      | none => ok e
      | some elements => do
        let o1 ← checked_prefix_u64 elements extra cap
        match o1 with
        | none => ok e
        | some elements1 => k elements1) =
    ok (match checkedPrefix cap.val 1 (global.val.map (·.val) ++ extra.val.map (·.val)) with
      | none => e
      | some n => K n) := by
  obtain ⟨r1, hr1, hv1⟩ := wp_spec_to_exists (checked_prefix_u64_spec 1#u64 global cap)
  rw [hr1, bind_ok, checkedPrefix_append]
  rw [show (1#u64).val = 1 from rfl] at hv1
  cases r1 with
  | none => rw [← hv1]; rfl
  | some z =>
    rw [← hv1]
    obtain ⟨r2, hr2, hv2⟩ := wp_spec_to_exists (checked_prefix_u64_spec z extra cap)
    simp only [Option.map_some, Option.bind_some, hr2, bind_ok]
    cases r2 with
    | none => rw [← hv2]; rfl
    | some w => rw [← hv2]; exact hk w

theorem check_mpi_global_payload_refines_spec (kind : GlobalPayloadKind)
    (global combined_extra : Slice Std.Usize) (width : Std.Usize) (word_max : Std.U64) :
    check_mpi_global_payload kind global combined_extra width word_max =
      ok (globalPayloadSpec kind (global.val.map (·.val)) (combined_extra.val.map (·.val))
        width.val word_max.val) := by
  cases kind <;> unfold check_mpi_global_payload globalPayloadSpec <;> simp only [bind_ok]
  all_goals
    refine' (prefix_pair global combined_extra _ _ _ _ (fun z => _)).trans _
    rotate_right
    · rfl
    have hchk := U64.checked_mul_bv_spec z (UScalar.cast .U64 width)
    rw [cast_to_u64_val, u64_max_eq] at hchk
    simp only [lift, bind_ok]
    cases h : z.checked_mul (UScalar.cast .U64 width) with
    | none =>
      rw [h] at hchk
      simp only [hchk, ↓reduceIte]
    | some bytes =>
      rw [h] at hchk
      obtain ⟨hle, hb, _⟩ := hchk
      generalize z.val * width.val = m at hle hb ⊢
      dsimp only
      split_ifs <;> first | rfl | scalar_tac

/-- On a 64-bit `usize`, `[2^32, 2^32, 0]` overflows `u64` before its zero, so every kind
rejects it, while the zero-first count of `FormatKernel.element_count_u64_two` is `0`. -/
theorem check_mpi_global_payload_overflow_witness (kind : GlobalPayloadKind)
    (global combined_extra : Slice Std.Usize) (width : Std.Usize) (word_max : Std.U64)
    (hg : global.val.map (·.val) = [2 ^ 32, 2 ^ 32, 0]) :
    check_mpi_global_payload kind global combined_extra width word_max =
        ok (.Err .GlobalElementLimit) ∧
    elementCountImpl (2 ^ 64 - 1) [2 ^ 32, 2 ^ 32, 0] = some 0 ∧
    ∀ first second : Slice Std.U64, first.val.map (·.val) = [2 ^ 32, 2 ^ 32] →
      second.val.map (·.val) = [0] →
      ∃ z : Std.U64, PencilSpec.Impl.FormatKernel.element_count_u64_two first second = ok (some z) ∧ z.val = 0 := by
  refine ⟨?_, overflowing_prefix.1, fun first second hf hs =>
    (FormatKernelRefinement.hdf5_global_overflow_witness first second hf hs).1⟩
  have hnone : ∀ cap : ℕ, cap ≤ 2 ^ 64 - 1 →
      checkedPrefix cap 1 ([2 ^ 32, 2 ^ 32, 0] ++ combined_extra.val.map (·.val)) = none := by
    intro cap hcap
    rw [checkedPrefix_append]
    simp only [checkedPrefix]
    split_ifs <;> first | rfl | omega
  have hw := u64_val_le word_max
  rw [check_mpi_global_payload_refines_spec, hg]
  cases kind <;> unfold globalPayloadSpec <;> dsimp only <;> rw [hnone _ (by omega)]

/-- The witness hypothesis is satisfiable on a 64-bit `usize`. -/
theorem overflow_witness_inhabited (h64 : System.Platform.numBits = 64) :
    ∃ global : Slice Std.Usize, global.val.map (·.val) = [2 ^ 32, 2 ^ 32, 0] := by
  have ha : 2 ^ 32 < 2 ^ UScalarTy.Usize.numBits := by simp [h64]
  have hz : 0 < 2 ^ UScalarTy.Usize.numBits := by simp
  let a : Std.Usize := UScalar.ofNatCore (2 ^ 32) ha
  let z : Std.Usize := UScalar.ofNatCore 0 hz
  refine ⟨Slice.from [a, a, z] ?_, ?_⟩
  · simp [Usize.max, Usize.numBits, h64]
  · simp [a, z, UScalar.ofNatCore_val_eq]

/-! ## Named MPI record acceptance -/

instance : DecidableEq NamedRecordScalar
  | .Supported, .Supported => isTrue rfl
  | .Retired, .Retired => isTrue rfl
  | .Supported, .Retired => isFalse (fun h => NamedRecordScalar.noConfusion h)
  | .Retired, .Supported => isFalse (fun h => NamedRecordScalar.noConfusion h)

theorem named_record_layout_spec (spatial extra_rank metadata_len : Std.Usize) :
    ∃ r, named_record_layout spatial extra_rank metadata_len = ok r ∧
      r.map (·.val) = if NamedScan.recordLayout spatial.val extra_rank.val metadata_len.val
        then some (spatial.val + extra_rank.val) else none := by
  apply wp_spec_to_exists
  unfold named_record_layout
  rw [MAX_PROTOCOL_RANK]
  step* <;> first | scalar_tac | (simp_all [NamedScan.recordLayout]; done) | (simp_all [NamedScan.recordLayout]; omega)

private theorem checked_product_loop_spec (values : Slice Std.Usize) (start : Std.Usize) :
    checked_product_loop values start 0#usize ⦃ r =>
      r.map (·.val) = checkedPrefix Usize.max start.val (values.val.map (·.val)) ⦄ := by
  unfold checked_product_loop
  apply loop.spec_decr_nat (measure := fun st : Std.Usize × Std.Usize => values.length - st.2.val)
    (inv := fun st => st.2.val ≤ values.length ∧
      checkedPrefix Usize.max start.val (values.val.map (·.val)) =
        checkedPrefix Usize.max st.1.val ((values.val.map (·.val)).drop st.2.val))
  · rintro ⟨p, a⟩ ⟨ha, hp⟩
    dsimp only at ha hp ⊢
    unfold checked_product_loop.body
    by_cases hlt : a.val < values.length
    · have hlt' : a < Slice.len values := by simpa using hlt
      simp only [hlt', ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec values a hlt)
      intro x hx
      apply WP.spec_bind (lift_wp _)
      intro o ho
      have hchk := Usize.checked_mul_bv_spec p x
      rw [ho] at hchk
      have hlen : a.val < (values.val.map (·.val)).length := by simpa using hlt
      have hdrop : (values.val.map (·.val)).drop a.val =
          x.val :: (values.val.map (·.val)).drop (a.val + 1) := by
        rw [List.drop_eq_getElem_cons hlen, List.getElem_map, hx]
      cases o with
      | none =>
        simp only [WP.spec_ok]
        rw [hp, hdrop]
        simp only [checkedPrefix, Option.map_none]
        rw [ite_eq_right (fun h => by omega)]
      | some next =>
        obtain ⟨hle, hnext, _⟩ := hchk
        apply WP.spec_bind (Usize.add_spec (x := a) (y := 1#usize)
          (by have h1 := Slice.length_ineq values; have h2 : a.val < values.val.length := hlt
              simp; omega))
        intro a1 ha1
        simp only [WP.spec_ok]
        have ha1' : a1.val = a.val + 1 := by simpa using ha1
        refine ⟨⟨by omega, ?_⟩, by omega⟩
        rw [hp, hdrop]
        simp only [checkedPrefix, ← hnext, show next.val ≤ Usize.max by omega, ↓reduceIte]
        rw [ha1']
    · have hge : ¬ a < Slice.len values := by simpa using hlt
      simp only [hge, ↓reduceIte, WP.spec_ok]
      have hall : (values.val.map (·.val)).drop a.val = [] :=
        List.drop_of_length_le (by simp at *; omega)
      rw [hp, hall]
      simp [checkedPrefix]
  · exact ⟨by simp, by simp⟩

/-- `check_named_record` on natural numbers, for either `usize` width. -/
def namedRecordSpec (width metadataLen : ℕ) (declared : Option ℕ) (global extra : List ℕ)
    (nameValid : Bool) (scalar : Option NamedRecordScalar) : Option (ℕ × NamedRecordScalar) :=
  if NamedScan.recordLayout global.length extra.length metadataLen = true ∧ nameValid = true then
    match checkedPrefix Usize.max 1 (global ++ extra), scalar with
    | some elements, some s =>
      if elements * width ≤ Usize.max ∧ (declared = none ∨ declared = some (elements * width))
      then some (elements * width, s) else none
    | _, _ => none
  else none

theorem check_named_record_spec (width metadata_len : Std.Usize)
    (declared_payload : Option Std.Usize) (global extra : Slice Std.Usize) (name_valid : Bool)
    (scalar_status : Option NamedRecordScalar) :
    ∃ r, check_named_record width metadata_len declared_payload global extra name_valid
        scalar_status = ok r ∧
      r.map (fun c => (c.payload_bytes.val, c.scalar)) =
        namedRecordSpec width.val metadata_len.val (declared_payload.map (·.val))
          (global.val.map (·.val)) (extra.val.map (·.val)) name_valid scalar_status := by
  obtain ⟨r0, hr0, hv0⟩ := named_record_layout_spec (Slice.len global) (Slice.len extra) metadata_len
  have hg : (Slice.len global).val = global.val.length := by simp
  have he : (Slice.len extra).val = extra.val.length := by simp
  rw [hg, he] at hv0
  unfold check_named_record namedRecordSpec
  simp only [List.length_map]
  rw [hr0, bind_ok, checkedPrefix_append]
  cases r0 with
  | none =>
    have hl : ¬ NamedScan.recordLayout global.val.length extra.val.length
        metadata_len.val = true := by
      intro h; simp [h] at hv0
    exact ⟨none, rfl, by simp [hl]⟩
  | some n =>
    have hl : NamedScan.recordLayout global.val.length extra.val.length
        metadata_len.val = true := by
      by_contra h; simp [h] at hv0
    simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte, hl,
      true_and]
    cases name_valid with
    | false => exact ⟨none, rfl, by simp⟩
    | true =>
    obtain ⟨o1, h1, hv1⟩ := wp_spec_to_exists (checked_product_loop_spec global 1#usize)
    simp only [checked_product, h1, bind_ok, ↓reduceIte]
    rw [show (1#usize).val = 1 from rfl] at hv1
    cases o1 with
    | none => exact ⟨none, rfl, by rw [← hv1]; rfl⟩
    | some z =>
    rw [← hv1, Option.map_some, Option.bind_some]
    obtain ⟨o2, h2, hv2⟩ := wp_spec_to_exists (checked_product_loop_spec extra z)
    simp only [h2, bind_ok]
    cases o2 with
    | none => exact ⟨none, rfl, by rw [← hv2]; rfl⟩
    | some w =>
    rw [← hv2, Option.map_some]
    cases scalar_status with
    | none => exact ⟨none, rfl, rfl⟩
    | some sc =>
    have hchk := Usize.checked_mul_bv_spec w width
    simp only [lift, bind_ok]
    cases h : w.checked_mul width with
    | none =>
      rw [h] at hchk
      exact ⟨none, rfl, by simp only [Option.map_none]; rw [ite_eq_right (fun h => by omega)]⟩
    | some bytes =>
      rw [h] at hchk
      obtain ⟨hle, hb, _⟩ := hchk
      cases declared_payload with
      | none => exact ⟨some ⟨bytes, sc⟩, by simp, by simp [hb, hle]⟩
      | some d =>
        by_cases hd : d = bytes
        · subst hd
          exact ⟨some ⟨d, sc⟩, by simp, by simp [hb, hle]⟩
        · have hdv : d.val ≠ w.val * width.val := by rw [← hb]; exact fun e => hd (by scalar_tac)
          exact ⟨none, by simp [hd], by simp [hdv]⟩

/-- The `Spec.IoPersistence` scalar status a kernel scalar status stands for. -/
def statusOf : Option NamedRecordScalar → ScalarStatus
  | some .Supported => .supported
  | some .Retired => .retired
  | none => .unknown

def fieldsOf («name» : Bytes) (typ : Std.U64) (width : Std.Usize) (global extra : Slice Std.Usize) :
    NamedScan.Fields :=
  ⟨«name», typ.val, width.val, global.val.map (·.val), extra.val.map (·.val)⟩

private theorem checkRecord_unfold (f : NamedScan.Fields) (m : ℕ) (p : Option ℕ) :
    NamedScan.checkRecord f m p = (do
      guard (NamedScan.recordLayout f.global.length f.extra.length m)
      let pair ← (do
        guard (NamedScan.validName f.name)
        guard (f.typ ≤ NamedScan.wordMax ∧ f.width ≤ NamedScan.wordMax)
        guard ((f.global ++ f.extra).all (· ≤ NamedScan.wordMax))
        let elements ← checkedPrefix NamedScan.wordMax 1 (f.global ++ f.extra)
        let status := scalarStatusImpl .namedMpi f.typ f.width
        guard (status ≠ .unknown)
        let bytes := elements * f.width
        guard (bytes ≤ NamedScan.wordMax)
        return (bytes, status == .supported) : Option (ℕ × Bool))
      guard (p = none ∨ p = some pair.1)
      return pair) := rfl

private lemma usize_le_wordMax (h64 : System.Platform.numBits = 64) (x : Std.Usize) :
    x.val ≤ NamedScan.wordMax := by
  have h1 : x.val < 2 ^ System.Platform.numBits := x.hBounds
  rw [h64] at h1
  unfold NamedScan.wordMax
  omega

private lemma usize_max_eq_wordMax (h64 : System.Platform.numBits = 64) : Usize.max = NamedScan.wordMax := by
  simp [Usize.max, Usize.numBits, h64, NamedScan.wordMax]

/-- On a 64-bit `usize`, with the name check and scalar status supplied by the caller as
`NamedScan` defines them, `check_named_record` is `NamedScan.checkRecord`; `none` as the
declared payload is the `decode_catalog` case. -/
theorem check_named_record_refines_checkRecord (h64 : System.Platform.numBits = 64)
    («name» : Bytes) (typ : Std.U64) (width metadata_len : Std.Usize)
    (declared : Option Std.Usize) (global extra : Slice Std.Usize)
    (scalar_status : Option NamedRecordScalar)
    (hstatus : statusOf scalar_status = scalarStatusImpl .namedMpi typ.val width.val) :
    ∃ r, check_named_record width metadata_len declared global extra
        (NamedScan.validName «name») scalar_status = ok r ∧
      r.map (fun c => (c.payload_bytes.val, c.scalar == .Supported)) =
        NamedScan.checkRecord (fieldsOf «name» typ width global extra) metadata_len.val
          (declared.map (·.val)) := by
  obtain ⟨r, hr, hv⟩ := check_named_record_spec width metadata_len declared global extra
    (NamedScan.validName «name») scalar_status
  refine ⟨r, hr, ?_⟩
  have hmap : r.map (fun c => (c.payload_bytes.val, c.scalar == .Supported)) =
      (r.map (fun c => (c.payload_bytes.val, c.scalar))).map (fun q => (q.1, q.2 == .Supported)) := by
    rw [Option.map_map]; rfl
  have htyp : typ.val ≤ NamedScan.wordMax := by
    have := typ.hBounds; unfold NamedScan.wordMax; simp at this; omega
  have hall : ((global.val.map (·.val)) ++ extra.val.map (·.val)).all
      (· ≤ NamedScan.wordMax) = true := by
    simp only [List.all_eq_true, List.mem_append, List.mem_map, decide_eq_true_eq]
    rintro _ (⟨x, _, rfl⟩ | ⟨x, _, rfl⟩) <;> exact usize_le_wordMax h64 x
  rw [hmap, hv, checkRecord_unfold]
  unfold namedRecordSpec fieldsOf
  rw [usize_max_eq_wordMax h64, ← hstatus]
  dsimp only
  have hw := usize_le_wordMax h64 width
  clear hv hmap hr hstatus
  generalize checkedPrefix NamedScan.wordMax 1 _ = cp
  cases cp <;> rcases scalar_status with _ | _ | _ <;> cases declared <;>
    cases NamedScan.validName «name» <;>
    by_cases hl : NamedScan.recordLayout (List.map (fun x => x.val) global.val).length
      (List.map (fun x => x.val) extra.val).length metadata_len.val = true <;>
    simp_all [statusOf, guard] <;> split_ifs <;> simp_all

theorem check_named_record_refines_acceptRecord (h64 : System.Platform.numBits = 64)
    («name» : Bytes) (typ : Std.U64) (width metadata_len : Std.Usize) (global extra : Slice Std.Usize)
    (scalar_status : Option NamedRecordScalar)
    (hstatus : statusOf scalar_status = scalarStatusImpl .namedMpi typ.val width.val)
    (hmeta : metadata_len.val = (fieldsOf «name» typ width global extra).meta) :
    ∃ r, check_named_record width metadata_len none global extra (NamedScan.validName «name»)
        scalar_status = ok r ∧
      r.bind (fun c => if c.scalar = .Supported then some c.payload_bytes.val else none) =
        NamedScan.acceptRecord (fieldsOf «name» typ width global extra) := by
  obtain ⟨r, hr, hv⟩ := check_named_record_refines_checkRecord h64 «name» typ width metadata_len
    none global extra scalar_status hstatus
  refine ⟨r, hr, ?_⟩
  rw [hmeta, Option.map_none] at hv
  unfold NamedScan.acceptRecord
  rw [← hv]
  rcases r with _ | ⟨b, _ | _⟩ <;> simp [guard]

/-- The status `named_mpi.rs::check_record` derives from the Phase 2 scalar tables. -/
def rustScalarStatus (w r : Option Std.Usize) (width : Std.Usize) : Option NamedRecordScalar :=
  if w = some width then some .Supported else if r = some width then some .Retired else none

/-- Bridge to `FormatKernelRefinement.scalar_tables_refines_public`: the status computed from
the extracted supported and retired tables is `scalarStatusImpl .namedMpi`, so it meets the
`hstatus` hypothesis above. -/
theorem named_scalar_status_bridge (code : Std.U64) (width : Std.Usize) :
    ∃ w r, PencilSpec.Impl.ScalarCodeKernel.scalar_width code = ok w ∧
      PencilSpec.Impl.FormatKernel.retired_scalar_width code = ok r ∧
      statusOf (rustScalarStatus w r width) = scalarStatusImpl .namedMpi code.val width.val := by
  obtain ⟨w, r, hw, hr, -, -, -, hall⟩ := FormatKernelRefinement.scalar_tables_refines_public.1 code
  refine ⟨w, r, hw, hr, ?_⟩
  rw [scalarStatus_refines_spec, ← hall .namedMpi width.val]
  unfold rustScalarStatus
  rcases w with _ | a <;> rcases r with _ | b <;> simp only [Option.some.injEq, UScalar.eq_equiv] <;> grind [statusOf]

/-- A parsed header with a valid record layout advances the cursor by at least
`72 + 1 + 24 + 8` bytes and stays within the file and `i64`; this grounds
`NamedScan.scanRoot_terminates` on the extracted header parser. -/
theorem parse_named_record_header_progress (rh : Array Std.U8 72#usize)
    (cursor file_size : Std.Usize) (h : NamedRecordHeader) (nr er rank : Std.Usize)
    (hp : parse_named_record_header rh cursor file_size = ok (some h))
    (hl : named_record_layout nr er h.metadata_len = ok (some rank)) :
    cursor.val + 105 ≤ h.end_offset.val ∧ h.end_offset.val ≤ file_size.val ∧
      h.end_offset.val < 2 ^ 63 := by
  obtain ⟨r, hr, hv⟩ := parse_named_record_header_spec rh cursor file_size
  rw [hp, ok.injEq] at hr
  subst hr
  obtain ⟨q, hq, hqv⟩ := named_record_layout_spec nr er h.metadata_len
  rw [hl, ok.injEq] at hq
  subst hq
  simp only [Option.map_some] at hqv
  split_ifs at hqv with hlay
  simp only [PencilSpec.Algorithm.IoSession.NamedScan.recordLayout, decide_eq_true_eq] at hlay
  simp only [Option.map_some] at hv
  unfold parseHeaderSpec at hv
  dsimp only at hv
  split_ifs at hv with hc
  simp only [headerTuple, Option.some.injEq, Prod.mk.injEq] at hv
  omega


/-- The file defect a payload tail check reports. -/
def tailDefect (payloadOffset payloadBytes fileSize : ℕ) : Option FileDefect :=
  if payloadOffset + payloadBytes < fileSize then some .trailingBytes
  else if fileSize < payloadOffset + payloadBytes then some .truncatedPayload else none

/-- The MPI v1 header checks: the exact expected and declared lengths, with
`InvalidHeader` taking priority over `InvalidHeaderLength` only where the declared length
does not fit a 32-bit `usize`; the magic and version check on the prefix bytes; and the
payload tail, which compares `payload_offset + payload_bytes` with the file size without
`u64` wraparound and reports a `Spec.IoPersistence` tail defect, an invalid file once
committed. -/
theorem v1_header_checks_refines_spec :
    (∀ n e g : Std.U64, ∃ r, v1_expected_header_len n e g = ok r ∧
      resultVal (·.val) r = v1ExpectedSpec n.val e.val g.val) ∧
    (∀ declared file_size : Std.U64, ∃ r, v1_declared_header_len declared file_size = ok r ∧
      resultVal (·.val) r = v1DeclaredSpec declared.val file_size.val) ∧
    (System.Platform.numBits = 64 → ∀ declared file_size : Std.U64,
      v1DeclaredSpec declared.val file_size.val ≠ .Err .InvalidHeader) ∧
    (System.Platform.numBits = 32 → ∀ file_size : ℕ,
      v1DeclaredSpec (2 ^ 32) file_size = .Err .InvalidHeader) ∧
    (∀ pfx : Array Std.U8 96#usize, check_v1_magic_and_version pfx = ok
      (if (pfx.val.take 8).map (·.val) ≠ v1Magic then .Err .InvalidMagic
        else if wordAt pfx.val 8 ≠ 4 then .Err .InvalidVersion else .Ok ())) ∧
    (∀ off bytes size : Std.U64,
      check_payload_tail off bytes size = ok (decide (off.val + bytes.val = size.val)) ∧
      (check_payload_tail off bytes size = ok true ↔ tailDefect off.val bytes.val size.val = none) ∧
      ∀ d outcome, tailDefect off.val bytes.val size.val = some d →
        (MpiFileContract (some d) .committed outcome ↔ outcome = some .invalidFile)) := by
  refine ⟨v1_expected_header_len_spec, v1_declared_header_len_spec, fun h64 d f => ?_,
    fun h32 f => ?_, check_v1_magic_and_version_spec, fun off bytes size => ?_⟩
  · have hd : d.val ≤ Usize.max := by
      have := d.hBounds; rw [usize_max_eq, h64]; simp at this ⊢; omega
    unfold v1DeclaredSpec
    rw [ite_not_taken (by omega)]
    split_ifs <;> simp
  · unfold v1DeclaredSpec
    rw [ite_taken (by rw [usize_max_eq, h32]; norm_num)]
  · refine ⟨check_payload_tail_spec off bytes size, ?_, fun d outcome hd => ?_⟩
    · rw [check_payload_tail_spec, tailDefect, ok.injEq, decide_eq_true_eq]
      split_ifs <;> simp <;> omega
    · cases d <;> simp [MpiFileContract]

/-- With `limit = 2^31 - 1` (what `mpi_io.rs` passes as `c_int::MAX`), the three subarray
checks are exactly the guards of `Algorithm.IoFormat.buildMpiLayout`, the layout behind
`mpiIo_roundTrip_refines_spec`: the local byte count within `PublicMpiByteLimit`, the subarray
rank `N + extra + 1 ≤ 1024`, and every dimension and start within `PublicMpiByteLimit`. -/
theorem mpi_subarray_limits_refines_ioFormat (limit : Std.Usize)
    (hlimit : limit.val = PublicMpiByteLimit) :
    (∀ elements width : Std.Usize, ∃ r, checked_local_byte_count elements width limit = ok r ∧
      resultVal (·.val) r = if elements.val * width.val ≤ PublicMpiByteLimit
        then .Ok (elements.val * width.val) else .Err .LocalByteLimit) ∧
    (∀ spatial extra : Std.Usize, ∃ r, mpi_subarray_rank spatial extra = ok r ∧
      resultVal (·.val) r = if spatial.val + extra.val + 1 ≤ 1024
        then .Ok (spatial.val + extra.val + 1) else .Err .RankLimit) ∧
    (∀ value : Std.Usize, ∃ r, checked_mpi_c_int value = ok r ∧
      resultVal (·.val) r = if value.val ≤ PublicMpiByteLimit
        then .Ok (value.val : ℤ) else .Err .IntOverflow) ∧
    (∀ {N : ℕ} (global spatial starts : Fin N → ℕ) (extra : List ℕ) (width : ℕ),
      (buildMpiLayout global spatial starts extra width).isSome ↔
        ((List.ofFn spatial).prod * extra.prod * width ≤ PublicMpiByteLimit ∧
          N + extra.length + 1 ≤ 1024 ∧
          ∀ x ∈ mpiSubarrayDims (List.ofFn global) extra width ++
              mpiSubarrayLocal (List.ofFn spatial) extra width ++
              mpiSubarrayStarts (List.ofFn starts) extra.length, x ≤ PublicMpiByteLimit)) := by
  refine ⟨fun e w => ?_, mpi_subarray_rank_spec, checked_mpi_c_int_spec, fun global spatial starts extra width => ?_⟩
  · rw [← hlimit]; exact checked_local_byte_count_spec e w limit
  · unfold buildMpiLayout
    dsimp only
    split_ifs with h
    · simp only [Option.isSome_some, true_iff]
      exact ⟨h.1, h.2.1, fun x hx => of_decide_eq_true (List.all_eq_true.mp h.2.2 x hx)⟩
    · simp only [Option.isSome_none, Bool.false_eq_true, false_iff]
      rintro ⟨h1, h2, h3⟩
      exact h ⟨h1, h2, List.all_eq_true.mpr fun x hx => decide_eq_true (h3 x hx)⟩

/-- The named MPI record checks refine `Algorithm.IoSession.NamedScan`: the layout rule
`recordLayout`; on a 64-bit `usize`, `checkRecord` (with `none` as the declared payload for
`decode_catalog`) under the caller's name check and the scalar status that
`named_scalar_status_bridge` derives from the Phase 2 tables; and the progress bound behind
`scanRoot_terminates`. `acceptRecord` and `validHeader` are separate theorems. -/
theorem named_record_refines_namedScan :
    (∀ spatial extra_rank metadata_len : Std.Usize,
      ∃ r, named_record_layout spatial extra_rank metadata_len = ok r ∧
        r.map (·.val) = if NamedScan.recordLayout spatial.val extra_rank.val metadata_len.val
          then some (spatial.val + extra_rank.val) else none) ∧
    (System.Platform.numBits = 64 → ∀ («name» : Bytes) (typ : Std.U64)
      (width metadata_len : Std.Usize) (declared : Option Std.Usize)
      (global extra : Slice Std.Usize) (scalar_status : Option NamedRecordScalar),
      statusOf scalar_status = scalarStatusImpl .namedMpi typ.val width.val →
      ∃ r, check_named_record width metadata_len declared global extra
          (NamedScan.validName «name») scalar_status = ok r ∧
        r.map (fun c => (c.payload_bytes.val, c.scalar == .Supported)) =
          NamedScan.checkRecord (fieldsOf «name» typ width global extra) metadata_len.val
            (declared.map (·.val))) ∧
    (∀ (code : Std.U64) (width : Std.Usize), ∃ w r,
      PencilSpec.Impl.ScalarCodeKernel.scalar_width code = ok w ∧
      PencilSpec.Impl.FormatKernel.retired_scalar_width code = ok r ∧
      statusOf (rustScalarStatus w r width) = scalarStatusImpl .namedMpi code.val width.val) ∧
    (∀ (rh : Array Std.U8 72#usize) (cursor file_size : Std.Usize)
      (h : NamedRecordHeader) (nr er rank : Std.Usize),
      parse_named_record_header rh cursor file_size = ok (some h) →
      named_record_layout nr er h.metadata_len = ok (some rank) →
      cursor.val + 105 ≤ h.end_offset.val ∧ h.end_offset.val ≤ file_size.val ∧
        h.end_offset.val < 2 ^ 63) :=
  ⟨named_record_layout_spec, check_named_record_refines_checkRecord,
    named_scalar_status_bridge, parse_named_record_header_progress⟩

end PencilSpec.Impl.MpiProtocolKernelRefinement
