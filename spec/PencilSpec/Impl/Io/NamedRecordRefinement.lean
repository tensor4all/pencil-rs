import Aeneas
import PencilSpec.Algorithm.Io.IoControls
import PencilSpec.Algorithm.Io.IoSession.NamedScan
import PencilSpec.Impl.MpiProtocolKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Io.IoCommon
import PencilSpec.Impl.Io.ScalarStatusRefinement
import PencilSpec.Impl.Io.MpiProtocolKernelRefinement
import PencilSpec.Impl.Io.MpiOptionsAndCatalogRefinement

/-! Refinement of the named MPI record rule for both `usize` widths: the UTF-8 validator
`valid_utf8` of `lib.rs::valid_name_bytes` (against Lean core's `ByteArray.validateUTF8`, hence
`String.fromUTF8?`), the name check `NamedScan.validName`, the record checks
`NamedScan.{checkedScalar, checkRecord, acceptRecord}` of `named_mpi::{check_record,
accept_record}`, and the unsupported-scalar status word `IoControls.encodeNamedStatus`. -/
namespace PencilSpec.Impl.Io.NamedRecordRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Algorithm.Io.IoSession PencilSpec.Algorithm.Io.IoFormat
open PencilSpec.Impl.MpiProtocolKernel PencilSpec.Impl.RefinementCommon PencilSpec.Impl.Io.IoCommon
open PencilSpec.Impl.Io.ScalarStatusRefinement PencilSpec.Impl.Io.MpiProtocolKernelRefinement
open PencilSpec.Impl.Io.MpiOptionsAndCatalogRefinement
open ByteArray.utf8DecodeChar?

/-! ## UTF-8 sequences

`natLen left w x y z` is the length of the well-formed UTF-8 sequence that starts with byte `w`
followed by `x`, `y`, `z`, with `left` bytes from `w` to the end, or 0: the bit tests and scalar
bounds of Lean core's `verify₂`, `verify₃` and `verify₄`, which `utf8_sequence_len` repeats. -/

def natLen (left w x y z : ℕ) : ℕ :=
  if w &&& 128 = 0 then 1
  else if w &&& 224 = 192 then
    if 1 < left ∧ x &&& 192 = 128 ∧ 128 ≤ (w &&& 31) <<< 6 ||| x &&& 63 then 2 else 0
  else if w &&& 240 = 224 then
    if 2 < left ∧ x &&& 192 = 128 ∧ y &&& 192 = 128 ∧
      2048 ≤ (w &&& 15) <<< 12 ||| (x &&& 63) <<< 6 ||| y &&& 63 ∧
      ((w &&& 15) <<< 12 ||| (x &&& 63) <<< 6 ||| y &&& 63 < 55296 ∨
        57343 < (w &&& 15) <<< 12 ||| (x &&& 63) <<< 6 ||| y &&& 63) then 3 else 0
  else if w &&& 248 = 240 then
    if 3 < left ∧ x &&& 192 = 128 ∧ y &&& 192 = 128 ∧ z &&& 192 = 128 ∧
      65536 ≤ (w &&& 7) <<< 18 ||| (x &&& 63) <<< 12 ||| (y &&& 63) <<< 6 ||| z &&& 63 ∧
      (w &&& 7) <<< 18 ||| (x &&& 63) <<< 12 ||| (y &&& 63) <<< 6 ||| z &&& 63 ≤ 1114111 then 4
    else 0
  else 0

private lemma and_mod32 (a c : ℕ) (h : c < 4294967296) : (a &&& c) % 4294967296 = a &&& c :=
  Nat.mod_eq_of_lt (lt_of_le_of_lt Nat.and_le_right h)

private lemma and_shl_mod32 (a c k : ℕ) (h : c * 2 ^ k < 4294967296) :
    ((a &&& c) <<< k) % 4294967296 = (a &&& c) <<< k := by
  apply Nat.mod_eq_of_lt
  rw [Nat.shiftLeft_eq]
  exact lt_of_le_of_lt (Nat.mul_le_mul_right _ Nat.and_le_right) h

local macro "fin" : tactic => `(tactic| (
  simp only [natLen, verify₂, verify₃, verify₄, assemble₂Unchecked, assemble₃Unchecked,
    assemble₄Unchecked, UInt8.isUTF8ContinuationByte, Bool.not_eq_true', beq_eq_false_iff_ne, beq_iff_eq,
    Bool.or_eq_true, Bool.and_eq_true, ← UInt8.toNat_inj, UInt8.toNat_and, UInt32.le_iff_toNat_le,
    UInt32.lt_iff_toNat_lt, UInt32.toNat_or, UInt32.toNat_shiftLeft, UInt8.toNat_toUInt32,
    UInt32.toNat_and, UInt8.reduceToNat, UInt32.reduceToNat, Nat.reduceMod, Nat.reducePow,
    and_shl_mod32 _ 31 6 (by norm_num), and_shl_mod32 _ 15 12 (by norm_num),
    and_shl_mod32 _ 63 6 (by norm_num), and_shl_mod32 _ 7 18 (by norm_num),
    and_shl_mod32 _ 63 12 (by norm_num)] at *
  split_ifs <;> simp_all [← UInt8.toNat_inj, UInt8.toNat_and, UInt8.reduceToNat] <;> omega))

theorem validateUTF8At_natLen (B : ByteArray) (i : ℕ) (hi : i < B.size) :
    B.validateUTF8At i = decide (natLen (B.size - i) B[i].toNat (B.data.getD (i+1) 0).toNat
      (B.data.getD (i+2) 0).toNat (B.data.getD (i+3) 0).toNat ≠ 0) := by
  have hg : ∀ k (hk : i + k < B.size), (B.data.getD (i + k) 0).toNat = B[i + k].toNat := by
    intro k hk; simp [Array.getD_eq_getD_getElem?, ByteArray.getElem_eq_getElem_data, hk]
  unfold ByteArray.validateUTF8At
  rw [dite_eq_left hi]
  split
  all_goals rename_i heq
  all_goals simp only [parseFirstByte] at heq
  all_goals split_ifs at heq
  all_goals simp only [beq_iff_eq, ← UInt8.toNat_inj, UInt8.toNat_and, UInt8.reduceToNat] at *
  · simp [natLen, *]
  · simp [verify₁, natLen, *]
  · by_cases h1 : i + 1 < B.size
    · rw [dite_eq_left h1, hg 1 h1]
      fin
    · rw [dite_eq_right h1]; simp [natLen, *]
  · by_cases h1 : i + 2 < B.size
    · rw [dite_eq_left h1, hg 1 (by omega), hg 2 h1]
      fin
    · rw [dite_eq_right h1]; simp [natLen, *]
  · by_cases h1 : i + 3 < B.size
    · rw [dite_eq_left h1, hg 1 (by omega), hg 2 (by omega), hg 3 h1]
      fin
    · rw [dite_eq_right h1]; simp [natLen, *]

@[local step] theorem utf8_continuation_spec (b : Std.U8) :
    utf8_continuation b ⦃ r => r = decide (b.val &&& 192 = 128) ⦄ := by
  unfold utf8_continuation
  simp only [lift, bind_ok, WP.spec_ok, UScalar.eq_equiv, UScalar.val_and]
  rfl

set_option maxHeartbeats 1000000 in
theorem utf8_sequence_len_spec (bytes : Slice Std.U8) (at' : Std.Usize) (h : at'.val < bytes.length) :
    utf8_sequence_len bytes at' ⦃ n => n.val = natLen (bytes.length - at'.val)
      (bytes.val.getD at'.val 0#u8).val (bytes.val.getD (at'.val + 1) 0#u8).val
      (bytes.val.getD (at'.val + 2) 0#u8).val (bytes.val.getD (at'.val + 3) 0#u8).val ⦄ := by
  have hB : ∀ k (hk : k < bytes.val.length), (bytes.val[k]'hk) = bytes.val.getD k 0#u8 := by
    intro k hk; simp [List.getD_eq_getElem?_getD, hk]
  generalize hw : (bytes.val.getD at'.val 0#u8) = w
  generalize hx : (bytes.val.getD (at'.val + 1) 0#u8) = x
  generalize hy : (bytes.val.getD (at'.val + 2) 0#u8) = y
  generalize hz : (bytes.val.getD (at'.val + 3) 0#u8) = z
  unfold utf8_sequence_len
  step*
  all_goals
    simp only [Slice.len_val, UScalar.val_and, UScalar.cast_val_eq, UScalar.val_or,
      UScalar.eq_equiv, UScalar.lt_equiv, UScalar.le_equiv, ge_iff_le, gt_iff_lt, U32.size,
      UScalarTy.numBits, hB] at *
    simp_all [natLen, U32.numBits, and_mod32, and_shl_mod32]

theorem utf8ByteSize_natLen (B : ByteArray) (i : ℕ) (hi : i < B.size) (h : B[i].IsUTF8FirstByte)
    (hv : natLen (B.size - i) B[i].toNat (B.data.getD (i+1) 0).toNat
      (B.data.getD (i+2) 0).toNat (B.data.getD (i+3) 0).toNat ≠ 0) :
    B[i].utf8ByteSize h = natLen (B.size - i) B[i].toNat (B.data.getD (i+1) 0).toNat
      (B.data.getD (i+2) 0).toNat (B.data.getD (i+3) 0).toNat := by
  simp only [UInt8.utf8ByteSize, natLen, ← UInt8.toNat_inj, UInt8.toNat_and, UInt8.reduceToNat] at *
  split_ifs at * <;> simp_all

/-- The bytes of a slice as a Lean `ByteArray`. -/
def byteArrayOf (bytes : Slice Std.U8) : ByteArray := ⟨(toBytes bytes).toArray⟩

private lemma byteArrayOf_size (bytes : Slice Std.U8) : (byteArrayOf bytes).size = bytes.length := by
  simp [byteArrayOf, ByteArray.size, toBytes_length]

private lemma byteArrayOf_getD (bytes : Slice Std.U8) (k : ℕ) :
    ((byteArrayOf bytes).data.getD k 0).toNat = (bytes.val.getD k 0#u8).val := by
  simp only [byteArrayOf, toBytes, Array.getD_eq_getD_getElem?, List.getElem?_toArray,
    List.getElem?_map, List.getD_eq_getElem?_getD]
  cases h : bytes.val[k]? <;> simp [UInt8.toNat_ofNat']

private lemma byteArrayOf_get (bytes : Slice Std.U8) (k : ℕ) (hk : k < (byteArrayOf bytes).size) :
    (byteArrayOf bytes)[k].toNat = (bytes.val.getD k 0#u8).val := by
  rw [← byteArrayOf_getD]
  have hk' : k < (byteArrayOf bytes).data.size := hk
  simp [Array.getD_eq_getD_getElem?, ByteArray.getElem_eq_getElem_data, Array.getElem?_eq_getElem hk']

private lemma natLen_le {left w x y z : ℕ} (h : 0 < left) : natLen left w x y z ≤ left := by
  unfold natLen; split_ifs <;> omega

private lemma go_congr (B : ByteArray) {i j : ℕ} (hij : i = j) (hi : i ≤ B.size) (hj : j ≤ B.size) :
    ByteArray.validateUTF8.go B i hi = ByteArray.validateUTF8.go B j hj := by
  subst hij; rfl

theorem valid_utf8_spec (bytes : Slice Std.U8) :
    valid_utf8 bytes = ok (byteArrayOf bytes).validateUTF8 := by
  have hs : (byteArrayOf bytes).size = bytes.length := byteArrayOf_size bytes
  apply eq_ok_of_spec
  unfold valid_utf8 valid_utf8_loop
  apply loop.spec_decr_nat (fun a : Std.Usize => bytes.length - a.val)
    (fun a => ∃ h : a.val ≤ (byteArrayOf bytes).size,
      (byteArrayOf bytes).validateUTF8 = ByteArray.validateUTF8.go (byteArrayOf bytes) a.val h)
  · rintro a ⟨ha, hinv⟩
    unfold valid_utf8_loop.body
    dsimp only
    split
    · rename_i hlt
      have hlt' : a.val < bytes.length := by simpa using hlt
      obtain ⟨n, hn, hv⟩ := wp_spec_to_exists (utf8_sequence_len_spec bytes a hlt')
      rw [hn, bind_ok]
      have hgo := hinv
      rw [ByteArray.validateUTF8.go, dite_eq_left (by omega)] at hgo
      have hat := validateUTF8At_natLen (byteArrayOf bytes) a.val (by omega)
      simp only [hs, byteArrayOf_getD, byteArrayOf_get] at hat
      split
      · rename_i h0
        have hz : n.val = 0 := by simpa using congrArg UScalar.val h0
        rw [hv] at hz
        apply (WP.spec_ok _).2
        have hf : (byteArrayOf bytes).validateUTF8At a.val = false := by
          rw [hat, hz]; exact decide_eq_false (fun h => h rfl)
        split at hgo
        · exact hgo.symm
        · rename_i heq; rw [hf] at heq; cases heq
      · rename_i h0
        have hz : n.val ≠ 0 := fun e => h0 (UScalar.eq_of_val_eq (by simpa using e))
        have hle : n.val ≤ bytes.length - a.val := hv ▸ natLen_le (by omega)
        have ht : (byteArrayOf bytes).validateUTF8At a.val = true := by
          rw [hat, ← hv]; exact decide_eq_true hz
        have hmax := Slice.length_ineq bytes
        obtain ⟨c, hc, hcv⟩ := wp_spec_to_exists (Usize.add_spec (x := a) (y := n) (by scalar_tac))
        rw [hc, bind_ok]
        apply (WP.spec_ok _).2
        refine ⟨⟨by omega, ?_⟩, by omega⟩
        rw [hgo]
        split
        · rename_i heq; rw [ht] at heq; cases heq
        · rename_i hT
          apply go_congr
          have hsz := utf8ByteSize_natLen (byteArrayOf bytes) a.val (by omega)
            (ByteArray.isUTF8FirstByte_of_validateUTF8At hT)
          simp only [hs, byteArrayOf_getD, byteArrayOf_get] at hsz
          rw [hsz (by rw [← hv]; exact hz), ← hv, hcv]
    · rename_i hge
      apply (WP.spec_ok _).2
      dsimp only
      have hl : bytes.length = bytes.val.length := rfl
      rw [hinv, ByteArray.validateUTF8.go, dite_eq_right (by simp at hge; omega)]
  · exact ⟨by simp, rfl⟩

theorem fromUTF8_isSome (B : ByteArray) : (String.fromUTF8? B).isSome = B.validateUTF8 := by
  unfold String.fromUTF8?
  by_cases h : B.IsValidUTF8
  · rw [dite_eq_left h, ByteArray.validateUTF8_eq_true_iff.2 h]; rfl
  · rw [dite_eq_right h, ByteArray.validateUTF8_eq_false_iff.2 h]; rfl

/-- `valid_utf8` is `String.fromUTF8?` succeeding, on every byte slice. -/
theorem valid_utf8_isUtf8 (bytes : Slice Std.U8) :
    valid_utf8 bytes = ok (isUtf8 (toBytes bytes)) := by
  rw [valid_utf8_spec, isUtf8, ← fromUTF8_isSome]; rfl

/-- On the bytes of a Rust `str`, `valid_utf8` returns `true`. -/
theorem valid_utf8_str (key : String) (bytes : Slice Std.U8)
    (hb : toBytes bytes = key.toUTF8.data.toList) : valid_utf8 bytes = ok true := by
  rw [valid_utf8_isUtf8, hb]; unfold isUtf8; rw [Array.toArray_toList]; unfold String.fromUTF8?
  rw [dite_eq_left (show ByteArray.IsValidUTF8 ⟨key.toUTF8.data⟩ from key.isValidUTF8)]; rfl

/-! ## Coverage finals (#445) -/

/-- `lib.rs::valid_name_bytes` (`valid_named_key_structure(bytes) && valid_utf8(bytes)`) on every
byte slice, for both `usize` widths: `NamedScan.validName`. `valid_utf8` runs only when the
structure check holds; otherwise the name is already invalid. -/
theorem validName_final (bytes : Slice Std.U8) :
    ∃ b, valid_named_key_structure bytes = ok b ∧
      if b then ∃ u, valid_utf8 bytes = ok u ∧ u = NamedScan.validName (toBytes bytes)
      else NamedScan.validName (toBytes bytes) = false := by
  obtain ⟨b, hb, hv⟩ := valid_named_key_wrapper_refines_namedScan bytes
  refine ⟨b, hb, ?_⟩
  cases b
  · simpa using hv.symm
  · exact ⟨_, valid_utf8_isUtf8 bytes, by simpa using hv⟩

private theorem nameCheck_exists («name» : Slice Std.U8) :
    ∃ n, (∃ b, valid_named_key_structure «name» = ok b ∧
        if b then valid_utf8 «name» = ok n else n = false) ∧
      n = NamedScan.validName (toBytes «name») := by
  obtain ⟨b, hb, hv⟩ := validName_final «name»
  cases b
  · exact ⟨false, ⟨false, hb, rfl⟩, by simpa using hv.symm⟩
  · obtain ⟨u, hu, rfl⟩ := hv
    exact ⟨_, ⟨true, hb, hu⟩, rfl⟩

/-- `named_mpi::check_record` on every record, for both `usize` widths: the scalar status from the
`scalar_width`, `retired_scalar_width` and `scalar_status` kernels (mapped by `namedScalarOf`), the
name check `valid_name_bytes` (the structure check, then `valid_utf8` only when it holds), and `check_named_record`, whose result is
`NamedScan.checkRecord`. -/
theorem checkRecord_final («name» : Slice Std.U8) (typ : Std.U64) (width metadata_len : Std.Usize)
    (declared : Option Std.Usize) (global extra : Slice Std.Usize) :
    ∃ w r s n c,
      PencilSpec.Impl.ScalarCodeKernel.scalar_width typ = ok w ∧
      PencilSpec.Impl.FormatKernel.retired_scalar_width typ = ok r ∧
      scalar_status (widthU64 w) (widthU64 r) (UScalar.cast .U64 width) true = ok s ∧
      (∃ b, valid_named_key_structure «name» = ok b ∧
        if b then valid_utf8 «name» = ok n else n = false) ∧
      check_named_record width metadata_len declared global extra n (namedScalarOf s) = ok c ∧
      c.map (fun c => (c.payload_bytes.val, c.scalar == .Supported)) =
        NamedScan.checkRecord (fieldsOf (toBytes «name») typ width global extra) metadata_len.val
          (declared.map (·.val)) := by
  obtain ⟨w, r, s, hw, hr, hs, hst⟩ := namedScalarOf_status typ width
  obtain ⟨n, hn, rfl⟩ := nameCheck_exists «name»
  obtain ⟨c, hc, hcv⟩ := check_named_record_refines_checkRecord (toBytes «name») typ width
    metadata_len declared global extra (namedScalarOf s) hst
  exact ⟨w, r, s, _, c, hw, hr, hs, hn, hc, hcv⟩

/-- The same `check_record` result as `checkRecord_final`, stated through
`NamedScan.checkedScalar`: no record without the layout, otherwise the checked scalar pair whose
byte count equals a declared payload. -/
theorem checkedScalar_final («name» : Slice Std.U8) (typ : Std.U64)
    (width metadata_len : Std.Usize) (declared : Option Std.Usize) (global extra : Slice Std.Usize) :
    ∃ w r s n c,
      PencilSpec.Impl.ScalarCodeKernel.scalar_width typ = ok w ∧
      PencilSpec.Impl.FormatKernel.retired_scalar_width typ = ok r ∧
      scalar_status (widthU64 w) (widthU64 r) (UScalar.cast .U64 width) true = ok s ∧
      (∃ b, valid_named_key_structure «name» = ok b ∧
        if b then valid_utf8 «name» = ok n else n = false) ∧
      check_named_record width metadata_len declared global extra n (namedScalarOf s) = ok c ∧
      c.map (fun c => (c.payload_bytes.val, c.scalar == .Supported)) =
        if NamedScan.recordLayout global.length extra.length metadata_len.val then
          (NamedScan.checkedScalar (fieldsOf (toBytes «name») typ width global extra)).bind
            fun pair => if declared.map (·.val) = none ∨ declared.map (·.val) = some pair.1
              then some pair else none
        else none := by
  obtain ⟨w, r, s, n, c, hw, hr, hs, hn, hc, hv⟩ :=
    checkRecord_final «name» typ width metadata_len declared global extra
  refine ⟨w, r, s, n, c, hw, hr, hs, hn, hc, ?_⟩
  rw [hv]
  have hg : (fieldsOf (toBytes «name») typ width global extra).global.length = global.length := by
    simp [fieldsOf]
  have he : (fieldsOf (toBytes «name») typ width global extra).extra.length = extra.length := by
    simp [fieldsOf]
  unfold NamedScan.checkRecord
  rw [hg, he]
  cases NamedScan.recordLayout global.length extra.length metadata_len.val
  · rfl
  · cases NamedScan.checkedScalar (fieldsOf (toBytes «name») typ width global extra)
    · rfl
    · simp only [guard, Option.bind]; split_ifs <;> simp_all

/-- `named_mpi::accept_record` on every record its only caller `decode_catalog` passes (no declared
payload, metadata length `16 + 8 * rank`), for both `usize` widths: `NamedScan.acceptRecord`. -/
theorem acceptRecord_final («name» : Slice Std.U8) (typ : Std.U64) (width metadata_len : Std.Usize)
    (global extra : Slice Std.Usize)
    (hmeta : metadata_len.val = 16 + (global.length + extra.length) * 8) :
    ∃ w r s n c,
      PencilSpec.Impl.ScalarCodeKernel.scalar_width typ = ok w ∧
      PencilSpec.Impl.FormatKernel.retired_scalar_width typ = ok r ∧
      scalar_status (widthU64 w) (widthU64 r) (UScalar.cast .U64 width) true = ok s ∧
      (∃ b, valid_named_key_structure «name» = ok b ∧
        if b then valid_utf8 «name» = ok n else n = false) ∧
      check_named_record width metadata_len none global extra n (namedScalarOf s) = ok c ∧
      (c.bind fun c => if c.scalar = .Supported then some c.payload_bytes.val else none) =
        NamedScan.acceptRecord (fieldsOf (toBytes «name») typ width global extra) := by
  obtain ⟨w, r, s, hw, hr, hs, hst⟩ := namedScalarOf_status typ width
  obtain ⟨n, hn, rfl⟩ := nameCheck_exists «name»
  obtain ⟨c, hc, hcv⟩ := check_named_record_refines_acceptRecord (toBytes «name») typ width
    metadata_len global extra (namedScalarOf s) hst (by simp [hmeta, fieldsOf, NamedScan.Fields.meta])
  exact ⟨w, r, s, _, c, hw, hr, hs, hn, hc, hcv⟩

/-- The named failure status words on every tag: `scan_root`'s unsupported-scalar word from
`unsupported_scalar_status` for every `u64` code, and the nine exported `STATUS_*` constants of the
other failures, are `IoControls.encodeNamedStatus`. -/
theorem encodeNamedStatus_final (code : Std.U64) :
    (∃ s, unsupported_scalar_status code = ok s ∧
      s.val = PencilSpec.Algorithm.Io.IoControls.encodeNamedStatus (.unsupportedScalar code.val)) ∧
    [STATUS_CONTAINER_HEADER, STATUS_CONTAINER_SIZE, STATUS_RECORD_LIMIT, STATUS_METADATA_READ,
        STATUS_ALLOCATION, STATUS_DIMENSIONS_ALLOCATION, STATUS_INDEX_ALLOCATION,
        STATUS_CATALOG_BYTES, STATUS_CATALOG_ENCODING].map (·.val) =
      [PencilSpec.Algorithm.Io.IoControls.NamedStatusTag.containerHeader, .containerSize,
        .recordLimit, .metadataRead, .allocation, .dimensionsAllocation, .indexAllocation,
        .catalogBytes, .catalogEncoding].map PencilSpec.Algorithm.Io.IoControls.encodeNamedStatus := by
  obtain ⟨hc, s, hs, hv⟩ := named_status_constants_spec
  refine ⟨⟨s ||| code, ?_, ?_⟩, hc⟩
  · simp [unsupported_scalar_status, hs]
  · rw [UScalar.val_or, hv]

end PencilSpec.Impl.Io.NamedRecordRefinement
