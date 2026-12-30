import Aeneas
import PencilSpec.Algorithm.Io.IoFormat
import PencilSpec.Impl.IndexDecodeKernel
import PencilSpec.Impl.ScalarCodeKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Io.IoCommon

/-!
# `IoElement` codecs: `scalar_code_kernel::{encode,decode}_{i32,i64}_le`
The `codec` hypotheses of the pack and decode finals (`EncodeValid`, `DecodeValid`), and their
discharge for the production integer codecs: `IoElement::{encode_le, decode_le}` for `i32` and
`i64` call the extracted kernels, which append and read the little-endian two's-complement bytes
(`encodeI32`, `decodeI32`, ...; `CodecValid` holds for each pair). Only the floating-point codecs
(`f32`, `f64`, `Complex<f32>`, `Complex<f64>`) keep the `codec` glue (Spike S, #445).
-/

namespace PencilSpec.Impl.Io.IntegerCodecRefinement

open Aeneas Aeneas.Std Result
open PencilSpec.Algorithm.Io.IoFormat (Bytes CodecValid)
open PencilSpec.Impl.IndexDecodeKernel PencilSpec.Impl.ScalarCodeKernel PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.Io.IoCommon (toBytes)

/-- The bytes of a `u8` vector. -/
def vecBytes (v : alloc.vec.Vec Std.U8) : Bytes := v.val.map fun b => UInt8.ofNat b.val

/-- `codec`: the wrapper's `LeEncode` instance (`IoElement::encode_le`) appends `encode x`, of
`width` bytes, to a vector with room for it. -/
def EncodeValid {T : Type} (inst : LeEncode T) (encode : T → Bytes) (width : ℕ) : Prop :=
  (∀ x, (encode x).length = width) ∧
  ∀ (x : T) (v : alloc.vec.Vec Std.U8), v.length + width ≤ Usize.max →
    ∃ v', inst.encode_le x v = ok v' ∧ vecBytes v' = vecBytes v ++ encode x

/-- `codec`: the wrapper's `LeDecode` instance (`IoElement::decode_le`) decodes every
`width`-byte slice as `decode`. -/
def DecodeValid {T : Type} (inst : LeDecode T) (decode : Bytes → T) (width : ℕ) : Prop :=
  ∀ s : Slice Std.U8, s.length = width → inst.decode_le s = ok (decode (toBytes s))

/-- The little-endian bytes of a bit vector. -/
def leBytes {n : ℕ} (x : BitVec n) : Bytes := x.toLEBytes.map fun b => UInt8.ofNat b.toNat

/-- The bit vector of `n` bits whose little-endian bytes start `b`. -/
def ofLeBytes (n : ℕ) (b : Bytes) : BitVec n := (BitVec.fromLEBytes (b.map UInt8.toBitVec)).setWidth n

/-- The canonical `i32` bytes: little-endian two's complement. -/
def encodeI32 (x : Std.I32) : Bytes := leBytes x.bv
def decodeI32 (b : Bytes) : Std.I32 := ⟨ofLeBytes 32 b⟩
/-- The canonical `i64` bytes: little-endian two's complement. -/
def encodeI64 (x : Std.I64) : Bytes := leBytes x.bv
def decodeI64 (b : Bytes) : Std.I64 := ⟨ofLeBytes 64 b⟩

private theorem leBytes_bits {n : ℕ} (x : BitVec n) :
    (leBytes x).map UInt8.toBitVec = x.toLEBytes := by
  simp only [leBytes, List.map_map]
  conv_rhs => rw [← List.map_id x.toLEBytes]
  refine List.map_congr_left fun b _ => ?_
  simp only [Function.comp_apply, id_eq]
  apply BitVec.eq_of_toNat_eq
  simp

private theorem ofLeBytes_leBytes {n : ℕ} (h : n % 8 = 0) (x : BitVec n) :
    ofLeBytes n (leBytes x) = x := by
  unfold ofLeBytes
  rw [leBytes_bits, BitVec.fromLEBytes_toLEBytes h]
  apply BitVec.eq_of_toNat_eq
  simp

theorem i32_codec : CodecValid 4 encodeI32 decodeI32 := fun x =>
  ⟨by simp [encodeI32, leBytes], by
    simp only [decodeI32, encodeI32, ofLeBytes_leBytes (by decide : 32 % 8 = 0)]⟩

theorem i64_codec : CodecValid 8 encodeI64 decodeI64 := fun x =>
  ⟨by simp [encodeI64, leBytes], by
    simp only [decodeI64, encodeI64, ofLeBytes_leBytes (by decide : 64 % 8 = 0)]⟩

private theorem extend_u8 (v : alloc.vec.Vec Std.U8) (s : Slice Std.U8)
    (h : v.length + s.length ≤ Usize.max) :
    ∃ v', alloc.vec.Vec.extend_from_slice core.clone.CloneU8 v s = ok v' ∧ v'.val = v.val ++ s.val := by
  have hs : alloc.vec.Vec.extend_from_slice core.clone.CloneU8 v s ⦃ v' => v'.val = v.val ++ s.val ⦄ := by
    unfold alloc.vec.Vec.extend_from_slice
    rw [dite_eq_left h]
    apply WP.spec_bind (List.clone_spec (fun x _ => rfl))
    rintro l' ⟨hl, -⟩
    exact (WP.spec_ok _).2 (by simp [hl])
  exact wp_spec_to_exists hs

private theorem ofNat_toNat (a : BitVec 8) : UInt8.ofNat a.toNat = ⟨a⟩ := by
  apply UInt8.toBitVec_inj.mp
  simp

private theorem encode_spec {n : Usize} (bytes : Aeneas.Std.Array Std.U8 n) (v : alloc.vec.Vec Std.U8)
    (enc : Bytes) (henc : bytes.val.map (fun b => UInt8.ofNat b.val) = enc)
    (h : v.length + n.val ≤ Usize.max) :
    ∃ v', alloc.vec.Vec.extend_from_slice core.clone.CloneU8 v (Aeneas.Std.Array.to_slice bytes) = ok v' ∧
      vecBytes v' = vecBytes v ++ enc := by
  obtain ⟨v', hv', hvv⟩ := extend_u8 v (Aeneas.Std.Array.to_slice bytes)
    (by simpa [Aeneas.Std.Array.to_slice, Slice.length] using h)
  refine ⟨v', hv', ?_⟩
  simp [vecBytes, hvv, ← henc, Aeneas.Std.Array.to_slice]

theorem encode_i32_le_valid : EncodeValid ⟨encode_i32_le⟩ encodeI32 4 := by
  refine ⟨fun x => by simp [encodeI32, leBytes], fun x v h => ?_⟩
  show ∃ v', encode_i32_le x v = ok v' ∧ _
  simp only [encode_i32_le, lift, bind_ok]
  exact encode_spec (core.num.I32.to_le_bytes x) v (encodeI32 x) (by
    simp [core.num.I32.to_le_bytes, Aeneas.Std.Array.from_val, encodeI32, leBytes]; intro a _; exact ofNat_toNat a) h

theorem encode_i64_le_valid : EncodeValid ⟨encode_i64_le⟩ encodeI64 8 := by
  refine ⟨fun x => by simp [encodeI64, leBytes], fun x v h => ?_⟩
  show ∃ v', encode_i64_le x v = ok v' ∧ _
  simp only [encode_i64_le, lift, bind_ok]
  exact encode_spec (core.num.I64.to_le_bytes x) v (encodeI64 x) (by
    simp [core.num.I64.to_le_bytes, Aeneas.Std.Array.from_val, encodeI64, leBytes]; intro a _; exact ofNat_toNat a) h

private theorem toBitVec_ofNat (b : Std.U8) : (UInt8.ofNat b.val).toBitVec = b.bv := by
  apply BitVec.eq_of_toNat_eq
  simp

private theorem bytes_bits (l : List Std.U8) :
    (l.map fun b => UInt8.ofNat b.val).map UInt8.toBitVec = l.map (·.bv) := by
  simp only [List.map_map]
  exact List.map_congr_left fun b _ => toBitVec_ofNat b

private theorem cast_fromLEBytes (l : List Std.U8) (n : ℕ) (h : 8 * (l.map (·.bv)).length = n) :
    BitVec.cast h (BitVec.fromLEBytes (l.map (·.bv))) = (BitVec.fromLEBytes (l.map (·.bv))).setWidth n := by
  apply BitVec.eq_of_toNat_eq
  have := (BitVec.fromLEBytes (l.map (·.bv))).isLt
  rw [BitVec.toNat_cast, BitVec.toNat_setWidth, Nat.mod_eq_of_lt (h ▸ this)]

theorem decode_i32_le_valid : DecodeValid ⟨decode_i32_le⟩ decodeI32 4 := by
  intro s hs
  show decode_i32_le s = _
  have hl : s.val.length = 4 := hs
  rcases hv : s.val with _|⟨a0,_|⟨a1,_|⟨a2,_|⟨a3,_|⟨a4,l⟩⟩⟩⟩⟩ <;> rw [hv] at hl <;> simp at hl
  simp only [decode_i32_le, decodeI32, toBytes, ofLeBytes]
  simp only [Slice.index_usize, Slice.getElem?_Usize_eq, hv]
  simp [core.num.I32.from_le_bytes, Aeneas.Std.Array.make]
  convert cast_fromLEBytes [a0, a1, a2, a3] 32 rfl using 3 <;>
    first | rfl | (rw [← hv]; exact bytes_bits _) | (rw [← hv]; simp)

theorem decode_i64_le_valid : DecodeValid ⟨decode_i64_le⟩ decodeI64 8 := by
  intro s hs
  show decode_i64_le s = _
  have hl : s.val.length = 8 := hs
  rcases hv : s.val with _|⟨a0,_|⟨a1,_|⟨a2,_|⟨a3,_|⟨a4,_|⟨a5,_|⟨a6,_|⟨a7,_|⟨a8,l⟩⟩⟩⟩⟩⟩⟩⟩⟩ <;>
    rw [hv] at hl <;> simp at hl
  simp only [decode_i64_le, decodeI64, toBytes, ofLeBytes]
  simp only [Slice.index_usize, Slice.getElem?_Usize_eq, hv]
  simp [core.num.I64.from_le_bytes, Aeneas.Std.Array.make]
  convert cast_fromLEBytes [a0, a1, a2, a3, a4, a5, a6, a7] 64 rfl using 3 <;>
    first | rfl | (rw [← hv]; exact bytes_bits _) | (rw [← hv]; simp)

/-- The production encoders as the pack finals state them: `IoElement::encode_le` for `i32` and
`i64` is `encode_i32_le` / `encode_i64_le` (discharged here); any other (floating-point) encoder
enters as `EncodeValid` (`codec`). -/
theorem encodeValid_of {T : Type} {inst : LeEncode T} {encode : T → Bytes} {width : ℕ}
    (h : EncodeValid inst encode width ∨
      (∃ _ : T = Std.I32, HEq inst (LeEncode.mk encode_i32_le) ∧ HEq encode encodeI32 ∧ width = 4) ∨
      (∃ _ : T = Std.I64, HEq inst (LeEncode.mk encode_i64_le) ∧ HEq encode encodeI64 ∧ width = 8)) :
    EncodeValid inst encode width := by
  rcases h with h | ⟨rfl, h1, h2, rfl⟩ | ⟨rfl, h1, h2, rfl⟩
  · exact h
  · cases h1; cases h2; exact encode_i32_le_valid
  · cases h1; cases h2; exact encode_i64_le_valid

/-- The production decoders as the decode finals state them: `IoElement::decode_le` for `i32` and
`i64` is `decode_i32_le` / `decode_i64_le` (discharged here); any other (floating-point) decoder
enters as `DecodeValid` (`codec`). -/
theorem decodeValid_of {T : Type} {inst : LeDecode T} {decode : Bytes → T} {width : ℕ}
    (h : DecodeValid inst decode width ∨
      (∃ _ : T = Std.I32, HEq inst (LeDecode.mk decode_i32_le) ∧ HEq decode decodeI32 ∧ width = 4) ∨
      (∃ _ : T = Std.I64, HEq inst (LeDecode.mk decode_i64_le) ∧ HEq decode decodeI64 ∧ width = 8)) :
    DecodeValid inst decode width := by
  rcases h with h | ⟨rfl, h1, h2, rfl⟩ | ⟨rfl, h1, h2, rfl⟩
  · exact h
  · cases h1; cases h2; exact decode_i32_le_valid
  · cases h1; cases h2; exact decode_i64_le_valid

end PencilSpec.Impl.Io.IntegerCodecRefinement
