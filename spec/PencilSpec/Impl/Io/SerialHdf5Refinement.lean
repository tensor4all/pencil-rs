import Aeneas
import PencilSpec.Algorithm.Io.IoControls
import PencilSpec.Impl.SerialLayoutKernel
import PencilSpec.Impl.FormatKernel
import PencilSpec.Impl.Io.Hdf5ControlsRefinement
import PencilSpec.Impl.Io.SchemaKernelRefinement
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Algorithm.Io.SerialPersistence
import PencilSpec.Impl.Io.IntegerCodecRefinement
import PencilSpec.Algorithm.Io.HeaderDecisions
import PencilSpec.Impl.SchemaKernel
import PencilSpec.Impl.Io.IoDecisionsRefinement
import PencilSpec.Impl.Io.FormatKernelRefinement
import PencilSpec.Algorithm.Io.IoSession.Hdf5TreeWalk

/-!
# Serial HDF5 (`serial_hdf5.rs`) against `Algorithm.Io.{IoControls,SerialPersistence,HeaderDecisions}`

`layout` (F10): the rank, element-count, combined-product and payload-byte kernels in the order of
`serial_hdf5.rs::layout`, and the native dataspace from `native_axis_slot`.
-/

namespace PencilSpec.Impl.Io.SerialHdf5Refinement

open Aeneas Aeneas.Std Result
open PencilSpec.Algorithm.Io.IoControls
open PencilSpec.Impl.SerialLayoutKernel
open PencilSpec.Impl.Io.Hdf5ControlsRefinement PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.Io.SchemaKernelRefinement (logicalIndex slotExtent)
open PencilSpec.Algorithm.Io.IoFormat (Bytes checkAxes)
open PencilSpec.Algorithm.Io.SerialPersistence
open PencilSpec.Impl.ScalarCodeKernel PencilSpec.Impl.Io.IntegerCodecRefinement
open PencilSpec.Impl.Io.IoCommon (toBytes toBytes_length)

/-! ## `layout` -/

/-- `serial_hdf5.rs::layout` on every input (`usize` of either width): the kernels in Rust's order
(rank, `element_count` of `global`, the zero short-circuit on `global_elements == 0 ||
extra.contains(&0)`, `element_count` of `extra` and `checked_combined_elements`, then
`validate_serial_payload_bytes`), with each kernel error mapped to its `SerialLayoutError`, compute
`serialHdf5Layout`; on success `native_axis_slot` selects the native dataspace
`(global ++ extra).reverse`. -/
theorem serialHdf5Layout_final (global extra : Slice Std.Usize) (len width : Std.Usize) :
    ∃ r, (do
      let rank ← validate_serial_rank global.len extra.len
      match rank with
      | .Err _ => ok (.error .invalidRank)
      | .Ok () =>
        let g ← FormatKernel.element_count global
        match g with
        | .Err _ => ok (.error .elementCount)
        | .Ok g =>
          let elements : Except SerialLayoutError Std.Usize ←
            if g.val = 0 ∨ 0 ∈ extra.val.map (·.val) then ok (.ok 0#usize) else do
            let e ← FormatKernel.element_count extra
            match e with
            | .Err _ => ok (.error .elementCount)
            | .Ok e =>
              let n ← checked_combined_elements g e
              match n with
              | .Err _ => ok (.error .globalElementLimit)
              | .Ok n => ok (.ok n)
          match elements with
          | .error err => ok (.error err)
          | .ok elements =>
            let bytes ← validate_serial_payload_bytes elements len width
            match bytes with
            | .Ok bytes => ok (.ok bytes)
            | .Err .SliceLengthMismatch => ok (.error .sliceLengthMismatch)
            | .Err _ => ok (.error .serialPayloadBytes) :
          Result (Except SerialLayoutError Std.Usize)) = ok r ∧
      r.map (·.val) = serialHdf5Layout Usize.max Isize.max.toNat (global.val.map (·.val))
        (extra.val.map (·.val)) len.val width.val ∧
      (∀ bytes, r = .ok bytes → ∀ pos : Std.Usize, pos.val < global.length + extra.length →
        ∃ slot, native_axis_slot global.len extra.len pos = ok (some slot) ∧
          slotExtent global.val extra.val slot = (global.val ++ extra.val).reverse[pos.val]?) := by
  obtain ⟨r, hr, hm⟩ := serial_layout_mirror_matches global extra len width
  refine ⟨r, hr, hm, fun bytes hb pos hpos => ?_⟩
  have rank : global.length + extra.length ≤ 32 := by
    subst hb
    by_contra h
    unfold serialHdf5Layout at hm
    rw [ite_eq_left_of_eq_true _ _ (eq_true (by simp [Slice.length] at h ⊢; omega))] at hm
    cases hm
  have := usize_max_ge
  obtain ⟨-, fits, -⟩ := PencilSpec.Impl.Io.SchemaKernelRefinement.native_axis_slot_bijection_reverse global.val extra.val global.len extra.len
    (by simp) (by simp)
  obtain ⟨slot, hs, -, -, he⟩ := fits (by simp [Slice.length] at rank ⊢; omega) pos
    (by simpa [Slice.length] using hpos)
  exact ⟨slot, hs, he⟩

/-! ## Payload codec loops -/

/-- The serial `LeEncode` instance as the shared `codec` predicate states it. -/
abbrev encodeOf {T : Type} (inst : LeEncode T) : IndexDecodeKernel.LeEncode T := ⟨inst.encode_le⟩

/-- The serial `LeDecode` instance as the shared `codec` predicate states it. -/
abbrev decodeOf {T : Type} (inst : LeDecode T) : IndexDecodeKernel.LeDecode T := ⟨inst.decode_le⟩

private theorem vecBytes_len (v : alloc.vec.Vec Std.U8) : (vecBytes v).length = v.length := by
  simp [vecBytes]

private theorem serial_pack_wp {T : Type} (inst : LeEncode T) (copy : core.marker.Copy T)
    (encode : T → Bytes) (width : ℕ) (hcodec : EncodeValid (encodeOf inst) encode width)
    (values : Slice T) (out : alloc.vec.Vec Std.U8)
    (hroom : out.length + values.length * width ≤ Usize.max) :
    serial_pack inst copy values out ⦃ out' =>
      out'.length = out.length + values.length * width ∧
      vecBytes out' = vecBytes out ++ values.val.flatMap encode ⦄ := by
  have hw := hcodec.1
  unfold serial_pack serial_pack_loop
  refine loop.spec_decr_nat
    (fun st : alloc.vec.Vec Std.U8 × Std.Usize => values.length - st.2.val)
    (fun st => st.2.val ≤ values.length ∧ st.1.length = out.length + st.2.val * width ∧
      vecBytes st.1 = vecBytes out ++ (values.val.take st.2.val).flatMap encode) _ _ _ ?_ ?_
  · rintro ⟨o, k⟩ ⟨hk, hol, hob⟩
    dsimp only at *
    unfold serial_pack_loop.body
    wp_if_lt hlt | hge
    · wp_idx values k as t ht
      have hroom' : o.length + width ≤ Usize.max := by
        rw [hol, add_assoc, ← Nat.succ_mul]
        exact le_trans (Nat.add_le_add_left (Nat.mul_le_mul_right _ hlt) _) hroom
      obtain ⟨v', hv', hvb⟩ := hcodec.2 t o hroom'
      rw [show inst.encode_le t o = ok v' from hv', bind_ok]
      wp_step_i values k as k1 hk1
      wp_ok
      refine ⟨⟨by omega, ?_, ?_⟩, by omega⟩
      · rw [← vecBytes_len, hvb, List.length_append, vecBytes_len, hol, hw, hk1, Nat.succ_mul]
        ring
      · rw [hvb, hob, hk1, List.take_succ_eq_append_getElem (by simpa [Slice.length] using hlt),
          List.flatMap_append, ht]
        simp
    · have hkv : k.val = values.length := by omega
      wp_ok ⟨by rw [hol, hkv], by rw [hob, hkv, List.take_of_length_le (by simp [Slice.length])]⟩
  · exact ⟨by simp, by simp, by simp⟩

/-- `serial_pack` appends `serialPack encode f values.len()` for any `f` listing the values. -/
theorem serial_pack_spec {T : Type} (inst : LeEncode T) (copy : core.marker.Copy T)
    (encode : T → Bytes) (width : ℕ) (hcodec : EncodeValid (encodeOf inst) encode width)
    (values : Slice T) (out : alloc.vec.Vec Std.U8)
    (hroom : out.length + values.length * width ≤ Usize.max) (f : ℕ → T)
    (hf : ∀ k (hk : k < values.length), values.val[k] = f k) :
    ∃ out', serial_pack inst copy values out = ok out' ∧
      out'.length = out.length + values.length * width ∧
      vecBytes out' = vecBytes out ++ serialPack encode f values.length := by
  obtain ⟨out', h, hl, hb⟩ := wp_spec_to_exists
    (serial_pack_wp inst copy encode width hcodec values out hroom)
  refine ⟨out', h, hl, ?_⟩
  have hv : values.val = (List.range values.length).map f :=
    List.ext_getElem (by simp [Slice.length]) fun k h1 _ => by
      simp [hf k (by simpa [Slice.length] using h1)]
  rw [hb, serialPack, hv, List.flatMap_map]

private theorem serial_unpack_wp {T : Type} (inst : LeDecode T) (decode : Bytes → T)
    (width : Std.Usize) (hcodec : DecodeValid (decodeOf inst) decode width.val)
    (packed : Slice Std.U8) (destination : Slice T)
    (hpacked : packed.length = destination.length * width.val) :
    serial_unpack inst packed width destination ⦃ dst' =>
      dst'.val = (List.range destination.length).map
        (serialRead decode (toBytes packed) width.val) ⦄ := by
  have hmax := slice_len_le_max packed
  unfold serial_unpack serial_unpack_loop
  refine loop.spec_decr_nat
    (fun st : Slice T × Std.Usize => destination.length - st.2.val)
    (fun st => st.2.val ≤ destination.length ∧
      st.1.val = (List.range st.2.val).map (serialRead decode (toBytes packed) width.val) ++
        destination.val.drop st.2.val) _ _ _ ?_ ?_
  · rintro ⟨dst, k⟩ ⟨hk, hdst⟩
    dsimp only at *
    have hdl : dst.length = destination.length := by
      simp only [Slice.length, hdst, List.length_append, List.length_map, List.length_range,
        List.length_drop]; simp [Slice.length] at hk; omega
    unfold serial_unpack_loop.body
    wp_if_lt hlt | hge
    · have hle : (k.val + 1) * width.val ≤ packed.length := by
        rw [hpacked]; exact Nat.mul_le_mul_right _ (by omega)
      rw [Nat.add_one_mul] at hle
      wp_bind (Usize.mul_spec (x := k) (y := width) (by omega)) => st hst
      wp_bind (Usize.add_spec (x := st) (y := width) (by omega)) => en hen
      rw [Slice.index_SliceIndexRangeUsizeSliceInst]
      wp_bind (core.slice.index.SliceIndexRangeUsizeSlice.index.step_spec _ packed
        ((UScalar.le_equiv _ _).2 (by dsimp only; omega)) (by dsimp only; omega)) as sl ⟨hsv, hsl⟩
      dsimp only at hsv hsl
      rw [show inst.decode_le sl = ok (decode (toBytes sl)) from hcodec sl (by omega), bind_ok]
      wp_bind (Slice.index_mut_usize_spec dst k hlt) as ⟨t, back⟩ ⟨-, hback⟩
      subst hback
      wp_bind (Slice.update_spec (dst.set k t) k _ (by simpa using hlt)) as s1 hs1
      wp_step_i dst k as k1 hk1
      wp_ok
      refine ⟨⟨by omega, ?_⟩, by omega⟩
      have hval : decode (toBytes sl) = serialRead decode (toBytes packed) width.val k.val := by
        simp only [serialRead, toBytes, hsv, List.slice, List.map_take, List.map_drop]
        rw [hen, hst, Nat.add_sub_cancel_left, Nat.mul_comm]
      rw [hs1, hk1, Slice.set_val_eq, Slice.set_val_eq, List.set_set, hdst, hval]
      have hacc := set_append_drop ((List.range k.val).map
        (serialRead decode (toBytes packed) width.val)) destination.val
        (serialRead decode (toBytes packed) width.val k.val)
        (by simp [Slice.length] at hdl hlt ⊢; omega)
      simp only [List.length_map, List.length_range] at hacc
      rw [hacc, List.range_succ, List.map_append]
      simp
    · have hkd : k.val = destination.length := by omega
      wp_ok (by rw [hdst, hkd, List.drop_of_length_le (by simp [Slice.length]), List.append_nil])
  · exact ⟨by simp, by simp⟩

theorem serial_unpack_spec {T : Type} (inst : LeDecode T) (decode : Bytes → T)
    (width : Std.Usize) (hcodec : DecodeValid (decodeOf inst) decode width.val)
    (packed : Slice Std.U8) (destination : Slice T)
    (hpacked : packed.length = destination.length * width.val) :
    ∃ dst', serial_unpack inst packed width destination = ok dst' ∧
      dst'.val = (List.range destination.length).map
        (serialRead decode (toBytes packed) width.val) :=
  wp_spec_to_exists (serial_unpack_wp inst decode width hcodec packed destination hpacked)

/-- The staged errors of `write_hdf5_serial` before HDF5 writes: layout validation or vector
reservation. -/
inductive SerialPackError where
  | layout (err : SerialLayoutError)
  | allocationFailed
  deriving DecidableEq

/-- `write_hdf5_serial`'s staging around `serial_pack`: a layout error or failed `try_vec_cap`
returns its error without creating or packing a buffer; only when both succeed does `pack` run. -/
def packSerialStage (r : Except SerialLayoutError Std.Usize) (allocOk : Bool)
    (pack : Std.Usize → Result (alloc.vec.Vec Std.U8)) :
    Result (Except SerialPackError (alloc.vec.Vec Std.U8)) :=
  match r with
  | .error err => ok (.error (.layout err))
  | .ok bytes =>
    if allocOk then do
      let out' ← pack bytes
      ok (.ok out')
    else ok (.error .allocationFailed)

/-- The staged errors of `read_hdf5_serial` before `serial_unpack`: layout validation, staging
reservation, or the HDF5 open/metadata/read/close closure. -/
inductive SerialReadError where
  | layout (err : SerialLayoutError)
  | allocationFailed
  | hdf5
  deriving DecidableEq

/-- `read_hdf5_serial`'s staging around `serial_unpack`: any failing gate (layout, `try_vec_cap`,
or the HDF5 closure) returns its error with `destination` unchanged without reading or unpacking
`packed`; only when all three succeed does `unpack` run. -/
def readSerialStage {T : Type} (r : Except SerialLayoutError Std.Usize) (allocOk hdf5Ok : Bool)
    (destination : Slice T) (unpack : Std.Usize → Result (Slice T)) :
    Result (Except SerialReadError Unit × Slice T) :=
  match r with
  | .error err => ok (.error (.layout err), destination)
  | .ok bytes =>
    if allocOk then
      if hdf5Ok then do
        let dst' ← unpack bytes
        ok (.ok (), dst')
      else ok (.error .hdf5, destination)
    else ok (.error .allocationFailed, destination)

private theorem serialHdf5Layout_ok_bounds (global extra : Slice Std.Usize) (len width bytes : Std.Usize)
    (hm : Except.ok bytes.val = serialHdf5Layout Usize.max Isize.max.toNat
      (global.val.map (·.val)) (extra.val.map (·.val)) len.val width.val) :
    bytes.val = len.val * width.val ∧ bytes.val ≤ Isize.max.toNat := by
  obtain ⟨⟨-, -, -, -, -, -, hle⟩, hbe⟩ := (serialHdf5Layout_ok_iff Usize.max Isize.max.toNat
    (global.val.map (·.val)) (extra.val.map (·.val)) len.val width.val bytes.val).mp hm.symm
  exact ⟨hbe, hbe ▸ hle⟩

/-- `write_hdf5_serial`'s staged payload preparation on every input (`usize` of either width):
`layout::<T>(global, extra, values.len())` runs first (matching `serialHdf5Layout`), returning its
error before any buffer exists; on `Ok bytes` (`bytes = values.len() * width ≤ isize::MAX ≤ usize::MAX`),
a failed `try_vec_cap(bytes)` (`allocOk = false`) returns `AllocationFailed` before packing; and
only when both succeed does `serial_pack` run on the empty reserved vector `out`, appending
`serialPack encode f values.len()` (`bytes` bytes). `IoElement::encode_le` is the extracted
`encode_i32_le` / `encode_i64_le` for `i32` / `i64` and `EncodeValid` (`codec`) for the
floating-point scalars. -/
theorem serialPack_final {T : Type} (inst : LeEncode T) (copy : core.marker.Copy T)
    (encode : T → Bytes) (width : Std.Usize)
    (hcodec : EncodeValid (encodeOf inst) encode width.val ∨
      (∃ _ : T = Std.I32, HEq inst (LeEncode.mk encode_i32_le) ∧ HEq encode encodeI32 ∧
        width.val = 4) ∨
      (∃ _ : T = Std.I64, HEq inst (LeEncode.mk encode_i64_le) ∧ HEq encode encodeI64 ∧
        width.val = 8))
    (global extra : Slice Std.Usize) (values : Slice T) (allocOk : Bool)
    (f : ℕ → T) (hf : ∀ k (hk : k < values.length), values.val[k] = f k) :
    ∃ r, (do
      let rank ← validate_serial_rank global.len extra.len
      match rank with
      | .Err _ => ok (.error .invalidRank)
      | .Ok () =>
        let g ← FormatKernel.element_count global
        match g with
        | .Err _ => ok (.error .elementCount)
        | .Ok g =>
          let elements : Except SerialLayoutError Std.Usize ←
            if g.val = 0 ∨ 0 ∈ extra.val.map (·.val) then ok (.ok 0#usize) else do
            let e ← FormatKernel.element_count extra
            match e with
            | .Err _ => ok (.error .elementCount)
            | .Ok e =>
              let n ← checked_combined_elements g e
              match n with
              | .Err _ => ok (.error .globalElementLimit)
              | .Ok n => ok (.ok n)
          match elements with
          | .error err => ok (.error err)
          | .ok elements =>
            let bytes ← validate_serial_payload_bytes elements values.len width
            match bytes with
            | .Ok bytes => ok (.ok bytes)
            | .Err .SliceLengthMismatch => ok (.error .sliceLengthMismatch)
            | .Err _ => ok (.error .serialPayloadBytes) :
          Result (Except SerialLayoutError Std.Usize)) = ok r ∧
      r.map (·.val) = serialHdf5Layout Usize.max Isize.max.toNat (global.val.map (·.val))
        (extra.val.map (·.val)) values.length width.val ∧
      (match r with
      | .error err => ∀ pack, packSerialStage (.error err) allocOk pack = ok (.error (.layout err))
      | .ok bytes =>
        bytes.val = values.length * width.val ∧ bytes.val ≤ Isize.max.toNat ∧
        (allocOk = false → ∀ pack,
          packSerialStage (.ok bytes) false pack = ok (.error .allocationFailed)) ∧
        (allocOk = true → ∀ out : alloc.vec.Vec Std.U8, out.length = 0 →
          ∃ out', serial_pack inst copy values out = ok out' ∧
            packSerialStage (.ok bytes) true (fun _ => serial_pack inst copy values out) =
              ok (.ok out') ∧
            out'.length = bytes.val ∧
            vecBytes out' = serialPack encode f values.length)) := by
  have hc : EncodeValid (encodeOf inst) encode width.val := by
    rcases hcodec with h | ⟨rfl, h1, h2, hw⟩ | ⟨rfl, h1, h2, hw⟩
    · exact h
    · cases h1; cases h2; rw [hw]; exact encode_i32_le_valid
    · cases h1; cases h2; rw [hw]; exact encode_i64_le_valid
  obtain ⟨r, hr, hm⟩ := serial_layout_mirror_matches global extra values.len width
  have hlen : values.len.val = values.length := by simp
  rw [hlen] at hm
  refine ⟨r, hr, hm, ?_⟩
  cases r with
  | error err => intro pack; rfl
  | ok bytes =>
    have hm' : Except.ok bytes.val = serialHdf5Layout Usize.max Isize.max.toNat
        (global.val.map (·.val)) (extra.val.map (·.val)) values.len.val width.val := by
      rw [hlen]; exact hm
    obtain ⟨hbe, hle⟩ := serialHdf5Layout_ok_bounds global extra values.len width bytes hm'
    rw [hlen] at hbe
    refine ⟨hbe, hle, fun _ _ => rfl, fun _ out hout => ?_⟩
    have his := isize_max_toNat_le_usize_max
    obtain ⟨out', h, hl, hb⟩ := serial_pack_spec inst copy encode width.val hc values out
      (by rw [hout]; omega) f hf
    have he : vecBytes out = [] := by simp [vecBytes, List.length_eq_zero_iff.mp hout]
    exact ⟨out', h, by simp [packSerialStage, h], by omega, by rw [hb, he, List.nil_append]⟩

/-- `read_hdf5_serial`'s staged publication on every input (`usize` of either width):
`layout::<T>(global, extra, destination.len())` runs first (matching `serialHdf5Layout`), then
`try_vec_cap(bytes)` (`allocOk`), then the HDF5 open/validate/read/close closure (`hdf5Ok`); every
failing gate returns its error with `destination` unchanged without reading or unpacking `packed`.
Only when all three succeed does `serial_unpack` decode the `bytes`-byte `packed` buffer, writing
`serialRead decode packed WIDTH k` into slot `k` of `destination`. `IoElement::decode_le` is the
extracted `decode_i32_le` / `decode_i64_le` for `i32` / `i64` and `DecodeValid` (`codec`) for the
floating-point scalars. -/
theorem serialRead_final {T : Type} (inst : LeDecode T) (decode : Bytes → T) (width : Std.Usize)
    (hcodec : DecodeValid (decodeOf inst) decode width.val ∨
      (∃ _ : T = Std.I32, HEq inst (LeDecode.mk decode_i32_le) ∧ HEq decode decodeI32 ∧
        width.val = 4) ∨
      (∃ _ : T = Std.I64, HEq inst (LeDecode.mk decode_i64_le) ∧ HEq decode decodeI64 ∧
        width.val = 8))
    (global extra : Slice Std.Usize) (destination : Slice T) (allocOk hdf5Ok : Bool) :
    ∃ r, (do
      let rank ← validate_serial_rank global.len extra.len
      match rank with
      | .Err _ => ok (.error .invalidRank)
      | .Ok () =>
        let g ← FormatKernel.element_count global
        match g with
        | .Err _ => ok (.error .elementCount)
        | .Ok g =>
          let elements : Except SerialLayoutError Std.Usize ←
            if g.val = 0 ∨ 0 ∈ extra.val.map (·.val) then ok (.ok 0#usize) else do
            let e ← FormatKernel.element_count extra
            match e with
            | .Err _ => ok (.error .elementCount)
            | .Ok e =>
              let n ← checked_combined_elements g e
              match n with
              | .Err _ => ok (.error .globalElementLimit)
              | .Ok n => ok (.ok n)
          match elements with
          | .error err => ok (.error err)
          | .ok elements =>
            let bytes ← validate_serial_payload_bytes elements destination.len width
            match bytes with
            | .Ok bytes => ok (.ok bytes)
            | .Err .SliceLengthMismatch => ok (.error .sliceLengthMismatch)
            | .Err _ => ok (.error .serialPayloadBytes) :
          Result (Except SerialLayoutError Std.Usize)) = ok r ∧
      r.map (·.val) = serialHdf5Layout Usize.max Isize.max.toNat (global.val.map (·.val))
        (extra.val.map (·.val)) destination.length width.val ∧
      (match r with
      | .error err => ∀ unpack,
          readSerialStage (.error err) allocOk hdf5Ok destination unpack =
            ok (.error (.layout err), destination)
      | .ok bytes =>
        bytes.val = destination.length * width.val ∧ bytes.val ≤ Isize.max.toNat ∧
        (allocOk = false → ∀ unpack,
          readSerialStage (.ok bytes) false hdf5Ok destination unpack =
            ok (.error .allocationFailed, destination)) ∧
        (allocOk = true → hdf5Ok = false → ∀ unpack,
          readSerialStage (.ok bytes) true false destination unpack =
            ok (.error .hdf5, destination)) ∧
        (allocOk = true → hdf5Ok = true → ∀ packed : Slice Std.U8, packed.length = bytes.val →
          ∃ dst', serial_unpack inst packed width destination = ok dst' ∧
            readSerialStage (.ok bytes) true true destination
              (fun _ => serial_unpack inst packed width destination) = ok (.ok (), dst') ∧
            dst'.length = destination.length ∧
            ∀ k, k < destination.length →
              dst'.val[k]? = some (serialRead decode (toBytes packed) width.val k))) := by
  have hc : DecodeValid (decodeOf inst) decode width.val := by
    rcases hcodec with h | ⟨rfl, h1, h2, hw⟩ | ⟨rfl, h1, h2, hw⟩
    · exact h
    · cases h1; cases h2; rw [hw]; exact decode_i32_le_valid
    · cases h1; cases h2; rw [hw]; exact decode_i64_le_valid
  obtain ⟨r, hr, hm⟩ := serial_layout_mirror_matches global extra destination.len width
  have hlen : destination.len.val = destination.length := by simp
  rw [hlen] at hm
  refine ⟨r, hr, hm, ?_⟩
  cases r with
  | error err => intro unpack; rfl
  | ok bytes =>
    have hm' : Except.ok bytes.val = serialHdf5Layout Usize.max Isize.max.toNat
        (global.val.map (·.val)) (extra.val.map (·.val)) destination.len.val width.val := by
      rw [hlen]; exact hm
    obtain ⟨hbe, hle⟩ := serialHdf5Layout_ok_bounds global extra destination.len width bytes hm'
    rw [hlen] at hbe
    refine ⟨hbe, hle, fun _ _ => rfl, fun _ _ _ => rfl, fun _ _ packed hpacked => ?_⟩
    obtain ⟨dst', h, hv⟩ := serial_unpack_spec inst decode width hc packed destination (by omega)
    refine ⟨dst', h, by simp [readSerialStage, h], by simp [Slice.length, hv], fun k hk => ?_⟩
    rw [hv, List.getElem?_map, List.getElem?_range hk]
    rfl

/-! ## Scalar attributes and `validate_metadata` -/

open PencilSpec.Algorithm.Io.HeaderDecisions

/-- A one-element slice: the `&[value]` that `Metadata::matches_scalar` builds. -/
def one (x : Std.U64) : Slice Std.U64 := Slice.from [x] (by have := usize_max_ge; simp; omega)

/-- The empty slice: `validate_metadata`'s stored extra shape when none is expected. -/
def noExtra : Slice Std.U64 := Slice.from [] (by simp)

@[simp] theorem one_val (x : Std.U64) : (one x).val = [x] := Slice.from_val _ _

@[simp] theorem noExtra_val : noExtra.val = [] := Slice.from_val _ _

theorem scalar_matches_spec (read : Slice Std.U64) (expected : Std.U64) :
    scalar_matches read expected = ok (decide (read.val = [expected])) := by
  unfold scalar_matches
  rcases hv : read.val with _ | ⟨v, _ | ⟨b, rest⟩⟩
  · have hlen : ¬ Slice.len read = 1#usize := by
      intro h; have := congrArg UScalar.val h; simp [hv] at this
    simp [hlen]
  · have hlen : Slice.len read = 1#usize := UScalar.eq_of_val_eq (by simp [hv])
    have hidx : Slice.index_usize read 0#usize = ok v := by
      rw [slice_index_ok read 0#usize (by simp [hv])]; simp [hv]
    simp only [hlen, ↓reduceIte, hidx, bind_ok, List.cons.injEq, and_true]
  · have hlen : ¬ Slice.len read = 1#usize := by
      intro h; have := congrArg UScalar.val h; simp [hv] at this
    simp [hlen]

private theorem one_matches (x e : Std.U64) :
    scalar_matches (one x) e = ok (x.val == e.val) := by
  rw [scalar_matches_spec, one_val]
  congr 1
  by_cases h : x.val = e.val
  · simp [(u64_eq_iff x e).2 h]
  · simp [h, show x ≠ e from fun he => h (by rw [he])]

/-- The requested view of `validate_metadata<T>(dataset, global, extra)`. -/
def requestedOf (vglobal vextra : Slice Std.Usize) (vcode : Std.U64) (vwidth : Std.Usize) :
    Requested := ⟨vglobal.val.map (·.val), vextra.val.map (·.val), vcode.val, vwidth.val⟩

private theorem slice_one_matches (s : Slice Std.U64) (x e : Std.U64) (hs : s.val = [x]) :
    scalar_matches s e = ok (x.val == e.val) := by
  rw [scalar_matches_spec, hs]
  congr 1
  by_cases h : x.val = e.val
  · simp [(u64_eq_iff x e).2 h]
  · simp [h, show x ≠ e from fun he => h (by rw [he])]

/-- `hdf5_schema::Metadata::matches_view` (called by `hdf5_io::read_schema_metadata` on
`Metadata::expected` with the five 1-element scalar slices) staged in Rust's short-circuit `&&`
order: `Version`, `Rank`, `TypeCode`, `Width`, `ExtraRank`. Each later `scalar_matches` runs only
after every earlier attribute matched; every `false` branch equals `Attributes.matchesView = false`
independently of later attributes, and the final branch equals `Attributes.matchesView`. -/
theorem matchesView_final (version : Slice Std.U64) (ver : Std.U64) (hv : version.val = [ver])
    (vglobal vextra : Slice Std.Usize) (vcode : Std.U64) (vwidth : Std.Usize) :
    ∃ v, scalar_matches version 4#u64 = ok v ∧
      (v = false → ∀ commit rank code width extraRank shapesOk,
        Attributes.matchesView ⟨ver.val, commit, rank, code, width, extraRank, shapesOk⟩
          (requestedOf vglobal vextra vcode vwidth) = false) ∧
      (v = true → ∀ (rank : Slice Std.U64) (rv : Std.U64), rank.val = [rv] →
        ∃ r, scalar_matches rank (UScalar.cast .U64 vglobal.len) = ok r ∧
          (r = false → ∀ commit code width extraRank shapesOk,
            Attributes.matchesView ⟨ver.val, commit, rv.val, code, width, extraRank, shapesOk⟩
              (requestedOf vglobal vextra vcode vwidth) = false) ∧
          (r = true → ∀ (code : Slice Std.U64) (cv : Std.U64), code.val = [cv] →
            ∃ c, scalar_matches code vcode = ok c ∧
              (c = false → ∀ commit width extraRank shapesOk,
                Attributes.matchesView ⟨ver.val, commit, rv.val, cv.val, width, extraRank, shapesOk⟩
                  (requestedOf vglobal vextra vcode vwidth) = false) ∧
              (c = true → ∀ (width : Slice Std.U64) (wv : Std.U64), width.val = [wv] →
                ∃ w, scalar_matches width (UScalar.cast .U64 vwidth) = ok w ∧
                  (w = false → ∀ commit extraRank shapesOk,
                    Attributes.matchesView ⟨ver.val, commit, rv.val, cv.val, wv.val, extraRank, shapesOk⟩
                      (requestedOf vglobal vextra vcode vwidth) = false) ∧
                  (w = true → ∀ (extraRank : Slice Std.U64) (ev : Std.U64), extraRank.val = [ev] →
                    ∃ e, scalar_matches extraRank (UScalar.cast .U64 vextra.len) = ok e ∧
                      ∀ commit shapesOk,
                        e = Attributes.matchesView
                          ⟨ver.val, commit, rv.val, cv.val, wv.val, ev.val, shapesOk⟩
                          (requestedOf vglobal vextra vcode vwidth))))) := by
  refine ⟨ver.val == 4, slice_one_matches version ver 4#u64 hv, ?_, ?_⟩
  · intro hf commit rank code width extraRank shapesOk
    simp [Attributes.matchesView, requestedOf, hf]
  · intro hv4 rank rv hr
    have hrm : scalar_matches rank (UScalar.cast .U64 vglobal.len) = ok (rv.val == vglobal.length) := by
      simpa [cast_u64_val, Slice.len_val] using slice_one_matches rank rv (UScalar.cast .U64 vglobal.len) hr
    refine ⟨rv.val == vglobal.length, hrm, ?_, ?_⟩
    · intro hf commit code width extraRank shapesOk
      simp [Attributes.matchesView, requestedOf, hf]
    · intro hr' code cv hc
      refine ⟨cv.val == vcode.val, slice_one_matches code cv vcode hc, ?_, ?_⟩
      · intro hf commit width extraRank shapesOk
        simp [Attributes.matchesView, requestedOf, hf]
      · intro hc' width wv hw
        have hwm : scalar_matches width (UScalar.cast .U64 vwidth) = ok (wv.val == vwidth.val) := by
          simpa [cast_u64_val] using slice_one_matches width wv (UScalar.cast .U64 vwidth) hw
        refine ⟨wv.val == vwidth.val, hwm, ?_, ?_⟩
        · intro hf commit extraRank shapesOk
          simp [Attributes.matchesView, requestedOf, hf]
        · intro hw' extraRank ev he
          have hem : scalar_matches extraRank (UScalar.cast .U64 vextra.len) = ok (ev.val == vextra.length) := by
            simpa [cast_u64_val, Slice.len_val] using
              slice_one_matches extraRank ev (UScalar.cast .U64 vextra.len) he
          refine ⟨ev.val == vextra.length, hem, ?_⟩
          intro commit shapesOk
          simp [Attributes.matchesView, requestedOf, Slice.length, hv4, hr', hc', hw']

/-- `shape_bytes_fit` on every input. -/
theorem shape_bytes_fit_spec (elements : Option Std.U64) (bytes_rule : Bool) (width : Std.U64) :
    shape_bytes_fit elements bytes_rule width =
      ok (if bytes_rule ∧ width.val = 0 then true else match elements with
        | none => false
        | some e => !bytes_rule || decide (e.val * width.val ≤ U64.max)) := by
  unfold shape_bytes_fit
  have hw : (width = 0#u64) ↔ width.val = 0 := by rw [u64_eq_iff]; rfl
  cases bytes_rule <;> cases elements
  · simp
  · simp
  · by_cases h0 : width.val = 0 <;> simp [hw, h0]
  · rename_i e
    by_cases h0 : width.val = 0
    · simp [hw, h0]
    · have hm := U64.checked_mul_bv_spec e width
      simp only [hw, h0, and_false, ite_false, Bool.not_true, Bool.false_or, lift, bind_ok]
      cases hc : U64.checked_mul e width with
      | none => rw [hc] at hm; simp [core.option.Option.is_some]; omega
      | some z => rw [hc] at hm; simp [core.option.Option.is_some]; omega

/-- Non-native Rust error returned by `serial_hdf5::read_attribute`:
`sizeLimit` when `native_shape` rejects an HDF5 `hsize_t` extent outside `usize` (`usize::try_from`,
before `attribute_length`), and `metadataMismatch` when the attribute is missing, `attribute_length`
rejects its rank/length, or its HDF5 datatype is not `u64`. -/
inductive AttrReadError where
  | sizeLimit
  | metadataMismatch
  deriving DecidableEq

/-- Maps `AttrReadError` to the corresponding `HeaderDecisions.Check` failure (`Failure.sizeLimit`
or `Failure.metadataMismatch`). -/
def AttrReadError.toFailure : AttrReadError → PencilSpec.Spec.Io.IoPersistence.Failure
  | .sizeLimit => .sizeLimit
  | .metadataMismatch => .metadataMismatch

/-- One `serial_hdf5::read_attribute` `?` gate in `validate_metadata`: when `read_attribute`
returns a Rust error (`read = .error err`), `validate_metadata` returns `SizeLimit` (when
`native_shape` fails `usize::try_from`) or `MetadataMismatch` (missing attribute, `attribute_length`
rejection, or non-`u64` datatype) immediately without reading later attributes or calling later
kernels; only on `.ok a` does `next a` run. -/
def attrReadStage {α : Type} (read : Except AttrReadError α) (next : α → Check) : Check :=
  match read with
  | .error err => .error (.failed err.toFailure)
  | .ok a => next a

/-- `serial_hdf5::validate_metadata<T>(dataset, global, extra)` staged branch-by-branch in Rust's
exact read/check order: every `read_attribute` call (`verRead`, `codeRead`, `rankRead`,
`widthRead`, `extraRankRead`, `commitRead`, `extraRead` when `0 < vextra.length`, `globalRead`,
`gridRead`, `permRead`) is staged through `attrReadStage` at its exact call site, returning
`SizeLimit` (`AttrReadError.sizeLimit` when `native_shape` fails `usize::try_from`) or
`MetadataMismatch` (`AttrReadError.metadataMismatch` for missing attribute, `attribute_length`
rejection, or non-`u64` datatype — including a `u32`-typed retired code before
`check_retired_scalar`) without binding later attributes or running later kernels. Only on `.ok`
does each attribute value enter scope: `verRead` (`version.val = [ver]` from `read_len = Some 1`)
and `codeRead` precede `check_retired_scalar`; `rankRead`, `widthRead`, `extraRankRead`, and
`commitRead` are each bound only on the branch that reaches them; when `0 < vextra.length`,
`extraRead` runs before `same_extents`, and when `vextra.length = 0`, `attr_exists` (`extraExists`)
runs without calling `read_attribute`; then `globalRead`, `gridRead`, and `permRead` are staged in
left-to-right order before `metadata_acceptance`. Every rejected branch after scalar reads succeed
(including `MetadataMismatch` at shape read gates as `shapesOk = false`) and the success branch
equal `Attributes.readSerial`. -/
theorem readSerial_final (vglobal vextra : Slice Std.Usize) (vcode : Std.U64) (vwidth : Std.Usize)
    (verRead : Except AttrReadError Std.U64) :
    (∀ err, verRead = .error err → ∀ next, attrReadStage verRead next = .error (.failed err.toFailure)) ∧
    (∀ ver : Std.U64, verRead = .ok ver → ∀ version : Slice Std.U64, version.val = [ver] →
      (∀ next, attrReadStage verRead next = next ver) ∧
      ∀ codeRead : Except AttrReadError Std.U64,
        (∀ err, codeRead = .error err → ∀ next, attrReadStage codeRead next = .error (.failed err.toFailure)) ∧
        (∀ code : Std.U64, codeRead = .ok code →
          (∀ next, attrReadStage codeRead next = next code) ∧
          ∃ rw k,
            FormatKernel.retired_scalar_width code = ok rw ∧
            check_retired_scalar version rw.isSome = ok k ∧
            (∀ e, k = .Err e → ∀ rank width extraRank commit shapesOk,
              Attributes.readSerial ⟨ver.val, commit, rank, code.val, width, extraRank, shapesOk⟩
                (requestedOf vglobal vextra vcode vwidth) = .error (.unsupportedScalar code.val)) ∧
            (k = .Ok false → ∀ rank width extraRank commit shapesOk,
              Attributes.readSerial ⟨ver.val, commit, rank, code.val, width, extraRank, shapesOk⟩
                (requestedOf vglobal vextra vcode vwidth) = .error (.failed .metadataMismatch)) ∧
            (k = .Ok true → ∀ rankRead : Except AttrReadError Std.U64,
              (∀ err, rankRead = .error err → ∀ next, attrReadStage rankRead next = .error (.failed err.toFailure)) ∧
              (∀ rank : Std.U64, rankRead = .ok rank →
                (∀ next, attrReadStage rankRead next = next rank) ∧
                ∃ r, scalar_matches (one rank) (UScalar.cast .U64 vglobal.len) = ok r ∧
                  (r = false → ∀ width extraRank commit shapesOk,
                    Attributes.readSerial ⟨ver.val, commit, rank.val, code.val, width, extraRank, shapesOk⟩
                      (requestedOf vglobal vextra vcode vwidth) = .error (.failed .metadataMismatch)) ∧
                  (r = true →
                    ∃ c, scalar_matches (one code) vcode = ok c ∧
                      (c = false → ∀ width extraRank commit shapesOk,
                        Attributes.readSerial ⟨ver.val, commit, rank.val, code.val, width, extraRank, shapesOk⟩
                          (requestedOf vglobal vextra vcode vwidth) = .error (.failed .metadataMismatch)) ∧
                      (c = true → ∀ widthRead : Except AttrReadError Std.U64,
                        (∀ err, widthRead = .error err → ∀ next, attrReadStage widthRead next = .error (.failed err.toFailure)) ∧
                        (∀ width : Std.U64, widthRead = .ok width →
                          (∀ next, attrReadStage widthRead next = next width) ∧
                          ∃ w, scalar_matches (one width) (UScalar.cast .U64 vwidth) = ok w ∧
                            (w = false → ∀ extraRank commit shapesOk,
                              Attributes.readSerial ⟨ver.val, commit, rank.val, code.val, width.val, extraRank, shapesOk⟩
                                (requestedOf vglobal vextra vcode vwidth) = .error (.failed .metadataMismatch)) ∧
                            (w = true → ∀ extraRankRead : Except AttrReadError Std.U64,
                              (∀ err, extraRankRead = .error err → ∀ next, attrReadStage extraRankRead next = .error (.failed err.toFailure)) ∧
                              (∀ extraRank : Std.U64, extraRankRead = .ok extraRank →
                                (∀ next, attrReadStage extraRankRead next = next extraRank) ∧
                                ∃ e, scalar_matches (one extraRank) (UScalar.cast .U64 vextra.len) = ok e ∧
                                  (e = false → ∀ commit shapesOk,
                                    Attributes.readSerial ⟨ver.val, commit, rank.val, code.val, width.val, extraRank.val, shapesOk⟩
                                      (requestedOf vglobal vextra vcode vwidth) = .error (.failed .metadataMismatch)) ∧
                                  (e = true → ∀ commitRead : Except AttrReadError Std.U64,
                                    (∀ err, commitRead = .error err → ∀ next, attrReadStage commitRead next = .error (.failed err.toFailure)) ∧
                                    (∀ commit : Std.U64, commitRead = .ok commit →
                                      (∀ next, attrReadStage commitRead next = next commit) ∧
                                      ∃ s, SchemaKernel.commit_state commit = ok s ∧
                                        (s ≠ .Complete → ∀ shapesOk,
                                          Attributes.readSerial ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, shapesOk⟩
                                            (requestedOf vglobal vextra vcode vwidth) =
                                            match s with
                                            | .Incomplete => .error (.failed .incompleteFile)
                                            | .Invalid => .error (.failed .invalidFile)
                                            | .Complete => .ok ()) ∧
                                        (s = .Complete →
                                          let afterExtra (stored : Slice Std.U64) : Prop :=
                                            ∀ globalRead : Except AttrReadError (Slice Std.U64),
                                              (∀ err, globalRead = .error err →
                                                (∀ next, attrReadStage globalRead next = .error (.failed err.toFailure)) ∧
                                                (err = .metadataMismatch →
                                                  Attributes.readSerial ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                                                    (requestedOf vglobal vextra vcode vwidth) = .error (.failed .metadataMismatch))) ∧
                                              (∀ global : Slice Std.U64, globalRead = .ok global →
                                                (∀ next, attrReadStage globalRead next = next global) ∧
                                                ∀ gridRead : Except AttrReadError (Slice Std.U64),
                                                  (∀ err, gridRead = .error err →
                                                    (∀ next, attrReadStage gridRead next = .error (.failed err.toFailure)) ∧
                                                    (err = .metadataMismatch →
                                                      Attributes.readSerial ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                                                        (requestedOf vglobal vextra vcode vwidth) = .error (.failed .metadataMismatch))) ∧
                                                  (∀ grid : Slice Std.U64, gridRead = .ok grid →
                                                    (∀ next, attrReadStage gridRead next = next grid) ∧
                                                    ∀ permRead : Except AttrReadError (Slice Std.U64),
                                                      (∀ err, permRead = .error err →
                                                        (∀ next, attrReadStage permRead next = .error (.failed err.toFailure)) ∧
                                                        (err = .metadataMismatch →
                                                          Attributes.readSerial ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                                                            (requestedOf vglobal vextra vcode vwidth) = .error (.failed .metadataMismatch))) ∧
                                                      (∀ perm : Slice Std.U64, permRead = .ok perm →
                                                        (∀ next, attrReadStage permRead next = next perm) ∧
                                                        ∃ ec bf,
                                                          FormatKernel.element_count_u64_two global stored = ok ec ∧
                                                          shape_bytes_fit ec false (UScalar.cast .U64 vwidth) = ok bf ∧
                                                          (bf = false →
                                                            Attributes.readSerial ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                                                              (requestedOf vglobal vextra vcode vwidth) = .error (.failed .metadataMismatch)) ∧
                                                          (bf = true →
                                                            ∃ vs, FormatKernel.valid_shape global = ok vs ∧
                                                              (vs = false →
                                                                Attributes.readSerial ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                                                                  (requestedOf vglobal vextra vcode vwidth) = .error (.failed .metadataMismatch)) ∧
                                                              (vs = true →
                                                                ∃ gs, SchemaKernel.same_extents global vglobal = ok gs ∧
                                                                  (gs = false →
                                                                    Attributes.readSerial ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                                                                      (requestedOf vglobal vextra vcode vwidth) = .error (.failed .metadataMismatch)) ∧
                                                                  (gs = true →
                                                                    ∃ xs, SchemaKernel.same_extents stored vextra = ok xs ∧
                                                                      (xs = false →
                                                                        Attributes.readSerial ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                                                                          (requestedOf vglobal vextra vcode vwidth) = .error (.failed .metadataMismatch)) ∧
                                                                      (xs = true →
                                                                        ∃ g, SchemaKernel.check_writer_grid grid vglobal.len = ok g ∧
                                                                          (g ≠ .Ok () →
                                                                            Attributes.readSerial ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                                                                              (requestedOf vglobal vextra vcode vwidth) = .error (.failed .metadataMismatch)) ∧
                                                                          (g = .Ok () →
                                                                            ∃ p, FormatKernel.is_permutation perm vglobal.len = ok p ∧
                                                                              Attributes.readSerial ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, p⟩
                                                                                (requestedOf vglobal vextra vcode vwidth) =
                                                                                if p then .ok () else .error (.failed .metadataMismatch)))))))))
                                          (0 < vextra.length →
                                            ∀ extraRead : Except AttrReadError (Slice Std.U64),
                                              (∀ err, extraRead = .error err →
                                                (∀ next, attrReadStage extraRead next = .error (.failed err.toFailure)) ∧
                                                (err = .metadataMismatch →
                                                  Attributes.readSerial ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                                                    (requestedOf vglobal vextra vcode vwidth) = .error (.failed .metadataMismatch))) ∧
                                              (∀ extraAttr : Slice Std.U64, extraRead = .ok extraAttr →
                                                (∀ next, attrReadStage extraRead next = next extraAttr) ∧
                                                ∃ x, SchemaKernel.same_extents extraAttr vextra = ok x ∧
                                                  (x = false →
                                                    Attributes.readSerial ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                                                      (requestedOf vglobal vextra vcode vwidth) = .error (.failed .metadataMismatch)) ∧
                                                  (x = true → afterExtra extraAttr))) ∧
                                          (vextra.length = 0 →
                                            ∀ extraExists : Bool,
                                              (extraExists = true →
                                                Attributes.readSerial ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                                                  (requestedOf vglobal vextra vcode vwidth) = .error (.failed .metadataMismatch)) ∧
                                              (extraExists = false → afterExtra noExtra)))))))))))))) := by
  refine ⟨fun err h next => by rw [h]; rfl, fun ver hver version hv => ⟨fun next => by rw [hver]; rfl, fun codeRead => ?_⟩⟩
  refine ⟨fun err h next => by rw [h]; rfl, fun code hcode => ⟨fun next => by rw [hcode]; rfl, ?_⟩⟩
  obtain ⟨rw, k, hrw, hk, hkv⟩ := IoDecisionsRefinement.hdf5Retired_final version code
  rw [hv] at hkv
  simp only [PencilSpec.Algorithm.Io.IoFormat.hdf5Retired] at hkv
  refine ⟨rw, k, hrw, hk, ?_, ?_, ?_⟩
  · intro e he rank width extraRank commit shapesOk
    rw [he] at hkv
    have hb : (ver.val == 4 && (PencilSpec.Algorithm.Io.IoFormat.retired.lookup code.val).isSome) = true := by
      cases h1 : (ver.val == 4) <;> cases h2 : (PencilSpec.Algorithm.Io.IoFormat.retired.lookup code.val).isSome <;>
        simp only [h1, h2, Bool.false_and, Bool.true_and, ↓reduceIte] at hkv ⊢ <;>
        cases hkv
    unfold Attributes.readSerial require
    rw [hb]; rfl
  · intro hf rank width extraRank commit shapesOk
    rw [hf] at hkv
    have h4 : (ver.val == 4) = false := by
      cases h1 : (ver.val == 4) <;> cases h2 : (PencilSpec.Algorithm.Io.IoFormat.retired.lookup code.val).isSome <;>
        simp only [h1, h2, Bool.false_and, Bool.true_and, ↓reduceIte] at hkv ⊢ <;>
        cases hkv
    unfold Attributes.readSerial Attributes.matchesView requestedOf require
    simp only [h4, Bool.false_and, Bool.not_false, ↓reduceIte]; rfl
  · intro ht rankRead
    refine ⟨fun err h next => by rw [h]; rfl, fun rank hrank => ⟨fun next => by rw [hrank]; rfl, ?_⟩⟩
    rw [ht] at hkv
    have h4 : (ver.val == 4) = true := by
      cases h1 : (ver.val == 4) <;> cases h2 : (PencilSpec.Algorithm.Io.IoFormat.retired.lookup code.val).isSome <;>
        simp only [h1, h2, Bool.false_and, Bool.true_and, ↓reduceIte] at hkv ⊢ <;>
        cases hkv
    have hnr : (PencilSpec.Algorithm.Io.IoFormat.retired.lookup code.val).isSome = false := by
      cases h2 : (PencilSpec.Algorithm.Io.IoFormat.retired.lookup code.val).isSome
      · rfl
      · simp only [h4, h2, Bool.true_and, ↓reduceIte] at hkv
        cases hkv
    have hrm : scalar_matches (one rank) (UScalar.cast .U64 vglobal.len) = ok (rank.val == vglobal.length) := by
      simpa [cast_u64_val, Slice.len_val] using one_matches rank (UScalar.cast .U64 vglobal.len)
    refine ⟨rank.val == vglobal.length, hrm, ?_, ?_⟩
    · intro hf width extraRank commit shapesOk
      unfold Attributes.readSerial Attributes.matchesView requestedOf require
      simp only [List.length_map, Slice.length] at hf ⊢
      rw [h4, hnr, hf]; rfl
    · intro hr
      refine ⟨code.val == vcode.val, one_matches code vcode, ?_, ?_⟩
      · intro hf width extraRank commit shapesOk
        unfold Attributes.readSerial Attributes.matchesView requestedOf require
        simp only [List.length_map, Slice.length] at hr ⊢
        rw [h4, hnr, hr, hf]; rfl
      · intro hc widthRead
        refine ⟨fun err h next => by rw [h]; rfl, fun width hwidth => ⟨fun next => by rw [hwidth]; rfl, ?_⟩⟩
        have hwm : scalar_matches (one width) (UScalar.cast .U64 vwidth) = ok (width.val == vwidth.val) := by
          simpa [cast_u64_val] using one_matches width (UScalar.cast .U64 vwidth)
        refine ⟨width.val == vwidth.val, hwm, ?_, ?_⟩
        · intro hf extraRank commit shapesOk
          unfold Attributes.readSerial Attributes.matchesView requestedOf require
          simp only [List.length_map, Slice.length] at hr ⊢
          rw [h4, hnr, hr, hc, hf]; rfl
        · intro hw extraRankRead
          refine ⟨fun err h next => by rw [h]; rfl, fun extraRank her => ⟨fun next => by rw [her]; rfl, ?_⟩⟩
          have hem : scalar_matches (one extraRank) (UScalar.cast .U64 vextra.len) = ok (extraRank.val == vextra.length) := by
            simpa [cast_u64_val, Slice.len_val] using one_matches extraRank (UScalar.cast .U64 vextra.len)
          refine ⟨extraRank.val == vextra.length, hem, ?_, ?_⟩
          · intro hf commit shapesOk
            unfold Attributes.readSerial Attributes.matchesView requestedOf require
            simp only [List.length_map, Slice.length] at hr hf ⊢
            rw [h4, hnr, hr, hc, hw, hf]; rfl
          · intro he commitRead
            refine ⟨fun err h next => by rw [h]; rfl, fun commit hcommit => ⟨fun next => by rw [hcommit]; rfl, ?_⟩⟩
            obtain ⟨s, hs, hacc⟩ := IoDecisionsRefinement.acceptCommit_hdf5_final commit
            have hhead : ∀ shapesOk,
                Attributes.readSerial ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, shapesOk⟩
                  (requestedOf vglobal vextra vcode vwidth) =
                (do acceptCommit commit.val; require shapesOk (.failed .metadataMismatch)) := by
              intro shapesOk
              unfold Attributes.readSerial Attributes.matchesView requestedOf require
              simp only [List.length_map, Slice.length] at hr he ⊢
              rw [h4, hnr, hr, hc, hw, he]; rfl
            refine ⟨s, hs, ?_, ?_⟩
            · intro hne shapesOk
              rw [hhead shapesOk, hacc]
              cases s with
              | Complete => exact absurd rfl hne
              | Incomplete => rfl
              | Invalid => rfl
            · intro hcomp
              have hshapes : ∀ shapesOk,
                  Attributes.readSerial ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, shapesOk⟩
                    (requestedOf vglobal vextra vcode vwidth) =
                  if shapesOk then .ok () else .error (.failed .metadataMismatch) := by
                intro shapesOk
                rw [hhead shapesOk, hacc, hcomp]
                cases shapesOk <;> rfl
              dsimp only
              have hafter : ∀ stored : Slice Std.U64,
                  ∀ globalRead : Except AttrReadError (Slice Std.U64),
                    (∀ err, globalRead = .error err →
                      (∀ next, attrReadStage globalRead next = .error (.failed err.toFailure)) ∧
                      (err = .metadataMismatch →
                        Attributes.readSerial ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                          (requestedOf vglobal vextra vcode vwidth) = .error (.failed .metadataMismatch))) ∧
                    (∀ global : Slice Std.U64, globalRead = .ok global →
                      (∀ next, attrReadStage globalRead next = next global) ∧
                      ∀ gridRead : Except AttrReadError (Slice Std.U64),
                        (∀ err, gridRead = .error err →
                          (∀ next, attrReadStage gridRead next = .error (.failed err.toFailure)) ∧
                          (err = .metadataMismatch →
                            Attributes.readSerial ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                              (requestedOf vglobal vextra vcode vwidth) = .error (.failed .metadataMismatch))) ∧
                        (∀ grid : Slice Std.U64, gridRead = .ok grid →
                          (∀ next, attrReadStage gridRead next = next grid) ∧
                          ∀ permRead : Except AttrReadError (Slice Std.U64),
                            (∀ err, permRead = .error err →
                              (∀ next, attrReadStage permRead next = .error (.failed err.toFailure)) ∧
                              (err = .metadataMismatch →
                                Attributes.readSerial ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                                  (requestedOf vglobal vextra vcode vwidth) = .error (.failed .metadataMismatch))) ∧
                            (∀ perm : Slice Std.U64, permRead = .ok perm →
                              (∀ next, attrReadStage permRead next = next perm) ∧
                              ∃ ec bf,
                                FormatKernel.element_count_u64_two global stored = ok ec ∧
                                shape_bytes_fit ec false (UScalar.cast .U64 vwidth) = ok bf ∧
                                (bf = false →
                                  Attributes.readSerial ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                                    (requestedOf vglobal vextra vcode vwidth) = .error (.failed .metadataMismatch)) ∧
                                (bf = true →
                                  ∃ vs, FormatKernel.valid_shape global = ok vs ∧
                                    (vs = false →
                                      Attributes.readSerial ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                                        (requestedOf vglobal vextra vcode vwidth) = .error (.failed .metadataMismatch)) ∧
                                    (vs = true →
                                      ∃ gs, SchemaKernel.same_extents global vglobal = ok gs ∧
                                        (gs = false →
                                          Attributes.readSerial ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                                            (requestedOf vglobal vextra vcode vwidth) = .error (.failed .metadataMismatch)) ∧
                                        (gs = true →
                                          ∃ xs, SchemaKernel.same_extents stored vextra = ok xs ∧
                                            (xs = false →
                                              Attributes.readSerial ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                                                (requestedOf vglobal vextra vcode vwidth) = .error (.failed .metadataMismatch)) ∧
                                            (xs = true →
                                              ∃ g, SchemaKernel.check_writer_grid grid vglobal.len = ok g ∧
                                                (g ≠ .Ok () →
                                                  Attributes.readSerial ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                                                    (requestedOf vglobal vextra vcode vwidth) = .error (.failed .metadataMismatch)) ∧
                                                (g = .Ok () →
                                                  ∃ p, FormatKernel.is_permutation perm vglobal.len = ok p ∧
                                                    Attributes.readSerial ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, p⟩
                                                      (requestedOf vglobal vextra vcode vwidth) =
                                                      if p then .ok () else .error (.failed .metadataMismatch))))))))) := by
                intro stored globalRead
                refine ⟨fun err h => ⟨fun next => by rw [h]; rfl, fun _ => hshapes false⟩,
                  fun global hglobal => ⟨fun next => by rw [hglobal]; rfl, fun gridRead => ?_⟩⟩
                refine ⟨fun err h => ⟨fun next => by rw [h]; rfl, fun _ => hshapes false⟩,
                  fun grid hgrid => ⟨fun next => by rw [hgrid]; rfl, fun permRead => ?_⟩⟩
                refine ⟨fun err h => ⟨fun next => by rw [h]; rfl, fun _ => hshapes false⟩,
                  fun perm hperm => ⟨fun next => by rw [hperm]; rfl, ?_⟩⟩
                obtain ⟨-, ec, hec, -⟩ := FormatKernelRefinement.element_count_u64_two_refines_spec global stored
                refine ⟨ec, _, hec, shape_bytes_fit_spec ec false (UScalar.cast .U64 vwidth),
                  fun _ => hshapes false, fun _ => ?_⟩
                obtain ⟨vs, hvs, -⟩ := wp_spec_to_exists (FormatKernelRefinement.valid_shape_spec global)
                refine ⟨vs, hvs, fun _ => hshapes false, fun _ =>
                  ⟨_, (SchemaKernelRefinement.same_extents_iff global vglobal).1,
                    fun _ => hshapes false, fun _ =>
                  ⟨_, (SchemaKernelRefinement.same_extents_iff stored vextra).1,
                    fun _ => hshapes false, fun _ => ?_⟩⟩⟩
                obtain ⟨g, hg, -⟩ :=
                  SchemaKernelRefinement.check_writer_grid_refines_both_backends grid vglobal.len
                refine ⟨g, hg, fun _ => hshapes false, fun _ =>
                  ⟨_, FormatKernelRefinement.is_permutation_refines_spec perm vglobal.len, hshapes _⟩⟩
              refine ⟨fun _ extraRead => ?_, fun _ extraExists => ⟨fun _ => hshapes false, fun _ => hafter noExtra⟩⟩
              refine ⟨fun err h => ⟨fun next => by rw [h]; rfl, fun _ => hshapes false⟩,
                fun extraAttr hextra => ⟨fun next => by rw [hextra]; rfl,
                  _, (SchemaKernelRefinement.same_extents_iff extraAttr vextra).1,
                  fun _ => hshapes false, fun _ => hafter extraAttr⟩⟩

/-! ## Writer provenance (`valid_writer_provenance`) -/

/-- `hdf5_schema::valid_writer_provenance(grid, permutation, n)` on the inputs its callers pass
(`permutation.len() = n` from `Attribute::read_len` / `attribute_length`, and `n ≤ 1024`):
`check_writer_grid(grid, n)` runs first; when it returns `Err`, `valid_writer_provenance`
short-circuits to `false` without calling `is_permutation`; when it returns `Ok ()`,
`is_permutation(permutation, n)` returns `checkAxes n [] permutation` (#445 final). -/
theorem checkAxes_final (grid values : Slice Std.U64) (n : Std.Usize)
    (len : values.length = n.val) (bound : n.val ≤ 1024) :
    ∃ g res,
      SchemaKernel.check_writer_grid grid n = ok g ∧
      (match g with
      | .Err _ => res = false
      | .Ok () => FormatKernel.is_permutation values n = ok res ∧
          res = checkAxes n.val [] (values.val.map (·.val))) ∧
      res = ((g matches .Ok ()) && checkAxes n.val [] (values.val.map (·.val))) := by
  obtain ⟨g, hg, -⟩ := SchemaKernelRefinement.check_writer_grid_refines_both_backends grid n
  cases g with
  | Err e => exact ⟨.Err e, false, hg, rfl, rfl⟩
  | Ok u =>
    cases u
    have hp := FormatKernelRefinement.is_permutation_refines_spec values n
    have hl : (values.val.map (·.val)).length = n.val := by simpa [Slice.length] using len
    have hchk : PencilSpec.Algorithm.Io.IoFormat.isPermutationImpl n.val (values.val.map (·.val)) =
        checkAxes n.val [] (values.val.map (·.val)) := by
      unfold PencilSpec.Algorithm.Io.IoFormat.isPermutationImpl
      simp [hl, bound]
    rw [hchk] at hp
    exact ⟨.Ok (), checkAxes n.val [] (values.val.map (·.val)), hg, ⟨hp, rfl⟩, rfl⟩

/-! ## Leaf metadata acceptance -/

open PencilSpec.Algorithm.Io.IoSession.Hdf5TreeWalk (Metadata ValidLeafMetadata)
open PencilSpec.Spec.Io.IoPersistence (ZeroFirstCheckedProductSpec)

private theorem zeroFirst_some_iff (dims : List ℕ) :
    (∃ n, ZeroFirstCheckedProductSpec U64.max dims (some n)) ↔ dims.prod < 2 ^ 64 := by
  have hmax : U64.max = 2 ^ 64 - 1 := u64_max_eq
  unfold ZeroFirstCheckedProductSpec
  by_cases h0 : 0 ∈ dims
  · simp [h0, List.prod_eq_zero h0]
  · by_cases hp : dims.prod ≤ U64.max
    · simp [h0, hp]; omega
    · simp [h0, hp]; omega

private theorem bytes_fit_iff (ec : Option Std.U64) (L : List ℕ) (w : ℕ)
    (hzf : ec.map (·.val) = if 0 ∈ L then some 0 else if L.prod ≤ U64.max then some L.prod
      else none) :
    (if true = true ∧ w = 0 then true else match (generalizing := false) ec with
      | none => false
      | some e => !true || decide (e.val * w ≤ U64.max)) = decide (L.prod * w < 2 ^ 64) := by
  have hmax : U64.max = 2 ^ 64 - 1 := u64_max_eq
  by_cases hw0 : w = 0
  · simp [hw0]
  · simp only [true_and, hw0, ite_false, Bool.not_true, Bool.false_or]
    by_cases h0 : 0 ∈ L
    · simp only [h0, ↓reduceIte] at hzf
      cases ec with
      | none => cases hzf
      | some e => simp at hzf; simp [hzf, List.prod_eq_zero h0]
    · simp only [h0, ↓reduceIte] at hzf
      by_cases hpl : L.prod ≤ U64.max
      · simp only [hpl, ↓reduceIte] at hzf
        cases ec with
        | none => cases hzf
        | some e => simp at hzf; simp [hzf]; omega
      · simp only [hpl, ↓reduceIte] at hzf
        cases ec with
        | none =>
          have : L.prod * 1 ≤ L.prod * w := Nat.mul_le_mul_left L.prod (Nat.pos_of_ne_zero hw0)
          simp only [Bool.false_eq, decide_eq_false_iff_not, not_lt]; omega
        | some e => cases hzf

/-- `metadata_acceptance` under the catalog's byte rule (`ShapeRule::Bytes`, version-only
expectations, so the shape comparisons hold): `shape_bytes_fit` of the zero-first element count and
the scalar width, `combined_rank_in_range` of the global and extra ranks, `valid_shape`,
`check_writer_grid` and `is_permutation` on the spatial rank. `ValidLeafMetadata` holds exactly
when they all accept and the version, marker, scalar, extra-attribute (validated before
`metadata_acceptance` in `finish_schema_shapes`), native-shape and datatype conditions hold. -/
theorem ValidLeafMetadata_final (m : Metadata) (global extra grid perm : Slice Std.U64)
    (width : Std.U64)
    (hg : m.global = global.val.map (·.val)) (he : m.extra = extra.val.map (·.val))
    (hgr : m.grid = grid.val.map (·.val)) (hp : m.permutation = perm.val.map (·.val))
    (hw : m.width = width.val) :
    ∃ ec bf rk vs g p,
      FormatKernel.element_count_u64_two global extra = ok ec ∧
      shape_bytes_fit ec true width = ok bf ∧
      SchemaKernel.combined_rank_in_range (UScalar.cast .U64 global.len)
        (UScalar.cast .U64 extra.len) = ok rk ∧
      FormatKernel.valid_shape global = ok vs ∧
      SchemaKernel.check_writer_grid grid global.len = ok g ∧
      FormatKernel.is_permutation perm global.len = ok p ∧
      (ValidLeafMetadata m ↔
        (m.version = 4 ∧ m.committed = true ∧
          PencilSpec.Algorithm.Io.IoFormat.scalarStatusImpl .parallelHdf5 m.typ m.width =
            .supported ∧
          m.extraAttribute = !m.extra.isEmpty ∧ m.nativeShape = (m.global ++ m.extra).reverse ∧
          m.typeMatches = true) ∧
        (bf && rk && vs && (g matches .Ok ()) && p) = true) := by
  have hmax : U64.max = 2 ^ 64 - 1 := u64_max_eq
  obtain ⟨-, ec, hec, -, hzf⟩ := FormatKernelRefinement.element_count_u64_two_refines_spec global extra
  obtain ⟨-, hrk, -⟩ := SchemaKernelRefinement.combined_rank_in_range_iff
    (UScalar.cast .U64 global.len) (UScalar.cast .U64 extra.len)
  obtain ⟨vs, hvs, hvsP⟩ := wp_spec_to_exists (FormatKernelRefinement.valid_shape_spec global)
  obtain ⟨g, hgk, -, -, hgOk⟩ :=
    SchemaKernelRefinement.check_writer_grid_refines_both_backends grid global.len
  refine ⟨ec, _, _, vs, g, _, hec, shape_bytes_fit_spec _ _ _, hrk, hvs, hgk,
    FormatKernelRefinement.is_permutation_refines_spec perm global.len, ?_⟩
  unfold ZeroFirstCheckedProductSpec at hzf
  have hbf := bytes_fit_iff ec ((global.val ++ extra.val).map (fun x : Std.U64 => x.val)) width.val
    hzf
  rw [List.map_append, ← hg, ← he] at hbf
  have hrk' : decide ((UScalar.cast .U64 global.len).val + (UScalar.cast .U64 extra.len).val ≤ 1024) =
      decide (m.global.length + m.extra.length ≤ 1024) := by
    simp [hg, he]
  have hvs' : vs = decide (m.global ≠ [] ∧ m.global.prod < 2 ^ 64) := by
    rw [hg]
    cases vs
    · symm; simp only [decide_eq_false_iff_not]
      rintro ⟨hne, hlt⟩
      exact absurd (hvsP.mpr ⟨by simpa using hne, (zeroFirst_some_iff _).mpr hlt⟩) (by simp)
    · obtain ⟨hne, hz⟩ := hvsP.mp rfl
      symm; simp only [decide_eq_true_eq]
      exact ⟨by simpa using hne, (zeroFirst_some_iff _).mp hz⟩
  have hg' : (match (generalizing := false) g with | .Ok () => true | _ => false) =
      decide (m.grid ≠ [] ∧ m.grid.length ≤ m.global.length ∧
      0 ∉ m.grid ∧ m.grid.prod < 2 ^ 64) := by
    have hpos : (∀ v ∈ grid.val.map (·.val), 0 < v) ↔ 0 ∉ m.grid := by
      rw [hgr]; constructor
      · intro h hz; exact absurd (h 0 hz) (lt_irrefl 0)
      · intro h v hv; exact Nat.pos_of_ne_zero fun h0 => h (h0 ▸ hv)
    have hz : ∀ (hp0 : 0 ∉ m.grid), ZeroFirstCheckedProductSpec U64.max (grid.val.map (·.val))
        (some (grid.val.map (·.val)).prod) ↔ m.grid.prod < 2 ^ 64 := by
      intro hp0
      rw [← hgr]
      unfold ZeroFirstCheckedProductSpec
      simp only [hp0, ↓reduceIte]
      by_cases hpl : m.grid.prod ≤ U64.max <;> simp [hpl] <;> omega
    cases g with
    | Ok u =>
      cases u
      obtain ⟨h1, h2, h3, h4⟩ := hgOk.mp rfl
      symm; simp only [decide_eq_true_eq]
      have h3' := hpos.mp h3
      refine ⟨by rw [hgr]; simpa using h1, by rw [hgr, hg]; simpa [Slice.length] using h2, h3',
        (hz h3').mp h4⟩
    | Err e =>
      symm; simp only [decide_eq_false_iff_not]
      rintro ⟨h1, h2, h3, h4⟩
      have := hgOk.mpr ⟨by rw [hgr] at h1; simpa using h1, by rw [hgr, hg] at h2; simpa [Slice.length]
        using h2, hpos.mpr h3, (hz h3).mpr h4⟩
      cases this
  have hn : (Slice.len global).val = m.global.length := by simp [hg]
  rw [hbf, hrk', hvs', hg', hn, ← hp]
  unfold ValidLeafMetadata
  rw [hw]
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  tauto

end PencilSpec.Impl.Io.SerialHdf5Refinement
