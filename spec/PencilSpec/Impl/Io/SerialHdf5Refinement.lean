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
open PencilSpec.Algorithm.Io.IoFormat (Bytes)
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

/-- `write_hdf5_serial`'s payload on every slice: into the empty `try_vec_cap(bytes)` vector,
`serial_pack` writes `serialPack encode` of the values, `len * WIDTH` bytes. `IoElement::encode_le`
is the extracted `encode_i32_le` / `encode_i64_le` for `i32` / `i64` and the `codec` hypothesis
`EncodeValid` for the floating-point scalars. -/
theorem serialPack_final {T : Type} (inst : LeEncode T) (copy : core.marker.Copy T)
    (encode : T → Bytes) (width : ℕ)
    (hcodec : EncodeValid (encodeOf inst) encode width ∨
      (∃ _ : T = Std.I32, HEq inst (LeEncode.mk encode_i32_le) ∧ HEq encode encodeI32 ∧
        width = 4) ∨
      (∃ _ : T = Std.I64, HEq inst (LeEncode.mk encode_i64_le) ∧ HEq encode encodeI64 ∧
        width = 8))
    (values : Slice T) (out : alloc.vec.Vec Std.U8) (hout : out.length = 0)
    (hfit : values.length * width ≤ Usize.max) (f : ℕ → T)
    (hf : ∀ k (hk : k < values.length), values.val[k] = f k) :
    ∃ out', serial_pack inst copy values out = ok out' ∧
      out'.length = values.length * width ∧
      vecBytes out' = serialPack encode f values.length := by
  have hc : EncodeValid (encodeOf inst) encode width := by
    rcases hcodec with h | ⟨rfl, h1, h2, rfl⟩ | ⟨rfl, h1, h2, rfl⟩
    · exact h
    · cases h1; cases h2; exact encode_i32_le_valid
    · cases h1; cases h2; exact encode_i64_le_valid
  obtain ⟨out', h, hl, hb⟩ := serial_pack_spec inst copy encode width hc values out
    (by rw [hout]; omega) f hf
  have he : vecBytes out = [] := by simp [vecBytes, List.length_eq_zero_iff.mp hout]
  exact ⟨out', h, by rw [hl, hout, zero_add], by rw [hb, he, List.nil_append]⟩

/-- `read_hdf5_serial`'s publication on every destination: from the `len * WIDTH`-byte staging
buffer, `serial_unpack` writes `serialRead decode packed WIDTH k` into slot `k` of the destination.
`IoElement::decode_le` is the extracted `decode_i32_le` / `decode_i64_le` for `i32` / `i64` and the
`codec` hypothesis `DecodeValid` for the floating-point scalars. -/
theorem serialRead_final {T : Type} (inst : LeDecode T) (decode : Bytes → T) (width : Std.Usize)
    (hcodec : DecodeValid (decodeOf inst) decode width.val ∨
      (∃ _ : T = Std.I32, HEq inst (LeDecode.mk decode_i32_le) ∧ HEq decode decodeI32 ∧
        width.val = 4) ∨
      (∃ _ : T = Std.I64, HEq inst (LeDecode.mk decode_i64_le) ∧ HEq decode decodeI64 ∧
        width.val = 8))
    (packed : Slice Std.U8) (destination : Slice T)
    (hpacked : packed.length = destination.length * width.val) :
    ∃ dst', serial_unpack inst packed width destination = ok dst' ∧
      dst'.length = destination.length ∧
      ∀ k, k < destination.length →
        dst'.val[k]? = some (serialRead decode (toBytes packed) width.val k) := by
  have hc : DecodeValid (decodeOf inst) decode width.val := by
    rcases hcodec with h | ⟨rfl, h1, h2, hw⟩ | ⟨rfl, h1, h2, hw⟩
    · exact h
    · cases h1; cases h2; rw [hw]; exact decode_i32_le_valid
    · cases h1; cases h2; rw [hw]; exact decode_i64_le_valid
  obtain ⟨dst', h, hv⟩ := serial_unpack_spec inst decode width hc packed destination hpacked
  refine ⟨dst', h, by simp [Slice.length, hv], fun k hk => ?_⟩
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

/-- `Attributes.matchesView` on every stored attribute: each attribute compared with the
expectation of `Metadata::expected` (`global.len() as u64`, `T::CODE`, `T::WIDTH as u64`,
`extra.len() as u64`, version 4) by `scalar_matches`, which `Metadata::matches_scalar` (through
`Metadata::matches` on the one-element slice) and the parallel reader's `Metadata::matches` call. -/
theorem matchesView_final (version : Slice Std.U64) (ver : Std.U64) (hv : version.val = [ver])
    (rank code width extraRank : Std.U64)
    (vglobal vextra : Slice Std.Usize) (vcode : Std.U64) (vwidth : Std.Usize) (a : Attributes)
    (ha : a.version = ver.val ∧ a.rank = rank.val ∧ a.code = code.val ∧ a.width = width.val ∧
      a.extraRank = extraRank.val) :
    ∃ v r c w e,
      scalar_matches version 4#u64 = ok v ∧
      scalar_matches (one rank) (UScalar.cast .U64 vglobal.len) = ok r ∧
      scalar_matches (one code) vcode = ok c ∧
      scalar_matches (one width) (UScalar.cast .U64 vwidth) = ok w ∧
      scalar_matches (one extraRank) (UScalar.cast .U64 vextra.len) = ok e ∧
      (v && r && c && w && e) = a.matchesView (requestedOf vglobal vextra vcode vwidth) := by
  refine ⟨_, _, _, _, _, scalar_matches_spec version 4#u64, one_matches _ _, one_matches _ _,
    one_matches _ _, one_matches _ _, ?_⟩
  obtain ⟨h1, h2, h3, h4, h5⟩ := ha
  have hv4 : decide ([ver] = [4#u64]) = (ver.val == 4) := by
    by_cases h : ver.val = 4
    · simp [(u64_eq_iff ver 4#u64).2 (by simp [h])]
    · simp [h, show ver ≠ 4#u64 from fun he => h (by rw [he]; rfl)]
  simp only [hv, hv4, Attributes.matchesView, requestedOf, h1, h2, h3, h4, h5, cast_u64_val,
    Slice.len_val, List.length_map]

private abbrev mismatch : Result Check := ok (.error (.failed .metadataMismatch))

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

/-- `serial_hdf5::validate_metadata<T>(dataset, global, extra)` on every file whose attribute reads
succeed, staged as Rust runs it: the version and type attributes, `check_retired_scalar`
(`UnsupportedScalar`), the rank, type, width and extra-rank comparisons (each attribute read only
after the previous one matched), `accept_commit`, the extra shape (read and compared when `extra`
is nonempty, otherwise required absent), then `metadata_acceptance` of the element-count rule. The
result is `Attributes.readSerial` with `shapesOk` the conjunction of the shape-stage kernels
(`shape_bytes_fit` of the zero-first element count under the element rule, then the shape,
extent and provenance kernels). Every
`MetadataMismatch` field and the `InvalidFile` reason are `metadataMismatch` and `invalidFile`. -/
theorem readSerial_final (version : Slice Std.U64) (ver : Std.U64) (hv : version.val = [ver])
    (code rank width extraRank commit : Std.U64) (extraAttr : Slice Std.U64) (extraExists : Bool)
    (global grid perm : Slice Std.U64)
    (vglobal vextra : Slice Std.Usize) (vcode : Std.U64) (vwidth : Std.Usize) :
    ∃ x ec bf vs gs xs g p,
      (if 0 < vextra.length then SchemaKernel.same_extents extraAttr vextra
        else ok (!extraExists)) = ok x ∧
      FormatKernel.element_count_u64_two global
        (if 0 < vextra.length then extraAttr else noExtra) = ok ec ∧
      shape_bytes_fit ec false (UScalar.cast .U64 vwidth) = ok bf ∧
      FormatKernel.valid_shape global = ok vs ∧
      SchemaKernel.same_extents global vglobal = ok gs ∧
      SchemaKernel.same_extents (if 0 < vextra.length then extraAttr else noExtra) vextra = ok xs ∧
      SchemaKernel.check_writer_grid grid vglobal.len = ok g ∧
      FormatKernel.is_permutation perm vglobal.len = ok p ∧
      (do
        let rw ← FormatKernel.retired_scalar_width code
        let k ← check_retired_scalar version rw.isSome
        match k with
        | .Err _ => ok (.error (.unsupportedScalar code.val))
        | .Ok vok =>
          if !vok then mismatch else do
          let r ← scalar_matches (one rank) (UScalar.cast .U64 vglobal.len)
          if !r then mismatch else do
          let c ← scalar_matches (one code) vcode
          if !c then mismatch else do
          let w ← scalar_matches (one width) (UScalar.cast .U64 vwidth)
          if !w then mismatch else do
          let e ← scalar_matches (one extraRank) (UScalar.cast .U64 vextra.len)
          if !e then mismatch else do
          let s ← SchemaKernel.commit_state commit
          match s with
          | .Incomplete => ok (.error (.failed .incompleteFile))
          | .Invalid => ok (.error (.failed .invalidFile))
          | .Complete => do
            let x ← if 0 < vextra.length then SchemaKernel.same_extents extraAttr vextra
              else ok (!extraExists)
            if !x then mismatch else do
            let stored := if 0 < vextra.length then extraAttr else noExtra
            let ec ← FormatKernel.element_count_u64_two global stored
            let bf ← shape_bytes_fit ec false (UScalar.cast .U64 vwidth)
            if !bf then mismatch else do
            let vs ← FormatKernel.valid_shape global
            if !vs then mismatch else do
            let gs ← SchemaKernel.same_extents global vglobal
            if !gs then mismatch else do
            let xs ← SchemaKernel.same_extents stored vextra
            if !xs then mismatch else do
            let g ← SchemaKernel.check_writer_grid grid vglobal.len
            match g with
            | .Err _ => mismatch
            | .Ok () => do
              let p ← FormatKernel.is_permutation perm vglobal.len
              if !p then mismatch else ok (.ok ()) : Result Check) =
        ok (Attributes.readSerial
          ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val,
            x && bf && vs && gs && xs && g matches .Ok () && p⟩
          (requestedOf vglobal vextra vcode vwidth)) := by
  obtain ⟨x, hx⟩ : ∃ x, (if 0 < vextra.length then SchemaKernel.same_extents extraAttr vextra
      else ok (!extraExists)) = ok x := by
    split
    · exact ⟨_, (SchemaKernelRefinement.same_extents_iff _ _).1⟩
    · exact ⟨_, rfl⟩
  obtain ⟨-, ec, hec, -⟩ := FormatKernelRefinement.element_count_u64_two_refines_spec global
    (if 0 < vextra.length then extraAttr else noExtra)
  obtain ⟨vs, hvs, -⟩ := wp_spec_to_exists (FormatKernelRefinement.valid_shape_spec global)
  have hgs := (SchemaKernelRefinement.same_extents_iff global vglobal).1
  have hxs := (SchemaKernelRefinement.same_extents_iff
    (if 0 < vextra.length then extraAttr else noExtra) vextra).1
  obtain ⟨g, hg, -⟩ := SchemaKernelRefinement.check_writer_grid_refines_both_backends grid vglobal.len
  have hp := FormatKernelRefinement.is_permutation_refines_spec perm vglobal.len
  obtain ⟨bf, hbf⟩ : ∃ bf, shape_bytes_fit ec false (UScalar.cast .U64 vwidth) = ok bf :=
    ⟨_, shape_bytes_fit_spec _ _ _⟩
  refine ⟨x, ec, bf, vs, _, _, g, _, hx, hec, hbf, hvs, hgs, hxs, hg, hp, ?_⟩
  obtain ⟨rw, k, hrw, hk, hkv⟩ := IoDecisionsRefinement.hdf5Retired_final version code
  obtain ⟨st, hst, hacc⟩ := IoDecisionsRefinement.acceptCommit_hdf5_final commit
  simp only [hrw, hk, bind_ok, one_matches, hst, hx, hec, hbf, hvs, hgs, hxs, hg, hp]
  rw [hv] at hkv
  simp only at hkv
  subst hkv
  unfold Attributes.readSerial Attributes.matchesView requestedOf
  simp only [cast_u64_val, Slice.len_val, List.length_map]
  unfold PencilSpec.Algorithm.Io.IoFormat.hdf5Retired
  rw [hacc]
  clear hx hec hbf hvs hgs hxs hg hp hrw hk hst
  unfold require IoDecisionsRefinement.acceptOf
  simp only [Slice.length] at *
  generalize (ver.val == 4 : Bool) = b4
  generalize (List.lookup code.val PencilSpec.Algorithm.Io.IoFormat.retired).isSome = bret
  generalize (rank.val == vglobal.val.length : Bool) = br
  generalize (code.val == vcode.val : Bool) = bc
  generalize (width.val == vwidth.val : Bool) = bw
  generalize (extraRank.val == vextra.val.length : Bool) = be
  generalize decide (List.map (fun x => x.val) global.val = List.map (fun x => x.val) vglobal.val) = bg
  generalize decide (List.map (fun x => x.val) (if 0 < vextra.val.length then extraAttr else noExtra).val =
    List.map (fun x => x.val) vextra.val) = bx
  generalize PencilSpec.Algorithm.Io.IoFormat.isPermutationImpl vglobal.val.length
    (List.map (fun x => x.val) perm.val) = bp
  cases b4 <;> cases bret <;> try rfl
  cases br <;> try rfl
  cases bc <;> try rfl
  cases bw <;> try rfl
  cases be <;> try rfl
  cases st <;> try rfl
  cases x <;> try rfl
  cases bf <;> try rfl
  cases vs <;> try rfl
  cases bg <;> try rfl
  cases bx <;> try rfl
  cases g <;> try rfl
  cases bp <;> rfl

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
the scalar width, `valid_shape`, `check_writer_grid` and `is_permutation` on the spatial rank.
`ValidLeafMetadata` holds exactly when they all accept and the version, marker, scalar, rank,
extra-attribute, native-shape and datatype conditions of the other leaf stages hold. -/
theorem ValidLeafMetadata_final (m : Metadata) (global extra grid perm : Slice Std.U64)
    (width : Std.U64)
    (hg : m.global = global.val.map (·.val)) (he : m.extra = extra.val.map (·.val))
    (hgr : m.grid = grid.val.map (·.val)) (hp : m.permutation = perm.val.map (·.val))
    (hw : m.width = width.val) :
    ∃ ec bf vs g p,
      FormatKernel.element_count_u64_two global extra = ok ec ∧
      shape_bytes_fit ec true width = ok bf ∧
      FormatKernel.valid_shape global = ok vs ∧
      SchemaKernel.check_writer_grid grid global.len = ok g ∧
      FormatKernel.is_permutation perm global.len = ok p ∧
      (ValidLeafMetadata m ↔
        (m.version = 4 ∧ m.committed = true ∧
          PencilSpec.Algorithm.Io.IoFormat.scalarStatusImpl .parallelHdf5 m.typ m.width =
            .supported ∧
          m.global.length + m.extra.length ≤ 1024 ∧
          m.extraAttribute = !m.extra.isEmpty ∧ m.nativeShape = (m.global ++ m.extra).reverse ∧
          m.typeMatches = true) ∧
        (bf && vs && (g matches .Ok ()) && p) = true) := by
  have hmax : U64.max = 2 ^ 64 - 1 := u64_max_eq
  obtain ⟨-, ec, hec, -, hzf⟩ := FormatKernelRefinement.element_count_u64_two_refines_spec global extra
  obtain ⟨vs, hvs, hvsP⟩ := wp_spec_to_exists (FormatKernelRefinement.valid_shape_spec global)
  obtain ⟨g, hgk, -, -, hgOk⟩ :=
    SchemaKernelRefinement.check_writer_grid_refines_both_backends grid global.len
  refine ⟨ec, _, vs, g, _, hec, shape_bytes_fit_spec _ _ _, hvs, hgk,
    FormatKernelRefinement.is_permutation_refines_spec perm global.len, ?_⟩
  unfold ZeroFirstCheckedProductSpec at hzf
  have hbf := bytes_fit_iff ec ((global.val ++ extra.val).map (fun x : Std.U64 => x.val)) width.val
    hzf
  rw [List.map_append, ← hg, ← he] at hbf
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
  rw [hbf, hvs', hg', hn, ← hp]
  unfold ValidLeafMetadata
  rw [hw]
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  tauto

end PencilSpec.Impl.Io.SerialHdf5Refinement
