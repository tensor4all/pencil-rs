import Aeneas
import PencilSpec.Spec.Io.IoPersistence
import PencilSpec.Spec.Io.IoSession
import PencilSpec.Algorithm.Io.IoControls
import PencilSpec.Algorithm.Io.Agreement
import PencilSpec.Algorithm.Io.NamedCollections
import PencilSpec.Impl.MpiProtocolKernel
import PencilSpec.Impl.Io.IoCommon
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Io.Hdf5ControlsRefinement

/-! Refinement of the MPI-IO option, named key, catalog length and failure status functions of
`Impl.MpiProtocolKernel`, for both `usize` widths, to `Algorithm.Io.{IoControls,IoSession,Agreement}`
and `Spec.Io.IoSession`. Every kernel returns an outer `ok`. -/
namespace PencilSpec.Impl.Io.MpiOptionsAndCatalogRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Spec.Io.IoPersistence PencilSpec.Spec.Io.IoSession
open PencilSpec.Algorithm.Io.IoControls PencilSpec.Algorithm.Io.IoSession PencilSpec.Algorithm.Io.IoFormat

open PencilSpec.Impl.MpiProtocolKernel
open PencilSpec.Impl.RefinementCommon PencilSpec.Impl.Io.IoCommon
open PencilSpec.Impl.Io.Hdf5ControlsRefinement

/-! ## MPI-IO options -/

private theorem options_max_eq :
    ∃ m : Std.Usize, MAX_OPTIONS_DESCRIPTOR_BYTES = ok m ∧ m.val = 65536 := by
  unfold MAX_OPTIONS_DESCRIPTOR_BYTES
  apply wp_spec_to_exists
  have := usize_max_ge
  apply WP.spec_mono (Usize.mul_spec (x := 64#usize) (y := 1024#usize) (by simp; omega))
  intro z hz
  simpa using hz

theorem options_descriptor_base_size_spec (extra_len : Std.Usize) :
    ∃ r, options_descriptor_base_size extra_len = ok r ∧
      resultVal (·.val) r = if 16 + 8 * extra_len.val ≤ maxOptionsDescriptorBytes
        then .Ok (16 + 8 * extra_len.val) else .Err .DescriptorSizeLimit := by
  obtain ⟨m, hm, hmv⟩ := options_max_eq
  have := usize_max_ge
  apply wp_spec_to_exists; unfold options_descriptor_base_size maxOptionsDescriptorBytes
  simp only [hm]; step*; all_goals kernel_result_finish [resultVal]

theorem options_descriptor_add_hint_spec (current key_len val_len : Std.Usize) :
    ∃ r, options_descriptor_add_hint current key_len val_len = ok r ∧
      resultVal (·.val) r =
        if current.val + 16 + key_len.val + val_len.val ≤ maxOptionsDescriptorBytes
        then .Ok (current.val + 16 + key_len.val + val_len.val) else .Err .DescriptorSizeLimit := by
  obtain ⟨m, hm, hmv⟩ := options_max_eq
  have := usize_max_ge
  apply wp_spec_to_exists; unfold options_descriptor_add_hint maxOptionsDescriptorBytes
  simp only [hm]; step*; all_goals kernel_result_finish [resultVal]

def prevBytes (has_prev : Bool) (prev_key : Slice Std.U8) : Option Bytes :=
  if has_prev then some (toBytes prev_key) else none

private theorem options_ofNat_val (b : Std.U8) : (UInt8.ofNat b.val).toNat = b.val := by
  simp

private theorem options_ofNat_lt (a b : Std.U8) :
    UInt8.ofNat a.val < UInt8.ofNat b.val ↔ a.val < b.val := by
  rw [UInt8.lt_iff_toNat_lt, options_ofNat_val, options_ofNat_val]

private theorem options_contains_nul_spec (bytes : Slice Std.U8) :
    MpiProtocolKernel.contains_nul_u8 bytes = ok ((toBytes bytes).contains 0) := by
  have h : MpiProtocolKernel.contains_nul_u8 bytes = Hdf5ControlKernel.contains_nul_u8 bytes := by
    unfold MpiProtocolKernel.contains_nul_u8 MpiProtocolKernel.contains_nul_u8_loop
      MpiProtocolKernel.contains_nul_u8_loop.body Hdf5ControlKernel.contains_nul_u8
      Hdf5ControlKernel.contains_nul_u8_loop Hdf5ControlKernel.contains_nul_u8_loop.body; rfl
  rw [h, pathk_contains_nul_spec]

private theorem options_bytes_lex_lt_spec (left right : Slice Std.U8) :
    bytes_lex_lt left right = ok (decide (toBytes left < toBytes right)) := by
  have hll : left.length = left.val.length := rfl
  have hrl : right.length = right.val.length := rfl
  apply eq_ok_of_spec
  wp_slice_loop bytes_lex_lt bytes_lex_lt_loop body bytes_lex_lt_loop.body
    measure (fun i : Std.Usize => left.length - i.val)
    inv (fun i => i.val ≤ left.length ∧ i.val ≤ right.length ∧
      (toBytes left < toBytes right ↔
        (toBytes left).drop i.val < (toBytes right).drop i.val))
    as i ⟨hil, hir, hc⟩ if hl | hl
  · wp_if_lt hr | hr
    · wp_idx left i as a ha
      wp_idx right i as b hb
      rw [pathk_drop_cons left i.val hl, pathk_drop_cons right i.val hr, ← ha, ← hb,
        List.cons_lt_cons_iff] at hc
      by_cases hab : a = b
      · simp only [hab, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
        wp_step_i left i as i1 hi1'
        wp_ok ⟨⟨by omega, by omega, by rw [hc, hi1', hab]; simp⟩, by omega⟩
      · simp only [show (a != b) = true by simpa using hab, ↓reduceIte, WP.spec_ok,
          decide_eq_decide, hc, options_ofNat_lt]
        simp [show ¬ UInt8.ofNat a.val = UInt8.ofNat b.val by rwa [ofNat_inj]]
    · wp_ok
      rw [List.drop_of_length_le (l := toBytes right) (by rw [toBytes_length]; omega)] at hc
      simp only [List.not_lt_nil, iff_false] at hc; simp [hc]; omega
  · wp_ok
    rw [List.drop_of_length_le (l := toBytes left) (by rw [toBytes_length]; omega)] at hc
    rw [decide_eq_decide, hc]
    cases hd : List.drop i.val (toBytes right) <;>
      (have hlen := congrArg List.length hd
       rw [List.length_drop, toBytes_length] at hlen
       simp only [List.length_nil, List.length_cons, List.not_lt_nil, List.nil_lt_cons,
         iff_false, iff_true, UScalar.lt_equiv, Slice.len_val, Slice.length] at hlen hl ⊢
       omega)

private theorem options_toBytes_eq_nil (s : Slice Std.U8) : toBytes s = [] ↔ s.val = [] := by
  simp [toBytes]

theorem valid_mpi_hint_bytes_spec (key value : Slice Std.U8) (max_key max_val : Std.Usize)
    (has_prev : Bool) (prev_key : Slice Std.U8) :
    valid_mpi_hint_bytes key value max_key max_val has_prev prev_key =
      ok (mpiHintValid max_key.val max_val.val (prevBytes has_prev prev_key) (toBytes key)
        (toBytes value)) := by
  have hk := toBytes_length key
  have hv := toBytes_length value
  simp only [valid_mpi_hint_bytes, core.slice.Slice.is_empty, bind_ok, options_contains_nul_spec,
    options_bytes_lex_lt_spec, mpiHintValid, prevBytes]
  cases has_prev <;> split_ifs <;> simp_all [options_toBytes_eq_nil]

/-- Hints accepted in order, each against its predecessor as `options.rs` passes it, have
strictly increasing and therefore distinct keys. -/
theorem valid_mpi_hint_bytes_strict_order (max_key max_val : Std.Usize)
    (hints : List (Slice Std.U8 × Slice Std.U8))
    (valid : ∀ i (hi : i < hints.length),
      valid_mpi_hint_bytes (hints[i]'hi).1 (hints[i]'hi).2 max_key max_val (i != 0)
        (hints[i - 1]'(by omega)).1 = ok true) :
    (hints.map fun h => toBytes h.1).Pairwise (· < ·) ∧
      (hints.map fun h => toBytes h.1).Nodup := by
  have h := hintsValid_strict_order (maxKey := max_key.val) (maxVal := max_val.val)
    (hints := hints.map fun h => (toBytes h.1, toBytes h.2)) fun i hi => by
      simp only [List.length_map] at hi
      have hv := valid i hi
      rw [valid_mpi_hint_bytes_spec] at hv
      cases i <;> simp_all [prevBytes]
  rwa [List.map_map] at h

/-! ## Named MPI keys -/

def isUtf8 (bytes : Bytes) : Bool := (String.fromUTF8? ⟨bytes.toArray⟩).isSome

private theorem options_structure_spec (bytes : Slice Std.U8) :
    valid_named_key_structure bytes = ok (!(toBytes bytes).isEmpty &&
      decide ((toBytes bytes).length ≤ PublicNamedKeyMax) && !(toBytes bytes).contains 0) := by
  have hn : MAX_NAME.val = 1024 := by unfold MAX_NAME; rfl
  have hc := cast_u64_val bytes.len
  have hk := toBytes_length bytes
  simp only [valid_named_key_structure, core.slice.Slice.is_empty, lift, bind_ok,
    options_contains_nul_spec]
  split_ifs <;> simp_all [options_toBytes_eq_nil, PublicNamedKeyMax]

/-- `lib.rs::valid_name_bytes` is the structure check and UTF-8, which is
`NamedScan.validName`. -/
theorem valid_named_key_wrapper_refines_namedScan (bytes : Slice Std.U8) :
    ∃ b, valid_named_key_structure bytes = ok b ∧
      (b && isUtf8 (toBytes bytes)) = NamedScan.validName (toBytes bytes) :=
  ⟨_, options_structure_spec bytes, by simp [NamedScan.validName, isUtf8]⟩

theorem valid_named_key_structure_not_utf8 :
    ∃ bytes : Slice Std.U8, toBytes bytes = [0xff] ∧ valid_named_key_structure bytes = ok true ∧
      NamedScan.validName (toBytes bytes) = false := by
  have hb := usize_max_ge
  let s : Slice Std.U8 := ⟨1, .cons 255#u8 .nil, by omega⟩
  have ht : toBytes s = [0xff] := rfl
  refine ⟨s, ht, ?_, ?_⟩
  · rw [options_structure_spec, ht]; simp [PublicNamedKeyMax]
  · rw [ht]; decide

/-! ## Named MPI catalogs -/

theorem named_catalog_add_entry_len_spec (current : Std.U64)
    (name_len global_len extra_len : Std.Usize) :
    ∃ r, named_catalog_add_entry_len current name_len global_len extra_len = ok r ∧
      resultVal (·.val) r =
        if global_len.val + extra_len.val ≤ Usize.max ∧
            current.val + catalogEntryBytes name_len.val global_len.val extra_len.val ≤ U64.max
        then .Ok (current.val + catalogEntryBytes name_len.val global_len.val extra_len.val)
        else .Err .CatalogBytesLimit := by
  apply wp_spec_to_exists; unfold named_catalog_add_entry_len catalogEntryBytes; step*
  all_goals simp_all only [cast_u64_val]; kernel_result_finish [resultVal]

/-- Hand-written Lean mirror (F10) of the entry loop of `named_mpi.rs::encode_catalog`, calling the
extracted per-entry length kernel. Kernel-level for the pending ledger row `NamedScan.encodeCatalog`
(8b), not a refinement of the production wrapper. -/
def catalogLen : Std.U64 → List (Std.Usize × Std.Usize × Std.Usize) →
    Result (core.result.Result Std.U64 MpiProtocolKernelError)
  | total, [] => ok (.Ok total)
  | total, (name_len, global_len, extra_len) :: rest => do
    let next ← named_catalog_add_entry_len total name_len global_len extra_len
    match next with
    | .Ok next => catalogLen next rest
    | .Err e => ok (.Err e)

private def catalog_bytes (rs : List NamedScan.Record) : ℕ :=
  (rs.map fun r => catalogEntryBytes r.fields.name.length r.fields.global.length
    r.fields.extra.length).sum

private theorem catalog_fold (rs : List NamedScan.Record)
    (entries : List (Std.Usize × Std.Usize × Std.Usize))
    (shape : entries.map (fun e => (e.1.val, e.2.1.val, e.2.2.val)) =
      rs.map fun r => (r.fields.name.length, r.fields.global.length, r.fields.extra.length))
    (ranks : ∀ r ∈ rs, r.fields.global.length + r.fields.extra.length ≤ Usize.max)
    (acc : Std.U64) :
    ∃ res, catalogLen acc entries = ok res ∧
      match res with
      | .Ok total => total.val = acc.val + catalog_bytes rs ∧
          acc.val + catalog_bytes rs ≤ U64.max
      | .Err e => e = .CatalogBytesLimit ∧ U64.max < acc.val + catalog_bytes rs := by
  induction rs generalizing entries acc with
  | nil =>
    obtain rfl : entries = [] := by simpa using shape
    exact ⟨_, rfl, by simp only [catalog_bytes, List.map_nil, List.sum_nil]; scalar_tac⟩
  | cons r rs ih =>
    obtain ⟨⟨n, g, x⟩, es, rfl⟩ : ∃ e es, entries = e :: es := by
      cases entries with
      | nil => simp at shape
      | cons e es => exact ⟨e, es, rfl⟩
    simp only [List.map_cons, List.cons.injEq, Prod.mk.injEq] at shape
    obtain ⟨⟨hn, hg, hx⟩, shape⟩ := shape
    have hr := ranks r List.mem_cons_self
    rw [← hg, ← hx] at hr
    obtain ⟨r0, h0, v0⟩ := named_catalog_add_entry_len_spec acc n g x
    have hs : catalog_bytes (r :: rs) = catalogEntryBytes n.val g.val x.val + catalog_bytes rs := by
      simp [catalog_bytes, hn, hg, hx]
    rw [hs]
    simp only [catalogLen, h0, bind_ok]
    cases r0 with
    | Ok next =>
      simp only [resultVal, hr, true_and] at v0
      split_ifs at v0 with hle
      obtain ⟨res, h1, v1⟩ := ih es shape (fun r' m => ranks r' (List.mem_cons_of_mem r m)) next
      refine ⟨res, h1, ?_⟩
      simp only [core.result.Result.Ok.injEq] at v0
      split at v1
      · exact ⟨by omega, by omega⟩
      · exact ⟨v1.1, by omega⟩
    | Err e =>
      simp only [resultVal, hr, true_and] at v0
      split_ifs at v0 with hle
      simp only [core.result.Result.Err.injEq] at v0
      exact ⟨_, rfl, v0, by omega⟩
/-- Kernel-level (F10): the mirror `catalogLen` succeeds exactly when
`NamedScan.encodeCatalog` does, with the wire length; both fail on the same catalogs. It does not
refine `named_mpi::encode_catalog`; the ledger rows stay pending for 8b. -/
theorem catalog_len_mirror_matches_namedScan (rs : List NamedScan.Record)
    (entries : List (Std.Usize × Std.Usize × Std.Usize))
    (shape : entries.map (fun e => (e.1.val, e.2.1.val, e.2.2.val)) =
      rs.map fun r => (r.fields.name.length, r.fields.global.length, r.fields.extra.length))
    (ranks : ∀ r ∈ rs, r.fields.global.length + r.fields.extra.length ≤ Usize.max)
    (fits : ∀ r ∈ rs, NamedScan.Encodable r) :
    ∃ res, catalogLen 0#u64 entries = ok res ∧
      match res with
      | .Ok total => ∃ bytes, NamedScan.encodeCatalog rs = .ok bytes ∧ bytes.length = total.val
      | .Err e => e = .CatalogBytesLimit ∧ NamedScan.encodeCatalog rs = .error .catalogBytes := by
  have len : (rs.flatMap NamedScan.wire).length = catalog_bytes rs := by
    simp [catalog_bytes, List.length_flatMap, wire_length]
  have hw : NamedScan.wordMax = U64.max := by simp [NamedScan.wordMax, U64.max_eq]
  have h0 : (0#u64 : Std.U64).val = 0 := rfl
  obtain ⟨res, h, v⟩ := catalog_fold rs entries shape ranks 0#u64
  refine ⟨res, h, ?_⟩
  unfold NamedScan.encodeCatalog
  split at v
  · rw [h0, zero_add] at v
    refine ⟨_, ite_eq_left ⟨fits, by omega⟩, by omega⟩
  · rw [h0, zero_add] at v
    exact ⟨v.1, ite_eq_right fun c => by omega⟩

/-- The host bound: a 64-bit catalog length must also fit `usize`, which is stricter on 32-bit
targets. -/
theorem checked_catalog_len_usize_spec (total : Std.U64) :
    ∃ r, checked_catalog_len_usize total = ok r ∧
      resultVal (·.val) r = if total.val ≤ Usize.max then .Ok total.val
        else .Err .CatalogBytesLimit := by
  apply wp_spec_to_exists; unfold checked_catalog_len_usize
  have hmax := cast_u64_usize_max; step*
  all_goals
    subst_vars; simp only [gt_iff_lt, UScalar.lt_equiv, hmax, not_lt] at *
    split_ifs <;> simp_all [resultVal, UScalar.cast_val_eq]
    first | omega | exact mod_usize_pow _ (by omega)

/-! ## Named MPI failure statuses -/

def failureTag : NamedFailureKind → NamedStatusTag
  | .UnsupportedScalar code => .unsupportedScalar code.val
  | .ContainerHeader => .containerHeader
  | .ContainerSize => .containerSize
  | .RecordLimit => .recordLimit
  | .MetadataRead => .metadataRead
  | .Allocation => .allocation
  | .DimensionsAllocation => .dimensionsAllocation
  | .IndexAllocation => .indexAllocation
  | .CatalogBytes => .catalogBytes
  | .CatalogEncoding => .catalogEncoding

private theorem catalog_decode_none (n : ℕ) (hb : ¬n &&& (1 <<< 32) = 1 <<< 32)
    (h1 : n ≠ 1) (h2 : n ≠ 2) (h3 : n ≠ 3) (h4 : n ≠ 4) (h5 : n ≠ 5) (h6 : n ≠ 6) (h7 : n ≠ 7)
    (h8 : n ≠ 8) (h9 : n ≠ 9) : decodeNamedStatus n = none := by
  simp only [decodeNamedStatus, hb, ite_false]

/-- `decode_named_failure_status` is `decodeNamedStatus` on every `u64` and, on the canonical
image, returns the tag that encodes back to `status`. -/
theorem decode_named_failure_status_refines_spec (status : Std.U64) :
    ∃ r, decode_named_failure_status status = ok r ∧
      r.map failureTag = decodeNamedStatus status.val ∧
      (CanonicalNamedStatus status.val →
        (r.map failureTag).map encodeNamedStatus = some status.val) := by
  obtain ⟨r, hr, hd⟩ : ∃ r, decode_named_failure_status status = ok r ∧
      r.map failureTag = decodeNamedStatus status.val := by
    apply wp_spec_to_exists
    unfold decode_named_failure_status
    have hs : STATUS_UNSUPPORTED_SCALAR = ok 4294967296#u64 := by
      unfold STATUS_UNSUPPORTED_SCALAR; rfl
    rw [hs]
    simp only [bind_ok, lift]
    split
    · rename_i h
      have hb : status.val &&& (1 <<< 32) = 1 <<< 32 := by
        simpa using congrArg UScalar.val h
      rw [WP.spec_ok, decodeNamedStatus_upper_bits _ hb]
      simp only [failureTag, Option.map_some, UScalar.val_and, UScalar.cast_val_eq]
      have hm : core.num.U32.MAX.val % 2 ^ UScalarTy.U64.numBits = 2 ^ 32 - 1 := by decide
      rw [hm, Nat.and_two_pow_sub_one_eq_mod]
    · have hb : ¬status.val &&& (1 <<< 32) = 1 <<< 32 := by
        rename_i h
        intro e
        apply h
        rw [UScalar.eq_equiv]
        simpa using e
      split
      all_goals rw [WP.spec_ok]
      all_goals try rfl
      rename_i h1 h2 h3 h4 h5 h6 h7 h8 h9
      have ne : ∀ k : Std.U64, (status = k → False) → status.val ≠ k.val :=
        fun k h e => h ((UScalar.eq_equiv _ _).2 e)
      rw [Option.map_none, catalog_decode_none _ hb (ne _ h1) (ne _ h2) (ne _ h3) (ne _ h4)
        (ne _ h5) (ne _ h6) (ne _ h7) (ne _ h8) (ne _ h9)]
  exact ⟨r, hr, hd, fun c => hd ▸ encodeNamedStatus_decodeNamedStatus _ c⟩

/-- The status words `named_mpi.rs` writes are `encodeNamedStatus` of their tags, so the round
trip above covers them. The decoder matches the values `1..=9` inline, so this ties the
exported constants to it. -/
theorem named_status_constants_spec :
    [STATUS_CONTAINER_HEADER, STATUS_CONTAINER_SIZE, STATUS_RECORD_LIMIT, STATUS_METADATA_READ,
        STATUS_ALLOCATION, STATUS_DIMENSIONS_ALLOCATION, STATUS_INDEX_ALLOCATION,
        STATUS_CATALOG_BYTES, STATUS_CATALOG_ENCODING].map (·.val) =
      [NamedStatusTag.containerHeader, .containerSize, .recordLimit, .metadataRead, .allocation,
        .dimensionsAllocation, .indexAllocation, .catalogBytes, .catalogEncoding].map
        encodeNamedStatus ∧
    ∃ s, STATUS_UNSUPPORTED_SCALAR = ok s ∧
      ∀ code, encodeNamedStatus (.unsupportedScalar code) = s.val ||| code := by
  refine ⟨?_, 4294967296#u64, by unfold STATUS_UNSUPPORTED_SCALAR; rfl,
    fun code => by simp [encodeNamedStatus]⟩
  unfold STATUS_CONTAINER_HEADER STATUS_CONTAINER_SIZE STATUS_RECORD_LIMIT STATUS_METADATA_READ
    STATUS_ALLOCATION STATUS_DIMENSIONS_ALLOCATION STATUS_INDEX_ALLOCATION STATUS_CATALOG_BYTES
    STATUS_CATALOG_ENCODING
  rfl

/-! ## Coverage finals (#445): one theorem per kernel over every input -/

/-- `options_descriptor_add_hint` on every input: `Agreement.Controls.addHint` at the 64 KiB
descriptor limit, for a hint whose key and value have the lengths passed. -/
theorem options_descriptor_add_hint_final (current key_len val_len : Std.Usize)
    (hint : List UInt8 × List UInt8) (hk : hint.1.length = key_len.val)
    (hv : hint.2.length = val_len.val) :
    ∃ r, options_descriptor_add_hint current key_len val_len = ok r ∧
      resultVal (·.val) r =
        match PencilSpec.Algorithm.Io.Agreement.Controls.addHint maxOptionsDescriptorBytes
            current.val hint with
        | some n => .Ok n
        | none => .Err .DescriptorSizeLimit := by
  obtain ⟨r, hr, hval⟩ := options_descriptor_add_hint_spec current key_len val_len
  refine ⟨r, hr, ?_⟩
  rw [hval]
  unfold PencilSpec.Algorithm.Io.Agreement.Controls.addHint
  rw [hk, hv]
  split_ifs <;> rfl

/-- `valid_named_key_structure` on the bytes of every `str` key: `NamedCollections.checkName`
(the UTF-8 half of `lib.rs::valid_name_bytes` always holds for `str` bytes). -/
theorem valid_named_key_structure_checkName_final (key : String) (bytes : Slice Std.U8)
    (hb : toBytes bytes = key.toUTF8.data.toList) :
    ∃ b, valid_named_key_structure bytes = ok b ∧
      (b = true ↔ PencilSpec.Algorithm.Io.NamedCollections.checkName key = .ok ()) := by
  obtain ⟨b, hs, hv⟩ := valid_named_key_wrapper_refines_namedScan bytes
  have text : isUtf8 (toBytes bytes) = true := by
    rw [hb]; unfold isUtf8; rw [Array.toArray_toList]; unfold String.fromUTF8?
    rw [dite_eq_left (show ByteArray.IsValidUTF8 ⟨key.toUTF8.data⟩ from key.isValidUTF8)]; rfl
  refine ⟨b, hs, ?_⟩
  rw [text, Bool.and_true, hb] at hv
  unfold PencilSpec.Algorithm.Io.NamedCollections.checkName
  rw [← hv]
  cases b <;> simp

open PencilSpec.Algorithm.Io.Agreement (Controls le64 le64_length)

/-! ## The options descriptor of `options.rs::agree_controls` -/

/-- The `callback` glue: the `OptionHints` instance of `agree_controls` (`options.rs::HintBytes`)
answers hint `i` with the key and value bytes of `hints[i]`. -/
def HintBytes {H : Type} (inst : OptionHints H) (h : H) (hints : List (Bytes × Bytes)) : Prop :=
  ∀ (i : Std.Usize) (hi : i.val < hints.length),
    (∃ s, inst.key h i = ok s ∧ toBytes s = (hints[i.val]'hi).1) ∧
    (∃ s, inst.value h i = ok s ∧ toBytes s = (hints[i.val]'hi).2)

private def hintsTotal (hints : List (Bytes × Bytes)) : ℕ :=
  (hints.map fun x => 16 + x.1.length + x.2.length).sum

private def sizeOutcome (total : ℕ) : core.result.Result ℕ MpiProtocolKernelError :=
  if total ≤ maxOptionsDescriptorBytes then .Ok total else .Err .DescriptorSizeLimit

private theorem hintsTotal_drop (hints : List (Bytes × Bytes)) (i : ℕ) (hi : i < hints.length) :
    hintsTotal (hints.drop i) =
      16 + (hints[i]'hi).1.length + (hints[i]'hi).2.length + hintsTotal (hints.drop (i + 1)) := by
  unfold hintsTotal
  rw [List.drop_eq_getElem_cons hi, List.map_cons, List.sum_cons]

private theorem add_hint_sizes_spec {H : Type} (inst : OptionHints H) (h : H)
    (hints : List (Bytes × Bytes)) (count : Std.Usize) (hcount : count.val = hints.length)
    (hans : HintBytes inst h hints) (base : Std.Usize)
    (hbase : base.val ≤ maxOptionsDescriptorBytes) :
    add_hint_sizes inst base h count ⦃ r =>
      resultVal (·.val) r = sizeOutcome (base.val + hintsTotal hints) ⦄ := by
  unfold add_hint_sizes add_hint_sizes_loop
  apply loop.spec_decr_nat (fun st : Std.Usize × Std.Usize => count.val - st.2.val)
    (fun st => st.2.val ≤ count.val ∧ st.1.val ≤ maxOptionsDescriptorBytes ∧
      sizeOutcome (st.1.val + hintsTotal (hints.drop st.2.val)) =
        sizeOutcome (base.val + hintsTotal hints))
  · rintro ⟨size, i⟩ ⟨hi, hs, heq⟩
    dsimp only at *
    unfold add_hint_sizes_loop.body
    by_cases hlt : i < count
    · have hl : i.val < hints.length := by scalar_tac
      obtain ⟨⟨k, hk, hkb⟩, ⟨v, hv, hvb⟩⟩ := hans i hl
      have hkl : k.val.length = (hints[i.val]'hl).1.length := by rw [← hkb, toBytes_length]
      have hvl : v.val.length = (hints[i.val]'hl).2.length := by rw [← hvb, toBytes_length]
      obtain ⟨r, hr, hrv⟩ := options_descriptor_add_hint_spec size k.len v.len
      simp only [hlt, ↓reduceIte, hk, hv, bind_ok, hr]
      rw [hintsTotal_drop hints i.val hl] at heq
      simp only [Slice.len_val, Slice.length] at hrv
      rw [hkl, hvl] at hrv
      cases r with
      | Ok next =>
        split_ifs at hrv with hle
        swap
        · simp [resultVal] at hrv
        simp only [resultVal, core.result.Result.Ok.injEq] at hrv
        simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
        apply WP.spec_bind (add_one_val_spec i (by scalar_tac))
        intro i1 hi1
        apply (WP.spec_ok _).2
        dsimp only
        refine ⟨⟨by omega, by omega, ?_⟩, by omega⟩
        rw [← heq, hrv, hi1]
        congr 1; omega
      | Err e =>
        split_ifs at hrv with hgt
        · simp [resultVal] at hrv
        simp only [resultVal, core.result.Result.Err.injEq] at hrv
        subst hrv
        simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok,
          core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
          core.convert.FromSame.from, WP.spec_ok, resultVal, bind_tc_ok]
        rw [← heq]
        unfold sizeOutcome; split_ifs <;> first | omega | rfl
    · have hge : hints.length ≤ i.val := by scalar_tac
      simp only [hlt, ↓reduceIte, WP.spec_ok, resultVal]
      rw [← heq, List.drop_of_length_le hge]
      simp [hintsTotal, sizeOutcome, hs]
  · exact ⟨by simp, hbase, by simp⟩

/-- The descriptor size kernel on any hints and extra count: `optionsDescriptorSize` of their
lengths, or `DescriptorSizeLimit` above 64 KiB. -/
theorem options_descriptor_size_spec {H : Type} (inst : OptionHints H) (h : H)
    (hints : List (Bytes × Bytes)) (extra_len count : Std.Usize)
    (hcount : count.val = hints.length) (hans : HintBytes inst h hints) :
    ∃ r, options_descriptor_size inst extra_len h count = ok r ∧
      resultVal (·.val) r = sizeOutcome
        (optionsDescriptorSize extra_len.val (hints.map fun x => (x.1.length, x.2.length))) := by
  have htot : optionsDescriptorSize extra_len.val (hints.map fun x => (x.1.length, x.2.length)) =
      16 + 8 * extra_len.val + hintsTotal hints := by
    simp only [optionsDescriptorSize, hintsTotal, List.map_map]; rfl
  rw [htot]
  obtain ⟨r, hr, hrv⟩ := options_descriptor_base_size_spec extra_len
  unfold options_descriptor_size
  simp only [hr, bind_ok]
  cases r with
  | Ok base =>
    have hle : 16 + 8 * extra_len.val ≤ maxOptionsDescriptorBytes := by
      by_contra hc; simp [hc, resultVal] at hrv
    simp only [hle, ↓reduceIte, resultVal, core.result.Result.Ok.injEq] at hrv
    obtain ⟨r', hr', hv⟩ := wp_spec_to_exists
      (add_hint_sizes_spec inst h hints count hcount hans base (by omega))
    exact ⟨r', hr', by rw [hv, hrv]⟩
  | Err e =>
    have hgt : ¬ 16 + 8 * extra_len.val ≤ maxOptionsDescriptorBytes := by
      intro hc; simp [hc, resultVal] at hrv
    simp only [hgt, ↓reduceIte, resultVal, core.result.Result.Err.injEq] at hrv
    refine ⟨.Err e, rfl, ?_⟩
    simp only [resultVal, hrv, sizeOutcome]
    split_ifs <;> first | omega | rfl

/-- **`IoControls.optionsDescriptorSize`**: `options_descriptor_size`, called by `agree_controls`
with `extra.len()`, `hints.len()` and the `HintBytes` instance, returns `optionsDescriptorSize` of
the extra count and the hint lengths up to 64 KiB and `DescriptorSizeLimit` above. -/
theorem options_descriptor_size_final {H : Type} (inst : OptionHints H) (h : H)
    (hints : List (Bytes × Bytes)) (extra_len count : Std.Usize)
    (hcount : count.val = hints.length) (hans : HintBytes inst h hints) :
    ∃ r, options_descriptor_size inst extra_len h count = ok r ∧
      resultVal (·.val) r =
        let size := optionsDescriptorSize extra_len.val (hints.map fun x => (x.1.length, x.2.length))
        if size ≤ maxOptionsDescriptorBytes then .Ok size else .Err .DescriptorSizeLimit :=
  options_descriptor_size_spec inst h hints extra_len count hcount hans

/-- **`IoControls.optionsControlSize`**: `options_descriptor_size` returns the size bound of the
pre-agreement model, `DescriptorSizeLimit` where it is `none`. -/
theorem options_descriptor_size_controlSize_final {H : Type} (inst : OptionHints H) (h : H)
    (hints : List (Bytes × Bytes)) (extra_len count : Std.Usize)
    (hcount : count.val = hints.length) (hans : HintBytes inst h hints) :
    ∃ r, options_descriptor_size inst extra_len h count = ok r ∧
      resultVal (·.val) r =
        match optionsControlSize extra_len.val (hints.map fun x => (x.1.length, x.2.length)) with
        | some size => .Ok size
        | none => .Err .DescriptorSizeLimit := by
  obtain ⟨r, hr, hv⟩ := options_descriptor_size_spec inst h hints extra_len count hcount hans
  refine ⟨r, hr, ?_⟩
  rw [hv]
  unfold optionsControlSize sizeOutcome
  dsimp only
  split_ifs <;> rfl

/-- **`Agreement.Controls.size`**: on the controls `c` of one rank, `options_descriptor_size`
returns `c.size`, `DescriptorSizeLimit` where it is `none`. -/
theorem options_descriptor_size_controls_final {H : Type} (inst : OptionHints H) (h : H)
    (c : Controls) (extra_len count : Std.Usize) (hextra : extra_len.val = c.extra.length)
    (hcount : count.val = c.hints.length) (hans : HintBytes inst h c.hints) :
    ∃ r, options_descriptor_size inst extra_len h count = ok r ∧
      resultVal (·.val) r = match c.size with
        | some size => .Ok size
        | none => .Err .DescriptorSizeLimit := by
  obtain ⟨r, hr, hv⟩ :=
    options_descriptor_size_controlSize_final inst h c.hints extra_len count hcount hans
  refine ⟨r, hr, ?_⟩
  rw [hv, c.size_eq, hextra]
  rfl

private def prevKey (hints : List (Bytes × Bytes)) (i : ℕ) : Option Bytes :=
  if i = 0 then none else (hints[i - 1]?).map Prod.fst

/-! ### The descriptor bytes -/

private theorem le64_of_bytes (l : List Std.U8) (hl : l.length = 8) :
    l.map (fun b => UInt8.ofNat b.val) = le64 (leValue (l.map (·.val))) := by
  rcases l with _|⟨a0,_|⟨a1,_|⟨a2,_|⟨a3,_|⟨a4,_|⟨a5,_|⟨a6,_|⟨a7,_|⟨a8,l⟩⟩⟩⟩⟩⟩⟩⟩⟩ <;>
    simp at hl
  have h0 : a0.val < 256 := by scalar_tac
  have h1 : a1.val < 256 := by scalar_tac
  have h2 : a2.val < 256 := by scalar_tac
  have h3 : a3.val < 256 := by scalar_tac
  have h4 : a4.val < 256 := by scalar_tac
  have h5 : a5.val < 256 := by scalar_tac
  have h6 : a6.val < 256 := by scalar_tac
  have h7 : a7.val < 256 := by scalar_tac
  simp only [le64, leValue, List.range_succ, List.range_zero, List.nil_append, List.map_cons,
    List.map_nil, List.cons_append, List.cons.injEq, and_true]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> congr 1 <;> norm_num <;> omega

theorem le64_to_le_bytes (v : Std.U64) :
    (core.num.U64.to_le_bytes v).val.map (fun b => UInt8.ofNat b.val) = le64 v.val := by
  rw [le64_of_bytes _ (by simp), to_le_bytes_leValue]

private theorem toBytes_take (s : Slice Std.U8) (n : ℕ) :
    (toBytes s).take n = (s.val.take n).map fun b => UInt8.ofNat b.val := by
  simp [toBytes, List.map_take]

private theorem fits_of_prefix (cur : Slice Std.U8) (o : ℕ) (P S T : Bytes)
    (hT : T.length = cur.length) (ho : o ≤ cur.length)
    (h : (toBytes cur).take o ++ (P ++ S) = T) : o + P.length ≤ cur.length := by
  have := congrArg List.length h
  simp only [List.length_append, List.length_take, toBytes_length] at this
  omega

private theorem take_setSlice {α : Type} (l s : List α) (i n : ℕ) (hn : s.length = n)
    (h : i + n ≤ l.length) : (l.setSlice! i s).take (i + n) = l.take i ++ s := by
  subst hn
  have hm : min s.length (l.length - i) = s.length := min_eq_left (by omega)
  have hl : (l.take i).length = i := by simp; omega
  simp only [List.setSlice!, hm, List.append_assoc, List.take_append, hl,
    Nat.add_sub_cancel_left, List.take_of_length_le (le_refl _)]
  simp [List.take_of_length_le (show (l.take i).length ≤ i + s.length by omega)]

/-- The checked subslice `out[o..e]` and its write-back. -/
private theorem range_index_mut_ok (out : Slice Std.U8) (o e : Std.Usize) (h1 : o.val ≤ e.val)
    (h2 : e.val ≤ out.length) :
    ∃ sub back, core.slice.index.Slice.index_mut
      (core.slice.index.SliceIndexRangeUsizeSlice Std.U8) out { start := o, «end» := e } =
        ok (sub, back) ∧ sub.val = out.val.slice o.val e.val ∧
      ∀ d : Slice Std.U8, (back d).val = out.val.setSlice! o.val d.val := by
  simp only [core.slice.index.Slice.index_mut, core.slice.index.SliceIndexRangeUsizeSlice.index_mut]
  rw [ite_eq_left (by scalar_tac)]
  exact ⟨_, _, rfl, by simp, fun _ => by simp⟩

private theorem put_word_at_spec (out : Slice Std.U8) (o : Std.Usize) (v : Std.U64)
    (h : o.val + 8 ≤ out.length) :
    ∃ out', put_word_at out o v = ok out' ∧
      out'.val = out.val.setSlice! o.val (core.num.U64.to_le_bytes v).val := by
  obtain ⟨e, he, hev⟩ := wp_spec_to_exists
    (Usize.add_spec (x := o) (y := 8#usize) (by have := slice_len_le_max out; scalar_tac))
  obtain ⟨sub, back, hix, hsub, hback⟩ := range_index_mut_ok out o e (by scalar_tac) (by scalar_tac)
  have hl : sub.val.length = 8 := by
    simp only [hsub, List.slice, List.length_take, List.length_drop, Slice.length] at hev h ⊢
    scalar_tac
  unfold put_word_at
  simp only [lift, bind_ok, he, hix, uncurry_apply_pair]
  apply wp_spec_to_exists
  step* <;> try (subst_vars; simp only [Slice.set_length, Slice.length] at *; scalar_tac)
  rw [hback]
  congr 1
  subst_vars
  apply List.ext_getElem
  · simp [hl]
  · intro j h1 h2
    have hj : j < 8 := by simpa using h2
    simp only [Slice.set_val_eq, List.getElem_set]
    interval_cases j <;> simp

private theorem put_word_prefix (cur : Slice Std.U8) (o : Std.Usize) (v : Std.U64) (S T : Bytes)
    (hT : T.length = cur.length) (ho : o.val ≤ cur.length)
    (h : (toBytes cur).take o.val ++ (le64 v.val ++ S) = T) :
    ∃ cur', put_word_at cur o v = ok cur' ∧ cur'.length = cur.length ∧
      (toBytes cur').take (o.val + 8) ++ S = T := by
  have hfit := fits_of_prefix cur o.val _ S T hT ho h
  rw [le64_length] at hfit
  obtain ⟨b, hb, hv⟩ := put_word_at_spec cur o v hfit
  have hw : (core.num.U64.to_le_bytes v).val.length = 8 := by simp
  refine ⟨b, hb, by simp [Slice.length, hv], ?_⟩
  rw [← h, ← List.append_assoc, toBytes_take, toBytes_take, hv,
    take_setSlice _ _ _ 8 hw hfit, List.map_append, le64_to_le_bytes]

private theorem take_set_succ {α : Type} (l : List α) (k : ℕ) (x : α) (hk : k < l.length) :
    (l.set k x).take (k + 1) = l.take k ++ [x] := by
  apply List.ext_getElem
  · simp; omega
  · intro j h1 h2
    simp only [List.length_take, List.length_set] at h1
    rw [List.getElem_take, List.getElem_append]
    by_cases hj : j < k
    · rw [dite_eq_left (by simp; omega), List.getElem_take, List.getElem_set_ne (by omega)]
    · rw [dite_eq_right (by simp; omega)]
      have : j = k := by omega
      subst this; simp

private theorem put_bytes_loop_spec (src dst : Slice Std.U8) (hl : dst.length = src.length) :
    put_bytes_loop src dst 0#usize ⦃ d => d.val = src.val ⦄ := by
  unfold put_bytes_loop
  apply loop.spec_decr_nat (fun st : Slice Std.U8 × Std.Usize => src.length - st.2.val)
    (fun st => st.2.val ≤ src.length ∧ st.1.length = src.length ∧
      st.1.val.take st.2.val = src.val.take st.2.val)
  · rintro ⟨d, i⟩ ⟨hi, hd, he⟩
    dsimp only at *
    unfold put_bytes_loop.body
    by_cases hlt : i.val < src.length
    · simp only [show i < src.len by scalar_tac, ↓reduceIte]
      rw [slice_index_ok src i hlt, bind_ok, slice_update_ok d i _ (by scalar_tac), bind_ok]
      apply WP.spec_bind (add_one_val_spec i (by scalar_tac))
      intro i1 hi1
      apply (WP.spec_ok _).2
      dsimp only
      refine ⟨⟨by omega, by simp [Slice.length, hd], ?_⟩, by omega⟩
      rw [hi1, Slice.set_val_eq, take_set_succ _ _ _ (by scalar_tac), he,
        List.take_succ_eq_append_getElem hlt]
    · simp only [show ¬ i < src.len by scalar_tac, ↓reduceIte, WP.spec_ok]
      rw [List.take_of_length_le (show d.val.length ≤ i.val by scalar_tac),
        List.take_of_length_le (show src.val.length ≤ i.val by scalar_tac)] at he
      exact he
  · exact ⟨by simp, hl, by simp⟩

private theorem put_bytes_prefix (cur : Slice Std.U8) (o : Std.Usize) (src : Slice Std.U8)
    (S T : Bytes) (hT : T.length = cur.length) (ho : o.val ≤ cur.length)
    (h : (toBytes cur).take o.val ++ (toBytes src ++ S) = T) :
    ∃ o' cur', put_bytes cur o src = ok (o', cur') ∧ o'.val = o.val + src.length ∧
      cur'.length = cur.length ∧ (toBytes cur').take o'.val ++ S = T := by
  have hfit := fits_of_prefix cur o.val _ S T hT ho h
  rw [toBytes_length] at hfit
  obtain ⟨e, he, hev⟩ := wp_spec_to_exists
    (Usize.add_spec (x := o) (y := src.len) (by have := slice_len_le_max cur; scalar_tac))
  simp only [Slice.len_val] at hev
  obtain ⟨sub, back, hix, hsub, hback⟩ := range_index_mut_ok cur o e (by omega) (by omega)
  have hsl : sub.length = src.length := by
    simp only [Slice.length, hsub, List.slice, List.length_take, List.length_drop] at hev hfit ⊢
    omega
  obtain ⟨d, hd, hdv⟩ := wp_spec_to_exists (put_bytes_loop_spec src sub hsl)
  unfold put_bytes
  dsimp only
  rw [he, bind_ok, hix, bind_ok]
  simp only [uncurry_apply_pair, hd, bind_ok]
  refine ⟨e, back d, rfl, by rw [hev], by simp [Slice.length, hback], ?_⟩
  rw [← h, hev, toBytes_take, toBytes_take, hback, hdv,
    take_setSlice _ _ _ _ rfl (by simpa [Slice.length] using hfit), List.map_append]
  simp [toBytes, List.append_assoc]

private theorem put_extra_words_prefix (cur : Slice Std.U8) (o : Std.Usize) (extra : Slice Std.U64)
    (S T : Bytes) (hT : T.length = cur.length) (ho : o.val ≤ cur.length)
    (h : (toBytes cur).take o.val ++ ((extra.val.map fun x => le64 x.val).flatten ++ S) = T) :
    put_extra_words cur o extra ⦃ r => r.2.length = cur.length ∧ r.1.val ≤ cur.length ∧
      (toBytes r.2).take r.1.val ++ S = T ⦄ := by
  unfold put_extra_words put_extra_words_loop
  apply loop.spec_decr_nat
    (fun st : Slice Std.U8 × Std.Usize × Std.Usize => extra.length - st.2.2.val)
    (fun st => st.2.2.val ≤ extra.length ∧ st.1.length = cur.length ∧ st.2.1.val ≤ cur.length ∧
      (toBytes st.1).take st.2.1.val ++
        (((extra.val.drop st.2.2.val).map fun x => le64 x.val).flatten ++ S) = T)
  · rintro ⟨c, a, i⟩ ⟨hi, hc, ha, he⟩
    dsimp only at *
    unfold put_extra_words_loop.body
    by_cases hlt : i.val < extra.length
    · simp only [show i < extra.len by scalar_tac, ↓reduceIte]
      rw [slice_index_ok extra i hlt, bind_ok]
      rw [List.drop_eq_getElem_cons hlt, List.map_cons, List.flatten_cons,
        List.append_assoc] at he
      obtain ⟨c', hc', hc'l, hc'e⟩ := put_word_prefix c a _ _ T (by rw [hT, hc]) (by omega) he
      have hfit := fits_of_prefix c a.val _ _ T (by rw [hT, hc]) (by omega) he
      rw [le64_length] at hfit
      rw [hc', bind_ok]
      apply WP.spec_bind (Usize.add_spec (x := a) (y := 8#usize) (by scalar_tac))
      intro a1 ha1
      apply WP.spec_bind (add_one_val_spec i (by scalar_tac))
      intro i1 hi1
      apply (WP.spec_ok _).2
      dsimp only
      simp at ha1
      refine ⟨⟨by omega, by rw [hc'l, hc], by omega, ?_⟩, by omega⟩
      rw [ha1, hi1]; exact hc'e
    · simp only [show ¬ i < extra.len by scalar_tac, ↓reduceIte, WP.spec_ok]
      refine ⟨hc, ha, ?_⟩
      rw [← he, List.drop_of_length_le (by scalar_tac)]
      simp
  · exact ⟨by simp, rfl, ho, by simpa using h⟩

/-- One hint in the descriptor: key length, key, value length, value. -/
private def hintEnc (hint : Bytes × Bytes) : Bytes :=
  le64 hint.1.length ++ hint.1 ++ le64 hint.2.length ++ hint.2

private theorem put_hints_prefix {H : Type} (inst : OptionHints H) (h : H)
    (hints : List (Bytes × Bytes)) (count max_key max_val : Std.Usize)
    (hcount : count.val = hints.length) (hans : HintBytes inst h hints) (cur : Slice Std.U8)
    (o : Std.Usize) (T : Bytes) (hT : T.length = cur.length) (ho : o.val ≤ cur.length)
    (he : (toBytes cur).take o.val ++ (hints.map hintEnc).flatten = T) :
    put_hints inst cur o h count max_key max_val ⦃ r =>
      r.1 = Controls.hintsOk max_key.val max_val.val none hints ∧ (r.1 = true → toBytes r.2 = T) ⦄ := by
  unfold put_hints put_hints_loop
  apply loop.spec_decr_nat
    (fun st : Slice Std.U8 × Std.Usize × Std.Usize => count.val - st.2.2.val)
    (fun st => st.2.2.val ≤ count.val ∧ st.1.length = cur.length ∧ st.2.1.val ≤ cur.length ∧
      (toBytes st.1).take st.2.1.val ++ ((hints.drop st.2.2.val).map hintEnc).flatten = T ∧
      Controls.hintsOk max_key.val max_val.val none hints =
        Controls.hintsOk max_key.val max_val.val (prevKey hints st.2.2.val) (hints.drop st.2.2.val))
  · rintro ⟨c, a, i⟩ ⟨hi, hc, ha, he, hok⟩
    dsimp only at *
    unfold put_hints_loop.body
    by_cases hlt : i < count
    · have hl : i.val < hints.length := by scalar_tac
      obtain ⟨⟨k, hk, hkb⟩, ⟨v, hv, hvb⟩⟩ := hans i hl
      have hp : ∃ p : Std.Usize, (if i > 0#usize then i - 1#usize else ok 0#usize) = ok p ∧
          p.val = i.val - 1 := by
        by_cases hz : i.val = 0
        · exact ⟨0#usize, by simp [show ¬ i > 0#usize by scalar_tac], by simp [hz]⟩
        · have := Usize.sub_spec (x := i) (y := 1#usize) (by scalar_tac)
          obtain ⟨p, hp, hpv⟩ := wp_spec_to_exists this
          exact ⟨p, by simp [show i > 0#usize by scalar_tac, hp], by simp at hpv; omega⟩
      obtain ⟨p, hpe, hpv⟩ := hp
      obtain ⟨⟨q, hq, hqb⟩, -⟩ := hans p (by omega)
      simp only [hlt, ↓reduceIte, hk, hv, hpe, hq, bind_ok, valid_mpi_hint_bytes_spec]
      have hprev : prevBytes (decide (i > 0#usize)) q = prevKey hints i.val := by
        unfold prevBytes prevKey
        by_cases hz : i.val = 0
        · simp [hz, show ¬ i > 0#usize by scalar_tac]
        · simp only [show i > 0#usize by scalar_tac, decide_true, ↓reduceIte, hz]
          rw [List.getElem?_eq_getElem (by omega), Option.map_some, hqb]
          simp [hpv]
      rw [List.drop_eq_getElem_cons hl, Controls.hintsOk] at hok
      rw [hprev, hkb, hvb]
      cases hb : mpiHintValid max_key.val max_val.val (prevKey hints i.val) (hints[i.val]'hl).1
          (hints[i.val]'hl).2
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        rw [hok, hb, Bool.false_and]
        simp
      simp only [↓reduceIte, lift, bind_ok]
      have hT' : T.length = c.length := by rw [hT, hc]
      rw [List.drop_eq_getElem_cons hl, List.map_cons, List.flatten_cons] at he
      have hkl : (UScalar.cast .U64 k.len).val = (hints[i.val]'hl).1.length := by
        rw [cast_u64_val, Slice.len_val, ← hkb, toBytes_length]
      have hvl : (UScalar.cast .U64 v.len).val = (hints[i.val]'hl).2.length := by
        rw [cast_u64_val, Slice.len_val, ← hvb, toBytes_length]
      have e1 : (toBytes c).take a.val ++ (le64 (UScalar.cast .U64 k.len).val ++
          (toBytes k ++ (le64 (UScalar.cast .U64 v.len).val ++ (toBytes v ++
            ((hints.drop (i.val + 1)).map hintEnc).flatten)))) = T := by
        rw [← he, hkl, hvl, hkb, hvb]; simp [hintEnc]
      have ha' : a.val ≤ c.length := by rw [hc]; exact ha
      obtain ⟨c1, hc1, hc1l, hc1e⟩ := put_word_prefix c a _ _ T hT' ha' e1
      have hf1 := fits_of_prefix c a.val _ _ T hT' ha' e1
      simp only [le64_length] at hf1
      rw [hc1, bind_ok]
      apply WP.spec_bind (Usize.add_spec (x := a) (y := 8#usize) (by scalar_tac))
      intro a8 ha8
      simp at ha8
      rw [← ha8] at hc1e
      obtain ⟨a2, c2, hc2, ha2, hc2l, hc2e⟩ :=
        put_bytes_prefix c1 a8 k _ T (by rw [hT', hc1l]) (by rw [hc1l]; omega) hc1e
      have hf2 := fits_of_prefix c1 a8.val (toBytes k) _ T (by rw [hT', hc1l]) (by rw [hc1l]; omega)
        hc1e
      rw [toBytes_length] at hf2
      rw [hc2, bind_ok, uncurry_apply_pair]
      obtain ⟨c3, hc3, hc3l, hc3e⟩ :=
        put_word_prefix c2 a2 _ _ T (by rw [hT', hc2l, hc1l]) (by rw [hc2l, hc1l]; omega) hc2e
      have hf2' := fits_of_prefix c2 a2.val _ _ T (by rw [hT', hc2l, hc1l])
        (by rw [hc2l, hc1l]; omega) hc2e
      rw [le64_length] at hf2'
      have hmax2 := slice_len_le_max c2
      rw [hc3, bind_ok]
      apply WP.spec_bind (Usize.add_spec (x := a2) (y := 8#usize) (by scalar_tac))
      intro a9 ha9
      simp at ha9
      rw [← ha9] at hc3e
      have hf3 := fits_of_prefix c3 a9.val (toBytes v) _ T (by rw [hT', hc3l, hc2l, hc1l])
        (by rw [hc3l, hc2l, hc1l]; omega) hc3e
      obtain ⟨a4, c4, hc4, ha4, hc4l, hc4e⟩ :=
        put_bytes_prefix c3 a9 v _ T (by rw [hT', hc3l, hc2l, hc1l]) (by rw [hc3l, hc2l, hc1l]; omega)
          hc3e
      rw [hc4, bind_ok, uncurry_apply_pair]
      apply WP.spec_bind (add_one_val_spec i (by scalar_tac))
      intro i1 hi1
      apply (WP.spec_ok _).2
      dsimp only
      rw [toBytes_length] at hf3
      refine ⟨⟨by omega, by rw [hc4l, hc3l, hc2l, hc1l, hc], by rw [hc3l, hc2l, hc1l] at hf3; omega,
        by rw [hi1]; exact hc4e, ?_⟩, by omega⟩
      rw [hok, hb, Bool.true_and, hi1]
      unfold prevKey
      simp [List.getElem?_eq_getElem hl]
    · have hge : hints.length ≤ i.val := by scalar_tac
      simp only [hlt, ↓reduceIte, WP.spec_ok]
      rw [List.drop_of_length_le hge, Controls.hintsOk] at hok
      rw [List.drop_of_length_le hge] at he
      refine ⟨hok.symm, fun _ => ?_⟩
      have hlen := congrArg List.length he
      simp only [List.map_nil, List.flatten_nil, List.append_nil, List.length_take,
        toBytes_length] at he hlen
      rw [← he, List.take_of_length_le (by rw [toBytes_length]; omega)]
  · exact ⟨by simp, rfl, ho, by simpa using he, by simp [prevKey]⟩

/-- The writer on the controls `c` of one rank: it returns `Controls.hintsOk` and, when the hints
are valid, leaves `Controls.bytes` in a buffer of that length. -/
private theorem write_options_descriptor_spec {H : Type} (inst : OptionHints H) (h : H)
    (c : Controls) (out : Slice Std.U8) (mode : Std.U64) (extra : Slice Std.U64)
    (count max_key max_val : Std.Usize) (hmode : c.mode = mode.val)
    (hextra : c.extra = extra.val.map (·.val)) (hcount : count.val = c.hints.length)
    (hans : HintBytes inst h c.hints) (hlen : out.length = c.bytes.length) :
    write_options_descriptor inst out mode extra h count max_key max_val ⦃ r =>
      r.1 = Controls.hintsOk max_key.val max_val.val none c.hints ∧
        (r.1 = true → toBytes r.2 = c.bytes) ⦄ := by
  have hT : c.bytes.length = out.length := hlen.symm
  have hb : c.bytes = le64 mode.val ++ (le64 (UScalar.cast .U64 count).val ++
      ((extra.val.map fun x => le64 x.val).flatten ++ (c.hints.map hintEnc).flatten)) := by
    unfold Controls.bytes hintEnc
    rw [hmode, hextra, cast_u64_val, hcount]
    simp [List.append_assoc, Function.comp_def]
  have e0 : (toBytes out).take (0#usize).val ++ (le64 mode.val ++
      (le64 (UScalar.cast .U64 count).val ++
        ((extra.val.map fun x => le64 x.val).flatten ++ (c.hints.map hintEnc).flatten))) =
      c.bytes := by
    rw [hb]; simp
  have u0 : (0#usize).val = 0 := rfl
  have u8 : (8#usize).val = 8 := rfl
  have u16 : (16#usize).val = 16 := rfl
  have hf0 := fits_of_prefix out (0#usize).val _ _ _ hT (by simp) e0
  rw [le64_length] at hf0
  obtain ⟨c1, hc1, hc1l, hc1e⟩ := put_word_prefix out 0#usize mode _ _ hT (by simp) e0
  rw [show (0#usize).val + 8 = (8#usize).val by simp] at hc1e
  have hf1 := fits_of_prefix c1 (8#usize).val _ _ _ (by rw [hT, hc1l])
    (by rw [hc1l]; rw [u0] at hf0; rw [u8]; omega) hc1e
  rw [le64_length] at hf1
  obtain ⟨c2, hc2, hc2l, hc2e⟩ := put_word_prefix c1 8#usize _ _ _ (by rw [hT, hc1l])
    (by rw [hc1l]; rw [u0] at hf0; rw [u8]; omega) hc1e
  rw [show (8#usize).val + 8 = (16#usize).val by simp] at hc2e
  obtain ⟨⟨a, c3⟩, hc3, hc3l, ha, hc3e⟩ := wp_spec_to_exists
    (put_extra_words_prefix c2 16#usize extra _ _ (by rw [hT, hc2l, hc1l])
      (by rw [hc2l, hc1l]; rw [u8] at hf1; rw [u16]; omega) hc2e)
  dsimp only at hc3l ha hc3e
  unfold write_options_descriptor
  simp only [hc1, hc2, hc3, bind_ok, lift, uncurry_apply_pair]
  exact put_hints_prefix inst h c.hints count max_key max_val hcount hans c3 a c.bytes
    (by rw [hT, hc3l, hc2l, hc1l]) (by rw [hc3l]; exact ha) (by simpa using hc3e)

/-- The writer as `agree_controls` reaches it: after `options_descriptor_size` returned
`Ok(size)` (`c.size = some size`) and `try_vec_zeroed(size)` succeeded (`c.builds`), any buffer of
length `size` gets `Controls.hintsOk` and, on valid hints, `Controls.bytes`. A size error or a
failed allocation returns before any buffer exists. -/
private theorem agree_controls_writer_spec {H : Type} (inst : OptionHints H) (h : H)
    (c : Controls) (mode : Std.U64) (extra : Slice Std.U64) (count max_key max_val : Std.Usize)
    (hmode : c.mode = mode.val) (hextra : c.extra = extra.val.map (·.val))
    (hcount : count.val = c.hints.length) (hans : HintBytes inst h c.hints) :
    ∃ r, options_descriptor_size inst extra.len h count = ok r ∧
      match r with
      | .Err _ => c.size = none
      | .Ok size => c.size = some size.val ∧
        (c.builds = false → c.build = .error .allocationFailed) ∧
        (c.builds = true → ∀ out : Slice Std.U8, out.length = size.val →
          ∃ valid out', write_options_descriptor inst out mode extra h count max_key max_val =
            ok (valid, out') ∧ valid = Controls.hintsOk max_key.val max_val.val none c.hints ∧
            (valid = true → toBytes out' = c.bytes)) := by
  obtain ⟨r, hr, hv⟩ := options_descriptor_size_controls_final inst h c extra.len count
    (by rw [Slice.len_val, hextra, List.length_map]) hcount hans
  refine ⟨r, hr, ?_⟩
  cases r with
  | Err e => cases hc : c.size <;> simp_all [resultVal]
  | Ok size =>
    have hs : c.size = some size.val := by
      cases hc : c.size <;> simp_all [resultVal]
    refine ⟨hs, fun hb => by unfold Controls.build; simp [hs, hb], fun _ out hout => ?_⟩
    obtain ⟨⟨valid, out'⟩, hw, hok, hbytes⟩ := wp_spec_to_exists
      (write_options_descriptor_spec inst h c out mode extra count max_key max_val hmode hextra
        hcount hans (by rw [hout, c.size_length size.val hs]))
    exact ⟨valid, out', hw, hok, hbytes⟩

/-- **`Agreement.Controls.hintsOk`**: in `agree_controls` on the controls `c` of one rank,
`options_descriptor_size` returns `Err` exactly where `c.size = none` (`SizeLimit`, no buffer),
a failed `try_vec_zeroed(size)` (`c.builds = false`) is `allocationFailed`, and otherwise
`write_options_descriptor`, called on the zeroed buffer of length `size` with the native limits
(`c.maxKey`, `c.maxVal`), `hints.len()` and the `HintBytes` instance, returns
`Controls.hintsOk`: each hint against the key before it. -/
theorem write_options_descriptor_hintsOk_final {H : Type} (inst : OptionHints H) (h : H)
    (c : Controls) (mode : Std.U64) (extra : Slice Std.U64) (count max_key max_val : Std.Usize)
    (hmode : c.mode = mode.val) (hextra : c.extra = extra.val.map (·.val))
    (hcount : count.val = c.hints.length) (hkey : c.maxKey = max_key.val)
    (hval : c.maxVal = max_val.val) (hans : HintBytes inst h c.hints) :
    ∃ r, options_descriptor_size inst extra.len h count = ok r ∧
      match r with
      | .Err _ => c.size = none
      | .Ok size => c.size = some size.val ∧
        (c.builds = false → c.build = .error .allocationFailed) ∧
        (c.builds = true → ∀ out : Slice Std.U8, out.length = size.val →
          ∃ valid out', write_options_descriptor inst out mode extra h count max_key max_val =
            ok (valid, out') ∧ valid = Controls.hintsOk c.maxKey c.maxVal none c.hints) := by
  obtain ⟨r, hr, hm⟩ := agree_controls_writer_spec inst h c mode extra count max_key max_val
    hmode hextra hcount hans
  refine ⟨r, hr, ?_⟩
  cases r with
  | Err _ => exact hm
  | Ok size =>
    obtain ⟨hs, hf, ht⟩ := hm
    refine ⟨hs, hf, fun hb out hout => ?_⟩
    obtain ⟨valid, out', hw, hok, -⟩ := ht hb out hout
    exact ⟨valid, out', hw, by rw [hkey, hval]; exact hok⟩

/-- **`Agreement.Controls.bytes`**: in `agree_controls` on the controls `c` of one rank,
`options_descriptor_size` returns `Err` exactly where `c.size = none` (`SizeLimit`, no buffer),
a failed `try_vec_zeroed(size)` (`c.builds = false`) is `allocationFailed`, and otherwise
`write_options_descriptor`, called on the zeroed buffer of length `size` with `mode as u64`,
`extra`, `hints.len()` and the `HintBytes` instance, leaves `Controls.bytes` in the buffer on
valid hints. -/
theorem write_options_descriptor_bytes_final {H : Type} (inst : OptionHints H) (h : H)
    (c : Controls) (mode : Std.U64) (extra : Slice Std.U64) (count max_key max_val : Std.Usize)
    (hmode : c.mode = mode.val) (hextra : c.extra = extra.val.map (·.val))
    (hcount : count.val = c.hints.length) (hans : HintBytes inst h c.hints) :
    ∃ r, options_descriptor_size inst extra.len h count = ok r ∧
      match r with
      | .Err _ => c.size = none
      | .Ok size => c.size = some size.val ∧
        (c.builds = false → c.build = .error .allocationFailed) ∧
        (c.builds = true → ∀ out : Slice Std.U8, out.length = size.val →
          ∃ valid out', write_options_descriptor inst out mode extra h count max_key max_val =
            ok (valid, out') ∧ (valid = true → toBytes out' = c.bytes)) := by
  obtain ⟨r, hr, hm⟩ := agree_controls_writer_spec inst h c mode extra count max_key max_val
    hmode hextra hcount hans
  refine ⟨r, hr, ?_⟩
  cases r with
  | Err _ => exact hm
  | Ok size =>
    obtain ⟨hs, hf, ht⟩ := hm
    refine ⟨hs, hf, fun hb out hout => ?_⟩
    obtain ⟨valid, out', hw, -, hbytes⟩ := ht hb out hout
    exact ⟨valid, out', hw, hbytes⟩

/-- **`Agreement.Controls.build`**: the local preparation of `agree_controls` on the controls `c`
of one rank. The size kernel, the allocation (`allocation` glue: `c.builds` is whether
`try_vec_zeroed(size)` succeeds) and the writer, in the wrapper's order, give `Controls.build`: a
size error is `sizeLimit` (`SizeLimit`), a failed allocation `allocationFailed`, rejected hints
`invalidInput`, and otherwise the zeroed buffer of the returned size holds the descriptor. -/
theorem agree_controls_build_final {H : Type} (inst : OptionHints H) (h : H) (c : Controls)
    (mode : Std.U64) (extra : Slice Std.U64) (count max_key max_val : Std.Usize)
    (hmode : c.mode = mode.val) (hextra : c.extra = extra.val.map (·.val))
    (hcount : count.val = c.hints.length) (hkey : c.maxKey = max_key.val)
    (hval : c.maxVal = max_val.val) (hans : HintBytes inst h c.hints) :
    ∃ r, options_descriptor_size inst extra.len h count = ok r ∧
      match r with
      | .Err _ => c.build = .error .sizeLimit
      | .Ok size =>
        (c.builds = false → c.build = .error .allocationFailed) ∧
        (c.builds = true → ∀ out : Slice Std.U8, out.length = size.val →
          ∃ valid out', write_options_descriptor inst out mode extra h count max_key max_val =
            ok (valid, out') ∧
            c.build = if valid then .ok (toBytes out') else .error .invalidInput) := by
  obtain ⟨r, hr, hv⟩ := options_descriptor_size_controls_final inst h c extra.len count
    (by rw [Slice.len_val, hextra, List.length_map]) hcount hans
  refine ⟨r, hr, ?_⟩
  cases r with
  | Err e =>
    have hs : c.size = none := by
      cases hc : c.size <;> simp_all [resultVal]
    unfold Controls.build; rw [hs]
  | Ok size =>
    have hs : c.size = some size.val := by
      cases hc : c.size <;> simp_all [resultVal]
    refine ⟨fun hb => by unfold Controls.build; simp [hs, hb], fun hb out hout => ?_⟩
    obtain ⟨⟨valid, out'⟩, hw, hok, hbytes⟩ := wp_spec_to_exists
      (write_options_descriptor_spec inst h c out mode extra count max_key max_val hmode hextra
        hcount hans (by rw [hout, c.size_length size.val hs]))
    refine ⟨valid, out', hw, ?_⟩
    dsimp only at hok hbytes
    unfold Controls.build
    cases valid with
    | false => simp [hs, hb, hkey, hval, ← hok]
    | true => simp [hs, hb, hkey, hval, ← hok, hbytes rfl]

end PencilSpec.Impl.Io.MpiOptionsAndCatalogRefinement
