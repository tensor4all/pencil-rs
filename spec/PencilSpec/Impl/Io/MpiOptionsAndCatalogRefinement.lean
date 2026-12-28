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
`Impl.MpiProtocolKernel`, for both `usize` widths, to `Algorithm.Io.{IoControls,IoSession}` and
`Spec.Io.IoSession`. Every kernel returns an outer `ok`. -/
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

/-- The hint loop of `options.rs::agree_controls` after the base size. -/
def hintSizes : Std.Usize → List (Std.Usize × Std.Usize) →
    Result (core.result.Result Std.Usize MpiProtocolKernelError)
  | size, [] => ok (.Ok size)
  | size, (key_len, val_len) :: rest => do
    let next ← options_descriptor_add_hint size key_len val_len
    match next with
    | .Ok next => hintSizes next rest
    | .Err e => ok (.Err e)

/-- Hand-written Lean mirror (F10) of the descriptor size loop of `options.rs::agree_controls`:
the base kernel, then one hint kernel per hint. Kernel-level for the pending ledger rows
`IoControls.optionsControlSize` and `Agreement.Controls.size`; not a refinement of the production
wrapper. -/
def descriptorSize (extra_len : Std.Usize) (hints : List (Std.Usize × Std.Usize)) :
    Result (core.result.Result Std.Usize MpiProtocolKernelError) := do
  let base ← options_descriptor_base_size extra_len
  match base with
  | .Ok base => hintSizes base hints
  | .Err e => ok (.Err e)

private theorem options_hintSizes_spec (size : Std.Usize) (hints : List (Std.Usize × Std.Usize))
    (hsize : size.val ≤ maxOptionsDescriptorBytes) :
    ∃ r, hintSizes size hints = ok r ∧
      resultVal (·.val) r =
        let total := size.val + (hints.map fun h => 16 + h.1.val + h.2.val).sum
        if total ≤ maxOptionsDescriptorBytes then .Ok total else .Err .DescriptorSizeLimit := by
  induction hints generalizing size with
  | nil => exact ⟨.Ok size, rfl, by simp [hsize, resultVal]⟩
  | cons h rest ih =>
    obtain ⟨k, v⟩ := h
    obtain ⟨r, hr, hrv⟩ := options_descriptor_add_hint_spec size k v
    simp only [hintSizes, hr, bind_ok]
    cases r with
    | Ok next =>
      have hle : size.val + 16 + k.val + v.val ≤ maxOptionsDescriptorBytes := by
        by_contra hc; simp [hc, resultVal] at hrv
      simp only [hle, ↓reduceIte, resultVal, core.result.Result.Ok.injEq] at hrv
      obtain ⟨r', hr', hr'v⟩ := ih next (by omega)
      refine ⟨r', hr', ?_⟩
      rw [hr'v, hrv]
      simp only [List.map_cons, List.sum_cons]
      congr 1 <;> simp only [Nat.add_assoc]
    | Err e =>
      have hgt : ¬ size.val + 16 + k.val + v.val ≤ maxOptionsDescriptorBytes := by
        intro hc; simp [hc, resultVal] at hrv
      simp only [hgt, ↓reduceIte, resultVal, core.result.Result.Err.injEq] at hrv
      refine ⟨.Err e, rfl, ?_⟩
      simp only [List.map_cons, List.sum_cons, hrv]
      split_ifs
      · omega
      · rfl

/-- Kernel-level (F10): the mirror `descriptorSize`'s base and hint kernels bounded by
`optionsDescriptorSize`, pending 8f. -/
theorem descriptor_size_mirror_bounded (extra_len : Std.Usize)
    (hints : List (Std.Usize × Std.Usize)) :
    ∃ r, descriptorSize extra_len hints = ok r ∧
      resultVal (·.val) r =
        let size := optionsDescriptorSize extra_len.val (hints.map fun h => (h.1.val, h.2.val))
        if size ≤ maxOptionsDescriptorBytes then .Ok size else .Err .DescriptorSizeLimit := by
  obtain ⟨r, hr, hrv⟩ := options_descriptor_base_size_spec extra_len
  simp only [descriptorSize, hr, bind_ok, optionsDescriptorSize, List.map_map]
  cases r with
  | Ok base =>
    have hle : 16 + 8 * extra_len.val ≤ maxOptionsDescriptorBytes := by
      by_contra hc; simp [hc, resultVal] at hrv
    simp only [hle, ↓reduceIte, resultVal, core.result.Result.Ok.injEq] at hrv
    obtain ⟨r', hr', hr'v⟩ := options_hintSizes_spec base hints (by omega)
    exact ⟨r', hr', by rw [hr'v, hrv]; rfl⟩
  | Err e =>
    have hgt : ¬ 16 + 8 * extra_len.val ≤ maxOptionsDescriptorBytes := by
      intro hc; simp [hc, resultVal] at hrv
    simp only [hgt, ↓reduceIte, resultVal, core.result.Result.Err.injEq] at hrv
    refine ⟨.Err e, rfl, ?_⟩
    simp only [hrv]
    split_ifs
    · omega
    · rfl

/-- Kernel-level (F10): the mirror `descriptorSize` matches the pre-agreement model
`optionsControlSize`, pending 8f. -/
theorem descriptor_size_mirror_matches_preAgreement (extra_len : Std.Usize)
    (hints : List (Std.Usize × Std.Usize)) :
    ∃ r, descriptorSize extra_len hints = ok r ∧
      resultVal (·.val) r =
        match optionsControlSize extra_len.val (hints.map fun h => (h.1.val, h.2.val)) with
        | some size => .Ok size
        | none => .Err .DescriptorSizeLimit := by
  obtain ⟨r, hr, hvalue⟩ := descriptor_size_mirror_bounded extra_len hints
  refine ⟨r, hr, ?_⟩
  rw [hvalue]
  unfold optionsControlSize
  rw [maxOptionsDescriptorBytes_eq_public]
  dsimp only
  let size := optionsDescriptorSize extra_len.val (hints.map fun h => (h.1.val, h.2.val))
  by_cases fits : size ≤ PublicPerRankDescriptorMax <;> simp [size, fits]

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

end PencilSpec.Impl.Io.MpiOptionsAndCatalogRefinement
