import Aeneas
import PencilSpec.Spec.IoPersistence
import PencilSpec.Algorithm.IoChunkedRaw
import PencilSpec.Impl.MpiProtocolKernel
import PencilSpec.Impl.MpiProtocolKernelRefinement

/-!
# Rust-to-Algorithm-to-Spec refinement for the chunked and raw MPI checks

Connects the chunked (`PNCHUNK4`) and raw MPI functions of
`crates/pencil-io/src/mpi_protocol_kernel.rs` (extracted in `Impl.MpiProtocolKernel`) to
`Algorithm.IoChunkedRaw` and `Spec.IoPersistence`. Every theorem holds for both 32-bit and
64-bit `usize` and proves the outer Aeneas `ok` (no panic, no overflow) with the exact result.
`wordAt bytes o` is the little-endian `u64` at byte `o`.
- Chunked framing: `chunked_validate_prefix_refines_spec`,
  `chunked_parse_scalar_header_refines_spec` and `chunked_parse_ranks_refines_spec` give the
  exact magic, version, length, size and rank-word rules. `chunked_parse_scalar_precedes_ranks`
  shows that `chunked.rs::parse` reports a retired scalar type before reading the rank words.
- Chunked geometry: `chunked_header_geometry_refines_algorithm` against `headerGeometrySpec`
  (layout rules, `Algorithm.IoChunkedRaw.chunkedHeaderBytes` within 1 MiB, payload end within
  `usize` and `i64`), with `chunked_header_geometry_ok`,
  `chunked_header_geometry_global_overflow_first` and `chunked_geometry_offsets_end`, which joins
  it to `Algorithm.IoChunkedRaw.chunked_offsets_disjoint_and_cover`. `chunked_rank_step_spec` is
  `Algorithm.IoChunkedRaw.chunkedRankStep` without overflow.
- Raw reads: `raw_payload_bounds_refines_spec` (exact `RawGlobalPayload`, `RawPayloadEnd`,
  `RawOffset` priority) and `raw_payload_bounds_ok`, `raw_file_size_sufficient_spec`,
  `raw_component_width_spec`, and `raw_read_refines_spec`, which composes them with
  `Algorithm.IoChunkedRaw.rawRead_refines_spec` into `Spec.IoPersistence.RawReadContract`.
- Big-endian swap: `swap_component_endianness_refines_reverseChunks` (both errors leave
  `bytes` unchanged) and `swap_component_endianness_involutive`.
-/

namespace PencilSpec.Impl.ChunkedRawRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Spec.IoPersistence PencilSpec.Algorithm.IoChunkedRaw PencilSpec.Algorithm.IoFormat
open PencilSpec.Impl.MpiProtocolKernel PencilSpec.Impl.MpiProtocolKernelRefinement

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

private theorem usize_max_eq : Usize.max = 2 ^ System.Platform.numBits - 1 := by
  simp [Usize.max, Usize.numBits]

private theorem usize_max_ge : 2 ^ 32 - 1 ≤ Usize.max := by
  rw [usize_max_eq]
  cases System.Platform.numBits_eq with
  | inl h => rw [h]
  | inr h => rw [h]; norm_num

private theorem usize_max_le : Usize.max ≤ 2 ^ 64 - 1 := by
  rw [usize_max_eq]
  cases System.Platform.numBits_eq with
  | inl h => rw [h]; norm_num
  | inr h => rw [h]

private theorem usize_le_max (x : Std.Usize) : x.val ≤ Usize.max := by
  have h : x.val < 2 ^ System.Platform.numBits := x.hBounds
  rw [usize_max_eq]
  omega

private theorem cast_to_u64_val (x : Std.Usize) : (UScalar.cast .U64 x).val = x.val := by
  rw [UScalar.cast_val_eq]
  apply Nat.mod_eq_of_lt
  have h1 := usize_le_max x
  have h2 := usize_max_le
  simp; omega

private theorem i64_max_val : (IScalar.hcast .U64 core.num.I64.MAX).val = 2 ^ 63 - 1 := by
  simp [core.num.I64.MAX, I64.rMax]

private theorem i64_rmax_u64 : (I64.rMax % 18446744073709551616).toNat = 9223372036854775807 := by
  simp [I64.rMax]

private theorem bmod_small_64 (x : ℕ) (h : x ≤ 9223372036854775807) :
    (x : ℤ).bmod 18446744073709551616 = x := by
  rw [Int.bmod_def, Int.emod_eq_of_lt (by omega) (by omega)]
  split_ifs <;> omega

private theorem u64_max_eq : U64.max = 2 ^ 64 - 1 := by simp [U64.max, U64.numBits]

/-! ## Rank step and raw payload checks -/

theorem chunked_rank_step_spec (offset count width : Std.Usize) :
    ∃ r, chunked_rank_step offset count width = ok r ∧
      resultVal (·.val) r = if chunkedRankStep offset.val count.val width.val ≤ Usize.max
        then .Ok (chunkedRankStep offset.val count.val width.val)
        else .Err .InvalidChunkedMetadata := by
  unfold chunked_rank_step chunkedRankStep
  have hm := Usize.checked_mul_bv_spec count width
  simp only [lift, bind_ok]
  cases h : count.checked_mul width with
  | none =>
    rw [h] at hm
    refine ⟨.Err .InvalidChunkedMetadata, by
      simp [core.option.Option.ok_or, core.result.Result.Insts.CoreOpsTry.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual], ?_⟩
    rw [ite_eq_right_iff.2 (fun h => absurd h (by nlinarith))]
    rfl
  | some b =>
    rw [h] at hm
    obtain ⟨_, hb, _⟩ := hm
    have ha := Usize.checked_add_bv_spec offset b
    cases h2 : offset.checked_add b with
    | none =>
      rw [h2] at ha
      refine ⟨.Err .InvalidChunkedMetadata, by
        simp [core.option.Option.ok_or, core.result.Result.Insts.CoreOpsTry.branch, h2], ?_⟩
      rw [ite_eq_right_iff.2 (fun h => absurd h (by omega))]
      rfl
    | some e =>
      rw [h2] at ha
      obtain ⟨_, he, _⟩ := ha
      refine ⟨.Ok e, by
        simp [core.option.Option.ok_or, core.result.Result.Insts.CoreOpsTry.branch, h2], ?_⟩
      rw [ite_eq_left (by omega)]
      simp [resultVal]; omega

def rawLimitError : RawLimit → MpiProtocolKernelError
  | .globalPayload => .RawGlobalPayload
  | .payloadEnd => .RawPayloadEnd
  | .offset => .RawOffset

/-- `raw_payload_bounds` is `Algorithm.IoChunkedRaw.rawPayloadBounds`: the exact
`RawGlobalPayload`, `RawPayloadEnd`, `RawOffset` priority, and on success the start as an
`i64` and the end. -/
theorem raw_payload_bounds_refines_spec (global_elements extra_elements width : Std.Usize)
    (byte_offset : Std.U64) :
    ∃ r, raw_payload_bounds global_elements extra_elements width byte_offset = ok r ∧
      resultVal (fun b => (b.offset.val, b.end.val)) r =
        match rawPayloadBounds global_elements.val extra_elements.val width.val
            byte_offset.val with
        | .ok payloadEnd => .Ok ((byte_offset.val : ℤ), payloadEnd)
        | .error limit => .Err (rawLimitError limit) := by
  apply wp_spec_to_exists
  unfold raw_payload_bounds
  step*
  all_goals
    unfold rawPayloadBounds
    simp only [u64_max_eq] at *
    split_ifs <;> simp_all [resultVal, rawLimitError, i64_rmax_u64] <;>
      first | omega | exact bmod_small_64 _ (by omega)

theorem raw_file_size_sufficient_spec (file_size : Std.I64) (payload_end : Std.U64) :
    raw_file_size_sufficient file_size payload_end =
      ok (rawFileSizeSufficient file_size.val payload_end.val) := by
  unfold raw_file_size_sufficient rawFileSizeSufficient
  by_cases h : 0 ≤ file_size.val
  · have h' : file_size >= 0#i64 := by scalar_tac
    simp only [h', ↓reduceIte, lift, bind_ok, ok.injEq]
    have hlt : file_size.val < 2 ^ 63 := by have := file_size.hBounds; scalar_tac
    have hv : (IScalar.hcast .U64 file_size).val = file_size.val.toNat := by
      rw [IScalar.hcast_val_eq]
      congr 1
      exact Int.emod_eq_of_lt h (by simp; omega)
    simp only [ge_iff_le, UScalar.le_equiv, hv, h, true_and, decide_eq_decide]
    omega
  · have h' : ¬ file_size >= 0#i64 := by scalar_tac
    simp [h', h]

/-- `raw_component_width` rejects a zero width or an odd complex width and otherwise returns
`Algorithm.IoChunkedRaw.rawComponentWidth`. -/
theorem raw_component_width_spec (type_code : Std.U64) (width : Std.Usize) :
    ∃ r, raw_component_width type_code width = ok r ∧
      resultVal (·.val) r = if width.val = 0 ∨
          ((type_code.val = 11 ∨ type_code.val = 12) ∧ width.val % 2 ≠ 0)
        then .Err .InvalidComponentWidth else .Ok (rawComponentWidth type_code.val width.val) := by
  apply wp_spec_to_exists
  unfold raw_component_width rawComponentWidth
  step* <;> simp_all [resultVal]

/-! ## Chunked framing words -/

-- `MpiProtocolKernelRefinement` keeps its `le_word` lemmas private; this is the same proof.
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

@[local step]
private theorem le_word_step (bytes : Slice Std.U8) (o : Std.Usize) (h : o.val + 8 ≤ bytes.length) :
    le_word bytes o ⦃ w => w.val = wordAt bytes.val o.val ⦄ := by
  obtain ⟨w, hw, hv⟩ := le_word_spec bytes o h
  rw [hw]; exact (WP.spec_ok w).2 hv

/-- `b"PNCHUNK4"`. -/
def chunkedMagic : List ℕ := [80, 78, 67, 72, 85, 78, 75, 52]

private theorem chunked_magic_val :
    (core.num.U64.from_le_bytes CHUNKED_MAGIC).val = leValue chunkedMagic := by
  rw [from_le_bytes_val]
  unfold CHUNKED_MAGIC
  rfl

def toResult {α : Type} : Option α → core.result.Result α MpiProtocolKernelError
  | some a => .Ok a
  | none => .Err .InvalidChunkedMetadata

private theorem u64_bne_iff (x y : Std.U64) : (x != y) = true ↔ x.val ≠ y.val := by
  simp only [bne_iff_ne, ne_eq]
  exact ⟨fun h e => h (UScalar.eq_of_val_eq e), fun h e => h (e ▸ rfl)⟩

private theorem usize_bne_iff (x y : Std.Usize) : (x != y) = true ↔ x.val ≠ y.val := by
  simp only [bne_iff_ne, ne_eq]
  exact ⟨fun h e => h (UScalar.eq_of_val_eq e), fun h e => h (e ▸ rfl)⟩

private theorem chunked_prefix_eq : CHUNKED_PREFIX_BYTES = 96#usize := by
  unfold CHUNKED_PREFIX_BYTES; rfl

private theorem chunked_version_eq : CHUNKED_VERSION = 4#u64 := by
  unfold CHUNKED_VERSION; rfl

private theorem max_header_bytes_eq : MAX_HEADER_BYTES = ok 1048576#u64 := by
  unfold MAX_HEADER_BYTES; rfl

private theorem max_rank_val : MAX_PROTOCOL_RANK.val = 1024 := by unfold MAX_PROTOCOL_RANK; rfl

private theorem mod_usize (x : ℕ) (h : x ≤ Usize.max) : x % 2 ^ System.Platform.numBits = x := by
  apply Nat.mod_eq_of_lt
  have := Nat.one_le_two_pow (n := System.Platform.numBits)
  rw [usize_max_eq] at h
  omega

private theorem magic_lift :
    lift (core.num.U64.from_le_bytes CHUNKED_MAGIC) = ok (core.num.U64.from_le_bytes CHUNKED_MAGIC) :=
  rfl

private theorem usize_max_cast : (UScalar.cast .U64 core.num.Usize.MAX).val = Usize.max := by
  rw [cast_to_u64_val]; simp [core.num.Usize.MAX]

/-- The prefix check on natural numbers: the 96-byte prefix of `Spec.IoPersistence`, the
`PNCHUNK4` magic, version 4, and a declared length of at least the prefix, at most 1 MiB and
at most the file size. -/
def validatePrefixSpec (pfx : List Std.U8) (fileSize : ℕ) : Option ℕ :=
  if pfx.length = PublicChunkedPrefixBytes ∧ wordAt pfx 0 = leValue chunkedMagic ∧
      wordAt pfx 8 = 4 ∧ PublicChunkedPrefixBytes ≤ wordAt pfx 16 ∧ wordAt pfx 16 ≤ 1048576 ∧
      wordAt pfx 16 ≤ fileSize
  then some (wordAt pfx 16) else none

theorem chunked_validate_prefix_refines_spec (pfx : Slice Std.U8) (file_size : Std.Usize) :
    ∃ r, chunked_validate_prefix pfx file_size = ok r ∧
      resultVal (·.val) r = toResult (validatePrefixSpec pfx.val file_size.val) := by
  apply wp_spec_to_exists
  unfold chunked_validate_prefix
  simp only [max_header_bytes_eq, chunked_prefix_eq, chunked_version_eq, magic_lift, bind_ok]
  have hM := usize_max_ge
  have hf := usize_le_max file_size
  have hmax := usize_max_cast
  step*
  all_goals
    simp only [u64_bne_iff, usize_bne_iff, not_not, chunked_magic_val] at *
    first
    | scalar_tac
    | (unfold validatePrefixSpec toResult
       split_ifs <;> first
         | (simp_all [resultVal, PublicChunkedPrefixBytes]; done)
         | (simp_all [resultVal, PublicChunkedPrefixBytes]
            first | scalar_tac | exact mod_usize _ (by omega)))

/-- The full-header identity check: at least the prefix, the magic and version, the length
word equal to the header length and the size word equal to the file size, then the scalar code
and width words, each within `usize`. -/
def parseScalarHeaderSpec (bytes : List Std.U8) (fileSize : ℕ) : Option (ℕ × ℕ) :=
  if PublicChunkedPrefixBytes ≤ bytes.length ∧ wordAt bytes 0 = leValue chunkedMagic ∧
      wordAt bytes 8 = 4 ∧ wordAt bytes 16 = bytes.length ∧ wordAt bytes 24 = fileSize ∧
      wordAt bytes 32 ≤ Usize.max ∧ wordAt bytes 40 ≤ Usize.max
  then some (wordAt bytes 32, wordAt bytes 40) else none

theorem chunked_parse_scalar_header_refines_spec (bytes : Slice Std.U8) (file_size : Std.Usize) :
    ∃ r, chunked_parse_scalar_header bytes file_size = ok r ∧
      resultVal (fun p => (p.1.val, p.2.val)) r =
        toResult (parseScalarHeaderSpec bytes.val file_size.val) := by
  apply wp_spec_to_exists
  unfold chunked_parse_scalar_header
  simp only [chunked_prefix_eq, chunked_version_eq, magic_lift, bind_ok]
  have hM := usize_max_ge
  have hf := usize_le_max file_size
  have hl := usize_le_max (Slice.len bytes)
  have hmax := usize_max_cast
  step*
  all_goals
    try simp only [u64_bne_iff, not_not, chunked_magic_val] at *
    first
    | scalar_tac
    | (unfold parseScalarHeaderSpec toResult
       split_ifs <;> first
         | (simp_all [resultVal, PublicChunkedPrefixBytes]; done)
         | (simp_all [resultVal, PublicChunkedPrefixBytes]; scalar_tac))

/-- The rank words after the scalar check: each of `n`, `e` and `m` is at most 1024. -/
def parseRanksSpec (bytes : List Std.U8) : Option (ℕ × ℕ × ℕ) :=
  if PublicChunkedPrefixBytes ≤ bytes.length ∧ wordAt bytes 48 ≤ 1024 ∧ wordAt bytes 56 ≤ 1024 ∧
      wordAt bytes 64 ≤ 1024
  then some (wordAt bytes 48, wordAt bytes 56, wordAt bytes 64) else none

theorem chunked_parse_ranks_refines_spec (bytes : Slice Std.U8) :
    ∃ r, chunked_parse_ranks bytes = ok r ∧
      resultVal (fun p => (p.1.val, p.2.1.val, p.2.2.val)) r = toResult (parseRanksSpec bytes.val) := by
  apply wp_spec_to_exists
  unfold chunked_parse_ranks
  simp only [chunked_prefix_eq]
  have hM := usize_max_ge
  have hr : (UScalar.cast .U64 MAX_PROTOCOL_RANK).val = 1024 := by
    rw [cast_to_u64_val, max_rank_val]
  step*
  all_goals
    first
    | scalar_tac
    | (unfold parseRanksSpec toResult
       split_ifs <;> first
         | (simp_all [resultVal, PublicChunkedPrefixBytes]; done)
         | (simp_all [resultVal, PublicChunkedPrefixBytes]
            first | scalar_tac | (refine ⟨?_, ?_, ?_⟩ <;> exact mod_usize _ (by omega))))

/-- `chunked.rs::parse` up to the rank words: the framing words, then the scalar status as
`ScalarType::decode` and `is_retired_scalar_code` classify it (`Spec.IoPersistence.PublicScalarCodes`
for the chunked format), then the rank words. -/
def chunkedParseHead (bytes : Slice Std.U8) (size : Std.Usize) :
    Result (Except ScalarOutcome (ℕ × ℕ × ℕ)) := do
  let r ← chunked_parse_scalar_header bytes size
  match r with
  | .Err _ => ok (.error .invalidFile)
  | .Ok (code, width) =>
    match PublicScalarCodes .chunked code.val width.val with
    | .retired => ok (.error .unsupportedScalar)
    | .unknown => ok (.error .invalidFile)
    | .supported => do
      let q ← chunked_parse_ranks bytes
      match q with
      | .Err _ => ok (.error .invalidFile)
      | .Ok (n, e, m) => ok (.ok (n.val, e.val, m.val))

/-- A retired scalar type is reported before the rank words are read, so it wins over
`n, e, m > 1024`; an unknown one is an invalid file. -/
theorem chunked_parse_scalar_precedes_ranks (bytes : Slice Std.U8) (size : Std.Usize) :
    chunkedParseHead bytes size = ok (match parseScalarHeaderSpec bytes.val size.val with
      | none => .error .invalidFile
      | some (code, width) => match PublicScalarCodes .chunked code width with
        | .retired => .error .unsupportedScalar
        | .unknown => .error .invalidFile
        | .supported => match parseRanksSpec bytes.val with
          | none => .error .invalidFile
          | some ranks => .ok ranks) := by
  obtain ⟨r, hr, hv⟩ := chunked_parse_scalar_header_refines_spec bytes size
  unfold chunkedParseHead
  rw [hr, bind_ok]
  rcases r with ⟨code, width⟩ | e
  · simp only [resultVal] at hv
    cases hs : parseScalarHeaderSpec bytes.val size.val with
    | none => rw [hs] at hv; cases hv
    | some p =>
      rw [hs] at hv
      simp only [toResult, core.result.Result.Ok.injEq] at hv
      rw [← hv]
      dsimp only
      cases PublicScalarCodes .chunked code.val width.val with
      | retired => rfl
      | unknown => rfl
      | supported =>
        obtain ⟨q, hq, hqv⟩ := chunked_parse_ranks_refines_spec bytes
        simp only [hq, bind_ok]
        rcases q with ⟨n, e, m⟩ | err
        · cases hp : parseRanksSpec bytes.val with
          | none => rw [hp] at hqv; cases hqv
          | some t =>
            rw [hp] at hqv
            simp only [resultVal, toResult, core.result.Result.Ok.injEq] at hqv
            rw [← hqv]
        · cases hp : parseRanksSpec bytes.val with
          | none => rfl
          | some t => rw [hp] at hqv; cases hqv
  · cases hs : parseScalarHeaderSpec bytes.val size.val with
    | none => rfl
    | some p => rw [hs] at hv; cases hv

/-! ## Header geometry -/

private theorem has_zero_usize_spec (values : Slice Std.Usize) :
    has_zero_usize values ⦃ b => b = decide (0 ∈ values.val.map (·.val)) ⦄ := by
  unfold has_zero_usize has_zero_usize_loop
  apply loop.spec_decr_nat (measure := fun a : Std.Usize => values.length - a.val)
    (inv := fun a => a.val ≤ values.length ∧ 0 ∉ (values.val.map (·.val)).take a.val)
  · intro a ⟨ha, hz⟩
    unfold has_zero_usize_loop.body
    step*
    · -- found a zero
      have hm : i1 ∈ values.val := by simp_all [List.getElem_mem]
      have h0 : i1.val = 0 := by scalar_tac
      have hmem : 0 ∈ values.val.map (·.val) := List.mem_map.2 ⟨i1, hm, h0⟩
      simp [hmem]
    · refine ⟨by scalar_tac, ?_, by scalar_tac⟩
      rw [axis1_post, List.take_add_one]
      simp only [List.mem_append, not_or]
      refine ⟨hz, ?_⟩
      simp only [List.getElem?_map, Option.toList]
      rw [List.getElem?_eq_getElem (by scalar_tac)]
      simp_all
    · have hall : (values.val.map (·.val)).take a.val = values.val.map (·.val) :=
        List.take_of_length_le (by simp; scalar_tac)
      rw [hall] at hz
      simp [hz]
  · exact ⟨by simp, by simp⟩

private theorem checked_product_spec (start : Std.Usize) (values : Slice Std.Usize) :
    checked_product start values ⦃ r =>
      r.map (·.val) = checkedPrefix Usize.max start.val (values.val.map (·.val)) ⦄ := by
  unfold checked_product checked_product_loop
  apply loop.spec_decr_nat (measure := fun st : Std.Usize × Std.Usize => values.length - st.2.val)
    (inv := fun st => st.2.val ≤ values.length ∧
      checkedPrefix Usize.max start.val (values.val.map (·.val)) =
        checkedPrefix Usize.max st.1.val ((values.val.map (·.val)).drop st.2.val))
  · rintro ⟨p, a⟩ ⟨ha, hp⟩
    unfold checked_product_loop.body
    dsimp only at ha hp ⊢
    have hlen : ∀ h : a.val < values.length, (values.val.map (·.val)).drop a.val =
        (values.val[a.val]'h).val :: (values.val.map (·.val)).drop (a.val + 1) := by
      intro h
      rw [List.drop_eq_getElem_cons (by simpa using h), List.getElem_map]
    step*
    · rw [hp, hlen (by scalar_tac)]
      simp only [checkedPrefix]
      rw [ite_eq_right_iff.2 (fun h => by simp_all; omega)]
      rfl
    · refine ⟨by scalar_tac, ?_, by scalar_tac⟩
      rw [hp, hlen (by scalar_tac)]
      simp only [checkedPrefix]
      rw [ite_eq_left (by simp_all)]
      simp_all
    · have hall : (values.val.map (·.val)).drop a.val = [] :=
        List.drop_of_length_le (by simp; scalar_tac)
      rw [hp, hall]
      simp [checkedPrefix]
  · exact ⟨by simp, by simp⟩

private theorem checkedPrefix_pos (cap : ℕ) {acc : ℕ} (fits : acc ≤ cap) (ds : List ℕ)
    (nz : 0 ∉ ds) :
    checkedPrefix cap acc ds = if acc * ds.prod ≤ cap then some (acc * ds.prod) else none := by
  induction ds generalizing acc with
  | nil => simp [checkedPrefix, fits]
  | cons d ds ih =>
    have hd : 0 < d := Nat.pos_of_ne_zero fun h => nz (h ▸ List.mem_cons_self)
    have hds : 0 ∉ ds := fun h => nz (List.mem_cons_of_mem _ h)
    simp only [checkedPrefix, List.prod_cons]
    by_cases h : acc * d ≤ cap
    · rw [ite_eq_left h, ih h hds, Nat.mul_assoc]
      by_cases h2 : acc * (d * ds.prod) ≤ cap <;> simp [h2]
    · rw [ite_eq_right h]
      have hp : 0 < ds.prod := Nat.pos_of_ne_zero (by simpa [List.prod_eq_zero_iff] using hds)
      have : ¬ acc * (d * ds.prod) ≤ cap := fun h' => h (le_trans (by
        rw [← Nat.mul_assoc]; exact Nat.le_mul_of_pos_right _ hp) h')
      simp [this]

private theorem checkedPrefix_one (l : List ℕ) (h : 0 ∉ l) :
    checkedPrefix Usize.max 1 l = if l.prod ≤ Usize.max then some l.prod else none := by
  rw [checkedPrefix_pos _ (by have := usize_max_ge; omega) l h, one_mul]

private theorem elementCount_eq (l : List ℕ) :
    elementCountImpl Usize.max l =
      if 0 ∈ l then some 0 else if l.prod ≤ Usize.max then some l.prod else none := by
  unfold elementCountImpl
  by_cases h : 0 ∈ l
  · simp [h]
  · simp only [h, ite_false]
    exact checkedPrefix_one l h

private theorem product_zero_first_spec (values : Slice Std.Usize) :
    product_zero_first_usize values ⦃ r =>
      r.map (·.val) = elementCountImpl Usize.max (values.val.map (·.val)) ⦄ := by
  unfold product_zero_first_usize elementCountImpl
  apply WP.spec_bind (has_zero_usize_spec values)
  intro b hb
  subst hb
  by_cases h : 0 ∈ values.val.map (·.val)
  · simp [h]
  · simp only [h, decide_false, Bool.false_eq_true, ↓reduceIte]
    exact checked_product_spec 1#usize values

/-- Distinct axes below `n` and below the 1024-entry `seen` table. -/
def axesDistinctSpec (axes : List ℕ) (n : ℕ) : Bool :=
  decide (axes.Nodup ∧ ∀ a ∈ axes, a < n ∧ a < 1024)

private theorem not_nodup_of_mem_take {l : List ℕ} {i : ℕ} (hi : i < l.length)
    (hm : l[i] ∈ l.take i) : ¬ l.Nodup := by
  intro hn
  have hs : (l.take (i + 1)).Nodup := hn.sublist (List.take_sublist _ _)
  rw [List.take_add_one, List.getElem?_eq_getElem hi, Option.toList_some] at hs
  exact (List.nodup_append.1 hs).2.2 _ hm _ (List.mem_singleton_self _) rfl

private theorem axes_distinct_in_range_spec (axes : Slice Std.Usize) (n : Std.Usize) :
    axes_distinct_in_range axes n ⦃ b => b = axesDistinctSpec (axes.val.map (·.val)) n.val ⦄ := by
  unfold axes_distinct_in_range axes_distinct_in_range_loop
  have hr := max_rank_val
  apply loop.spec_decr_nat
    (measure := fun st : Aeneas.Std.Array Bool 1024#usize × Std.Usize => axes.length - st.2.val)
    (inv := fun st => st.2.val ≤ axes.length ∧
      axesDistinctSpec ((axes.val.map (·.val)).take st.2.val) n.val = true ∧
      ∀ k < 1024, st.1.val[k]! = decide (k ∈ (axes.val.map (·.val)).take st.2.val))
  · rintro ⟨seen, i⟩ ⟨hi, hd, hs⟩
    unfold axes_distinct_in_range_loop.body
    dsimp only at hi hd hs ⊢
    have hmem : ∀ (h : i.val < axes.length), (axes.val[i.val]'h).val ∈ axes.val.map (·.val) :=
      fun h => List.mem_map.2 ⟨_, List.getElem_mem _, rfl⟩
    have hget : ∀ (h : i.val < axes.length),
        (axes.val.map (·.val))[i.val]'(by simpa using h) = (axes.val[i.val]'h).val := by
      intro h; simp
    step*
    · rename_i hge
      have hm := hmem (by scalar_tac)
      rw [← axis_post] at hm
      simp only [axesDistinctSpec, Bool.false_eq, decide_eq_false_iff_not, not_and]
      intro _ hall
      have := (hall _ hm).1
      scalar_tac
    · rename_i hge
      have hm := hmem (by scalar_tac)
      rw [← axis_post] at hm
      simp only [axesDistinctSpec, Bool.false_eq, decide_eq_false_iff_not, not_and]
      intro _ hall
      have := (hall _ hm).2
      scalar_tac
    · rename_i hb
      have hlt : axis.val < 1024 := by scalar_tac
      have hsa := hs axis.val hlt
      have hb' : seen.val[axis.val]! = true := by
        rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem (by simpa using hlt)]
        simp_all
      rw [hb', eq_comm, decide_eq_true_iff] at hsa
      have hi' : i.val < (axes.val.map (·.val)).length := by simp; scalar_tac
      have hai : (axes.val.map (·.val))[i.val] = axis.val := by rw [axis_post]; simp
      rw [← hai] at hsa
      have := not_nodup_of_mem_take hi' hsa
      simp only [axesDistinctSpec, Bool.false_eq, decide_eq_false_iff_not, not_and]
      exact fun h => absurd h this
    · rename_i hb
      have hlt : axis.val < 1024 := by scalar_tac
      have hsa := hs axis.val hlt
      have hb' : seen.val[axis.val]! = false := by
        rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem (by simpa using hlt)]
        simp_all
      rw [hb', eq_comm, decide_eq_false_iff_not] at hsa
      have hi' : i.val < (axes.val.map (·.val)).length := by simp; scalar_tac
      have hai : (axes.val.map (·.val))[i.val] = axis.val := by rw [axis_post]; simp
      have htake : (axes.val.map (·.val)).take i2.val =
          (axes.val.map (·.val)).take i.val ++ [axis.val] := by
        rw [i2_post, List.take_add_one, List.getElem?_eq_getElem hi', hai, Option.toList_some]
      simp only [axesDistinctSpec, decide_eq_true_eq] at hd
      refine ⟨by scalar_tac, ?_, fun k hk => ?_, by scalar_tac⟩
      · simp only [axesDistinctSpec, decide_eq_true_eq, htake]
        refine ⟨List.nodup_append.2 ⟨hd.1, List.nodup_singleton _, ?_⟩, ?_⟩
        · intro x hx y hy
          rw [List.mem_singleton] at hy
          intro e; subst e; subst hy; exact hsa hx
        · intro x hx
          rw [List.mem_append, List.mem_singleton] at hx
          rcases hx with hx | rfl
          · exact hd.2 x hx
          · constructor <;> scalar_tac
      · rw [a_post, htake, Array.set_val_eq, List.getElem!_eq_getElem?_getD, List.getElem?_set]
        by_cases hka : axis.val = k
        · subst hka
          simp [hk]
        · have hsk := hs k hk
          rw [List.getElem!_eq_getElem?_getD] at hsk
          have hne : k ≠ axis.val := fun h => hka h.symm
          simp only [hka, ite_false, List.mem_append, List.mem_singleton, hne, or_false]
          exact hsk
    · rename_i hge
      have hall : (axes.val.map (·.val)).take i.val = axes.val.map (·.val) :=
        List.take_of_length_le (by simp; scalar_tac)
      rw [hall] at hd
      exact hd.symm
  · refine ⟨by simp, by simp [axesDistinctSpec], fun k hk => ?_⟩
    have h1024 : (1024#usize).val = 1024 := rfl
    have h0 : (0#usize).val = 0 := rfl
    simp only [Array.repeat_val, h1024, h0, List.getElem!_eq_getElem?_getD, List.getElem?_replicate,
      ite_eq_left hk, Option.getD_some, List.take_zero, List.not_mem_nil, decide_false]

@[local step]
private theorem has_zero_usize_step (values : Slice Std.Usize) :
    has_zero_usize values ⦃ b => b = decide (0 ∈ values.val.map (·.val)) ⦄ :=
  has_zero_usize_spec values

@[local step]
private theorem checked_product_step (start : Std.Usize) (values : Slice Std.Usize) :
    checked_product start values ⦃ r =>
      r.map (·.val) = checkedPrefix Usize.max start.val (values.val.map (·.val)) ⦄ :=
  checked_product_spec start values

@[local step]
private theorem axes_distinct_step (axes : Slice Std.Usize) (n : Std.Usize) :
    axes_distinct_in_range axes n ⦃ b => b = axesDistinctSpec (axes.val.map (·.val)) n.val ⦄ :=
  axes_distinct_in_range_spec axes n

@[local step]
private theorem product_zero_first_step (values : Slice Std.Usize) :
    product_zero_first_usize values ⦃ r =>
      r.map (·.val) = elementCountImpl Usize.max (values.val.map (·.val)) ⦄ :=
  product_zero_first_spec values

/-- The layout rules of `chunked_layout_valid`: `n = global.length` spatial axes with
`0 < n`, `n + e ≤ 1024`, a grid of `0 < m ≤ n` positive extents whose product is the
communicator size, and distinct in-range decomposition and permutation axes. -/
abbrev layoutValidSpec (global extra grid decomp perm : List ℕ) (ranks : ℕ) : Prop :=
  0 < global.length ∧ global.length + extra.length ≤ 1024 ∧ 0 < grid.length ∧
    grid.length ≤ global.length ∧ decomp.length = grid.length ∧ perm.length = global.length ∧
    0 ∉ global ∧ 0 ∉ grid ∧ grid.prod = ranks ∧ decomp.Nodup ∧ (∀ a ∈ decomp, a < global.length) ∧
    perm.Nodup ∧ (∀ a ∈ perm, a < global.length)

private theorem axesDistinctSpec_iff (axes : List ℕ) (n : ℕ) (hn : n ≤ 1024) :
    axesDistinctSpec axes n = true ↔ axes.Nodup ∧ ∀ a ∈ axes, a < n := by
  unfold axesDistinctSpec
  simp only [decide_eq_true_eq]
  exact ⟨fun ⟨h1, h2⟩ => ⟨h1, fun a ha => (h2 a ha).1⟩,
    fun ⟨h1, h2⟩ => ⟨h1, fun a ha => ⟨h2 a ha, by have := h2 a ha; omega⟩⟩⟩

private theorem chunked_layout_valid_spec (global extra grid decomp perm : Slice Std.Usize)
    (ranks : Std.Usize) :
    chunked_layout_valid global extra grid decomp perm ranks ⦃ valid =>
      (valid = true ↔ layoutValidSpec (global.val.map (·.val)) (extra.val.map (·.val))
        (grid.val.map (·.val)) (decomp.val.map (·.val)) (perm.val.map (·.val)) ranks.val) ⦄ := by
  unfold chunked_layout_valid layoutValidSpec
  have hr := max_rank_val
  have hrk := usize_le_max ranks
  simp only [List.length_map]
  step*
  all_goals
    have hn : global.val.length ≤ 1024 := by scalar_tac
    have hs : 0 < global.val.length ∧ global.val.length + extra.val.length ≤ 1024 ∧
        0 < grid.val.length ∧ grid.val.length ≤ global.val.length ∧
        decomp.val.length = grid.val.length ∧ perm.val.length = global.val.length := by
      simp only [usize_bne_iff, not_not] at *
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> scalar_tac
    have hb0 : 0 ∉ global.val.map (·.val) := by simpa [b_post] using ‹¬b = true›
    have hg0 : 0 ∉ grid.val.map (·.val) := by simpa [b1_post] using ‹¬b1 = true›
    rw [checkedPrefix_one _ hg0] at o_post
    have hgl : (Slice.len global).val = global.val.length := Slice.len_val global
  · simp only [Bool.false_eq_true, false_iff]
    rintro ⟨-, -, -, -, -, -, -, -, hprod, -⟩
    rw [‹o = none›, hprod, ite_eq_left hrk] at o_post
    cases o_post
  · have hpr : (grid.val.map (·.val)).prod = ranks.val := by
      rw [‹o = some product›] at o_post
      split_ifs at o_post
      · simp only [Option.map_some, Option.some.injEq] at o_post
        rw [← o_post, ‹product = ranks›]
      · cases o_post
    rw [hgl] at b2_post valid_post
    have hd := (axesDistinctSpec_iff _ _ hn).1 (b2_post ▸ ‹b2 = true›)
    rw [valid_post, axesDistinctSpec_iff _ _ hn]
    exact ⟨fun hp => ⟨hs.1, hs.2.1, hs.2.2.1, hs.2.2.2.1, hs.2.2.2.2.1, hs.2.2.2.2.2, hb0, hg0, hpr,
      hd.1, hd.2, hp.1, hp.2⟩, fun h => ⟨h.2.2.2.2.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.2.2.2⟩⟩
  · simp only [Bool.false_eq_true, false_iff]
    rintro ⟨-, -, -, -, -, -, -, -, -, hd1, hd2, -⟩
    have := (axesDistinctSpec_iff _ _ hn).2 ⟨hd1, hd2⟩
    rw [← hgl, ← b2_post] at this
    exact ‹¬b2 = true› this
  · simp only [Bool.false_eq_true, false_iff]
    rintro ⟨-, -, -, -, -, -, -, -, hprod, -⟩
    rw [‹o = some product›, hprod, ite_eq_left hrk] at o_post
    simp only [Option.map_some, Option.some.injEq] at o_post
    exact ‹¬product = ranks› (UScalar.eq_of_val_eq o_post)

private theorem chunked_header_len_spec (n e m ranks : Std.Usize) (hn : n.val ≤ 1024)
    (he : e.val ≤ 1024) (hm : m.val ≤ 1024) :
    chunked_header_len n e m ranks ⦃ r => r.map (·.val) =
      if chunkedHeaderBytes n.val e.val m.val ranks.val ≤ 1048576
      then some (chunkedHeaderBytes n.val e.val m.val ranks.val) else none ⦄ := by
  unfold chunked_header_len chunkedHeaderBytes chunkedHeaderWords
  simp only [max_header_bytes_eq]
  have hM := usize_max_ge
  step*
  all_goals
    have hi2 : i2.val = m.val + 2 * n.val + 2 := by omega
    rw [hi2] at o_post
    subst_vars
    simp only [Option.map_none, Option.map_some, gt_iff_lt, UScalar.lt_equiv, cast_to_u64_val,
      not_lt, show (1048576#u64).val = 1048576 from rfl] at *
    split_ifs <;> first | rfl | omega | (simp only [Option.some.injEq]; omega)

private theorem opt_some {o : Option Std.Usize} {x : Std.Usize} {P : Prop} [Decidable P] {v : ℕ}
    (h : o.map (·.val) = if P then some v else none) (ho : o = some x) : x.val = v ∧ P := by
  subst ho
  split_ifs at h with hp
  · simp only [Option.map_some, Option.some.injEq] at h
    exact ⟨h, hp⟩
  · cases h

private theorem elem_some {o : Option Std.Usize} {x : Std.Usize} {l : List ℕ}
    (h : o.map (·.val) = elementCountImpl Usize.max l) (ho : o = some x) :
    x.val = l.prod ∧ (0 ∈ l ∨ l.prod ≤ Usize.max) := by
  rw [elementCount_eq] at h
  subst ho
  split_ifs at h with h0 hp
  · simp only [Option.map_some, Option.some.injEq] at h
    exact ⟨h.trans (List.prod_eq_zero h0).symm, Or.inl h0⟩
  · simp only [Option.map_some, Option.some.injEq] at h
    exact ⟨h, Or.inr hp⟩
  · cases h

private theorem elem_none {o : Option Std.Usize} {l : List ℕ}
    (h : o.map (·.val) = elementCountImpl Usize.max l) (ho : o = none) :
    0 ∉ l ∧ Usize.max < l.prod := by
  rw [elementCount_eq] at h
  subst ho
  split_ifs at h with h0 hp
  · cases h
  · cases h
  · exact ⟨h0, by omega⟩

private theorem opt_none {o : Option Std.Usize} {P : Prop} [Decidable P] {v : ℕ}
    (h : o.map (·.val) = if P then some v else none) (ho : o = none) : ¬ P := by
  subst ho
  split_ifs at h with hp
  · cases h
  · exact hp

/-- The payload end `headerLen + global.prod * extra.prod * width`, with the global product
checked before a zero extra extent and every intermediate within `usize`, and the end within
`i64`. -/
def payloadEndSpec (headerLen : ℕ) (global extra : List ℕ) (width : ℕ) : Option ℕ :=
  if global.prod ≤ Usize.max ∧ (0 ∈ extra ∨ extra.prod ≤ Usize.max) ∧
      global.prod * extra.prod ≤ Usize.max ∧ global.prod * extra.prod * width ≤ Usize.max ∧
      headerLen + global.prod * extra.prod * width ≤ Usize.max ∧
      headerLen + global.prod * extra.prod * width ≤ 2 ^ 63 - 1
  then some (headerLen + global.prod * extra.prod * width) else none

private theorem chunked_payload_end_spec (header_len : Std.Usize) (global extra : Slice Std.Usize)
    (width : Std.Usize) (hg : 0 ∉ global.val.map (·.val)) :
    chunked_payload_end header_len global extra width ⦃ r => r.map (·.val) =
      payloadEndSpec header_len.val (global.val.map (·.val)) (extra.val.map (·.val)) width.val ⦄ := by
  unfold chunked_payload_end payloadEndSpec
  have hi := i64_max_val
  have hM := usize_max_le
  step*
  · rw [checkedPrefix_one _ hg] at o_post
    have hG := opt_none o_post ‹o = none›
    rw [ite_eq_right (fun h => hG h.1)]; rfl
  · rw [checkedPrefix_one _ hg] at o_post
    obtain ⟨-, hG⟩ := opt_some o_post ‹o = some elements›
    obtain ⟨hE0, hE⟩ := elem_none o1_post ‹o1 = none›
    rw [ite_eq_right (fun h => by rcases h.2.1 with h' | h' <;> [exact hE0 h'; omega])]; rfl
  all_goals
    rw [checkedPrefix_one _ hg] at o_post
    obtain ⟨he, hG⟩ := opt_some o_post ‹o = some elements›
    obtain ⟨he1, hE⟩ := elem_some o1_post ‹o1 = some elements1›
    subst_vars
    simp only [he, he1, hE, true_and] at *
  · rw [ite_eq_right (fun h => by omega)]; rfl
  · obtain ⟨-, ht, -⟩ := o2_post
    rw [ht] at o3_post
    rw [ite_eq_right (fun h => by omega)]; rfl
  · obtain ⟨-, ht, -⟩ := o2_post
    obtain ⟨-, ht1, -⟩ := o3_post
    rw [ht] at ht1
    rw [ht1] at o4_post
    rw [ite_eq_right (fun h => by omega)]; rfl
  · obtain ⟨-, ht, -⟩ := o2_post
    obtain ⟨-, ht1, -⟩ := o3_post
    obtain ⟨-, hen, -⟩ := o4_post
    rw [ht] at ht1
    rw [ht1] at hen
    simp only [gt_iff_lt, UScalar.lt_equiv, cast_to_u64_val] at *
    rw [ite_eq_right (fun h => by omega)]; rfl
  · obtain ⟨h2, ht, -⟩ := o2_post
    obtain ⟨h3, ht1, -⟩ := o3_post
    obtain ⟨h4, hen, -⟩ := o4_post
    rw [ht] at ht1 h3
    rw [ht1] at hen h4
    simp only [gt_iff_lt, UScalar.lt_equiv, cast_to_u64_val, not_lt] at *
    rw [ite_eq_left (by omega)]
    simp only [Option.map_some, hen]

/-- `chunked_header_geometry` on natural numbers: the layout rules, then a header of
`Algorithm.IoChunkedRaw.chunkedHeaderBytes` within 1 MiB, then the payload end. The result is
the header length and the payload end. -/
def headerGeometrySpec (global extra grid decomp perm : List ℕ) (ranks width : ℕ) :
    Option (ℕ × ℕ) :=
  let hb := chunkedHeaderBytes global.length extra.length grid.length ranks
  if layoutValidSpec global extra grid decomp perm ranks ∧ hb ≤ 1048576 then
    (payloadEndSpec hb global extra width).map fun e => (hb, e)
  else none

theorem chunked_header_geometry_refines_algorithm (global extra grid decomp perm : Slice Std.Usize)
    (ranks width : Std.Usize) :
    ∃ r, chunked_header_geometry global extra grid decomp perm ranks width = ok r ∧
      resultVal (fun g => (g.header_len.val, g.end.val)) r =
        toResult (headerGeometrySpec (global.val.map (·.val)) (extra.val.map (·.val))
          (grid.val.map (·.val)) (decomp.val.map (·.val)) (perm.val.map (·.val)) ranks.val
          width.val) := by
  apply wp_spec_to_exists
  unfold chunked_header_geometry headerGeometrySpec
  simp only [List.length_map]
  apply WP.spec_bind (chunked_layout_valid_spec global extra grid decomp perm ranks)
  intro b hb
  by_cases hv : b = true
  · have hL := hb.1 hv
    have hl : (Slice.len global).val = global.val.length := Slice.len_val global
    have he : (Slice.len extra).val = extra.val.length := Slice.len_val extra
    have hm : (Slice.len grid).val = grid.val.length := Slice.len_val grid
    obtain ⟨hn0, hne, hm0, hmn, -, -, hg0, -⟩ := hL
    simp only [List.length_map] at hn0 hne hm0 hmn
    simp only [hv, ↓reduceIte]
    apply WP.spec_bind (chunked_header_len_spec _ _ _ ranks (by omega) (by omega) (by omega))
    intro o ho
    rw [hl, he, hm] at ho
    cases o with
    | none =>
      simp only [WP.spec_ok]
      have hbig := opt_none ho rfl
      rw [ite_eq_right (fun h => hbig h.2)]
      rfl
    | some len =>
      obtain ⟨hlen, hsmall⟩ := opt_some ho rfl
      simp only
      apply WP.spec_bind (chunked_payload_end_spec len global extra width hg0)
      intro o1 ho1
      rw [hlen] at ho1
      rw [ite_eq_left ⟨hb.1 hv, hsmall⟩, ← ho1]
      cases o1 with
      | none => simp [WP.spec_ok, toResult, resultVal]
      | some e => simp [WP.spec_ok, toResult, resultVal, hlen]
  · have hL : ¬ layoutValidSpec _ _ _ _ _ _ := fun h => hv (hb.2 h)
    simp only [hv, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    rw [ite_eq_right (fun h => hL h.1)]
    rfl

/-- On success the header is exactly `chunkedHeaderBytes`, at most 1 MiB, and the payload
end is `header_len + global.prod * extra.prod * width < 2^63`. -/
theorem chunked_header_geometry_ok (global extra grid decomp perm : Slice Std.Usize)
    (ranks width : Std.Usize) (g : ChunkedHeaderGeometry)
    (h : chunked_header_geometry global extra grid decomp perm ranks width = ok (.Ok g)) :
    g.header_len.val = chunkedHeaderBytes global.val.length extra.val.length grid.val.length
        ranks.val ∧ g.header_len.val ≤ 1048576 ∧
      g.end.val = g.header_len.val + (global.val.map (·.val)).prod *
        (extra.val.map (·.val)).prod * width.val ∧ g.end.val < 2 ^ 63 := by
  obtain ⟨r, hr, hv⟩ := chunked_header_geometry_refines_algorithm global extra grid decomp perm
    ranks width
  rw [h, ok.injEq] at hr
  subst hr
  unfold headerGeometrySpec payloadEndSpec at hv
  simp only [List.length_map] at hv
  split_ifs at hv with h1 h2
  · simp only [Option.map_some, toResult, resultVal, core.result.Result.Ok.injEq,
      Prod.mk.injEq] at hv
    obtain ⟨e1, e2⟩ := hv
    exact ⟨e1, e1 ▸ h1.2, by rw [e2, e1], by omega⟩
  · simp [toResult, resultVal] at hv
  · simp [toResult, resultVal] at hv

/-- A global product above `usize` is rejected even when an extra extent is zero. -/
theorem chunked_header_geometry_global_overflow_first
    (global extra grid decomp perm : Slice Std.Usize) (ranks width : Std.Usize)
    (hover : Usize.max < (global.val.map (·.val)).prod) :
    chunked_header_geometry global extra grid decomp perm ranks width =
      ok (.Err .InvalidChunkedMetadata) := by
  obtain ⟨r, hr, hv⟩ := chunked_header_geometry_refines_algorithm global extra grid decomp perm
    ranks width
  rw [hr]
  unfold headerGeometrySpec payloadEndSpec at hv
  simp only [List.length_map] at hv
  split_ifs at hv with h1 h2
  · omega
  · rcases r with _ | e <;> simp_all [toResult, resultVal]
  · rcases r with _ | e <;> simp_all [toResult, resultVal]

/-! ## Big-endian component swap -/

private theorem reverse_one_chunk_spec (bytes : Slice Std.U8) (start width : Std.Usize)
    (h : start.val + width.val ≤ bytes.length) :
    reverse_one_chunk bytes start width ⦃ out => out.length = bytes.length ∧
      ∀ j, out.val[j]! = if start.val ≤ j ∧ j < start.val + width.val
        then bytes.val[2 * start.val + width.val - 1 - j]! else bytes.val[j]! ⦄ := by
  unfold reverse_one_chunk reverse_one_chunk_loop
  have hmax := Slice.length_ineq bytes
  step*
  apply loop.spec_decr_nat
    (measure := fun st : Slice Std.U8 × Std.Usize × Std.Usize => st.2.2.val - st.2.1.val)
    (inv := fun st => st.1.length = bytes.length ∧ start.val ≤ st.2.1.val ∧
      st.2.1.val ≤ st.2.2.val ∧ st.2.2.val ≤ start.val + width.val ∧
      st.2.1.val + st.2.2.val = 2 * start.val + width.val ∧
      ∀ j, st.1.val[j]! = if (start.val ≤ j ∧ j < st.2.1.val) ∨
          (st.2.2.val ≤ j ∧ j < start.val + width.val)
        then bytes.val[2 * start.val + width.val - 1 - j]! else bytes.val[j]!)
  · rintro ⟨b, lo, hi⟩ ⟨hl, hs, hlh, hhe, hsum, hj⟩
    unfold reverse_one_chunk_loop.body
    dsimp only at hl hs hlh hhe hsum hj ⊢
    step*
    · refine ⟨by simp_all, by scalar_tac, by scalar_tac, by scalar_tac, by scalar_tac, ?_, by scalar_tac⟩
      intro j
      have hgap : lo.val + 1 < hi.val := by scalar_tac
      have hlo1 : low1.val = lo.val + 1 := by scalar_tac
      have hhi1 : high1.val = hi.val - 1 := by scalar_tac
      rw [hlo1, hhi1]
      by_cases hjl : j = lo.val
      · subst hjl
        have c1 : ¬((start.val ≤ hi.val - 1 ∧ hi.val - 1 < lo.val) ∨
            (hi.val ≤ hi.val - 1 ∧ hi.val - 1 < start.val + width.val)) := by omega
        have c2 : (start.val ≤ lo.val ∧ lo.val < lo.val + 1) ∨
            (hi.val - 1 ≤ lo.val ∧ lo.val < start.val + width.val) := by omega
        rw [bytes1_post1, hhi1, hj]
        simp only [c1, c2, ↓reduceIte]
        congr 1; omega
      · by_cases hjh : j = hi.val - 1
        · subst hjh
          have c1 : ¬((start.val ≤ lo.val ∧ lo.val < lo.val) ∨
              (hi.val ≤ lo.val ∧ lo.val < start.val + width.val)) := by omega
          have c2 : (start.val ≤ hi.val - 1 ∧ hi.val - 1 < lo.val + 1) ∨
              (hi.val - 1 ≤ hi.val - 1 ∧ hi.val - 1 < start.val + width.val) := by omega
          rw [← hhi1, bytes1_post2, hj, hhi1]
          simp only [c1, c2, ↓reduceIte]
          congr 1; omega
        · rw [bytes1_post3 j hjl (by rw [hhi1]; exact hjh), hj]
          by_cases hc : (start.val ≤ j ∧ j < lo.val) ∨ (hi.val ≤ j ∧ j < start.val + width.val)
          · rw [ite_eq_left hc, ite_eq_left (by omega)]
          · rw [ite_eq_right hc, ite_eq_right (by omega)]
    · refine ⟨hl, fun j => ?_⟩
      rw [hj]
      by_cases hin : start.val ≤ j ∧ j < start.val + width.val
      · rw [ite_eq_left hin]
        by_cases hc : (start.val ≤ j ∧ j < lo.val) ∨ (hi.val ≤ j ∧ j < start.val + width.val)
        · rw [ite_eq_left hc]
        · rw [ite_eq_right hc]
          congr 1; scalar_tac
      · rw [ite_eq_right hin, ite_eq_right (by omega)]
  · refine ⟨rfl, le_refl _, by scalar_tac, by scalar_tac, by scalar_tac, fun j => ?_⟩
    rw [ite_eq_right (by scalar_tac)]

private theorem chunk_fits {cw s n : ℕ} (hs : cw ∣ s) (hn : cw ∣ n) (hlt : s < n) :
    s + cw ≤ n := by
  obtain ⟨a, rfl⟩ := hs
  obtain ⟨c, rfl⟩ := hn
  have : a < c := by
    by_contra h
    exact absurd hlt (not_lt.2 (Nat.mul_le_mul_left _ (not_lt.1 h)))
  calc cw * a + cw = cw * (a + 1) := by ring
    _ ≤ cw * c := Nat.mul_le_mul_left _ this

private theorem mirror_in_chunk {cw s j : ℕ} (hcw : 0 < cw) (hs : cw ∣ s) (h1 : s ≤ j)
    (h2 : j < s + cw) : j / cw * cw + (cw - 1 - j % cw) = 2 * s + cw - 1 - j := by
  obtain ⟨a, rfl⟩ := hs
  obtain ⟨r, rfl⟩ : ∃ r, j = cw * a + r := ⟨j - cw * a, by omega⟩
  have hr : r < cw := by omega
  rw [Nat.add_comm (cw * a) r, Nat.add_mul_div_left _ _ hcw, Nat.div_eq_of_lt hr, zero_add,
    Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hr]
  rw [Nat.mul_comm a cw]
  omega

/-- `out` is `b` with the `cw` bytes at `st` reversed. -/
def ChunkReversed (b : Slice Std.U8) (st cw : ℕ) (out : Slice Std.U8) : Prop :=
  out.length = b.length ∧ ∀ j, out.val[j]! = if st ≤ j ∧ j < st + cw
    then b.val[2 * st + cw - 1 - j]! else b.val[j]!

/-- One step of the shared `reverse_chunks*` loop body: reverse one chunk with `chunk`, then
advance by `c`. -/
def chunkLoopBody (chunk : Slice Std.U8 → Std.Usize → Result (Slice Std.U8)) (c : Std.Usize)
    (bytes : Slice Std.U8) (start : Std.Usize) :
    Result (ControlFlow (Slice Std.U8 × Std.Usize) (Slice Std.U8)) := do
  let i := Slice.len bytes
  if start < i
  then
    let bytes1 ← chunk bytes start
    let start1 ← start + c
    ok (cont (bytes1, start1))
  else ok (done bytes)

/-- Every `reverse_chunks*` loop reverses each chunk of a length that `c` divides. -/
private theorem chunk_loop_spec (chunk : Slice Std.U8 → Std.Usize → Result (Slice Std.U8))
    (c : Std.Usize) (hchunk : ∀ b st, st.val + c.val ≤ b.length →
      chunk b st ⦃ out => ChunkReversed b st.val c.val out ⦄)
    (bytes : Slice Std.U8) (hcw : 0 < c.val) (hd : c.val ∣ bytes.length) :
    loop (fun (st : Slice Std.U8 × Std.Usize) => chunkLoopBody chunk c st.1 st.2) (bytes, 0#usize)
      ⦃ out => out.length = bytes.length ∧
        ∀ j, out.val[j]! = if j < bytes.length
          then bytes.val[j / c.val * c.val + (c.val - 1 - j % c.val)]! else bytes.val[j]! ⦄ := by
  apply loop.spec_decr_nat
    (measure := fun st : Slice Std.U8 × Std.Usize => bytes.length - st.2.val)
    (inv := fun st => st.1.length = bytes.length ∧ st.2.val ≤ bytes.length ∧ c.val ∣ st.2.val ∧
      ∀ j, st.1.val[j]! = if j < st.2.val
        then bytes.val[j / c.val * c.val + (c.val - 1 - j % c.val)]! else bytes.val[j]!)
  · rintro ⟨b, st⟩ ⟨hl, hle, hdiv, hj⟩
    unfold chunkLoopBody
    dsimp only at hl hle hdiv hj ⊢
    by_cases hlt : st.val < bytes.length
    · have hlt' : st < Slice.len b := by scalar_tac
      have hfit : st.val + c.val ≤ bytes.length := chunk_fits hdiv hd hlt
      simp only [hlt', ↓reduceIte]
      apply WP.spec_bind (hchunk b st (by rw [hl]; exact hfit))
      intro b' ⟨hl', hj'⟩
      have hmax := Slice.length_ineq bytes
      apply WP.spec_bind (Usize.add_spec (x := st) (y := c) (by scalar_tac))
      intro st' hst'
      simp only [WP.spec_ok]
      have hst'v : st'.val = st.val + c.val := by scalar_tac
      refine ⟨⟨by rw [hl', hl], by omega, by rw [hst'v]; exact Nat.dvd_add hdiv (dvd_refl _),
        fun j => ?_⟩, by omega⟩
      rw [hj', hst'v]
      by_cases hin : st.val ≤ j ∧ j < st.val + c.val
      · rw [ite_eq_left hin, ite_eq_left (by omega), hj,
          ite_eq_right (by omega), mirror_in_chunk hcw hdiv hin.1 hin.2]
      · rw [ite_eq_right hin, hj]
        by_cases hj0 : j < st.val
        · rw [ite_eq_left hj0, ite_eq_left (by omega)]
        · rw [ite_eq_right hj0, ite_eq_right (by omega)]
    · have hge : ¬ st < Slice.len b := by scalar_tac
      simp only [hge, ↓reduceIte, WP.spec_ok]
      refine ⟨hl, fun j => ?_⟩
      rw [hj]
      have : st.val = bytes.length := by omega
      rw [this]
  · refine ⟨rfl, by simp, by simp, fun j => ?_⟩
    simp

private theorem getElem!_set_eq {α : Type} [Inhabited α] (l : List α) (i j : ℕ) (x : α)
    (hi : i < l.length) : (l.set i x)[j]! = if i = j then x else l[j]! := by
  simp only [List.getElem!_eq_getElem?_getD, List.getElem?_set, hi, ↓reduceIte]
  split <;> rfl

private theorem getElem!_eq_getElem {l : List Std.U8} {i : ℕ} (h : i < l.length) :
    l[i] = l[i]! := by
  simp [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem h]

private theorem reverse4_spec (b : Slice Std.U8) (st : Std.Usize) (h : st.val + 4 ≤ b.length) :
    reverse4 b st ⦃ out => ChunkReversed b st.val 4 out ⦄ := by
  have hl : st.val + 4 ≤ b.val.length := h
  unfold reverse4 ChunkReversed
  step* <;> try (subst_vars; simp only [Slice.set_length] at *; scalar_tac)
  subst_vars
  refine ⟨by simp, fun j => ?_⟩
  simp only [Slice.set_val_eq]
  repeat rw [getElem!_set_eq _ _ _ _ (by (try simp only [List.length_set]); scalar_tac)]
  simp only [i_post, i1_post, i2_post] at *
  repeat rw [getElem!_eq_getElem (by scalar_tac)]
  split_ifs <;> first | omega | (congr 1; omega) | rfl

private theorem reverse8_spec (b : Slice Std.U8) (st : Std.Usize) (h : st.val + 8 ≤ b.length) :
    reverse8 b st ⦃ out => ChunkReversed b st.val 8 out ⦄ := by
  have hl : st.val + 8 ≤ b.val.length := h
  unfold reverse8 ChunkReversed
  step* <;> try (subst_vars; simp only [Slice.set_length] at *; scalar_tac)
  subst_vars
  refine ⟨by simp, fun j => ?_⟩
  simp only [Slice.set_val_eq]
  repeat rw [getElem!_set_eq _ _ _ _ (by (try simp only [List.length_set]); scalar_tac)]
  simp only [i_post, i1_post, i2_post, i3_post, i4_post, i5_post, i6_post] at *
  repeat rw [getElem!_eq_getElem (by scalar_tac)]
  by_cases hin : st.val ≤ j ∧ j < st.val + 8
  · obtain ⟨k, rfl⟩ : ∃ k, j = st.val + k := ⟨j - st.val, by omega⟩
    have hk : k < 8 := by omega
    rw [ite_eq_left hin]
    rcases (show k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 by omega) with
      rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
      (repeat rw [ite_eq_right (by omega)]) <;> rw [ite_eq_left (by omega)] <;> (congr 1; omega)
  · repeat rw [ite_eq_right (by omega)]

/-- The common post-state of every `reverse_chunks*` path. -/
def ChunksReversed (bytes : Slice Std.U8) (cw : ℕ) (out : Slice Std.U8) : Prop :=
  out.length = bytes.length ∧ ∀ j, out.val[j]! = if j < bytes.length
    then bytes.val[j / cw * cw + (cw - 1 - j % cw)]! else bytes.val[j]!

private theorem reverse_chunks_paths_spec (bytes : Slice Std.U8) (cw : Std.Usize) (hcw : 0 < cw.val)
    (hd : cw.val ∣ bytes.length) :
    (if cw = 8#usize then reverse_chunks8 bytes
      else if cw = 4#usize then reverse_chunks4 bytes else reverse_chunks bytes cw)
      ⦃ out => ChunksReversed bytes cw.val out ⦄ := by
  unfold ChunksReversed
  split_ifs with h8 h4
  · subst h8
    exact chunk_loop_spec reverse8 8#usize (fun b st h => reverse8_spec b st h) bytes (by decide) hd
  · subst h4
    exact chunk_loop_spec reverse4 4#usize (fun b st h => reverse4_spec b st h) bytes (by decide) hd
  · exact chunk_loop_spec (fun b st => reverse_one_chunk b st cw) cw
      (fun b st h => reverse_one_chunk_spec b st cw h) bytes hcw hd

/-- `swap_component_endianness` rejects a zero width and a length that is not a multiple of it
before touching `bytes`; otherwise it computes `Algorithm.IoChunkedRaw.reverseChunks`. -/
theorem swap_component_endianness_refines_reverseChunks (bytes : Slice Std.U8)
    (component_width : Std.Usize) :
    ∃ r out, swap_component_endianness bytes component_width = ok (r, out) ∧
      if component_width.val = 0 then r = .Err .InvalidComponentWidth ∧ out = bytes
      else if bytes.length % component_width.val ≠ 0 then
        r = .Err .LengthNotMultiple ∧ out = bytes
      else r = .Ok () ∧ out.val = reverseChunks component_width.val bytes.val := by
  unfold swap_component_endianness
  by_cases h0 : component_width.val = 0
  · have h0' : component_width = 0#usize := by scalar_tac
    simp only [h0', ↓reduceIte]
    exact ⟨_, _, rfl, rfl, rfl⟩
  · have h0' : ¬ component_width = 0#usize := by scalar_tac
    simp only [h0', ↓reduceIte, h0]
    have hm : core.num.Usize.is_multiple_of (Slice.len bytes) component_width =
        ok (bytes.length % component_width.val == 0) := by
      simp [core.num.Usize.is_multiple_of, UScalar.is_multiple_of]
    rw [hm, bind_ok]
    by_cases hd : bytes.length % component_width.val = 0
    · simp only [hd, beq_self_eq_true, ↓reduceIte, ne_eq, not_true_eq_false]
      obtain ⟨out, hout, hl, hj⟩ := wp_spec_to_exists
        (reverse_chunks_paths_spec bytes component_width (by omega) (Nat.dvd_of_mod_eq_zero hd))
      refine ⟨_, out, ?_, rfl, ?_⟩
      · revert hout
        split_ifs <;> intro hout <;> rw [hout, bind_ok]
      apply List.ext_getElem (by rw [reverseChunks_length]; exact hl)
      intro j h1 h2
      have e1 := hj j
      have e2 := reverseChunks_getElem (by omega) bytes.val (Nat.dvd_of_mod_eq_zero hd) j
      have hjl : j < bytes.length := by simpa [hl] using h1
      rw [ite_eq_left hjl, ← e2] at e1
      simp only [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem h1,
        List.getElem?_eq_getElem h2, Option.getD_some] at e1
      exact e1
    · have hb : (bytes.length % component_width.val == 0) = false := by simpa using hd
      simp only [hb, Bool.false_eq_true, ↓reduceIte, ne_eq, hd, not_false_eq_true]
      exact ⟨_, _, rfl, rfl, rfl⟩

/-- Swapping twice restores the bytes, including on rejected input. -/
theorem swap_component_endianness_involutive (bytes : Slice Std.U8)
    (component_width : Std.Usize) :
    ∃ r₁ once r₂ twice, swap_component_endianness bytes component_width = ok (r₁, once) ∧
      swap_component_endianness once component_width = ok (r₂, twice) ∧ twice = bytes := by
  obtain ⟨r₁, once, h₁, hs₁⟩ := swap_component_endianness_refines_reverseChunks bytes component_width
  obtain ⟨r₂, twice, h₂, hs₂⟩ := swap_component_endianness_refines_reverseChunks once component_width
  refine ⟨r₁, once, r₂, twice, h₁, h₂, ?_⟩
  by_cases h0 : component_width.val = 0
  · simp only [h0, ↓reduceIte] at hs₁ hs₂
    rw [hs₂.2, hs₁.2]
  by_cases hd : bytes.length % component_width.val = 0
  · simp only [h0, hd, ne_eq, not_true_eq_false, ↓reduceIte] at hs₁
    have hlen : once.length = bytes.length := by
      show once.val.length = bytes.val.length
      rw [hs₁.2, reverseChunks_length]
    simp only [h0, hlen, hd, ↓reduceIte] at hs₂
    apply Slice.ext
    rw [hs₂.2, hs₁.2, reverseChunks_involutive (by omega) _ (Nat.dvd_of_mod_eq_zero hd)]
  · simp only [h0, hd, ne_eq, not_false_eq_true, ↓reduceIte] at hs₁
    rw [hs₁.2] at hs₂
    simp only [h0, hd, ne_eq, not_false_eq_true, ↓reduceIte] at hs₂
    exact hs₂.2

/-! ## End-to-end statements -/

/-- With the header geometry the kernel accepts, the rank intervals of
`Algorithm.IoChunkedRaw.chunked_offsets_disjoint_and_cover` start after the kernel's header and
the last one ends at the kernel's payload end. -/
theorem chunked_geometry_offsets_end (global extra grid decomp perm : Slice Std.Usize)
    (ranks width : Std.Usize) (g : ChunkedHeaderGeometry)
    (h : chunked_header_geometry global extra grid decomp perm ranks width = ok (.Ok g))
    (coords : ℕ → List ℕ)
    (hcoords : ∀ r < ranks.val, (coords r).length = grid.val.length ∧
      ∀ j < grid.val.length, (coords r)[j]! < (grid.val.map (·.val))[j]!)
    (hinj : ∀ r < ranks.val, ∀ s < ranks.val, coords r = coords s → r = s)
    (hsurj : ∀ c : List ℕ, c.length = grid.val.length →
      (∀ j < grid.val.length, c[j]! < (grid.val.map (·.val))[j]!) →
      ∃ r < ranks.val, coords r = c) :
    let counts := (List.range ranks.val).map fun r =>
      chunkedRankCount (global.val.map (·.val)) (extra.val.map (·.val)) (grid.val.map (·.val))
        (decomp.val.map (·.val)) (coords r)
    (∀ r < ranks.val, g.header_len.val ≤ (chunkedRankOffsets g.header_len.val width.val counts)[r]!) ∧
      chunkedFinalOffset g.header_len.val width.val counts = g.end.val := by
  intro counts
  obtain ⟨hh, -, he, -⟩ := chunked_header_geometry_ok global extra grid decomp perm ranks width g h
  obtain ⟨r, hr, hv⟩ := chunked_header_geometry_refines_algorithm global extra grid decomp perm
    ranks width
  rw [h, ok.injEq] at hr
  subst hr
  have hL : layoutValidSpec (global.val.map (·.val)) (extra.val.map (·.val))
      (grid.val.map (·.val)) (decomp.val.map (·.val)) (perm.val.map (·.val)) ranks.val := by
    unfold headerGeometrySpec at hv
    simp only [List.length_map] at hv
    split_ifs at hv with hc
    · exact hc.1
    · simp [toResult, resultVal] at hv
  obtain ⟨-, -, -, -, hdl, -, -, hg0, -, hnd, hdr, -⟩ := hL
  have main := chunked_offsets_disjoint_and_cover (global.val.map (·.val)) (extra.val.map (·.val))
    (grid.val.map (·.val)) (decomp.val.map (·.val)) ranks.val width.val g.header_len.val coords hg0
    (by simpa using hdl) hnd hdr (by simpa using hcoords) hinj (by simpa using hsurj)
  exact ⟨main.1, by rw [main.2.2.2, he]⟩

/-- On success `raw_payload_bounds` returns the start as an `i64` and the end
`byte_offset + global_elements * extra_elements * width < 2^63`. -/
theorem raw_payload_bounds_ok (global_elements extra_elements width : Std.Usize)
    (byte_offset : Std.U64) (b : RawPayloadBounds)
    (h : raw_payload_bounds global_elements extra_elements width byte_offset = ok (.Ok b)) :
    b.offset.val = byte_offset.val ∧
      b.end.val = byte_offset.val + global_elements.val * extra_elements.val * width.val ∧
      b.end.val < 2 ^ 63 := by
  obtain ⟨r, hr, hv⟩ := raw_payload_bounds_refines_spec global_elements extra_elements width
    byte_offset
  rw [h, ok.injEq] at hr
  subst hr
  unfold rawPayloadBounds at hv
  split_ifs at hv <;> simp only [resultVal, core.result.Result.Ok.injEq, Prod.mk.injEq,
    reduceCtorEq] at hv
  exact ⟨hv.1, hv.2, by omega⟩

/-- The raw kernels compose with `Algorithm.IoChunkedRaw.rawRead_refines_spec`: accepted
payload bounds, a sufficient file size and an accepted component width give
`Spec.IoPersistence.RawReadContract` for the logical read. -/
theorem raw_read_refines_spec {α : Type} (global extra : List ℕ) (global_elements extra_elements
    width : Std.Usize) (byte_offset : Std.U64) (file_size : Std.I64) (type_code : Std.U64)
    (component_width : Std.Usize) (order : ByteOrder)
    (decodeLE : (Fin (rawComponents type_code.val) →
      Fin (rawComponentWidth type_code.val width.val) → UInt8) → α)
    (file : List UInt8) (b : RawPayloadBounds)
    (hg : global_elements.val = global.prod) (he : extra_elements.val = extra.prod)
    (hb : raw_payload_bounds global_elements extra_elements width byte_offset = ok (.Ok b))
    (hs : raw_file_size_sufficient file_size b.end = ok true)
    (hfile : (file.length : ℤ) = file_size.val)
    (hw : raw_component_width type_code width = ok (.Ok component_width)) :
    component_width.val = rawComponentWidth type_code.val width.val ∧
      RawReadContract (global ++ extra) b.offset.val.toNat order (rawComponents type_code.val)
        (rawComponentWidth type_code.val width.val) decodeLE file
        (rawRead global extra b.offset.val.toNat order type_code.val width.val decodeLE file) := by
  obtain ⟨r, hr, hv⟩ := raw_component_width_spec type_code width
  rw [hw, ok.injEq] at hr
  subst hr
  split_ifs at hv with hbad
  · simp [resultVal] at hv
  simp only [resultVal, core.result.Result.Ok.injEq] at hv
  refine ⟨hv, ?_⟩
  obtain ⟨hoff, -, -⟩ := raw_payload_bounds_ok _ _ _ _ b hb
  have hto : b.offset.val.toNat = byte_offset.val := by rw [hoff]; simp
  obtain ⟨r2, hr2, hv2⟩ := raw_payload_bounds_refines_spec global_elements extra_elements width
    byte_offset
  rw [hb, ok.injEq] at hr2
  subst hr2
  rw [raw_file_size_sufficient_spec, ok.injEq, ← hfile] at hs
  rw [hto]
  apply rawRead_refines_spec global extra byte_offset.val b.end.val order type_code.val width.val
    decodeLE file (by omega) (fun hc => Nat.dvd_of_mod_eq_zero (by omega))
  · rw [← hg, ← he]
    revert hv2
    cases rawPayloadBounds global_elements.val extra_elements.val width.val byte_offset.val with
    | ok e => intro hv2; simp only [resultVal, core.result.Result.Ok.injEq, Prod.mk.injEq] at hv2; rw [hv2.2]
    | error l => intro hv2; simp [resultVal] at hv2
  · exact hs

end PencilSpec.Impl.ChunkedRawRefinement
