import Aeneas
import PencilSpec.Spec.Io.IoPersistence
import PencilSpec.Algorithm.Io.IoChunkedRaw
import PencilSpec.Impl.MpiProtocolKernel
import PencilSpec.Impl.Io.FormatKernelRefinement
import PencilSpec.Impl.Io.IoCommon
import PencilSpec.Impl.RefinementCommon

/-! Refinement of the chunked (`PNCHUNK4`) functions of `Impl.MpiProtocolKernel`, for both `usize`
widths, to `Algorithm.Io.IoChunkedRaw` and `Spec.Io.IoPersistence`. Every kernel returns an outer
`ok`. -/
namespace PencilSpec.Impl.Io.ChunkedRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Spec.Io.IoPersistence PencilSpec.Algorithm.Io.IoChunkedRaw PencilSpec.Algorithm.Io.IoFormat
open PencilSpec.Impl.MpiProtocolKernel PencilSpec.Impl.Io.IoCommon
open PencilSpec.Impl.RefinementCommon

/-! ## Rank step -/

theorem chunked_rank_step_spec (offset count width : Std.Usize) :
    ∃ r, chunked_rank_step offset count width = ok r ∧
      resultVal (·.val) r = if chunkedRankStep offset.val count.val width.val ≤ Usize.max
        then .Ok (chunkedRankStep offset.val count.val width.val)
        else .Err .InvalidChunkedMetadata := by
  apply wp_spec_to_exists; unfold chunked_rank_step chunkedRankStep
  wp_checked_mul' hm | b hb _hle
  · simp [core.option.Option.ok_or, core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok,
      resultVal, show ¬ offset.val + count.val * width.val ≤ Usize.max by omega]
  · simp only [core.option.Option.ok_or, bind_ok]; wp_try_ok b
    wp_checked_add' ha | e he hle
    · simp [WP.spec_ok, resultVal, show ¬ offset.val + count.val * width.val ≤ Usize.max by omega]
    · simp [WP.spec_ok, resultVal, hb, he, show offset.val + count.val * width.val ≤ Usize.max by omega]

/-! ## Chunked framing words -/

/-- `b"PNCHUNK4"`. -/
def chunkedMagic : List ℕ := [80, 78, 67, 72, 85, 78, 75, 52]

private theorem chunked_magic_val :
    (core.num.U64.from_le_bytes CHUNKED_MAGIC).val = leValue chunkedMagic := by
  rw [from_le_bytes_val]; unfold CHUNKED_MAGIC; rfl

def toResult {α : Type} : Option α → core.result.Result α MpiProtocolKernelError
  | some a => .Ok a
  | none => .Err .InvalidChunkedMetadata

private theorem chunked_prefix_eq : CHUNKED_PREFIX_BYTES = 96#usize := by
  unfold CHUNKED_PREFIX_BYTES; rfl

private theorem chunked_version_eq : CHUNKED_VERSION = 4#u64 := by
  unfold CHUNKED_VERSION; rfl

private theorem magic_lift :
    lift (core.num.U64.from_le_bytes CHUNKED_MAGIC) = ok (core.num.U64.from_le_bytes CHUNKED_MAGIC) :=
  rfl

local macro "chunked_parse_finish" spec:ident : tactic =>
  `(tactic| (
    try simp only [u64_bne_iff, usize_bne_iff, not_not, chunked_magic_val] at *
    first
    | scalar_tac
    | (unfold $spec toResult
       split_ifs <;> simp_all [resultVal, PublicChunkedPrefixBytes] <;>
         first
         | scalar_tac
         | exact mod_usize_pow _ (by omega)
         | (refine ⟨?_, ?_, ?_⟩ <;> exact mod_usize_pow _ (by omega)))))

/-- The prefix check on natural numbers: the 96-byte prefix of `Spec.Io.IoPersistence`, the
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
  apply wp_spec_to_exists; unfold chunked_validate_prefix
  simp only [max_header_bytes_eq, chunked_prefix_eq, chunked_version_eq, magic_lift, bind_ok]
  have := usize_max_ge; have := usize_val_le_max file_size; have := cast_u64_usize_max
  step*; all_goals chunked_parse_finish validatePrefixSpec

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
  apply wp_spec_to_exists; unfold chunked_parse_scalar_header
  simp only [chunked_prefix_eq, chunked_version_eq, magic_lift, bind_ok]
  have := usize_max_ge; have := usize_val_le_max file_size
  have := usize_val_le_max (Slice.len bytes); have := cast_u64_usize_max
  step*; all_goals chunked_parse_finish parseScalarHeaderSpec

/-- The rank words after the scalar check: each of `n`, `e` and `m` is at most 1024. -/
def parseRanksSpec (bytes : List Std.U8) : Option (ℕ × ℕ × ℕ) :=
  if PublicChunkedPrefixBytes ≤ bytes.length ∧ wordAt bytes 48 ≤ 1024 ∧ wordAt bytes 56 ≤ 1024 ∧
      wordAt bytes 64 ≤ 1024
  then some (wordAt bytes 48, wordAt bytes 56, wordAt bytes 64) else none

theorem chunked_parse_ranks_refines_spec (bytes : Slice Std.U8) :
    ∃ r, chunked_parse_ranks bytes = ok r ∧
      resultVal (fun p => (p.1.val, p.2.1.val, p.2.2.val)) r = toResult (parseRanksSpec bytes.val) := by
  apply wp_spec_to_exists; unfold chunked_parse_ranks; simp only [chunked_prefix_eq]
  have := usize_max_ge
  have : (UScalar.cast .U64 MAX_PROTOCOL_RANK).val = 1024 := by rw [cast_u64_val, max_rank_val]
  step*; all_goals chunked_parse_finish parseRanksSpec

/-- `chunked.rs::parse` up to the rank words: the framing words, then the scalar status as
`ScalarType::decode` and `is_retired_scalar_code` classify it (`Spec.Io.IoPersistence.PublicScalarCodes`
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

@[local step]
private theorem has_zero_usize_spec (values : Slice Std.Usize) :
    has_zero_usize values ⦃ b => b = decide (0 ∈ values.val.map (·.val)) ⦄ := by
  have h : has_zero_usize values = FormatKernel.contains_zero values := by
    unfold has_zero_usize has_zero_usize_loop has_zero_usize_loop.body
      FormatKernel.contains_zero FormatKernel.contains_zero_loop FormatKernel.contains_zero_loop.body; rfl
  simpa [h] using FormatKernelRefinement.contains_zero_spec values

@[local step]
private theorem checked_product_spec (start : Std.Usize) (values : Slice Std.Usize) :
    checked_product start values ⦃ r =>
      r.map (·.val) = checkedPrefixProduct Usize.max start.val (values.val.map (·.val)) ⦄ := by
  simpa [checked_product] using checked_product_loop_spec values start

private theorem checkedPrefixProduct_one (l : List ℕ) (h : 0 ∉ l) :
    checkedPrefixProduct Usize.max 1 l = if l.prod ≤ Usize.max then some l.prod else none := by
  rw [checkedPrefix_eq (by have := usize_max_ge; omega) h, one_mul]

private theorem elementCount_eq (l : List ℕ) :
    elementCountImpl Usize.max l =
      if 0 ∈ l then some 0 else if l.prod ≤ Usize.max then some l.prod else none := by
  unfold elementCountImpl
  by_cases h : 0 ∈ l
  · simp [h]
  · simp only [h, ite_false]
    exact checkedPrefixProduct_one l h

@[local step]
private theorem product_zero_first_spec (values : Slice Std.Usize) :
    product_zero_first_usize values ⦃ r =>
      r.map (·.val) = elementCountImpl Usize.max (values.val.map (·.val)) ⦄ := by
  unfold product_zero_first_usize elementCountImpl
  wp_bind (has_zero_usize_spec values) => b hb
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

@[local step]
private theorem axes_distinct_in_range_spec (axes : Slice Std.Usize) (n : Std.Usize) :
    axes_distinct_in_range axes n ⦃ b => b = axesDistinctSpec (axes.val.map (·.val)) n.val ⦄ := by
  have hr := max_rank_val
  wp_loop axes_distinct_in_range axes_distinct_in_range_loop
    measure (fun st : Aeneas.Std.Array Bool 1024#usize × Std.Usize => axes.length - st.2.val)
    inv (fun st => st.2.val ≤ axes.length ∧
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
  have hrk := usize_val_le_max ranks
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
    rw [checkedPrefixProduct_one _ hg0] at o_post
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
    simp only [Option.map_none, Option.map_some, gt_iff_lt, UScalar.lt_equiv, cast_u64_val,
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
  have hi := i64_max_val; have hM := usize_max_le
  step*
  · rw [checkedPrefixProduct_one _ hg] at o_post
    rw [ite_eq_right (fun h => opt_none o_post ‹o = none› h.1)]; rfl
  · rw [checkedPrefixProduct_one _ hg] at o_post
    obtain ⟨hE0, hE⟩ := elem_none o1_post ‹o1 = none›
    rw [ite_eq_right (fun h => by rcases h.2.1 with h' | h' <;> [exact hE0 h'; omega])]; rfl
  all_goals
    rw [checkedPrefixProduct_one _ hg] at o_post
    obtain ⟨he, hG⟩ := opt_some o_post ‹o = some elements›
    obtain ⟨he1, hE⟩ := elem_some o1_post ‹o1 = some elements1›
    subst_vars; simp only [he, he1, hE, true_and, gt_iff_lt, UScalar.lt_equiv, cast_u64_val, not_lt] at *
    try obtain ⟨h2, ht, -⟩ := o2_post
    try obtain ⟨h3, ht1, -⟩ := o3_post
    try obtain ⟨h4, hen, -⟩ := o4_post
    simp_all

/-- `chunked_header_geometry` on natural numbers: the layout rules, then a header of
`Algorithm.Io.IoChunkedRaw.chunkedHeaderBytes` within 1 MiB, then the payload end. The result is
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
  apply wp_spec_to_exists; unfold chunked_header_geometry headerGeometrySpec
  simp only [List.length_map]
  wp_bind (chunked_layout_valid_spec global extra grid decomp perm ranks) => b hb
  by_cases hv : b = true
  · obtain ⟨hn0, hne, hm0, hmn, -, -, hg0, -⟩ := hb.1 hv
    simp only [List.length_map] at hn0 hne hm0 hmn; simp only [hv, ↓reduceIte]
    wp_bind (chunked_header_len_spec _ _ _ ranks (by simp; omega)
      (by simp; omega) (by simp; omega)) => o ho
    simp only [Slice.len_val] at ho
    cases o with
    | none => wp_ok (by rw [ite_eq_right (fun h => opt_none ho rfl h.2)]; rfl)
    | some len =>
      obtain ⟨hlen, hsmall⟩ := opt_some ho rfl; simp only
      wp_bind (chunked_payload_end_spec len global extra width hg0) => o1 ho1
      rw [hlen] at ho1; rw [ite_eq_left ⟨hb.1 hv, hsmall⟩, ← ho1]
      cases o1 <;> simp [WP.spec_ok, toResult, resultVal, hlen]
  · simp only [hv, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    rw [ite_eq_right (fun h => hv (hb.2 h.1))]; rfl

private theorem chunked_header_geometry_ok_iff (global extra grid decomp perm : Slice Std.Usize)
    (ranks width : Std.Usize) (g : ChunkedHeaderGeometry)
    (h : chunked_header_geometry global extra grid decomp perm ranks width = ok (.Ok g)) :
    layoutValidSpec (global.val.map (·.val)) (extra.val.map (·.val)) (grid.val.map (·.val))
        (decomp.val.map (·.val)) (perm.val.map (·.val)) ranks.val ∧
      g.header_len.val = chunkedHeaderBytes global.val.length extra.val.length grid.val.length
        ranks.val ∧ g.header_len.val ≤ 1048576 ∧
      g.end.val = g.header_len.val + (global.val.map (·.val)).prod *
        (extra.val.map (·.val)).prod * width.val ∧ g.end.val < 2 ^ 63 := by
  obtain ⟨r, hr, hv⟩ := chunked_header_geometry_refines_algorithm global extra grid decomp perm
    ranks width
  rw [h, ok.injEq] at hr; subst hr
  unfold headerGeometrySpec payloadEndSpec at hv; simp only [List.length_map] at hv
  split_ifs at hv with h1 h2
  · simp only [Option.map_some, toResult, resultVal, core.result.Result.Ok.injEq,
      Prod.mk.injEq] at hv
    exact ⟨h1.1, hv.1, hv.1 ▸ h1.2, by rw [hv.2, hv.1], by omega⟩
  all_goals simp [toResult, resultVal] at hv

/-- On success the header is exactly `chunkedHeaderBytes`, at most 1 MiB, and the payload
end is `header_len + global.prod * extra.prod * width < 2^63`. -/
theorem chunked_header_geometry_ok (global extra grid decomp perm : Slice Std.Usize)
    (ranks width : Std.Usize) (g : ChunkedHeaderGeometry)
    (h : chunked_header_geometry global extra grid decomp perm ranks width = ok (.Ok g)) :
    g.header_len.val = chunkedHeaderBytes global.val.length extra.val.length grid.val.length
        ranks.val ∧ g.header_len.val ≤ 1048576 ∧
      g.end.val = g.header_len.val + (global.val.map (·.val)).prod *
        (extra.val.map (·.val)).prod * width.val ∧ g.end.val < 2 ^ 63 :=
  (chunked_header_geometry_ok_iff global extra grid decomp perm ranks width g h).2

/-- A global product above `usize` is rejected even when an extra extent is zero. -/
theorem chunked_header_geometry_global_overflow_first
    (global extra grid decomp perm : Slice Std.Usize) (ranks width : Std.Usize)
    (hover : Usize.max < (global.val.map (·.val)).prod) :
    chunked_header_geometry global extra grid decomp perm ranks width =
      ok (.Err .InvalidChunkedMetadata) := by
  obtain ⟨r, hr, hv⟩ := chunked_header_geometry_refines_algorithm global extra grid decomp perm
    ranks width
  rw [hr]; unfold headerGeometrySpec payloadEndSpec at hv; simp only [List.length_map] at hv
  split_ifs at hv with h1 h2
  · omega
  all_goals rcases r with _ | e <;> simp_all [toResult, resultVal]

/-- With the header geometry the kernel accepts, the rank intervals of
`Algorithm.Io.IoChunkedRaw.chunked_offsets_disjoint_and_cover` start after the kernel's header and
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
  obtain ⟨⟨-, -, -, -, hdl, -, -, hg0, -, hnd, hdr, -⟩, hh, -, he, -⟩ :=
    chunked_header_geometry_ok_iff global extra grid decomp perm ranks width g h
  have main := chunked_offsets_disjoint_and_cover (global.val.map (·.val)) (extra.val.map (·.val))
    (grid.val.map (·.val)) (decomp.val.map (·.val)) ranks.val width.val g.header_len.val coords hg0
    (by simpa using hdl) hnd hdr (by simpa using hcoords) hinj (by simpa using hsurj)
  exact ⟨main.1, by rw [main.2.2.2, he]⟩

/-! ## Coverage finals (#445): one theorem per kernel over every input -/

/-- `chunked_header_geometry` on every input: `headerGeometrySpec`, and an accepted header is
`chunkedHeaderBytes = 8 * chunkedHeaderWords` bytes long. -/
theorem chunked_header_geometry_final (global extra grid decomp perm : Slice Std.Usize)
    (ranks width : Std.Usize) :
    ∃ r, chunked_header_geometry global extra grid decomp perm ranks width = ok r ∧
      resultVal (fun g => (g.header_len.val, g.end.val)) r =
        toResult (headerGeometrySpec (global.val.map (·.val)) (extra.val.map (·.val))
          (grid.val.map (·.val)) (decomp.val.map (·.val)) (perm.val.map (·.val)) ranks.val
          width.val) ∧
      ∀ g, r = .Ok g →
        g.header_len.val = chunkedHeaderBytes global.val.length extra.val.length
          grid.val.length ranks.val ∧
        chunkedHeaderBytes global.val.length extra.val.length grid.val.length ranks.val =
          8 * chunkedHeaderWords global.val.length extra.val.length grid.val.length ranks.val := by
  obtain ⟨r, hr, hv⟩ := chunked_header_geometry_refines_algorithm global extra grid decomp perm
    ranks width
  refine ⟨r, hr, hv, fun g hg => ⟨?_, rfl⟩⟩
  subst hg
  exact (chunked_header_geometry_ok global extra grid decomp perm ranks width g hr).1

end PencilSpec.Impl.Io.ChunkedRefinement
