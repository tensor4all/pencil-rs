import Aeneas
import PencilSpec.Spec.Io.IoPersistence
import PencilSpec.Algorithm.Io.IoChunkedRaw
import PencilSpec.Impl.MpiProtocolKernel
import PencilSpec.Impl.Io.FormatKernelRefinement
import PencilSpec.Impl.Io.IoCommon
import PencilSpec.Impl.RefinementCommon

/-! Refinement of the raw MPI functions of `Impl.MpiProtocolKernel`, for both `usize` widths, to
`Algorithm.Io.IoChunkedRaw` and `Spec.Io.IoPersistence`: payload bounds, component width and the
big-endian component swap. Every kernel returns an outer `ok`. -/
namespace PencilSpec.Impl.Io.RawMpiRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Spec.Io.IoPersistence PencilSpec.Algorithm.Io.IoChunkedRaw PencilSpec.Algorithm.Io.IoFormat
open PencilSpec.Impl.MpiProtocolKernel PencilSpec.Impl.Io.IoCommon
open PencilSpec.Impl.RefinementCommon

/-! ## Raw payload checks -/

private theorem i64_rmax_u64 : (I64.rMax % 18446744073709551616).toNat = 9223372036854775807 := by
  simp [I64.rMax]

def rawLimitError : RawLimit → MpiProtocolKernelError
  | .globalPayload => .RawGlobalPayload
  | .payloadEnd => .RawPayloadEnd
  | .offset => .RawOffset

/-- `raw_payload_bounds` is `Algorithm.Io.IoChunkedRaw.rawPayloadBounds`: the exact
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
  apply wp_spec_to_exists; unfold raw_payload_bounds rawPayloadBounds; step*
  all_goals
    simp only [u64_max_eq] at *
    split_ifs <;> simp_all [resultVal, rawLimitError, i64_rmax_u64] <;>
      first | omega | exact bmod_small_pow 64 _ (by omega)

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
`Algorithm.Io.IoChunkedRaw.rawComponentWidth`. -/
theorem raw_component_width_spec (type_code : Std.U64) (width : Std.Usize) :
    ∃ r, raw_component_width type_code width = ok r ∧
      resultVal (·.val) r = if width.val = 0 ∨
          ((type_code.val = 11 ∨ type_code.val = 12) ∧ width.val % 2 ≠ 0)
        then .Err .InvalidComponentWidth else .Ok (rawComponentWidth type_code.val width.val) := by
  apply wp_spec_to_exists
  unfold raw_component_width rawComponentWidth
  step* <;> simp_all [resultVal]

/-! ## Big-endian component swap -/

private theorem reverse_one_chunk_spec (bytes : Slice Std.U8) (start width : Std.Usize)
    (h : start.val + width.val ≤ bytes.length) :
    reverse_one_chunk bytes start width ⦃ out => out.length = bytes.length ∧
      ∀ j, out.val[j]! = if start.val ≤ j ∧ j < start.val + width.val
        then bytes.val[2 * start.val + width.val - 1 - j]! else bytes.val[j]! ⦄ := by
  unfold reverse_one_chunk
  have hmax := Slice.length_ineq bytes
  step*
  wp_loop reverse_one_chunk_loop
    measure (fun st : Slice Std.U8 × Std.Usize × Std.Usize => st.2.2.val - st.2.1.val)
    inv (fun st => st.1.length = bytes.length ∧ start.val ≤ st.2.1.val ∧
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
    («measure» := fun st : Slice Std.U8 × Std.Usize => bytes.length - st.2.val)
    («inv» := fun st => st.1.length = bytes.length ∧ st.2.val ≤ bytes.length ∧ c.val ∣ st.2.val ∧
      ∀ j, st.1.val[j]! = if j < st.2.val
        then bytes.val[j / c.val * c.val + (c.val - 1 - j % c.val)]! else bytes.val[j]!)
  · rintro ⟨b, st⟩ ⟨hl, hle, hdiv, hj⟩
    unfold chunkLoopBody
    dsimp only at hl hle hdiv hj ⊢
    by_cases hlt : st.val < bytes.length
    · have hlt' : st < Slice.len b := by scalar_tac
      have hfit : st.val + c.val ≤ bytes.length := chunk_fits hdiv hd hlt
      simp only [hlt', ↓reduceIte]
      wp_bind (hchunk b st (by rw [hl]; exact hfit)) => b' ⟨hl', hj'⟩
      have hmax := Slice.length_ineq bytes
      wp_bind (Usize.add_spec (x := st) (y := c) (by scalar_tac)) => st' hst'
      wp_ok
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

local macro "reverse_set_prep" fn:ident j:ident "[" posts:Lean.Parser.Tactic.simpLemma,* "]" : tactic =>
  `(tactic| (
    unfold $fn ChunkReversed
    step* <;> try (subst_vars; simp only [Slice.set_length] at *; scalar_tac)
    subst_vars; refine ⟨by simp, fun $j => ?_⟩
    simp only [Slice.set_val_eq]
    repeat rw [getElem!_set_eq _ _ _ _ (by (try simp only [List.length_set]); scalar_tac)]
    simp only [$posts,*] at *
    repeat rw [getElem_eq_getElem! _ _ (by scalar_tac)]))

private theorem reverse4_spec (b : Slice Std.U8) (st : Std.Usize) (h : st.val + 4 ≤ b.length) :
    reverse4 b st ⦃ out => ChunkReversed b st.val 4 out ⦄ := by
  have : st.val + 4 ≤ b.val.length := h
  reverse_set_prep reverse4 j [i_post, i1_post, i2_post]
  split_ifs <;> first | omega | (congr 1; omega) | rfl

private theorem reverse8_spec (b : Slice Std.U8) (st : Std.Usize) (h : st.val + 8 ≤ b.length) :
    reverse8 b st ⦃ out => ChunkReversed b st.val 8 out ⦄ := by
  have : st.val + 8 ≤ b.val.length := h
  reverse_set_prep reverse8 j [i_post, i1_post, i2_post, i3_post, i4_post, i5_post, i6_post]
  by_cases hin : st.val ≤ j ∧ j < st.val + 8
  · obtain ⟨k, rfl⟩ : ∃ k, j = st.val + k := ⟨j - st.val, by omega⟩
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
before touching `bytes`; otherwise it computes `Algorithm.Io.IoChunkedRaw.reverseChunks`. -/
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

/-! ## End-to-end raw reads -/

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

/-- The raw kernels compose with `Algorithm.Io.IoChunkedRaw.rawRead_refines_spec`: accepted
payload bounds, a sufficient file size and an accepted component width give
`Spec.Io.IoPersistence.RawReadContract` for the logical read. -/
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

end PencilSpec.Impl.Io.RawMpiRefinement
