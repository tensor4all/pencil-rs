import Aeneas
import PencilSpec.Spec.IoPersistence
import PencilSpec.Spec.IoSession
import PencilSpec.Algorithm.IoControls
import PencilSpec.Algorithm.IoSession.Hdf5TreeWalk
import PencilSpec.Algorithm.IoSession.NamedScan
import PencilSpec.Impl.SerialLayoutKernel
import PencilSpec.Impl.Hdf5ControlKernel
import PencilSpec.Impl.MpiProtocolKernel
import PencilSpec.Impl.MpiProtocolKernelRefinement
import PencilSpec.Impl.FormatKernel
import PencilSpec.Impl.FormatKernelRefinement

/-!
# Rust-to-Algorithm-to-Spec refinement for the I/O control checks

Connects `crates/pencil-io/src/serial_layout_kernel.rs` (`Impl.SerialLayoutKernel`),
`hdf5_control_kernel.rs` (`Impl.Hdf5ControlKernel`) and the options, key, catalog and status
functions of `mpi_protocol_kernel.rs` (`Impl.MpiProtocolKernel`) to `Algorithm.IoControls`,
`Algorithm.IoSession` and `Spec.IoSession`. Every theorem holds for both 32-bit and 64-bit
`usize` and proves the outer Aeneas `ok` (no panic, no overflow) with the exact result.
`toBytes` reads a `u8` slice as `Bytes`.
- Serial HDF5 layout: `validate_serial_rank_spec`, `checked_combined_elements_spec` and
  `validate_serial_payload_bytes_spec`; `serial_layout_refines_spec` composes them with
  `FormatKernel.element_count` in the order of `serial_hdf5.rs::layout` (`serialLayout`) into
  `Algorithm.IoControls.serialHdf5Layout` at `usize::MAX` and `isize::MAX`.
- HDF5 controls: `validate_hdf5_controls_refines_spec` is `hdf5ControlsValid`;
  `encode_hdf5_control_words_spec` writes `encodeHdf5ControlWords` and leaves `out` unchanged on
  `OutputTooSmall`; `encode_hdf5_control_words_injective` recovers the accepted configuration
  of positive rank from the written words.
- HDF5 paths: `valid_hdf5_path_bytes_spec` is `validPathBytes`, and on valid UTF-8
  `valid_hdf5_path_bytes_refines_validPath` is `Hdf5TreeWalk.validPathImpl` and
  `Spec.IoSession.ValidPath PublicHdf5PathLimits` of the decoded path split at `"/"`.
- MPI-IO options: `options_descriptor_size_bounded` (the size fold of `options.rs`,
  `descriptorSize`, is `optionsDescriptorSize` within 64 KiB), `valid_mpi_hint_bytes_spec` and
  `valid_mpi_hint_bytes_strict_order`.
- Named keys: `valid_named_key_wrapper_refines_namedScan`; the structure check alone accepts
  `[0xff]` (`valid_named_key_structure_not_utf8`).
- Named catalogs: `named_catalog_entry_len_refines_namedScan` (the entry fold of
  `encode_catalog`, `catalogLen`, agrees with `NamedScan.encodeCatalog` on the 64-bit wire
  length) and `checked_catalog_len_usize_spec` (the stricter host bound `usize::MAX`).
- Named statuses: `decode_named_failure_status_refines_spec` is `decodeNamedStatus` on every
  `u64` and inverts `encodeNamedStatus` on its canonical image; `named_status_constants_spec`
  states that the exported `STATUS_*` words are `encodeNamedStatus` of their tags.
-/

namespace PencilSpec.Impl.IoControlsRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Spec.IoPersistence PencilSpec.Spec.IoSession
open PencilSpec.Algorithm.IoControls PencilSpec.Algorithm.IoSession PencilSpec.Algorithm.IoFormat
open PencilSpec.Impl.SerialLayoutKernel PencilSpec.Impl.Hdf5ControlKernel
open PencilSpec.Impl.MpiProtocolKernel
open PencilSpec.Impl.MpiProtocolKernelRefinement (resultVal)

def toBytes (s : Slice Std.U8) : Bytes := s.val.map fun b => UInt8.ofNat b.val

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

private theorem cast_u64_val (x : Std.Usize) : (UScalar.cast .U64 x).val = x.val := by
  rw [UScalar.cast_val_eq]
  apply Nat.mod_eq_of_lt
  have h1 : x.val < 2 ^ System.Platform.numBits := x.hBounds
  cases System.Platform.numBits_eq with
  | inl h => rw [h] at h1; simp; omega
  | inr h => rw [h] at h1; simp; omega

private theorem usize_max_ge : 2 ^ 32 - 1 ≤ Usize.max := by
  rw [show Usize.max = 2 ^ System.Platform.numBits - 1 by simp [Usize.max, Usize.numBits]]
  cases System.Platform.numBits_eq with
  | inl h => rw [h]
  | inr h => rw [h]; norm_num

private theorem toBytes_length (s : Slice Std.U8) : (toBytes s).length = s.length := by
  simp [toBytes]

private theorem ofNat_eq_zero (b : Std.U8) : UInt8.ofNat b.val = 0 ↔ b = 0#u8 := by
  rw [← UInt8.toNat_inj, UScalar.eq_equiv]
  simp

private theorem ofNat_inj (b c : Std.U8) : UInt8.ofNat b.val = UInt8.ofNat c.val ↔ b = c := by
  rw [← UInt8.toNat_inj, UScalar.eq_equiv]
  simp

/-! ## Serial HDF5 layout -/

private theorem serial_isize_max_le : Isize.max.toNat ≤ Usize.max := by
  have h : Usize.max = 2 ^ System.Platform.numBits - 1 := by simp [Usize.max, Usize.numBits]
  simp only [Isize.max, Isize.numBits, IScalarTy.Isize_numBits_eq, h]
  cases System.Platform.numBits_eq with
  | inl h => rw [h]; norm_num
  | inr h => rw [h]; norm_num

private theorem serial_hcast_isize_max :
    (IScalar.hcast .Usize core.num.Isize.MAX : Std.Usize).val = Isize.max.toNat := by
  have hnn : (0 : Int) ≤ Isize.max := by
    simp only [Isize.max, Isize.numBits, IScalarTy.Isize_numBits_eq]
    cases System.Platform.numBits_eq with
    | inl h => rw [h]; norm_num
    | inr h => rw [h]; norm_num
  have hlt : Isize.max < (Usize.max : Int) := by
    simp only [Isize.max, Usize.max, Isize.numBits, Usize.numBits, IScalarTy.Isize_numBits_eq,
      UScalarTy.Usize_numBits_eq]
    cases System.Platform.numBits_eq with
    | inl h => rw [h]; norm_num
    | inr h => rw [h]; norm_num
  have h := IScalar.hcast_inBounds_spec (tgt_ty := .Usize) core.num.Isize.MAX
    ⟨by simpa [core.num.Isize.MAX] using hnn, by simp [core.num.Isize.MAX]; scalar_tac⟩
  simp only [lift, WP.spec_ok] at h
  have hlt' : Isize.max < 2 ^ System.Platform.numBits := by
    have : (Usize.max : Int) = 2 ^ System.Platform.numBits - 1 := by
      simp [Usize.max, Usize.numBits]
    omega
  simp [core.num.Isize.MAX, Int.emod_eq_of_lt hnn hlt']

theorem validate_serial_rank_spec (global_rank extra_rank : Std.Usize) :
    validate_serial_rank global_rank extra_rank =
      ok (if 0 < global_rank.val ∧ global_rank.val + extra_rank.val ≤ 32 then .Ok ()
        else .Err .InvalidRank) := by
  unfold validate_serial_rank
  by_cases h0 : global_rank = 0#usize
  · have : global_rank.val = 0 := by simp [h0]
    simp [h0]
  · have hpos : 0 < global_rank.val := by
      rcases Nat.eq_zero_or_pos global_rank.val with h | h
      · exact absurd (UScalar.eq_of_val_eq (by simp [h])) h0
      · exact h
    have ha := Usize.checked_add_bv_spec global_rank extra_rank
    simp only [h0, ite_false, lift, bind_ok]
    cases hc : global_rank.checked_add extra_rank with
    | none =>
      rw [hc] at ha
      have := usize_max_ge
      simp only
      rw [ite_eq_right_of_eq_false _ _ (eq_false (by omega))]
    | some r =>
      rw [hc] at ha
      obtain ⟨-, hr, -⟩ := ha
      simp only [SERIAL_MAX_RANK]
      by_cases hle : global_rank.val + extra_rank.val ≤ 32
      · rw [ite_eq_left_of_eq_true _ _ (eq_true (by scalar_tac)),
          ite_eq_left_of_eq_true _ _ (eq_true ⟨hpos, hle⟩)]
      · rw [ite_eq_right_of_eq_false _ _ (eq_false (by scalar_tac)),
          ite_eq_right_of_eq_false _ _ (eq_false (by omega))]

theorem checked_combined_elements_spec (global_elements extra_elements : Std.Usize) :
    ∃ r, checked_combined_elements global_elements extra_elements = ok r ∧
      match r with
      | .Ok n => n.val = global_elements.val * extra_elements.val ∧
          global_elements.val * extra_elements.val ≤ Usize.max
      | .Err e =>
          e = .GlobalElementLimit ∧ Usize.max < global_elements.val * extra_elements.val := by
  unfold checked_combined_elements
  have hm := Usize.checked_mul_bv_spec global_elements extra_elements
  simp only [lift, bind_ok]
  cases hc : global_elements.checked_mul extra_elements with
  | none =>
    rw [hc] at hm
    exact ⟨_, rfl, rfl, hm⟩
  | some n =>
    rw [hc] at hm
    exact ⟨_, rfl, hm.2.1, hm.1⟩

theorem validate_serial_payload_bytes_spec (elements len width : Std.Usize) :
    ∃ r, validate_serial_payload_bytes elements len width = ok r ∧
      match r with
      | .Ok bytes => elements = len ∧ bytes.val = len.val * width.val ∧
          len.val * width.val ≤ Isize.max.toNat
      | .Err e => (elements ≠ len ∧ e = .SliceLengthMismatch) ∨
          (elements = len ∧ Isize.max.toNat < len.val * width.val ∧ e = .SerialPayloadBytes) := by
  unfold validate_serial_payload_bytes
  by_cases he : elements = len
  · subst he
    have hm := Usize.checked_mul_bv_spec elements width
    simp only [bne_self_eq_false, Bool.false_eq_true, ite_false, lift, bind_ok]
    cases hc : elements.checked_mul width with
    | none =>
      rw [hc] at hm
      have := serial_isize_max_le
      exact ⟨_, rfl, Or.inr ⟨by simp, by omega, rfl⟩⟩
    | some b =>
      rw [hc] at hm
      obtain ⟨-, hb, -⟩ := hm
      have hi := serial_hcast_isize_max
      dsimp only

      by_cases hle : elements.val * width.val ≤ Isize.max.toNat
      · rw [ite_eq_left_of_eq_true _ _ (eq_true (by scalar_tac))]
        exact ⟨_, rfl, by simp, hb, hle⟩
      · rw [ite_eq_right_of_eq_false _ _ (eq_false (by scalar_tac))]
        exact ⟨_, rfl, Or.inr ⟨by simp, by omega, rfl⟩⟩
  · simp only [bne_iff_ne, ne_eq, he, not_false_eq_true, ite_true]
    exact ⟨_, rfl, Or.inl ⟨trivial, rfl⟩⟩

/-- `serial_hdf5.rs::layout` up to its native shape: the rank check, `element_count` of
`global`, the zero short-circuit, `element_count` of `extra` and the combined product, then the
slice length and payload bytes. -/
def serialLayout (global extra : Slice Std.Usize) (len width : Std.Usize) :
    Result (Except SerialLayoutError Std.Usize) := do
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
        | .Err _ => ok (.error .serialPayloadBytes)

private theorem serial_zero_first (dims : Slice Std.Usize) :
    ∃ r, FormatKernel.element_count dims = ok r ∧
      FormatKernelRefinement.okVal r = zeroFirstProduct Usize.max (dims.val.map (·.val)) := by
  obtain ⟨-, r, hr, -, hs⟩ := FormatKernelRefinement.element_count_refines_spec dims
  exact ⟨r, hr, hs⟩

private theorem serial_payload_tail (elements len width : Std.Usize) :
    ∃ r, (do
        let bytes ← validate_serial_payload_bytes elements len width
        match bytes with
        | .Ok bytes => ok (.ok bytes)
        | .Err .SliceLengthMismatch => ok (.error .sliceLengthMismatch)
        | .Err _ => ok (.error .serialPayloadBytes) :
          Result (Except SerialLayoutError Std.Usize)) = ok r ∧
      r.map (·.val) = (if elements.val ≠ len.val then do
          throw SerialLayoutError.sliceLengthMismatch
          if len.val * width.val ≤ Isize.max.toNat then pure (len.val * width.val)
            else throw SerialLayoutError.serialPayloadBytes
        else if len.val * width.val ≤ Isize.max.toNat then pure (len.val * width.val)
          else throw SerialLayoutError.serialPayloadBytes) := by
  obtain ⟨r, hr, hs⟩ := validate_serial_payload_bytes_spec elements len width
  rw [hr, bind_ok]
  cases r with
  | Ok bytes =>
    obtain ⟨he, hb, hle⟩ := hs
    subst he
    refine ⟨_, rfl, ?_⟩
    simp [hb, hle, Except.map, pure, Except.pure]
  | Err e =>
    rcases hs with ⟨hne, rfl⟩ | ⟨he, hlt, rfl⟩
    · have : elements.val ≠ len.val := fun h => hne (UScalar.eq_of_val_eq h)
      refine ⟨_, rfl, ?_⟩
      simp [this, Except.map, throw, throwThe, MonadExceptOf.throw]
      rfl
    · subst he
      refine ⟨_, rfl, ?_⟩
      simp [not_le.2 hlt, Except.map, throw, throwThe, MonadExceptOf.throw]

theorem serial_layout_refines_spec (global extra : Slice Std.Usize) (len width : Std.Usize) :
    ∃ r, serialLayout global extra len width = ok r ∧
      r.map (·.val) = serialHdf5Layout Usize.max Isize.max.toNat (global.val.map (·.val))
        (extra.val.map (·.val)) len.val width.val := by
  unfold serialLayout serialHdf5Layout
  rw [validate_serial_rank_spec]
  have hgl : (Slice.len global).val = (global.val.map (·.val)).length := by simp
  have hel : (Slice.len extra).val = (extra.val.map (·.val)).length := by simp
  by_cases hr : 0 < (Slice.len global).val ∧ (Slice.len global).val + (Slice.len extra).val ≤ 32
  · have hr' : ¬((global.val.map (·.val)).length = 0 ∨
        32 < (global.val.map (·.val)).length + (extra.val.map (·.val)).length) := by omega
    simp only [hr, and_self, ite_true, bind_ok, hr', ite_false]
    obtain ⟨g, hg, hgv⟩ := serial_zero_first global
    rw [hg]
    cases g with
    | Err e =>
      rw [← hgv]
      simp only [bind_ok]
      refine ⟨_, rfl, ?_⟩
      simp [FormatKernelRefinement.okVal]
      rfl
    | Ok g =>
      rw [← hgv]
      dsimp only [FormatKernelRefinement.okVal]
      simp only [bind_ok]
      by_cases hz : g.val = 0 ∨ 0 ∈ extra.val.map (·.val)
      · simp only [hz, ite_true, bind_ok, pure_bind]
        exact serial_payload_tail 0#usize len width
      · simp only [hz, ite_false]
        have hg0 : g.val ≠ 0 := by tauto
        have he0 : 0 ∉ extra.val.map (·.val) := by tauto
        obtain ⟨e, he, hev⟩ := serial_zero_first extra
        rw [he, bind_ok, ← hev]
        cases e with
        | Err err =>
          simp only [bind_ok]
          refine ⟨_, rfl, ?_⟩
          simp [FormatKernelRefinement.okVal]
          rfl
        | Ok e =>
          dsimp only [FormatKernelRefinement.okVal]
          obtain ⟨n, hn, hns⟩ := checked_combined_elements_spec g e
          rw [hn, bind_ok]
          cases n with
          | Err err =>
            obtain ⟨rfl, hbig⟩ := hns
            simp only [bind_ok]
            refine ⟨_, rfl, ?_⟩
            simp [not_le.2 hbig]
            rfl
          | Ok n =>
            obtain ⟨hnv, hle⟩ := hns
            simp only [bind_ok]
            simp only [hle, ↓reduceIte, pure_bind]
            rw [← hnv]
            exact serial_payload_tail n len width
  · have hr' : ((global.val.map (·.val)).length = 0 ∨
        32 < (global.val.map (·.val)).length + (extra.val.map (·.val)).length) := by omega
    simp only [hr, ite_false, bind_ok, hr', ite_true]
    exact ⟨_, rfl, rfl⟩

/-! ## HDF5 chunk and filter controls -/

/-- The filter configuration the wrapper passes: `has_chunks` selects `chunks`, `has_deflate`
selects `deflate_level`. -/
def filtersOf (has_chunks : Bool) (chunks : Slice Std.Usize) (shuffle has_deflate : Bool)
    (deflate_level : Std.U8) : Hdf5Filters :=
  ⟨if has_chunks then some (chunks.val.map (·.val)) else none, shuffle,
    if has_deflate then some deflate_level.val else none⟩

private abbrev hdf5ChunksOk (b : ℕ) (cs : List ℕ) : Prop :=
  (∀ c ∈ cs, 0 < c ∧ c ≤ 2 ^ 32 - 1) ∧ b * cs.prod < 2 ^ 32

private theorem hdf5_prod_pos (cs : List ℕ) (h : ∀ c ∈ cs, 0 < c ∧ c ≤ 2 ^ 32 - 1) :
    0 < cs.prod :=
  List.prod_pos fun c hc => (h c hc).1

private theorem hdf5_shift_32 : (1#u64 <<< 32#i32 : Result U64) = ok 4294967296#u64 := by
  rfl

private theorem chunks_valid_wp (chunks : Slice Std.Usize) (width : Std.Usize) :
    chunks_valid chunks width ⦃ r =>
      r = decide (hdf5ChunksOk width.val (chunks.val.map (·.val))) ⦄ := by
    unfold chunks_valid chunks_valid_loop
    simp only [lift, bind_ok]
    apply loop.spec_decr_nat (measure := fun st : Std.U64 × Std.Usize => chunks.length - st.2.val)
      (inv := fun st => st.2.val ≤ chunks.length ∧
        (hdf5ChunksOk width.val (chunks.val.map (·.val)) ↔
          hdf5ChunksOk st.1.val ((chunks.val.map (·.val)).drop st.2.val)))
    · rintro ⟨b, a⟩ ⟨ha, hp⟩
      dsimp only at ha hp ⊢
      unfold chunks_valid_loop.body
      by_cases hlt : a.val < chunks.length
      · have hlt' : a < Slice.len chunks := by simpa using hlt
        simp only [hlt', ↓reduceIte]
        apply WP.spec_bind (Slice.index_usize_spec chunks a hlt)
        intro x hx
        have hlen : a.val < (chunks.val.map (·.val)).length := by simpa using hlt
        have hdrop : (chunks.val.map (·.val)).drop a.val =
            x.val :: (chunks.val.map (·.val)).drop (a.val + 1) := by
          rw [List.drop_eq_getElem_cons hlen, List.getElem_map, hx]
        rw [hdrop] at hp
        by_cases h0 : x = 0#usize
        · simp only [h0, ↓reduceIte, WP.spec_ok, hp]
          simp [hdf5ChunksOk]
        · have h0v : x.val ≠ 0 := fun h => h0 (by scalar_tac)
          simp only [h0, ↓reduceIte, lift, bind_ok]
          by_cases hbig : x.val > 4294967295
          · have hbig' : (UScalar.cast .U64 x) > UScalar.cast .U64 core.num.U32.MAX := by
              show (UScalar.cast .U64 x).val > (UScalar.cast .U64 core.num.U32.MAX).val
              rw [cast_u64_val]; exact hbig
            simp only [hbig', ↓reduceIte, WP.spec_ok, hp]
            simp [hdf5ChunksOk]
            omega
          · have hbig' : ¬ (UScalar.cast .U64 x) > UScalar.cast .U64 core.num.U32.MAX := by
              show ¬ (UScalar.cast .U64 x).val > (UScalar.cast .U64 core.num.U32.MAX).val
              rw [cast_u64_val]; exact hbig
            simp only [hbig', ↓reduceIte]
            have hchk := U64.checked_mul_bv_spec b (UScalar.cast .U64 x)
            rw [cast_u64_val] at hchk
            have hm : U64.max = 2 ^ 64 - 1 := by simp [U64.max, U64.numBits]
            cases hmul : U64.checked_mul b (UScalar.cast .U64 x) with
            | none =>
              rw [hmul, hm] at hchk
              simp only [WP.spec_ok, hp]
              simp only [hdf5ChunksOk, List.mem_cons, List.prod_cons, forall_eq_or_imp,
                decide_eq_false_iff_not, not_and, Bool.false_eq, not_lt]
              rintro ⟨-, hall⟩
              simp only at hchk
              have hle : b.val * x.val ≤
                  b.val * (x.val * ((chunks.val.map (·.val)).drop (a.val + 1)).prod) := by
                rw [← mul_assoc]; exact Nat.le_mul_of_pos_right _ (hdf5_prod_pos _ hall)
              omega
            | some next =>
              rw [hmul] at hchk
              obtain ⟨-, hnext, -⟩ := hchk
              simp only
              apply WP.spec_bind (Usize.add_spec (x := a) (y := 1#usize)
                (by have h1 := Slice.length_ineq chunks; simp only [Slice.length] at hlt
                    simp; omega))
              intro a1 ha1
              have ha1' : a1.val = a.val + 1 := by simpa using ha1
              simp only [WP.spec_ok]
              refine ⟨⟨by omega, ?_⟩, by omega⟩
              rw [hp, ha1', hnext]
              simp only [hdf5ChunksOk, List.mem_cons, List.prod_cons, forall_eq_or_imp]
              constructor
              · rintro ⟨⟨-, hall⟩, hlt⟩; exact ⟨hall, by rw [mul_assoc]; exact hlt⟩
              · rintro ⟨hall, hlt⟩
                exact ⟨⟨⟨by omega, by omega⟩, hall⟩, by rw [← mul_assoc]; exact hlt⟩
      · have hge : ¬ a < Slice.len chunks := by simpa using hlt
        simp only [hge, ↓reduceIte]
        rw [hdf5_shift_32]
        simp only [bind_ok, WP.spec_ok]
        have hall : (chunks.val.map (·.val)).drop a.val = [] :=
          List.drop_of_length_le (by simp at *; omega)
        simp only [hp, hall]
        simp [hdf5ChunksOk]
    · exact ⟨by simp, by simp⟩

private theorem chunks_valid_spec (chunks : Slice Std.Usize) (width : Std.Usize) :
    chunks_valid chunks width =
      ok (decide (hdf5ChunksOk width.val (chunks.val.map (·.val)))) := by
  obtain ⟨v, hv, hp⟩ := wp_spec_to_exists (chunks_valid_wp chunks width)
  rw [hv, hp]

open PencilSpec.Algorithm.IoControls PencilSpec.Impl.IoControlsRefinement in
theorem validate_hdf5_controls_refines_spec (has_chunks : Bool) (chunks : Slice Std.Usize)
    (rank width : Std.Usize) (shuffle has_deflate : Bool) (deflate_level : Std.U8)
    (collective : Bool) :
    validate_hdf5_controls has_chunks chunks rank width shuffle has_deflate deflate_level
        collective =
      ok (hdf5ControlsValid (filtersOf has_chunks chunks shuffle has_deflate deflate_level)
        rank.val width.val collective) := by
  have hmax : HDF5_MAX_RANK.val = 32 := by simp [HDF5_MAX_RANK]
  unfold validate_hdf5_controls
  simp only [chunks_valid_spec, hdf5ControlsValid, filtersOf]
  cases has_chunks <;> cases shuffle <;> cases has_deflate <;> cases collective <;>
    simp [hmax] <;> split_ifs <;> simp_all <;>
    (rename_i h; intro h1 h2; have := h h1; omega)

private theorem enc_set_append (p d : List ℕ) (x : ℕ) (h : p.length < d.length) :
    (p ++ d.drop p.length).set p.length x = p ++ x :: d.drop (p.length + 1) := by
  rw [List.set_append_right _ _ (le_refl _), Nat.sub_self, List.drop_eq_getElem_cons h]
  rfl

private theorem enc_loop_spec (chunks : Slice Std.Usize) (s : Slice Std.U64) (pre : List ℕ)
    (hpre : pre.length = 4) (hlen : chunks.length + 4 ≤ s.length)
    (hs : s.val.map (·.val) = pre ++ (s.val.map (·.val)).drop 4) :
    encode_hdf5_control_words_loop chunks s 0#usize ⦃ s' =>
      s'.val.map (·.val) = pre ++ chunks.val.map (·.val) ++
        (s.val.map (·.val)).drop (chunks.length + 4) ⦄ := by
  unfold encode_hdf5_control_words_loop
  apply loop.spec_decr_nat
    (measure := fun st : Slice Std.U64 × Std.Usize => chunks.length - st.2.val)
    (inv := fun st => st.2.val ≤ chunks.length ∧ st.1.length = s.length ∧
      st.1.val.map (·.val) = pre ++ (chunks.val.map (·.val)).take st.2.val ++
        (s.val.map (·.val)).drop (st.2.val + 4))
  · rintro ⟨t, a⟩ ⟨ha, hl, ht⟩
    dsimp only at ha hl ht ⊢
    unfold encode_hdf5_control_words_loop.body
    by_cases hlt : a.val < chunks.length
    · have hlt' : a < Slice.len chunks := by simpa using hlt
      simp only [hlt', ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec chunks a hlt)
      intro x hx
      apply WP.spec_bind (Usize.add_spec (x := a) (y := 4#usize)
        (by have := Slice.length_ineq s; simp [Slice.length] at hlen hl hlt ⊢; omega))
      intro i2 hi2
      have hi2' : i2.val = a.val + 4 := by simpa using hi2
      simp only [lift, bind_ok]
      apply WP.spec_bind (Slice.update_spec t i2 _ (by rw [hl]; omega))
      intro t1 ht1
      apply WP.spec_bind (Usize.add_spec (x := a) (y := 1#usize)
        (by have := Slice.length_ineq chunks; simp [Slice.length] at hlt ⊢; omega))
      intro a1 ha1
      simp only [WP.spec_ok]
      have ha1' : a1.val = a.val + 1 := by simpa using ha1
      refine ⟨⟨by omega, by simp [ht1, hl, Slice.length], ?_⟩, by omega⟩
      have hp : (pre ++ (chunks.val.map (·.val)).take a.val).length = a.val + 4 := by
        simp [hpre, Slice.length] at hlt ⊢; omega
      have hset := enc_set_append (pre ++ (chunks.val.map (·.val)).take a.val)
        (s.val.map (·.val)) (chunks.val[a.val]'hlt).val
        (by rw [hp]; simp [Slice.length] at hlen hlt ⊢; omega)
      rw [hp] at hset
      rw [ht1, Slice.set_val_eq, List.map_set, ht, hi2', ha1', cast_u64_val, hx, hset,
        List.take_succ_eq_append_getElem (by simpa [Slice.length] using hlt)]
      simp [Nat.add_right_comm]
    · have hge : ¬ a < Slice.len chunks := by simpa using hlt
      simp only [hge, ↓reduceIte, WP.spec_ok]
      have ha' : a.val = chunks.length := by omega
      rw [ht, ha', List.take_of_length_le (by simp [Slice.length])]
  · refine ⟨by simp, rfl, ?_⟩
    simpa using hs

/-- The wrapper passes an empty `chunks` when it has none. -/
theorem encode_hdf5_control_words_spec (has_chunks : Bool) (chunks : Slice Std.Usize)
    (shuffle has_deflate : Bool) (deflate_level : Std.U8) (out : Slice Std.U64)
    (empty : has_chunks = true ∨ chunks.val = []) :
    ∃ r out', encode_hdf5_control_words chunks shuffle has_deflate deflate_level out =
        ok (r, out') ∧
      if chunks.length + 4 ≤ out.length then
        (∃ len : Std.Usize, r = .Ok len ∧ len.val = chunks.length + 4) ∧
          out'.val.map (·.val) =
            encodeHdf5ControlWords
                (filtersOf has_chunks chunks shuffle has_deflate deflate_level) ++
              (out.val.map (·.val)).drop (chunks.length + 4)
      else r = .Err .OutputTooSmall ∧ out' = out := by
  suffices h : encode_hdf5_control_words chunks shuffle has_deflate deflate_level out ⦃ p =>
      if chunks.length + 4 ≤ out.length then
        (∃ len : Std.Usize, p.1 = .Ok len ∧ len.val = chunks.length + 4) ∧
          p.2.val.map (·.val) =
            encodeHdf5ControlWords
                (filtersOf has_chunks chunks shuffle has_deflate deflate_level) ++
              (out.val.map (·.val)).drop (chunks.length + 4)
      else p.1 = .Err .OutputTooSmall ∧ p.2 = out ⦄ by
    obtain ⟨⟨r, o⟩, hv, hp⟩ := wp_spec_to_exists h
    exact ⟨r, o, hv, hp⟩
  unfold encode_hdf5_control_words
  have ha := Usize.checked_add_bv_spec (Slice.len chunks) 4#usize
  have hout := Slice.length_ineq out
  cases h2 : Usize.checked_add (Slice.len chunks) 4#usize with
  | none =>
    rw [h2] at ha
    simp only [lift, h2, bind_ok, WP.spec_ok]
    have hn : ¬ chunks.length + 4 ≤ out.length := by simp [Slice.length] at ha ⊢; omega
    simp [hn]
  | some len =>
    rw [h2] at ha
    obtain ⟨_, hlen, -⟩ := ha
    simp only [lift, h2, bind_ok]
    by_cases hfit : chunks.length + 4 ≤ out.length
    · have hng : ¬ len > Slice.len out := by simp [Slice.length] at hlen hfit ⊢; omega
      simp only [hng, ↓reduceIte, hfit]
      have h4 : 4 ≤ out.val.length := by simp [Slice.length] at hfit; omega
      obtain ⟨o0, o1, o2, o3, rest, hor⟩ :
          ∃ o0 o1 o2 o3 rest, out.val = o0 :: o1 :: o2 :: o3 :: rest := by
        match hv : out.val, h4 with
        | o0 :: o1 :: o2 :: o3 :: rest, _ => exact ⟨o0, o1, o2, o3, rest, rfl⟩
      have hsh : (if shuffle = true then ok 1#u64 else ok 0#u64) =
          ok (if shuffle then 1#u64 else 0#u64) := by cases shuffle <;> rfl
      obtain ⟨d, hd, hdv⟩ : ∃ d : Std.U64, (if has_deflate = true then
          UScalar.cast UScalarTy.U64 deflate_level + 1#u64 else ok 0#u64) = ok d ∧
          d.val = if has_deflate then deflate_level.val + 1 else 0 := by
        cases has_deflate
        · exact ⟨_, rfl, rfl⟩
        · have hc : (UScalar.cast UScalarTy.U64 deflate_level).val = deflate_level.val := by
            rw [UScalar.cast_val_eq]; apply Nat.mod_eq_of_lt
            have := deflate_level.hBounds; simp at this ⊢; omega
          have hb : (UScalar.cast UScalarTy.U64 deflate_level).val + (1#u64).val ≤ U64.max := by
            scalar_tac
          obtain ⟨z, hz, hzv⟩ := wp_spec_to_exists (U64.add_spec hb)
          exact ⟨z, by simpa using hz, by simp [hzv, hc]⟩
      apply WP.spec_bind (Slice.update_spec out 0#usize 2#u64 (by simp [Slice.length]; omega))
      intro t1 ht1
      rw [hsh, hd]
      simp only [bind_ok]
      apply WP.spec_bind (Slice.update_spec t1 1#usize _ (by simp [ht1, Slice.length]; omega))
      intro t2 ht2
      apply WP.spec_bind (Slice.update_spec t2 2#usize d (by simp [ht2, ht1, Slice.length]; omega))
      intro t3 ht3
      apply WP.spec_bind (Slice.update_spec t3 3#usize _
        (by simp [ht3, ht2, ht1, Slice.length]; omega))
      intro t4 ht4
      have ht4v : t4.val = 2#u64 :: (if shuffle then 1#u64 else 0#u64) :: d ::
          UScalar.cast UScalarTy.U64 chunks.len :: rest := by
        simp [ht4, ht3, ht2, ht1, hor]
      apply WP.spec_bind (enc_loop_spec chunks t4
        [2, if shuffle then 1 else 0, d.val, chunks.length] (by simp)
        (by simp [Slice.length, ht4v, hor] at hfit ⊢; omega)
        (by simp [ht4v]; cases shuffle <;> simp))
      intro t5 ht5
      simp only [WP.spec_ok]
      refine ⟨⟨len, rfl, by simpa [Slice.length] using hlen⟩, ?_⟩
      rw [ht5, ht4v]
      have hc : (chunks.val.map (·.val)) = ((filtersOf has_chunks chunks shuffle has_deflate
          deflate_level).chunks.getD []) := by
        rcases empty with h | h
        · simp [filtersOf, h]
        · cases has_chunks <;> simp [filtersOf, h]
      simp only [encodeHdf5ControlWords, ← hc, hdv, hor]
      cases shuffle <;> cases has_deflate <;> simp [filtersOf, Slice.length]
    · have hg : len > Slice.len out := by simp [Slice.length] at hlen hfit ⊢; omega
      simp [hg, hfit]

/-- Two accepted configurations of positive rank that write the same words are equal. -/
theorem encode_hdf5_control_words_injective {hasA hasB : Bool} {chunksA chunksB : Slice Std.Usize}
    {rankA rankB widthA widthB : Std.Usize} {shuffleA shuffleB deflateA deflateB : Bool}
    {levelA levelB : Std.U8} {collectiveA collectiveB : Bool} {out outA outB : Slice Std.U64}
    {lenA lenB : Std.Usize}
    (posA : 0 < rankA.val) (posB : 0 < rankB.val)
    (validA : validate_hdf5_controls hasA chunksA rankA widthA shuffleA deflateA levelA
      collectiveA = ok true)
    (validB : validate_hdf5_controls hasB chunksB rankB widthB shuffleB deflateB levelB
      collectiveB = ok true)
    (emptyA : hasA = true ∨ chunksA.val = []) (emptyB : hasB = true ∨ chunksB.val = [])
    (encA : encode_hdf5_control_words chunksA shuffleA deflateA levelA out = ok (.Ok lenA, outA))
    (encB : encode_hdf5_control_words chunksB shuffleB deflateB levelB out = ok (.Ok lenB, outB))
    (same : outA.val.take lenA.val = outB.val.take lenB.val) :
    filtersOf hasA chunksA shuffleA deflateA levelA =
      filtersOf hasB chunksB shuffleB deflateB levelB := by
  have words (has : Bool) (chunks : Slice Std.Usize) (sh dfl : Bool) (lvl : Std.U8)
      (o : Slice Std.U64) (len : Std.Usize) (emp : has = true ∨ chunks.val = [])
      (enc : encode_hdf5_control_words chunks sh dfl lvl out = ok (.Ok len, o)) :
      (o.val.take len.val).map (·.val) =
        encodeHdf5ControlWords (filtersOf has chunks sh dfl lvl) := by
    obtain ⟨r, o', e, spec⟩ := encode_hdf5_control_words_spec has chunks sh dfl lvl out emp
    rw [enc] at e
    simp only [Result.ok.injEq, Prod.mk.injEq] at e
    obtain ⟨rfl, rfl⟩ := e
    split_ifs at spec
    · obtain ⟨⟨l, hl, hlv⟩, hs⟩ := spec
      cases hl
      have hw : (encodeHdf5ControlWords (filtersOf has chunks sh dfl lvl)).length = len.val := by
        rcases emp with h | h
        · simp [encodeHdf5ControlWords, filtersOf, h, hlv, Slice.length]
        · cases has <;> simp [encodeHdf5ControlWords, filtersOf, h, hlv, Slice.length]
      rw [List.map_take, hs, List.take_left' hw]
    · exact absurd spec.1 (by simp)
  have vA := validA
  have vB := validB
  rw [validate_hdf5_controls_refines_spec, Result.ok.injEq] at vA vB
  apply encodeHdf5ControlWords_injective posA posB vA vB
  rw [← words hasA chunksA shuffleA deflateA levelA outA lenA emptyA encA,
    ← words hasB chunksB shuffleB deflateB levelB outB lenB emptyB encB, same]

/-! ## HDF5 session paths -/

private theorem pathk_get (s : Slice Std.U8) (i : ℕ) (hi : i < s.length) :
    (toBytes s)[i]'(by rw [toBytes_length]; exact hi) = UInt8.ofNat (s.val[i]'hi).val := by
  simp [toBytes]

private theorem pathk_contains_nul_spec (bytes : Slice Std.U8) :
    Hdf5ControlKernel.contains_nul_u8 bytes = ok ((toBytes bytes).contains 0) := by
  have h : Hdf5ControlKernel.contains_nul_u8 bytes ⦃ r => r = (toBytes bytes).contains 0 ⦄ := by
    unfold Hdf5ControlKernel.contains_nul_u8 Hdf5ControlKernel.contains_nul_u8_loop
    apply loop.spec_decr_nat (measure := fun i : Std.Usize => bytes.length - i.val)
      (inv := fun i => i.val ≤ bytes.length ∧ ((toBytes bytes).take i.val).contains 0 = false)
    · rintro i ⟨hi, hc⟩
      unfold Hdf5ControlKernel.contains_nul_u8_loop.body
      by_cases hlt : i.val < bytes.length
      · have hlt' : i < Slice.len bytes := by simpa using hlt
        simp only [hlt', ↓reduceIte]
        apply WP.spec_bind (Slice.index_usize_spec bytes i hlt)
        intro x hx
        have hget : (toBytes bytes)[i.val]'(by rw [toBytes_length]; exact hlt) =
            UInt8.ofNat x.val := by simp [toBytes, hx]
        by_cases hz : x = 0#u8
        · simp only [hz, ↓reduceIte, WP.spec_ok]
          symm
          rw [List.contains_iff_mem]
          have hmem := List.getElem_mem (l := toBytes bytes) (n := i.val)
            (by rw [toBytes_length]; exact hlt)
          rw [hget, hz] at hmem
          simpa using hmem
        · simp only [hz, ↓reduceIte]
          apply WP.spec_bind (Usize.add_spec (x := i) (y := 1#usize)
            (by have := Slice.length_ineq bytes; simp at hlt ⊢; omega))
          intro i1 hi1
          simp only [WP.spec_ok]
          have hi1' : i1.val = i.val + 1 := by simpa using hi1
          refine ⟨⟨by omega, ?_⟩, by omega⟩
          have hne : ¬ UInt8.ofNat x.val = 0 := by rw [ofNat_eq_zero]; exact hz
          rw [hi1', List.take_add_one,
            List.getElem?_eq_getElem (by rw [toBytes_length]; exact hlt), hget]
          simp only [List.contains_iff_mem, Bool.eq_false_iff, ne_eq] at hc
          simp [hc, Ne.symm hne]
      · have hge : ¬ i < Slice.len bytes := by simpa using hlt
        simp only [hge, ↓reduceIte, WP.spec_ok]
        rw [← hc, List.take_of_length_le (by rw [toBytes_length]; omega)]
    · exact ⟨by simp, by simp⟩
  obtain ⟨v, hv, rfl⟩ := wp_spec_to_exists h
  exact hv

private theorem pathk_of_spec {α : Type} {m : Result α} {v : α} (h : m ⦃ r => r = v ⦄) :
    m = ok v := by
  obtain ⟨w, hw, rfl⟩ := wp_spec_to_exists h
  exact hw

private theorem pathk_drop_cons (s : Slice Std.U8) (i : ℕ) (hi : i < s.length) :
    (toBytes s).drop i = UInt8.ofNat (s.val[i]'hi).val :: (toBytes s).drop (i + 1) := by
  rw [List.drop_eq_getElem_cons (by rw [toBytes_length]; exact hi)]
  simp [toBytes]

private theorem pathk_is_dot_spec (bytes : Slice Std.U8) (start len : Std.Usize)
    (h : start.val + len.val ≤ bytes.length) :
    is_dot_or_dotdot bytes start len =
      ok (decide (((toBytes bytes).drop start.val).take len.val = [46] ∨
        ((toBytes bytes).drop start.val).take len.val = [46, 46])) := by
  have h46 (x : Std.U8) : UInt8.ofNat x.val = 46 ↔ x = 46#u8 := by
    rw [← UInt8.toNat_inj, UScalar.eq_equiv]
    simp
  have hmax := Slice.length_ineq bytes
  have hl : bytes.length = bytes.val.length := rfl
  apply pathk_of_spec
  unfold is_dot_or_dotdot
  by_cases h1 : len = 1#usize
  · have h1' : len.val = 1 := by simp [h1]
    rw [ite_eq_left_of_eq_true _ _ (eq_true h1)]
    apply WP.spec_bind (Slice.index_usize_spec bytes start (by omega))
    intro x hx
    have hseg : ((toBytes bytes).drop start.val).take len.val = [UInt8.ofNat x.val] := by
      rw [pathk_drop_cons bytes start.val (by omega), h1']
      simp [hx]
    rw [hseg]
    by_cases hx46 : x = 46#u8 <;> simp [hx46, h46, h1]
  · have h1' : len.val ≠ 1 := fun e => h1 (by scalar_tac)
    rw [ite_eq_right_of_eq_false _ _ (eq_false h1)]
    by_cases h2 : len = 2#usize
    · have h2' : len.val = 2 := by simp [h2]
      rw [ite_eq_left_of_eq_true _ _ (eq_true h2)]
      apply WP.spec_bind (Slice.index_usize_spec bytes start (by omega))
      intro x hx
      by_cases hx46 : x = 46#u8
      · simp only [hx46, ↓reduceIte]
        apply WP.spec_bind (Usize.add_spec (x := start) (y := 1#usize)
          (by simp; omega))
        intro s1 hs1
        have hs1' : s1.val = start.val + 1 := by simpa using hs1
        apply WP.spec_bind (Slice.index_usize_spec bytes s1 (by omega))
        intro y hy
        have hseg : ((toBytes bytes).drop start.val).take len.val =
            [UInt8.ofNat x.val, UInt8.ofNat y.val] := by
          rw [pathk_drop_cons bytes start.val (by omega),
            pathk_drop_cons bytes (start.val + 1) (by omega), h2']
          simp [hx, hy, hs1']
        rw [hseg]
        by_cases hy46 : y = 46#u8 <;> simp [hx46, hy46, h46]
      · simp only [hx46, ↓reduceIte, WP.spec_ok]
        have hseg : ((toBytes bytes).drop start.val).take len.val =
            UInt8.ofNat x.val :: (((toBytes bytes).drop (start.val + 1)).take 1) := by
          rw [pathk_drop_cons bytes start.val (by omega), h2']
          simp [hx]
        rw [hseg]
        simp [h46, hx46]
    · have h2' : len.val ≠ 2 := fun e => h2 (by scalar_tac)
      rw [ite_eq_right_of_eq_false _ _ (eq_false h2), WP.spec_ok]
      symm
      simp only [decide_eq_false_iff_not]
      rintro (e | e) <;> have := congrArg List.length e <;>
        simp [toBytes_length] at this <;> omega

private theorem pathk_valid_component_spec (bytes : Slice Std.U8) (start len : Std.Usize)
    (h : start.val + len.val ≤ bytes.length) :
    valid_component bytes start len =
      ok (validComponentBytes (((toBytes bytes).drop start.val).take len.val)) := by
  have hseg : (((toBytes bytes).drop start.val).take len.val).length = len.val := by
    have hl : bytes.length = bytes.val.length := rfl
    simp [toBytes_length]
    omega
  have hmax : MAX_HDF5_COMPONENT.val = 255 := by simp [MAX_HDF5_COMPONENT]
  unfold valid_component
  by_cases h0 : len = 0#usize
  · have h0' : len.val = 0 := by simp [h0]
    simp only [h0, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
    simp [validComponentBytes]
  · have h0' : len.val ≠ 0 := fun e => h0 (by scalar_tac)
    have hne : (len != 0#usize) = true := by simpa using h0
    rw [ite_eq_left_of_eq_true _ _ (eq_true hne)]
    by_cases hc : len ≤ MAX_HDF5_COMPONENT
    · have hc' : len.val ≤ 255 := by rw [← hmax]; exact hc
      rw [ite_eq_left_of_eq_true _ _ (eq_true hc), pathk_is_dot_spec bytes start len h]
      simp only [validComponentBytes]
      have hemp : ¬ (((toBytes bytes).drop start.val).take len.val).isEmpty := by
        rw [List.isEmpty_iff, ← List.length_eq_zero_iff, hseg]
        exact h0'
      generalize ((toBytes bytes).drop start.val).take len.val = c at hemp hseg ⊢
      by_cases e1 : c = [46] <;> by_cases e2 : c = [46, 46] <;> simp [e1, e2, hemp, hseg, hc']
    · have hc' : ¬ len.val ≤ 255 := by rw [← hmax]; exact hc
      rw [ite_eq_right_of_eq_false _ _ (eq_false hc)]
      simp [validComponentBytes, hseg, hc']

private theorem pathk_drop_split (l : Bytes) (s i : ℕ) (hsi : s ≤ i) :
    l.drop s = (l.drop s).take (i - s) ++ l.drop i := by
  conv_lhs => rw [← List.take_append_drop (i - s) (l.drop s)]
  rw [List.drop_drop, Nat.add_sub_cancel' hsi]

private theorem pathk_components_spec (path : Slice Std.U8) :
    valid_hdf5_components path = ok (decide (((toBytes path).splitOn 47).length ≤ 32) &&
      ((toBytes path).splitOn 47).all validComponentBytes) := by
  have hl : path.length = path.val.length := rfl
  have hmax := Slice.length_ineq path
  have hlen := toBytes_length path
  have hdepth : MAX_HDF5_DEPTH.val = 32 := by simp [MAX_HDF5_DEPTH]
  have hmax32 := usize_max_ge
  apply pathk_of_spec
  unfold valid_hdf5_components valid_hdf5_components_loop
  apply loop.spec_decr_nat
    (measure := fun st : Std.Usize × Std.Usize × Std.Usize => path.length - st.2.2.val)
    (inv := fun st => 1 ≤ st.1.val ∧ st.1.val ≤ 32 ∧ st.2.1.val ≤ st.2.2.val ∧
      st.2.2.val ≤ path.length ∧
      (47 : UInt8) ∉ ((toBytes path).drop st.2.1.val).take (st.2.2.val - st.2.1.val) ∧
      (decide (st.1.val + (((toBytes path).drop st.2.1.val).splitOn 47).length ≤ 33) &&
        (((toBytes path).drop st.2.1.val).splitOn 47).all validComponentBytes) =
      (decide (((toBytes path).splitOn 47).length ≤ 32) &&
        ((toBytes path).splitOn 47).all validComponentBytes))
  · rintro ⟨c, s, i⟩ ⟨hc1, hc32, hsi, hin, hseg, heq⟩
    simp only at hc1 hc32 hsi hin hseg heq
    have hsplit := pathk_drop_split (toBytes path) s.val i.val hsi
    unfold valid_hdf5_components_loop.body
    dsimp only
    by_cases hlt : i.val < path.length
    · have hlt' : i < Slice.len path := by simpa using hlt
      rw [ite_eq_left_of_eq_true _ _ (eq_true hlt')]
      apply WP.spec_bind (Slice.index_usize_spec path i hlt)
      intro x hx
      have hdi := pathk_drop_cons path i.val hlt
      by_cases hslash : x = 47#u8
      · rw [ite_eq_left_of_eq_true _ _ (eq_true hslash)]
        have hx47 : UInt8.ofNat (path.val[i.val]'hlt).val = 47 := by rw [← hx, hslash]; rfl
        rw [hdi, hx47] at hsplit
        rw [hsplit, List.splitOn_append_cons_self_of_not_mem hseg] at heq
        have hpos := List.length_pos_iff_ne_nil.mpr
          (List.splitOn_ne_nil (47 : UInt8) ((toBytes path).drop (i.val + 1)))
        by_cases hfull : c = MAX_HDF5_DEPTH
        · have : c.val = 32 := by rw [hfull, hdepth]
          rw [ite_eq_left_of_eq_true _ _ (eq_true hfull), WP.spec_ok, ← heq]
          simp
          omega
        · have hc32' : c.val ≠ 32 := fun e => hfull (by rw [UScalar.eq_equiv, hdepth]; exact e)
          rw [ite_eq_right_of_eq_false _ _ (eq_false hfull)]
          apply WP.spec_bind (Usize.sub_spec (x := i) (y := s) hsi)
          intro d hd
          have hd' : d.val = i.val - s.val := hd.1
          rw [pathk_valid_component_spec path s d (by omega), hd']
          simp only [bind_ok]
          by_cases hv : validComponentBytes (((toBytes path).drop s.val).take (i.val - s.val))
          · rw [ite_eq_left_of_eq_true _ _ (eq_true hv)]
            apply WP.spec_bind (Usize.add_spec (x := c) (y := 1#usize) (by simp; omega))
            intro c1 hc1'
            apply WP.spec_bind (Usize.add_spec (x := i) (y := 1#usize) (by simp; omega))
            intro i1 hi1
            have hc1v : c1.val = c.val + 1 := by simpa using hc1'
            have hi1v : i1.val = i.val + 1 := by simpa using hi1
            rw [WP.spec_ok]
            dsimp only
            refine ⟨⟨by omega, by omega, le_refl _, by omega, by simp, ?_⟩, by omega⟩
            simp only [hc1v, hi1v, ← heq, List.length_cons, List.all_cons, hv, Bool.true_and]
            congr 1
            exact decide_eq_decide.mpr (by omega)
          · rw [ite_eq_right_of_eq_false _ _ (eq_false hv), WP.spec_ok, ← heq]
            simp [hv]
      · rw [ite_eq_right_of_eq_false _ _ (eq_false hslash)]
        apply WP.spec_bind (Usize.add_spec (x := i) (y := 1#usize) (by simp; omega))
        intro i1 hi1
        have hi1v : i1.val = i.val + 1 := by simpa using hi1
        rw [WP.spec_ok]
        dsimp only
        refine ⟨⟨hc1, hc32, by omega, by omega, ?_, heq⟩, by omega⟩
        have hxne : UInt8.ofNat x.val ≠ 47 := fun e =>
          hslash ((ofNat_inj x 47#u8).1 (by rw [e]; rfl))
        have htake : ((toBytes path).drop s.val).take (i1.val - s.val) =
            ((toBytes path).drop s.val).take (i.val - s.val) ++ [UInt8.ofNat x.val] := by
          rw [hi1v, show i.val + 1 - s.val = (i.val - s.val) + 1 by omega, List.take_add_one,
            List.getElem?_drop, show s.val + (i.val - s.val) = i.val by omega,
            List.getElem?_eq_getElem (by omega), pathk_get path i.val hlt]
          simp [hx]
        simp only [htake, List.mem_append, List.mem_singleton, not_or]
        exact ⟨hseg, Ne.symm hxne⟩
    · have hi : i.val = path.length := by omega
      have hlt' : ¬ i < Slice.len path := by simpa using hlt
      rw [ite_eq_right_of_eq_false _ _ (eq_false hlt')]
      apply WP.spec_bind (Usize.sub_spec (x := Slice.len path) (y := s) (by simp; omega))
      intro d hd
      have hd' : d.val = i.val - s.val := by have := hd.1; simp at this; omega
      rw [pathk_valid_component_spec path s d (by omega), hd']
      simp only [bind_ok, WP.spec_ok]
      have hnil : (toBytes path).drop i.val = [] := List.drop_eq_nil_of_le (by omega)
      rw [hnil, List.append_nil] at hsplit
      rw [← hsplit] at hseg ⊢
      rw [← heq, List.splitOn_eq_singleton hseg]
      simp
      omega
  · refine ⟨by simp, by simp, by simp, by simp, by simp, ?_⟩
    congr 1
    exact decide_eq_decide.mpr (by simp; omega)

theorem valid_hdf5_path_bytes_spec (path : Slice Std.U8) :
    valid_hdf5_path_bytes path = ok (validPathBytes (toBytes path)) := by
  have hlen := toBytes_length path
  have hmax : MAX_HDF5_PATH.val = 4096 := by simp [MAX_HDF5_PATH]
  unfold valid_hdf5_path_bytes validPathBytes
  simp only [core.slice.Slice.is_empty, bind_ok]
  by_cases h0 : path.length = 0
  · have he : (toBytes path).isEmpty = true := by
      rw [List.isEmpty_iff, ← List.length_eq_zero_iff, hlen, h0]
    simp [h0, he]
  · have he : (toBytes path).isEmpty = false := by
      rw [Bool.eq_false_iff, ne_eq, List.isEmpty_iff, ← List.length_eq_zero_iff, hlen]
      exact h0
    simp only [h0, decide_false, Bool.false_eq_true, ↓reduceIte, he, Bool.not_false,
      Bool.true_and]
    by_cases hle : Slice.len path ≤ MAX_HDF5_PATH
    · have hle' : (toBytes path).length ≤ 4096 := by
        rw [hlen, ← hmax]; simpa using hle
      rw [ite_eq_left_of_eq_true _ _ (eq_true hle), pathk_contains_nul_spec, bind_ok]
      cases hc : (toBytes path).contains 0
      · simp [hle', pathk_components_spec]
      · simp
    · have hle' : ¬ (toBytes path).length ≤ 4096 := by
        rw [hlen, ← hmax]; simpa using hle
      rw [ite_eq_right_of_eq_false _ _ (eq_false hle)]
      simp [hle']

theorem valid_hdf5_path_bytes_refines_validPath (path : Slice Std.U8)
    (utf8 : ByteArray.IsValidUTF8 ⟨(toBytes path).toArray⟩) :
    (valid_hdf5_path_bytes path = ok true ↔ Hdf5TreeWalk.validPathImpl
      ((String.fromUTF8 ⟨(toBytes path).toArray⟩ utf8).splitOn "/") = true) ∧
    (valid_hdf5_path_bytes path = ok true ↔ ValidPath PublicHdf5PathLimits
      ((String.fromUTF8 ⟨(toBytes path).toArray⟩ utf8).splitOn "/")) := by
  have h := validPathBytes_fromUTF8 ⟨(toBytes path).toArray⟩ utf8
  simp only at h
  rw [valid_hdf5_path_bytes_spec, Result.ok.injEq, h, Hdf5TreeWalk.validPathImpl_iff]
  exact ⟨Iff.rfl, Iff.rfl⟩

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
  unfold options_descriptor_base_size maxOptionsDescriptorBytes
  have hmul := Usize.checked_mul_bv_spec extra_len 8#usize
  simp only [lift, bind_ok]
  cases h : extra_len.checked_mul 8#usize with
  | none =>
    rw [h] at hmul
    refine ⟨.Err .DescriptorSizeLimit, rfl, ?_⟩
    simp at hmul
    split_ifs
    · omega
    · rfl
  | some w =>
    rw [h] at hmul
    obtain ⟨_, hw, _⟩ := hmul
    have hadd := Usize.checked_add_bv_spec w 16#usize
    simp at hw
    cases h2 : w.checked_add 16#usize with
    | none =>
      rw [h2] at hadd
      refine ⟨.Err .DescriptorSizeLimit, by simp [h2], ?_⟩
      simp at hadd
      split_ifs
      · omega
      · rfl
    | some sz =>
      rw [h2] at hadd
      obtain ⟨_, hsz, _⟩ := hadd
      simp at hsz
      by_cases hle : sz.val ≤ m.val
      · refine ⟨.Ok sz, by simp [h2, hm, hle], ?_⟩
        split_ifs <;> simp [resultVal] <;> omega
      · refine ⟨.Err .DescriptorSizeLimit, by simp [h2, hm, hle], ?_⟩
        split_ifs
        · omega
        · rfl

theorem options_descriptor_add_hint_spec (current key_len val_len : Std.Usize) :
    ∃ r, options_descriptor_add_hint current key_len val_len = ok r ∧
      resultVal (·.val) r =
        if current.val + 16 + key_len.val + val_len.val ≤ maxOptionsDescriptorBytes
        then .Ok (current.val + 16 + key_len.val + val_len.val) else .Err .DescriptorSizeLimit := by
  obtain ⟨m, hm, hmv⟩ := options_max_eq
  have := usize_max_ge
  unfold options_descriptor_add_hint maxOptionsDescriptorBytes
  have h1 := Usize.checked_add_bv_spec current 16#usize
  simp only [lift, bind_ok]
  cases e1 : current.checked_add 16#usize with
  | none =>
    rw [e1] at h1
    refine ⟨.Err .DescriptorSizeLimit, rfl, ?_⟩
    simp at h1
    split_ifs
    · omega
    · rfl
  | some a =>
    rw [e1] at h1
    obtain ⟨_, ha, _⟩ := h1
    simp at ha
    have h2 := Usize.checked_add_bv_spec a key_len
    cases e2 : a.checked_add key_len with
    | none =>
      rw [e2] at h2
      refine ⟨.Err .DescriptorSizeLimit, by simp [e2], ?_⟩
      split_ifs
      · omega
      · rfl
    | some b =>
      rw [e2] at h2
      obtain ⟨_, hb, _⟩ := h2
      have h3 := Usize.checked_add_bv_spec b val_len
      cases e3 : b.checked_add val_len with
      | none =>
        rw [e3] at h3
        refine ⟨.Err .DescriptorSizeLimit, by simp [e2, e3], ?_⟩
        split_ifs
        · omega
        · rfl
      | some c =>
        rw [e3] at h3
        obtain ⟨_, hc, _⟩ := h3
        by_cases hle : c.val ≤ m.val
        · refine ⟨.Ok c, by simp [e2, e3, hm, hle], ?_⟩
          split_ifs <;> simp [resultVal] <;> omega
        · refine ⟨.Err .DescriptorSizeLimit, by simp [e2, e3, hm, hle], ?_⟩
          split_ifs
          · omega
          · rfl

/-- The hint loop of `options.rs::agree_controls` after the base size. -/
def hintSizes : Std.Usize → List (Std.Usize × Std.Usize) →
    Result (core.result.Result Std.Usize MpiProtocolKernelError)
  | size, [] => ok (.Ok size)
  | size, (key_len, val_len) :: rest => do
    let next ← options_descriptor_add_hint size key_len val_len
    match next with
    | .Ok next => hintSizes next rest
    | .Err e => ok (.Err e)

/-- `options.rs::agree_controls`'s descriptor size: the base, then one step per hint. -/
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

theorem options_descriptor_size_bounded (extra_len : Std.Usize)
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

theorem options_descriptor_size_refines_preAgreement (extra_len : Std.Usize)
    (hints : List (Std.Usize × Std.Usize)) :
    ∃ r, descriptorSize extra_len hints = ok r ∧
      resultVal (·.val) r =
        match optionsControlSize extra_len.val (hints.map fun h => (h.1.val, h.2.val)) with
        | some size => .Ok size
        | none => .Err .DescriptorSizeLimit := by
  obtain ⟨r, hr, hvalue⟩ := options_descriptor_size_bounded extra_len hints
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
  have h : MpiProtocolKernel.contains_nul_u8 bytes ⦃ r => r = (toBytes bytes).contains 0 ⦄ := by
    unfold MpiProtocolKernel.contains_nul_u8 MpiProtocolKernel.contains_nul_u8_loop
    apply loop.spec_decr_nat (measure := fun i : Std.Usize => bytes.length - i.val)
      (inv := fun i => i.val ≤ bytes.length ∧ ((toBytes bytes).take i.val).contains 0 = false)
    · rintro i ⟨hi, hc⟩
      unfold MpiProtocolKernel.contains_nul_u8_loop.body
      by_cases hlt : i.val < bytes.length
      · have hlt' : i < Slice.len bytes := by simpa using hlt
        simp only [hlt', ↓reduceIte]
        apply WP.spec_bind (Slice.index_usize_spec bytes i hlt)
        intro x hx
        have hget : (toBytes bytes)[i.val]'(by rw [toBytes_length]; exact hlt) =
            UInt8.ofNat x.val := by simp [toBytes, hx]
        by_cases hz : x = 0#u8
        · simp only [hz, ↓reduceIte, WP.spec_ok]
          symm
          rw [List.contains_iff_mem]
          have hmem := List.getElem_mem (l := toBytes bytes) (n := i.val)
            (by rw [toBytes_length]; exact hlt)
          rw [hget, hz] at hmem
          simpa using hmem
        · simp only [hz, ↓reduceIte]
          apply WP.spec_bind (Usize.add_spec (x := i) (y := 1#usize)
            (by have := Slice.length_ineq bytes; simp at hlt ⊢; omega))
          intro i1 hi1
          simp only [WP.spec_ok]
          have hi1' : i1.val = i.val + 1 := by simpa using hi1
          refine ⟨⟨by omega, ?_⟩, by omega⟩
          have hne : ¬ UInt8.ofNat x.val = 0 := by rw [ofNat_eq_zero]; exact hz
          rw [hi1', List.take_add_one,
            List.getElem?_eq_getElem (by rw [toBytes_length]; exact hlt), hget]
          simp only [List.contains_iff_mem, Bool.eq_false_iff, ne_eq] at hc
          simp [hc, Ne.symm hne]
      · have hge : ¬ i < Slice.len bytes := by simpa using hlt
        simp only [hge, ↓reduceIte, WP.spec_ok]
        rw [← hc, List.take_of_length_le (by rw [toBytes_length]; omega)]
    · exact ⟨by simp, by simp⟩
  obtain ⟨v, hv, rfl⟩ := wp_spec_to_exists h
  exact hv

private theorem options_drop_cons (s : Slice Std.U8) (i : Std.Usize) (hi : i.val < s.length) :
    (toBytes s).drop i.val = UInt8.ofNat (s.val[i.val]'hi).val :: (toBytes s).drop (i.val + 1) := by
  rw [List.drop_eq_getElem_cons (by rw [toBytes_length]; exact hi)]
  simp [toBytes]

private theorem options_bytes_lex_lt_spec (left right : Slice Std.U8) :
    bytes_lex_lt left right = ok (decide (toBytes left < toBytes right)) := by
  have h : bytes_lex_lt left right ⦃ r => r = decide (toBytes left < toBytes right) ⦄ := by
    unfold bytes_lex_lt bytes_lex_lt_loop
    apply loop.spec_decr_nat (measure := fun i : Std.Usize => left.length - i.val)
      (inv := fun i => i.val ≤ left.length ∧ i.val ≤ right.length ∧
        (toBytes left < toBytes right ↔
          (toBytes left).drop i.val < (toBytes right).drop i.val))
    · rintro i ⟨hil, hir, hc⟩
      unfold bytes_lex_lt_loop.body
      by_cases hl : i.val < left.length
      · have hl' : i < Slice.len left := by simpa using hl
        simp only [hl', ↓reduceIte]
        by_cases hr : i.val < right.length
        · have hr' : i < Slice.len right := by simpa using hr
          simp only [hr', ↓reduceIte]
          apply WP.spec_bind (Slice.index_usize_spec left i hl)
          intro a ha
          apply WP.spec_bind (Slice.index_usize_spec right i hr)
          intro b hb
          rw [options_drop_cons left i hl, options_drop_cons right i hr, ← ha, ← hb,
            List.cons_lt_cons_iff] at hc
          by_cases hab : a = b
          · simp only [hab, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
            apply WP.spec_bind (Usize.add_spec (x := i) (y := 1#usize)
              (by have := Slice.length_ineq left; simp at hl ⊢; omega))
            intro i1 hi1
            simp only [WP.spec_ok]
            have hi1' : i1.val = i.val + 1 := by simpa using hi1
            refine ⟨⟨by omega, by omega, ?_⟩, by omega⟩
            rw [hc, hi1', hab]
            simp
          · have hne : (a != b) = true := by simpa using hab
            simp only [hne, ↓reduceIte, WP.spec_ok]
            have hne' : ¬ UInt8.ofNat a.val = UInt8.ofNat b.val := by
              rw [ofNat_inj]; exact hab
            rw [decide_eq_decide, hc, options_ofNat_lt]
            simp [hne']
        · have hr' : ¬ i < Slice.len right := by simpa using hr
          simp only [hr', ↓reduceIte, WP.spec_ok]
          rw [List.drop_of_length_le (l := toBytes right) (by rw [toBytes_length]; omega)]
            at hc
          simp only [List.not_lt_nil, iff_false] at hc
          have := hl; have := hr
          simp only [Slice.length] at *
          simp [hc]; omega
      · have hl' : ¬ i < Slice.len left := by simpa using hl
        simp only [hl', ↓reduceIte, WP.spec_ok]
        rw [List.drop_of_length_le (l := toBytes left) (by rw [toBytes_length]; omega)]
          at hc
        rw [decide_eq_decide, hc]
        cases hd : List.drop i.val (toBytes right) with
        | nil =>
          have hlen := congrArg List.length hd
          rw [List.length_drop, toBytes_length] at hlen
          simp only [List.length_nil, List.not_lt_nil, iff_false] at hlen ⊢
          simp only [UScalar.lt_equiv, Slice.len_val, Slice.length] at *; omega
        | cons x xs =>
          have hlen := congrArg List.length hd
          rw [List.length_drop, toBytes_length] at hlen
          simp only [List.length_cons, List.nil_lt_cons, iff_true] at hlen ⊢
          simp only [UScalar.lt_equiv, Slice.len_val, Slice.length] at *; omega
    · exact ⟨by simp, by simp, by simp⟩
  obtain ⟨v, hv, rfl⟩ := wp_spec_to_exists h
  exact hv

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
  apply wp_spec_to_exists
  unfold named_catalog_add_entry_len
  step*
  all_goals
    subst_vars
    simp_all only [cast_u64_val]
    unfold catalogEntryBytes
    split_ifs <;> simp_all [resultVal] <;> omega

/-- The entry loop of `named_mpi.rs::encode_catalog`. -/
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
/-- With record ranks within `usize`, the entry fold succeeds exactly when
`NamedScan.encodeCatalog` does, with the wire length; both fail on the same catalogs. -/
theorem named_catalog_entry_len_refines_namedScan (rs : List NamedScan.Record)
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
  apply wp_spec_to_exists
  unfold checked_catalog_len_usize
  have hmax : (UScalar.cast .U64 core.num.Usize.MAX).val = Usize.max := by
    rw [cast_u64_val]; rfl
  step*
  · rename_i h
    subst_vars
    simp only [gt_iff_lt, UScalar.lt_equiv, hmax] at h
    simp [resultVal, not_le.mpr h]
  · subst_vars
    have h : ¬total > UScalar.cast .U64 core.num.Usize.MAX := by assumption
    simp only [gt_iff_lt, UScalar.lt_equiv, hmax, not_lt] at h
    simp only [resultVal, h, ite_true]
    rw [UScalar.cast_val_eq, Nat.mod_eq_of_lt]
    have := Nat.one_le_two_pow (n := System.Platform.numBits)
    have : Usize.max = 2 ^ System.Platform.numBits - 1 := by simp [Usize.max, Usize.numBits]
    simp; omega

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

end PencilSpec.Impl.IoControlsRefinement
