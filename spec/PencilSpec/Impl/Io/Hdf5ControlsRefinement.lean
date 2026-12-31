import Aeneas
import PencilSpec.Spec.Io.IoPersistence
import PencilSpec.Spec.Io.IoSession
import PencilSpec.Algorithm.Io.IoControls
import PencilSpec.Impl.SerialLayoutKernel
import PencilSpec.Impl.Hdf5ControlKernel
import PencilSpec.Impl.Io.IoCommon
import PencilSpec.Impl.Io.FormatKernelRefinement
import PencilSpec.Impl.RefinementCommon

/-! Refinement of `Impl.{SerialLayoutKernel,Hdf5ControlKernel}`, for both `usize` widths, to
`Algorithm.Io.{IoControls,IoSession}` and `Spec.Io.IoSession`: the serial layout, the chunk and
filter controls, and session paths. Every kernel returns an outer `ok`. -/
namespace PencilSpec.Impl.Io.Hdf5ControlsRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Spec.Io.IoPersistence PencilSpec.Spec.Io.IoSession
open PencilSpec.Algorithm.Io.IoControls PencilSpec.Algorithm.Io.IoSession PencilSpec.Algorithm.Io.IoFormat
open PencilSpec.Impl.SerialLayoutKernel PencilSpec.Impl.Hdf5ControlKernel

open PencilSpec.Impl.RefinementCommon PencilSpec.Impl.Io.IoCommon

/-! ## Serial HDF5 layout -/

theorem validate_serial_rank_spec (global_rank extra_rank : Std.Usize) :
    validate_serial_rank global_rank extra_rank =
      ok (if 0 < global_rank.val ∧ global_rank.val + extra_rank.val ≤ 32 then .Ok ()
        else .Err .InvalidRank) := by
  apply eq_ok_of_spec; unfold validate_serial_rank
  have hs : SERIAL_MAX_RANK.val = 32 := by unfold SERIAL_MAX_RANK; rfl
  step* <;> split_ifs <;> simp_all <;> omega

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
      have := isize_max_toNat_le_usize_max
      exact ⟨_, rfl, Or.inr ⟨by simp, by omega, rfl⟩⟩
    | some b =>
      rw [hc] at hm
      obtain ⟨-, hb, -⟩ := hm
      have hi := hcast_isize_max_toNat
      dsimp only

      by_cases hle : elements.val * width.val ≤ Isize.max.toNat
      · rw [ite_eq_left_of_eq_true _ _ (eq_true (by scalar_tac))]
        exact ⟨_, rfl, by simp, hb, hle⟩
      · rw [ite_eq_right_of_eq_false _ _ (eq_false (by scalar_tac))]
        exact ⟨_, rfl, Or.inr ⟨by simp, by omega, rfl⟩⟩
  · simp only [bne_iff_ne, ne_eq, he, not_false_eq_true, ite_true]
    exact ⟨_, rfl, Or.inl ⟨trivial, rfl⟩⟩

/-- Hand-written Lean mirror of `serial_hdf5.rs::layout` (F10): the rank check, `element_count` of
`global`, the zero short-circuit, `element_count` of `extra` and the combined product, then the
slice length and payload bytes. Its body calls the extracted `validate_serial_rank` and
`validate_serial_payload_bytes`, but theorem statements name this mirror rather than those calls or
the production wrapper, so it does not refine the pending ledger row `IoControls.serialHdf5Layout`. -/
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
    obtain ⟨rfl, hb, hle⟩ := hs
    exact ⟨_, rfl, by simp [hb, hle, Except.map, pure, Except.pure]⟩
  | Err e =>
    rcases hs with ⟨hne, rfl⟩ | ⟨rfl, hlt, rfl⟩
    · exact ⟨_, rfl, by simp [show elements.val ≠ len.val from mt UScalar.eq_of_val_eq hne,
        Except.map, throw, throwThe, MonadExceptOf.throw]; rfl⟩
    · exact ⟨_, rfl, by simp [not_le.2 hlt, Except.map, throw, throwThe, MonadExceptOf.throw]⟩

private theorem except_err_map {ε : Type} (e : ε) :
    (Except.error e : Except ε Std.Usize).map (·.val) = Except.error e := rfl

/-- Kernel-level (F10): the mirror `serialLayout` matches `Algorithm.Io.IoControls.serialHdf5Layout`
when the element-count kernel is refined; the ledger row stays pending for 8d. -/
theorem serial_layout_mirror_matches (global extra : Slice Std.Usize) (len width : Std.Usize) :
    ∃ r, serialLayout global extra len width = ok r ∧
      r.map (·.val) = serialHdf5Layout Usize.max Isize.max.toNat (global.val.map (·.val))
        (extra.val.map (·.val)) len.val width.val := by
  unfold serialLayout serialHdf5Layout; rw [validate_serial_rank_spec]
  have hgl : (Slice.len global).val = (global.val.map (·.val)).length := by simp
  have hel : (Slice.len extra).val = (extra.val.map (·.val)).length := by simp
  by_cases hr : 0 < (Slice.len global).val ∧ (Slice.len global).val + (Slice.len extra).val ≤ 32
  · simp only [hr, and_self, ite_true, bind_ok, show ¬((global.val.map (·.val)).length = 0 ∨
      32 < (global.val.map (·.val)).length + (extra.val.map (·.val)).length) by omega, ite_false]
    obtain ⟨g, hg, hgv⟩ := serial_zero_first global
    rw [hg, bind_ok, ← hgv]
    cases g with
    | Err _ => exact ⟨_, rfl, except_err_map _⟩
    | Ok g =>
      dsimp only [FormatKernelRefinement.okVal]
      by_cases hz : g.val = 0 ∨ 0 ∈ extra.val.map (·.val)
      · simp only [hz, ite_true, bind_ok, pure_bind]; exact serial_payload_tail 0#usize len width
      · simp only [hz, ite_false]
        obtain ⟨e, he, hev⟩ := serial_zero_first extra
        rw [he, bind_ok, ← hev]
        cases e with
        | Err _ => simp only [bind_ok]; exact ⟨_, rfl, except_err_map _⟩
        | Ok e =>
          dsimp only [FormatKernelRefinement.okVal]
          obtain ⟨n, hn, hns⟩ := checked_combined_elements_spec g e
          rw [hn, bind_ok]
          cases n with
          | Err _ => simp only [bind_ok, not_le.2 hns.2, ↓reduceIte]; exact ⟨_, rfl, except_err_map _⟩
          | Ok n =>
            simp only [bind_ok, hns.2, ↓reduceIte, pure_bind]; rw [← hns.1]
            exact serial_payload_tail n len width
  · simp only [hr, ite_false, bind_ok, show (global.val.map (·.val)).length = 0 ∨
      32 < (global.val.map (·.val)).length + (extra.val.map (·.val)).length by omega, ite_true]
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
  unfold chunks_valid chunks_valid_loop; simp only [lift, bind_ok]
  apply loop.spec_decr_nat («measure» := fun st : Std.U64 × Std.Usize => chunks.length - st.2.val)
    («inv» := fun st => st.2.val ≤ chunks.length ∧
      (hdf5ChunksOk width.val (chunks.val.map (·.val)) ↔
        hdf5ChunksOk st.1.val ((chunks.val.map (·.val)).drop st.2.val)))
  · rintro ⟨b, a⟩ ⟨ha, hp⟩; dsimp only at ha hp ⊢; unfold chunks_valid_loop.body
    wp_if_lt hlt | hge
    · wp_idx chunks a as x hx
      rw [slice_map_drop chunks (·.val) a.val hlt, ← hx] at hp
      by_cases h0 : x = 0#usize
      · simp only [h0, ↓reduceIte, WP.spec_ok, hp]; simp [hdf5ChunksOk]
      · have h0v : x.val ≠ 0 := fun h => h0 (by scalar_tac)
        simp only [h0, ↓reduceIte, lift, bind_ok]
        by_cases hbig : x.val > 4294967295
        · simp only [show (UScalar.cast .U64 x) > UScalar.cast .U64 core.num.U32.MAX by
            show (UScalar.cast .U64 x).val > _; rw [cast_u64_val]; exact hbig, ↓reduceIte, WP.spec_ok, hp]
          simp [hdf5ChunksOk]; omega
        · simp only [show ¬ (UScalar.cast .U64 x) > UScalar.cast .U64 core.num.U32.MAX by
            show ¬ (UScalar.cast .U64 x).val > _; rw [cast_u64_val]; exact hbig, ↓reduceIte]
          have hchk := U64.checked_mul_bv_spec b (UScalar.cast .U64 x)
          rw [cast_u64_val, u64_max_eq] at hchk
          cases hmul : U64.checked_mul b (UScalar.cast .U64 x) with
          | none =>
            rw [hmul] at hchk; simp only [WP.spec_ok, hp, hdf5ChunksOk, List.mem_cons,
              List.prod_cons, forall_eq_or_imp, decide_eq_false_iff_not, not_and, Bool.false_eq, not_lt]
            rintro ⟨-, hall⟩; simp only at hchk
            have := Nat.le_mul_of_pos_right (b.val * x.val) (hdf5_prod_pos _ hall)
            rw [mul_assoc] at this; omega
          | some next =>
            rw [hmul] at hchk; obtain ⟨-, hnext, -⟩ := hchk; simp only
            wp_step_i chunks a as a1 ha1'
            wp_ok; refine ⟨⟨by omega, ?_⟩, by omega⟩
            rw [hp, ha1', hnext]; simp only [hdf5ChunksOk, List.mem_cons, List.prod_cons, forall_eq_or_imp]
            exact ⟨fun ⟨⟨_, hall⟩, h⟩ => ⟨hall, by rw [mul_assoc]; exact h⟩,
              fun ⟨hall, h⟩ => ⟨⟨⟨by omega, by omega⟩, hall⟩, by rw [← mul_assoc]; exact h⟩⟩
    · rw [hdf5_shift_32]
      simp only [bind_ok, WP.spec_ok, hp, slice_map_drop_eq_nil chunks (·.val) hge]
      simp [hdf5ChunksOk]
  · exact ⟨by simp, by dsimp only; rw [cast_u64_val]; simp⟩

private theorem chunks_valid_spec (chunks : Slice Std.Usize) (width : Std.Usize) :
    chunks_valid chunks width =
      ok (decide (hdf5ChunksOk width.val (chunks.val.map (·.val)))) := by
  obtain ⟨v, hv, hp⟩ := wp_spec_to_exists (chunks_valid_wp chunks width)
  rw [hv, hp]

open PencilSpec.Algorithm.Io.IoControls in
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

private theorem enc_loop_spec (chunks : Slice Std.Usize) (s : Slice Std.U64) (pre : List ℕ)
    (hpre : pre.length = 4) (hlen : chunks.length + 4 ≤ s.length)
    (hs : s.val.map (·.val) = pre ++ (s.val.map (·.val)).drop 4) :
    encode_hdf5_control_words_loop chunks s 0#usize ⦃ s' =>
      s'.val.map (·.val) = pre ++ chunks.val.map (·.val) ++
        (s.val.map (·.val)).drop (chunks.length + 4) ⦄ := by
  wp_slice_loop' encode_hdf5_control_words_loop body encode_hdf5_control_words_loop.body
    measure (fun st : Slice Std.U64 × Std.Usize => chunks.length - st.2.val)
    inv (fun st => st.2.val ≤ chunks.length ∧ st.1.length = s.length ∧
      st.1.val.map (·.val) = pre ++ (chunks.val.map (·.val)).take st.2.val ++
        (s.val.map (·.val)).drop (st.2.val + 4))
    as ⟨t, a⟩ ⟨ha, hl, ht⟩ if hlt | hge
  · wp_idx chunks a as x hx
    wp_bind (Usize.add_spec (x := a) (y := 4#usize)
      (by have := Slice.length_ineq s; simp [Slice.length] at hlen hl hlt ⊢; omega)) => i2 hi2
    have hi2' : i2.val = a.val + 4 := by simpa using hi2
    have hi2lt : i2.val < t.length := by omega
    simp only [lift, bind_ok]
    wp_upd t i2 _ as t1 ht1
    wp_step_i chunks a as a1 ha1'
    wp_ok; refine ⟨⟨by omega, by simp [ht1, hl, Slice.length], ?_⟩, by omega⟩
    have hp : (pre ++ (chunks.val.map (·.val)).take a.val).length = a.val + 4 := by
      simp [hpre, Slice.length] at hlt ⊢; omega
    have hset := set_append_drop (pre ++ (chunks.val.map (·.val)).take a.val)
      (s.val.map (·.val)) (chunks.val[a.val]'hlt).val
      (by rw [hp]; simp [Slice.length] at hlen hlt ⊢; omega)
    rw [hp] at hset
    rw [ht1, Slice.set_val_eq, List.map_set, ht, hi2', ha1', cast_u64_val, hx, hset,
      List.take_succ_eq_append_getElem (by simpa [Slice.length] using hlt)]
    simp [Nat.add_right_comm]
  · have ha' : a.val = chunks.length := by omega
    wp_ok (by rw [ht, ha', List.take_of_length_le (by simp [Slice.length])])
  · exact ⟨by simp, rfl, by simpa using hs⟩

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
      wp_bind (Slice.update_spec out 0#usize 2#u64 (by simp [Slice.length]; omega)) => t1 ht1
      rw [hsh, hd]
      simp only [bind_ok]
      wp_bind (Slice.update_spec t1 1#usize _ (by simp [ht1, Slice.length]; omega)) => t2 ht2
      wp_bind (Slice.update_spec t2 2#usize d (by simp [ht2, ht1, Slice.length]; omega)) => t3 ht3
      wp_bind
        (Slice.update_spec t3 3#usize _
        (by simp [ht3, ht2, ht1, Slice.length]; omega))
        => t4 ht4
      have ht4v : t4.val = 2#u64 :: (if shuffle then 1#u64 else 0#u64) :: d ::
          UScalar.cast UScalarTy.U64 chunks.len :: rest := by
        simp [ht4, ht3, ht2, ht1, hor]
      wp_bind
        (enc_loop_spec chunks t4
        [2, if shuffle then 1 else 0, d.val, chunks.length] (by simp)
        (by simp [Slice.length, ht4v, hor] at hfit ⊢; omega)
        (by simp [ht4v]; cases shuffle <;> simp))
        => t5 ht5
      wp_ok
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

theorem pathk_contains_nul_spec (bytes : Slice Std.U8) :
    Hdf5ControlKernel.contains_nul_u8 bytes = ok ((toBytes bytes).contains 0) := by
  apply eq_ok_of_spec
  wp_slice_loop Hdf5ControlKernel.contains_nul_u8 Hdf5ControlKernel.contains_nul_u8_loop
    body Hdf5ControlKernel.contains_nul_u8_loop.body
    measure (fun i : Std.Usize => bytes.length - i.val)
    inv (fun i => i.val ≤ bytes.length ∧ ((toBytes bytes).take i.val).contains 0 = false)
    as i ⟨hi, hc⟩ if hlt | hge
  · wp_idx bytes i as x hx
    have hget : (toBytes bytes)[i.val]'(by rw [toBytes_length]; exact hlt) =
        UInt8.ofNat x.val := by simp [toBytes, hx]
    by_cases hz : x = 0#u8
    · simp only [hz, ↓reduceIte, WP.spec_ok]
      symm; rw [List.contains_iff_mem]
      have hmem := List.getElem_mem (l := toBytes bytes) (n := i.val) (by rw [toBytes_length]; exact hlt)
      rw [hget, hz] at hmem; simpa using hmem
    · simp only [hz, ↓reduceIte]
      wp_step_i bytes i as i1 hi1'
      wp_ok; refine ⟨⟨by omega, ?_⟩, by omega⟩
      have hne : ¬ UInt8.ofNat x.val = 0 := by rw [ofNat_eq_zero]; exact hz
      rw [hi1', List.take_add_one, List.getElem?_eq_getElem (by rw [toBytes_length]; exact hlt), hget]
      simp only [List.contains_iff_mem, Bool.eq_false_iff, ne_eq] at hc
      simp [hc, Ne.symm hne]
  · wp_ok (by rw [← hc, List.take_of_length_le (by rw [toBytes_length]; omega)])

theorem pathk_drop_cons (s : Slice Std.U8) (i : ℕ) (hi : i < s.length) :
    (toBytes s).drop i = UInt8.ofNat (s.val[i]'hi).val :: (toBytes s).drop (i + 1) := by
  rw [List.drop_eq_getElem_cons (by rw [toBytes_length]; exact hi)]; simp [toBytes]

private theorem pathk_is_dot_spec (bytes : Slice Std.U8) (start len : Std.Usize)
    (h : start.val + len.val ≤ bytes.length) :
    is_dot_or_dotdot bytes start len =
      ok (decide (((toBytes bytes).drop start.val).take len.val = [46] ∨
        ((toBytes bytes).drop start.val).take len.val = [46, 46])) := by
  have hmax := Slice.length_ineq bytes
  have hl : bytes.length = bytes.val.length := rfl
  have h46 (z : Std.U8) : UInt8.ofNat z.val = 46 ↔ z = 46#u8 := ofNat_inj z 46#u8
  apply eq_ok_of_spec; unfold is_dot_or_dotdot
  by_cases h1 : len = 1#usize
  · have h1' : len.val = 1 := by simp [h1]
    have : start.val < bytes.length := by omega
    rw [ite_eq_left_of_eq_true _ _ (eq_true h1)]
    wp_idx bytes start as x hx
    rw [show ((toBytes bytes).drop start.val).take len.val = [UInt8.ofNat x.val] by
      rw [pathk_drop_cons bytes start.val (by omega), h1']; simp [hx]]
    by_cases hx46 : x = 46#u8 <;> simp [hx46, h46]
  · rw [ite_eq_right_of_eq_false _ _ (eq_false h1)]
    by_cases h2 : len = 2#usize
    · have h2' : len.val = 2 := by simp [h2]
      have : start.val < bytes.length := by omega
      rw [ite_eq_left_of_eq_true _ _ (eq_true h2)]
      wp_idx bytes start as x hx
      by_cases hx46 : x = 46#u8
      · simp only [hx46, ↓reduceIte]
        have : start.val < Usize.max := by omega
        wp_add_one start as s1 hs1'
        have : s1.val < bytes.length := by omega
        wp_idx bytes s1 as y hy
        rw [show ((toBytes bytes).drop start.val).take len.val = [UInt8.ofNat x.val, UInt8.ofNat y.val] by
          rw [pathk_drop_cons bytes start.val (by omega), pathk_drop_cons bytes (start.val + 1) (by omega), h2']
          simp [hx, hy, hs1']]
        by_cases hy46 : y = 46#u8 <;> simp [hx46, hy46, h46]
      · simp only [hx46, ↓reduceIte, WP.spec_ok]
        rw [show ((toBytes bytes).drop start.val).take len.val =
            UInt8.ofNat x.val :: (((toBytes bytes).drop (start.val + 1)).take 1) by
          rw [pathk_drop_cons bytes start.val (by omega), h2']; simp [hx]]
        simp [h46, hx46]
    · rw [ite_eq_right_of_eq_false _ _ (eq_false h2), WP.spec_ok]
      have h1' : len.val ≠ 1 := fun e => h1 (by scalar_tac)
      have h2' : len.val ≠ 2 := fun e => h2 (by scalar_tac)
      symm; simp only [decide_eq_false_iff_not]
      rintro (e | e) <;> have := congrArg List.length e <;> simp [toBytes_length] at this <;> omega

theorem pathk_valid_component_spec (bytes : Slice Std.U8) (start len : Std.Usize)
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

theorem pathk_components_spec (path : Slice Std.U8) :
    valid_hdf5_components path = ok (decide (((toBytes path).splitOn 47).length ≤ 32) &&
      ((toBytes path).splitOn 47).all validComponentBytes) := by
  have hl : path.length = path.val.length := rfl
  have hmax := Slice.length_ineq path
  have hlen := toBytes_length path
  have hdepth : MAX_HDF5_DEPTH.val = 32 := by simp [MAX_HDF5_DEPTH]
  have hmax32 := usize_max_ge
  apply eq_ok_of_spec
  wp_loop valid_hdf5_components valid_hdf5_components_loop
    measure (fun st : Std.Usize × Std.Usize × Std.Usize => path.length - st.2.2.val)
    inv (fun st => 1 ≤ st.1.val ∧ st.1.val ≤ 32 ∧ st.2.1.val ≤ st.2.2.val ∧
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
      wp_idx path i as x hx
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
          wp_bind (Usize.sub_spec (x := i) (y := s) hsi) => d hd
          have hd' : d.val = i.val - s.val := hd.1
          rw [pathk_valid_component_spec path s d (by omega), hd']
          simp only [bind_ok]
          by_cases hv : validComponentBytes (((toBytes path).drop s.val).take (i.val - s.val))
          · rw [ite_eq_left_of_eq_true _ _ (eq_true hv)]
            wp_bind (Usize.add_spec (x := c) (y := 1#usize) (by simp; omega)) => c1 hc1'
            wp_bind (Usize.add_spec (x := i) (y := 1#usize) (by simp; omega)) => i1 hi1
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
        wp_add_one i as i1 hi1v
        wp_ok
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
      wp_bind (Usize.sub_spec (x := Slice.len path) (y := s) (by simp; omega)) => d hd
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

/-! ## Coverage finals (#445): one theorem per kernel over every input -/

/-- `valid_hdf5_path_bytes` on every input: `validPathBytes`, whose components are checked by
`validComponentBytes`. -/
theorem valid_hdf5_path_bytes_final (path : Slice Std.U8) :
    valid_hdf5_path_bytes path = ok (validPathBytes (toBytes path)) ∧
      validPathBytes (toBytes path) =
        (!(toBytes path).isEmpty && decide ((toBytes path).length ≤ 4096) &&
          !(toBytes path).contains 0 && decide (((toBytes path).splitOn 47).length ≤ 32) &&
          ((toBytes path).splitOn 47).all validComponentBytes) :=
  ⟨valid_hdf5_path_bytes_spec path, rfl⟩

/-- `format_kernel::element_count` on every input: `Algorithm.Io.IoControls.zeroFirstProduct` at
`usize::MAX` (and `IoFormat.elementCountImpl`). -/
theorem element_count_final (dims : Slice Std.Usize) :
    ∃ r, PencilSpec.Impl.FormatKernel.element_count dims = ok r ∧
      PencilSpec.Impl.Io.FormatKernelRefinement.okVal r =
        elementCountImpl Usize.max (dims.val.map (·.val)) ∧
      PencilSpec.Impl.Io.FormatKernelRefinement.okVal r =
        zeroFirstProduct Usize.max (dims.val.map (·.val)) := by
  obtain ⟨-, r, hr, hv, hs⟩ := PencilSpec.Impl.Io.FormatKernelRefinement.element_count_refines_spec dims
  exact ⟨r, hr, hv, hs.trans (zeroFirstProduct_spec _ _).symm⟩

/-- `valid_hdf5_path_bytes` returns exactly `validPathImpl` of the `/` components (#445 final). -/
theorem valid_hdf5_path_bytes_validPathImpl_final (path : Slice Std.U8)
    (utf8 : ByteArray.IsValidUTF8 ⟨(toBytes path).toArray⟩) :
    valid_hdf5_path_bytes path = ok (Hdf5TreeWalk.validPathImpl
      ((String.fromUTF8 ⟨(toBytes path).toArray⟩ utf8).splitOn "/")) := by
  have h := validPathBytes_fromUTF8 ⟨(toBytes path).toArray⟩ utf8
  simp only at h
  rw [valid_hdf5_path_bytes_spec, h]

/-- `valid_component` on every in-bounds component is `validComponentBytes` of its bytes, and
`valid_path` (through `valid_hdf5_path_bytes` and `valid_hdf5_components`) applies it to every
`/`-component of the path (#445 final). -/
theorem valid_component_validComponentBytes_final (path bytes : Slice Std.U8) (start len : Std.Usize)
    (h : start.val + len.val ≤ bytes.length) :
    valid_component bytes start len =
        ok (validComponentBytes (((toBytes bytes).drop start.val).take len.val)) ∧
      valid_hdf5_components path = ok (decide (((toBytes path).splitOn 47).length ≤ 32) &&
        ((toBytes path).splitOn 47).all validComponentBytes) ∧
      valid_hdf5_path_bytes path = ok (!(toBytes path).isEmpty &&
        decide ((toBytes path).length ≤ 4096) && !(toBytes path).contains 0 &&
        decide (((toBytes path).splitOn 47).length ≤ 32) &&
        ((toBytes path).splitOn 47).all validComponentBytes) :=
  ⟨pathk_valid_component_spec bytes start len h, pathk_components_spec path,
    valid_hdf5_path_bytes_spec path⟩

end PencilSpec.Impl.Io.Hdf5ControlsRefinement
