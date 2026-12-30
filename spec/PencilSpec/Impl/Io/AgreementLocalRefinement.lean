import Aeneas
import PencilSpec.Algorithm.Io.Agreement
import PencilSpec.Algorithm.Io.AgreementEntry
import PencilSpec.Algorithm.Io.Collections
import PencilSpec.Impl.MpiProtocolKernel
import PencilSpec.Impl.Io.IoCommon
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Io.MpiOptionsAndCatalogRefinement

/-!
# Local encoders and checks of the I/O agreements (#445, PR 8e1)

Finals on the kernels of `mpi_protocol_kernel.rs` that `mpi_io.rs` and `collections.rs` call before
their agreements, for both `usize` widths:

- `allgather_total_withinLimit_final` (`check_allgather_limit`): `Agreement.withinLimit`.
- `gathered_chunks_equal_final` (`gather_agreed`): `Agreement.chunksExact` against the own bytes.
- `primary_descriptor_push_final` (`Descriptor::push_bytes`), `write_primary_descriptor_fields_final`
  and `build_descriptor_build_final` (`build_descriptor`): `Agreement.Primary.{push, fields, build}`.
- `mpi_call_operation_final` (`write_mpi_inner`, `read_mpi_inner`): `AgreementEntry.Call.operation`.
- `member_compatible_final` (`prepare_metadata`): `Collections.Call.compatible`.
-/

namespace PencilSpec.Impl.Io.AgreementLocalRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Impl
open PencilSpec.Impl.MpiProtocolKernel
open PencilSpec.Impl.RefinementCommon PencilSpec.Impl.Io.IoCommon
open PencilSpec.Impl.Io.MpiOptionsAndCatalogRefinement
open PencilSpec.Algorithm.Io
open PencilSpec.Algorithm.Io.Agreement (Bytes le64 le64_length)

/-! ## The allgather total -/

theorem max_allgather_bytes_eq : ∃ m : Std.U64, MAX_ALLGATHER_BYTES = ok m ∧ m.val = 67108864 := by
  unfold MAX_ALLGATHER_BYTES
  apply wp_spec_to_exists
  step*

/-- **`Agreement.withinLimit`**: `allgather_total`, called by `check_allgather_limit` with the
length and the rank count, returns the total `len * ranks` exactly where `withinLimit` holds,
`Limit` above it and `Overflow` when the product does not fit `u64`. -/
theorem allgather_total_withinLimit_final (len : Std.Usize) (ranks : Std.U64) :
    ∃ r, allgather_total len ranks = ok r ∧
      resultVal (·.val) r =
        if Agreement.withinLimit ranks.val len.val then .Ok (len.val * ranks.val)
        else if len.val * ranks.val ≤ U64.max then .Err .Limit else .Err .Overflow := by
  obtain ⟨m, hm, hmv⟩ := max_allgather_bytes_eq
  have hu := usize_max_ge
  have hc := cast_u64_val len
  have h64 := u64_max_eq
  apply wp_spec_to_exists
  unfold allgather_total
  apply WP.spec_bind (lift_spec _); rintro i rfl
  wp_u64_checked_mul hn | z hz hle
  · rw [hc] at hn
    have hw : Agreement.withinLimit ranks.val len.val = false := by
      simp only [Agreement.withinLimit, decide_eq_false_iff_not]; omega
    simp only [WP.spec_ok, resultVal, hw, Bool.false_eq_true, ↓reduceIte]
    rw [ite_eq_right (by omega)]
  · rw [hc] at hz hle
    simp only [hm, bind_ok]
    by_cases hz64 : z.val ≤ 67108864
    · have hw : Agreement.withinLimit ranks.val len.val = true := by
        simp only [Agreement.withinLimit, decide_eq_true_eq]; omega
      rw [ite_eq_left (by scalar_tac)]
      apply WP.spec_bind (lift_spec _); rintro j rfl
      have hz' : z.val ≤ Usize.max := by omega
      simp only [WP.spec_ok, resultVal, cast_to_usize_val z hz', hw, ↓reduceIte, hz]
    · have hw : Agreement.withinLimit ranks.val len.val = false := by
        simp only [Agreement.withinLimit, decide_eq_false_iff_not]; omega
      rw [ite_eq_right (by scalar_tac)]
      simp only [WP.spec_ok, resultVal, hw, Bool.false_eq_true, ↓reduceIte]
      rw [ite_eq_left hle]

/-! ## The gathered chunks -/

theorem chunk_equal_loop_spec (bytes chunk : Slice Std.U8) (hl : chunk.length = bytes.length) :
    chunk_equal_loop bytes chunk 0#usize = ok (decide (chunk.val = bytes.val)) := by
  apply eq_ok_of_spec
  wp_slice_loop chunk_equal_loop body chunk_equal_loop.body
    measure (fun i : Std.Usize => bytes.length - i.val)
    inv (fun i => i.val ≤ bytes.length ∧ chunk.val.take i.val = bytes.val.take i.val)
    as i ⟨hi, he⟩ if hlt | hge
  · have h1 : i.val < chunk.val.length := by simp only [Slice.length] at *; omega
    have h2 : i.val < bytes.val.length := by simp only [Slice.length] at *; omega
    wp_idx chunk i as a ha
    wp_idx bytes i as b hb
    by_cases hab : a = b
    · simp only [hab, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
      wp_step_i bytes i as i1 hi1
      wp_ok ⟨⟨by omega, by
        rw [hi1, List.take_succ_eq_append_getElem (l := chunk.val) h1,
          List.take_succ_eq_append_getElem (l := bytes.val) h2, he, ← ha, ← hb, hab]⟩, by omega⟩
    · simp only [show (a != b) = true by simpa using hab, ↓reduceIte]
      wp_ok
      rw [eq_comm, decide_eq_false_iff_not]
      intro heq
      exact hab (by rw [ha, hb]; exact List.getElem_of_eq heq _)
  · wp_ok
    have h1 : chunk.val.take i.val = chunk.val := List.take_of_length_le (by scalar_tac)
    have h2 : bytes.val.take i.val = bytes.val := List.take_of_length_le (by scalar_tac)
    rw [h1, h2] at he
    simp [he]

theorem map_ofNat_injective :
    Function.Injective (List.map fun x : Std.U8 => UInt8.ofNat x.val) :=
  List.map_injective_iff.mpr fun x y hxy => (ofNat_inj x y).mp hxy

theorem chunk_equal_spec (gathered bytes : Slice Std.U8) (at' : Std.Usize)
    (h : at'.val + bytes.length ≤ gathered.length) :
    chunk_equal gathered at' bytes =
      ok (decide (((toBytes gathered).drop at'.val).take bytes.length = toBytes bytes)) := by
  have hmax := slice_len_le_max gathered
  unfold chunk_equal
  obtain ⟨e, he, hev⟩ := wp_spec_to_exists
    (Usize.add_spec (x := at') (y := bytes.len) (by simp only [Slice.len_val]; scalar_tac))
  simp only [Slice.len_val] at hev
  simp only [he, bind_ok, core.slice.index.Slice.index,
    core.slice.index.SliceIndexRangeUsizeSlice.index]
  rw [ite_eq_left (by scalar_tac)]
  simp only [bind_ok]
  rw [chunk_equal_loop_spec _ _ (by simp [Slice.length, List.slice]; scalar_tac)]
  have hs : List.slice at'.val e.val gathered.val = (gathered.val.drop at'.val).take bytes.length := by
    simp [List.slice, hev, Slice.length]
  simp only [toBytes, ← List.map_drop, ← List.map_take, map_ofNat_injective.eq_iff, ← hs,
    Slice.from_val]

/-- **`Agreement.chunksExact`**: `gathered_chunks_equal`, called by `gather_agreed` with the gathered
buffer and the rank's own non-empty bytes, compares every chunk of `chunksExact` with those bytes. -/
theorem gathered_chunks_equal_final (gathered bytes : Slice Std.U8) (h : 0 < bytes.length) :
    gathered_chunks_equal gathered bytes =
      ok ((Agreement.chunksExact bytes.length (toBytes gathered)).all (· == toBytes bytes)) := by
  have hmax := slice_len_le_max gathered
  have hgl := toBytes_length gathered
  unfold gathered_chunks_equal
  dsimp only
  obtain ⟨count, hc, hcv⟩ := wp_spec_to_exists
    (Usize.div_spec gathered.len (y := bytes.len) (by simp only [Slice.len_val]; omega))
  simp only [Slice.len_val] at hcv
  rw [hc, bind_ok]
  have hcmax := usize_val_le_max count
  have hcl : count.val * bytes.length ≤ gathered.length := by
    rw [hcv]; exact Nat.div_mul_le_self _ _
  have hall : ∀ b, ((Agreement.chunksExact bytes.length (toBytes gathered)).all (· == toBytes bytes) = b) ↔
      (b = true ↔ ∀ k < count.val,
        ((toBytes gathered).drop (k * bytes.length)).take bytes.length = toBytes bytes) := by
    intro b
    simp only [Agreement.chunksExact, List.all_map, hgl, ← hcv]
    cases b <;> simp
  apply eq_ok_of_spec
  wp_usize_loop gathered_chunks_equal_loop body gathered_chunks_equal_loop.body
    measure (fun i : Std.Usize => count.val - i.val)
    inv (fun i => i.val ≤ count.val ∧ ∀ k < i.val,
      ((toBytes gathered).drop (k * bytes.length)).take bytes.length = toBytes bytes)
    as i ⟨hi, hpre⟩ if hlt | hge
  · dsimp only
    have hm : i.val * bytes.length + bytes.length ≤ gathered.length := by
      have := Nat.mul_le_mul_right bytes.length (show i.val + 1 ≤ count.val by omega)
      rw [Nat.succ_mul] at this; omega
    obtain ⟨a, ha, hav⟩ := wp_spec_to_exists
      (Usize.mul_spec (x := i) (y := bytes.len) (by simp only [Slice.len_val]; scalar_tac))
    simp only [Slice.len_val] at hav
    rw [ha, bind_ok, chunk_equal_spec gathered bytes a (by rw [hav]; exact hm), bind_ok, hav]
    split_ifs with hb
    · wp_add_one i as i1 hi1
      wp_ok ⟨⟨by omega, fun k hk => by
        rcases Nat.lt_succ_iff_lt_or_eq.mp (by omega : k < i.val + 1) with hk | hk
        · exact hpre k hk
        · subst hk; simpa using hb⟩, by omega⟩
    · wp_ok
      symm
      rw [hall]
      simp only [Bool.false_eq_true, false_iff, not_forall]
      exact ⟨i.val, hlt, by simpa using hb⟩
  · wp_ok
    symm
    rw [hall]
    simp only [true_iff]
    intro k hk
    exact hpre k (by omega)
  · exact ⟨by simp, fun k hk => by simp at hk⟩

/-! ## The descriptor operation -/

/-- **`AgreementEntry.Call.operation`**: `mpi_call_operation`, called by `write_mpi_inner` with
`write = true` and by `read_mpi_inner` with `write = false`, and `options.is_some()`, returns the
operation word of the call. -/
theorem mpi_call_operation_final (c : AgreementEntry.Call) :
    ∃ w, mpi_call_operation c.write c.options.isSome = ok w ∧
      w.val = AgreementEntry.Call.operation c := by
  unfold mpi_call_operation AgreementEntry.Call.operation
  cases c.write <;> cases c.options <;> simp

/-! ## Collection members -/

theorem usizes_equal_spec (left right : Slice Std.Usize) :
    usizes_equal left right = ok (decide (vals left = vals right)) := by
  unfold usizes_equal
  dsimp only
  by_cases hl : left.length = right.length
  · rw [show (left.len != right.len) = false by simpa using slice_len_eq_false hl]
    simp only [Bool.false_eq_true, ↓reduceIte]
    apply eq_ok_of_spec
    wp_slice_loop usizes_equal_loop body usizes_equal_loop.body
      measure (fun i : Std.Usize => left.length - i.val)
      inv (fun i => i.val ≤ left.length ∧ (vals left).take i.val = (vals right).take i.val)
      as i ⟨hi, he⟩ if hlt | hge
    · have h1 : i.val < left.val.length := by simp only [Slice.length] at *; omega
      have h2 : i.val < right.val.length := by simp only [Slice.length] at *; omega
      have hmax := slice_len_le_max left
      wp_idx left i as a ha
      wp_idx right i as b hb
      by_cases hab : a = b
      · simp only [hab, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
        wp_add_one i as i1 hi1
        wp_ok ⟨⟨by omega, by
          rw [hi1, vals_take_succ left i.val hlt, vals_take_succ right i.val (by omega), he, ← ha,
            ← hb, hab]⟩, by omega⟩
      · simp only [show (a != b) = true by simpa using hab, ↓reduceIte]
        wp_ok
        rw [eq_comm, decide_eq_false_iff_not]
        intro heq
        apply hab
        have := congrArg (fun l => l[i.val]?) heq
        simp only [vals, List.getElem?_map, List.getElem?_eq_getElem h1,
          List.getElem?_eq_getElem h2, Option.map_some, Option.some.injEq] at this
        rw [ha, hb]
        exact UScalar.eq_of_val_eq this
    · wp_ok
      rw [vals_take_eq_self left (by omega), vals_take_eq_self right (by omega)] at he
      simp [he]
  · rw [show (left.len != right.len) = true by simpa using slice_len_ne_true hl]
    simp only [↓reduceIte, ok.injEq]
    rw [eq_comm, decide_eq_false_iff_not]
    intro h
    apply hl
    have := congrArg List.length h
    simpa [vals, Slice.length] using this

/-- **`Collections.Call.compatible`**: `member_compatible`, called by `prepare_metadata`'s
`MemberFlags` closure for member `i` with its communicator handle compared with the caller's
(`same_communicator`), `first.same_layout(p)` (`same_layout`), the extra dimensions of member zero
and member `i` and the two slice lengths, returns `compatible i`. -/
theorem member_compatible_final {N M count : ℕ} [NeZero count] (c : Collections.Call N M count)
    (i : Fin count) (same_communicator same_layout : Bool) (first_extra extra : Slice Std.Usize)
    (first_len len : Std.Usize)
    (hcomm : same_communicator = ((c.members i).communicator == c.communicator))
    (hlayout : same_layout ↔
      PencilSpec.Spec.Array.ArrayOps.SameLayout (c.members 0).layout (c.members i).layout)
    (hfirst : vals first_extra = (c.members 0).extra) (hextra : vals extra = (c.members i).extra)
    (hfl : first_len.val = (c.members 0).localLen) (hl : len.val = (c.members i).localLen) :
    member_compatible same_communicator same_layout first_extra extra first_len len =
      ok (Collections.Call.compatible c i) := by
  classical
  unfold member_compatible Collections.Call.compatible
  rw [usizes_equal_spec, hfirst, hextra]
  cases hs : same_communicator <;> cases hy : same_layout <;>
    simp_all [usize_eq_iff]; split_ifs <;> simp_all

/-! ## The primary descriptor -/

/-- The first `len` bytes of `out` are `B`. -/
def Holds (out : Slice Std.U8) (len : Std.Usize) (B : Bytes) : Prop :=
  len.val = B.length ∧ (toBytes out).take len.val = B

/-- A push result in the 64 KiB descriptor buffer: `Ok` with the pushed bytes, or `SizeLimit`
where the model's fold is `none`. -/
def Pushed (p : core.result.Result Std.Usize PrimaryDescriptorError × Slice Std.U8) :
    Option Bytes → Prop
  | some B => p.2.length = 64 * 1024 ∧ ∃ e, p.1 = .Ok e ∧ Holds p.2 e B
  | none => p.2.length = 64 * 1024 ∧ p.1 = .Err .SizeLimit

theorem pushed_some {p} {B : Bytes} (h : Pushed p (some B)) :
    p.2.length = 64 * 1024 ∧ ∃ e, p.1 = .Ok e ∧ Holds p.2 e B := h

theorem pushed_none {p} (h : Pushed p none) : p.2.length = 64 * 1024 ∧ p.1 = .Err .SizeLimit := h

theorem push_spec (out : Slice Std.U8) (len : Std.Usize) (src : Slice Std.U8) (B : Bytes)
    (hout : out.length = 64 * 1024) (h : Holds out len B) :
    primary_descriptor_push out len src ⦃ p => Pushed p (Agreement.Primary.push B (toBytes src)) ⦄ := by
  obtain ⟨hlB, htake⟩ := h
  have hu := usize_max_ge
  have hsl := toBytes_length src
  have hol := toBytes_length out
  unfold primary_descriptor_push Agreement.Primary.push
  dsimp only
  wp_checked_add' hn | e he hle
  · simp only [Slice.len_val] at hn
    rw [ite_eq_right (by omega)]
    exact (WP.spec_ok _).2 ⟨hout, rfl⟩
  · simp only [Slice.len_val] at he hle
    dsimp only
    by_cases hfit : e.val ≤ out.length
    · rw [ite_eq_left (by scalar_tac), ite_eq_left (by omega)]
      have hT : ((toBytes out).take len.val ++ (toBytes src ++ (toBytes out).drop e.val)).length =
          out.length := by
        simp only [List.length_append, List.length_take, List.length_drop, hol, hsl]; omega
      obtain ⟨o', cur', hput, ho', hcl, heq⟩ :=
        put_bytes_prefix out len src _ _ hT (by omega) rfl
      rw [hput, bind_ok]
      refine (WP.spec_ok _).2 ⟨by rw [hcl, hout], o', rfl, ?_, ?_⟩
      · rw [ho', hlB, List.length_append, hsl]
      · rw [← htake]
        exact List.append_cancel_right (by rw [heq, List.append_assoc])
    · rw [ite_eq_right (by scalar_tac), ite_eq_right (by omega)]
      exact (WP.spec_ok _).2 ⟨hout, rfl⟩

theorem toBytes_le_bytes (v : Std.U64) :
    toBytes (Array.to_slice (core.num.U64.to_le_bytes v)) = le64 v.val := by
  rw [← le64_to_le_bytes]
  simp [toBytes, Array.to_slice, Slice.from_val]

theorem fold_cons (v : Bytes) (rest : List Bytes) (B : Bytes) :
    (v :: rest).foldlM Agreement.Primary.push B =
      (Agreement.Primary.push B v).bind fun B' => rest.foldlM Agreement.Primary.push B' := rfl

theorem push_words_spec (out : Slice Std.U8) (len : Std.Usize) (values : Slice Std.U64) (B : Bytes)
    (hout : out.length = 64 * 1024) (h : Holds out len B) :
    primary_push_words out len values ⦃ p =>
      Pushed p ((values.val.map fun v => le64 v.val).foldlM Agreement.Primary.push B) ⦄ := by
  unfold primary_push_words primary_push_words_loop
  apply loop.spec_decr_nat
    (fun st : Slice Std.U8 × Std.Usize × Std.Usize => values.length - st.2.2.val)
    (fun st => st.2.2.val ≤ values.length ∧ st.1.length = 64 * 1024 ∧ ∃ B', Holds st.1 st.2.1 B' ∧
      (values.val.map fun v => le64 v.val).foldlM Agreement.Primary.push B =
        ((values.val.drop st.2.2.val).map fun v => le64 v.val).foldlM Agreement.Primary.push B')
  · rintro ⟨o, l, i⟩ ⟨hi, ho, B', hB', hfold⟩
    dsimp only at *
    unfold primary_push_words_loop.body
    by_cases hlt : i.val < values.length
    · simp only [show i < values.len by scalar_tac, ↓reduceIte]
      rw [slice_index_ok values i hlt, bind_ok]
      simp only [lift, bind_ok]
      have hd : values.val.drop i.val = values.val[i.val] :: values.val.drop (i.val + 1) :=
        List.drop_eq_getElem_cons hlt
      rw [hd, List.map_cons, fold_cons] at hfold
      apply WP.spec_bind (push_spec o l _ B' ho hB')
      rintro ⟨r, o1⟩ hp
      rw [toBytes_le_bytes] at hp
      cases hpush : Agreement.Primary.push B' (le64 (values.val[i.val]).val) with
      | none =>
        rw [hpush] at hp
        obtain ⟨hl1, rfl⟩ := hp
        wp_try_err_ok Std.Usize PrimaryDescriptorError PrimaryDescriptorError.SizeLimit
        rw [hfold, hpush]
        exact ⟨hl1, rfl⟩
      | some B'' =>
        rw [hpush] at hp
        obtain ⟨hl1, e, rfl, hB''⟩ := hp
        wp_try_ok e
        have := slice_len_le_max values
        wp_add_one i as i1 hi1
        apply (WP.spec_ok _).2
        dsimp only
        refine ⟨⟨by omega, hl1, B'', hB'', ?_⟩, by omega⟩
        rw [hfold, hpush, hi1]
        rfl
    · simp only [show ¬ i < values.len by scalar_tac, ↓reduceIte]
      apply (WP.spec_ok _).2
      rw [hfold, List.drop_of_length_le (by scalar_tac)]
      exact ⟨ho, l, rfl, hB'⟩
  · exact ⟨by simp, hout, B, h, by simp⟩

theorem push_usizes_spec (out : Slice Std.U8) (len : Std.Usize) (values : Slice Std.Usize)
    (B : Bytes) (hout : out.length = 64 * 1024) (h : Holds out len B) :
    primary_push_usizes out len values ⦃ p =>
      Pushed p (((vals values).map le64).foldlM Agreement.Primary.push B) ⦄ := by
  unfold primary_push_usizes primary_push_usizes_loop
  apply loop.spec_decr_nat
    (fun st : Slice Std.U8 × Std.Usize × Std.Usize => values.length - st.2.2.val)
    (fun st => st.2.2.val ≤ values.length ∧ st.1.length = 64 * 1024 ∧ ∃ B', Holds st.1 st.2.1 B' ∧
      ((vals values).map le64).foldlM Agreement.Primary.push B =
        (((vals values).drop st.2.2.val).map le64).foldlM Agreement.Primary.push B')
  · rintro ⟨o, l, i⟩ ⟨hi, ho, B', hB', hfold⟩
    dsimp only at *
    unfold primary_push_usizes_loop.body
    by_cases hlt : i.val < values.length
    · simp only [show i < values.len by scalar_tac, ↓reduceIte]
      rw [slice_index_ok values i hlt, bind_ok]
      simp only [lift, bind_ok]
      have hd : (vals values).drop i.val = (values.val[i.val]).val :: (vals values).drop (i.val + 1) := by
        rw [List.drop_eq_getElem_cons (by simpa [vals, Slice.length] using hlt)]
        simp [vals]
      rw [hd, List.map_cons, fold_cons] at hfold
      apply WP.spec_bind (push_spec o l _ B' ho hB')
      rintro ⟨r, o1⟩ hp
      rw [toBytes_le_bytes, cast_u64_val] at hp
      cases hpush : Agreement.Primary.push B' (le64 (values.val[i.val]).val) with
      | none =>
        rw [hpush] at hp
        obtain ⟨hl1, rfl⟩ := hp
        wp_try_err_ok Std.Usize PrimaryDescriptorError PrimaryDescriptorError.SizeLimit
        rw [hfold, hpush]
        exact ⟨hl1, rfl⟩
      | some B'' =>
        rw [hpush] at hp
        obtain ⟨hl1, e, rfl, hB''⟩ := hp
        wp_try_ok e
        have := slice_len_le_max values
        wp_add_one i as i1 hi1
        apply (WP.spec_ok _).2
        dsimp only
        refine ⟨⟨by omega, hl1, B'', hB'', ?_⟩, by omega⟩
        rw [hfold, hpush, hi1]
        rfl
    · simp only [show ¬ i < values.len by scalar_tac, ↓reduceIte]
      apply (WP.spec_ok _).2
      rw [hfold, List.drop_of_length_le (by simpa [vals, Slice.length] using hlt)]
      exact ⟨ho, l, rfl, hB'⟩
  · exact ⟨by simp, hout, B, h, by simp⟩

/-- One `?` step of `write_primary_descriptor`: a push followed by the rest of the writer. -/
theorem chain_step {A : Result (core.result.Result Std.Usize PrimaryDescriptorError × Slice Std.U8)}
    {K : Std.Usize → Slice Std.U8 →
      Result (core.result.Result Std.Usize PrimaryDescriptorError × Slice Std.U8)}
    {m : Option Bytes} {f : Bytes → Option Bytes}
    (hA : A ⦃ p => Pushed p m ⦄)
    (hK : ∀ B e o, o.length = 64 * 1024 → Holds o e B → K e o ⦃ p => Pushed p (f B) ⦄) :
    (do
      let (r, out1) ← A
      let cf ← core.result.Result.Insts.CoreOpsTry.branch r
      match cf with
      | core.ops.control_flow.ControlFlow.Continue val => K val out1
      | core.ops.control_flow.ControlFlow.Break residual => do
        let r1 ← core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
          Std.Usize (core.convert.FromSame PrimaryDescriptorError) residual
        ok (r1, out1)) ⦃ p => Pushed p (m.bind f) ⦄ := by
  apply WP.spec_bind hA
  rintro ⟨r, o⟩ hp
  cases m with
  | none =>
    obtain ⟨hl, rfl⟩ := hp
    wp_try_err_ok Std.Usize PrimaryDescriptorError PrimaryDescriptorError.SizeLimit
    exact ⟨hl, rfl⟩
  | some B =>
    obtain ⟨hl, e, rfl, hB⟩ := hp
    wp_try_ok e
    exact hK B e o hl hB

theorem fold_append (l l' : List Bytes) (B : Bytes) :
    (l ++ l').foldlM Agreement.Primary.push B =
      (l.foldlM Agreement.Primary.push B).bind fun B' => l'.foldlM Agreement.Primary.push B' :=
  List.foldlM_append

theorem io_namespace_val : IO_NAMESPACE.val = 0x494f0000 := by unfold IO_NAMESPACE; rfl

theorem format_version_val : FORMAT_VERSION.val = 4 := by unfold FORMAT_VERSION; rfl

theorem fold_single (x B : Bytes) :
    [x].foldlM Agreement.Primary.push B = Agreement.Primary.push B x := by
  simp only [List.foldlM_cons, List.foldlM_nil]
  cases Agreement.Primary.push B x <;> rfl

/-- A push result of the fold over `fs` from the empty buffer: the whole of `fs` up to 64 KiB, else
`SizeLimit`. -/
theorem pushed_fold (fs : List Bytes) (r : core.result.Result Std.Usize PrimaryDescriptorError)
    (o : Slice Std.U8) (h : Pushed (r, o) (fs.foldlM Agreement.Primary.push [])) :
    (∀ len, r = .Ok len → len.val = fs.flatten.length ∧ (toBytes o).take len.val = fs.flatten) ∧
      r ≠ .Err .InvalidPath ∧ (r = .Err .SizeLimit → 64 * 1024 < fs.flatten.length) := by
  obtain ⟨whole, large⟩ := Agreement.Primary.push_all fs [] (Nat.zero_le _)
  simp only [List.length_nil, Nat.zero_add, List.nil_append] at whole large
  by_cases hfit : fs.flatten.length ≤ 64 * 1024
  · rw [whole hfit] at h
    obtain ⟨-, e, he1, he, ht⟩ := pushed_some h
    subst he1
    refine ⟨fun len hl => ?_, by simp, by simp⟩
    cases hl
    exact ⟨he, ht⟩
  · rw [large (by omega)] at h
    obtain ⟨-, he1⟩ := pushed_none h
    subst he1
    exact ⟨by simp, by simp, fun _ => by omega⟩

/-- `write_primary_descriptor` on the arguments of `c`: `InvalidPath` for a path with NUL, else
the fold of `Primary.push` over `c.fields` from the empty buffer. -/
theorem write_fields_spec (c : Agreement.Primary) (out path : Slice Std.U8) (operation : Std.U64)
    (shape extra grid decomposition permutation : Slice Std.Usize) (type_code : Std.U64)
    (width : Std.Usize) (hout : out.length = 64 * 1024) (hop : c.operation = operation.val)
    (hshape : c.shape = vals shape) (hextra : c.extra = vals extra) (hgrid : c.grid = vals grid)
    (hdecomp : c.decomp = vals decomposition) (hperm : c.perm = vals permutation)
    (htype : c.typeCode = type_code.val) (hwidth : c.width = width.val) :
    write_primary_descriptor out path operation shape extra grid decomposition permutation type_code
      width ⦃ p => if (toBytes path).contains 0 then p.1 = .Err .InvalidPath
        else Pushed p ((c.fields (toBytes path)).foldlM Agreement.Primary.push []) ⦄ := by
  have hf : c.fields (toBytes path) =
      ([0x494f0000, operation.val, 4, (vals shape).length, (vals grid).length, type_code.val,
        width.val, (vals extra).length].map le64) ++ ((vals shape).map le64 ++
      ((vals extra).map le64 ++ ((vals grid).map le64 ++ ((vals decomposition).map le64 ++
      ((vals permutation).map le64 ++ ([le64 (toBytes path).length] ++ [toBytes path])))))) := by
    simp only [Agreement.Primary.fields, hop, hshape, hextra, hgrid, hdecomp, hperm, htype, hwidth,
      List.map_append, List.append_assoc, List.cons_append, List.nil_append]
  unfold write_primary_descriptor
  rw [options_contains_nul_spec, bind_ok]
  cases hnul : (toBytes path).contains 0
  · simp only [Bool.false_eq_true, ↓reduceIte, lift, bind_ok]
    rw [hf]
    simp only [fold_append, fold_single]
    refine chain_step (m := ([0x494f0000, operation.val, 4, (vals shape).length, (vals grid).length,
        type_code.val, width.val, (vals extra).length].map le64).foldlM Agreement.Primary.push [])
      ?_ (fun B1 e1 o1 hl1 h1 => ?_)
    · have := push_words_spec out 0#usize (Array.to_slice (Array.make 8#usize [IO_NAMESPACE,
        operation, FORMAT_VERSION, UScalar.cast .U64 shape.len, UScalar.cast .U64 grid.len,
        type_code, UScalar.cast .U64 width, UScalar.cast .U64 extra.len])) [] hout ⟨rfl, by simp⟩
      convert this using 4
      simp [Array.to_slice, Slice.from_val, io_namespace_val, format_version_val, vals]
    refine chain_step (push_usizes_spec o1 e1 shape B1 hl1 h1) (fun B2 e2 o2 hl2 h2 => ?_)
    refine chain_step (push_usizes_spec o2 e2 extra B2 hl2 h2) (fun B3 e3 o3 hl3 h3 => ?_)
    refine chain_step (push_usizes_spec o3 e3 grid B3 hl3 h3) (fun B4 e4 o4 hl4 h4 => ?_)
    refine chain_step (push_usizes_spec o4 e4 decomposition B4 hl4 h4) (fun B5 e5 o5 hl5 h5 => ?_)
    refine chain_step (push_usizes_spec o5 e5 permutation B5 hl5 h5) (fun B6 e6 o6 hl6 h6 => ?_)
    refine chain_step ?_ (fun B7 e7 o7 hl7 h7 => ?_)
    · have := push_spec o6 e6 (Array.to_slice (core.num.U64.to_le_bytes
        (UScalar.cast .U64 path.len))) B6 hl6 h6
      rwa [toBytes_le_bytes, cast_u64_val, Slice.len_val, ← toBytes_length] at this
    · exact push_spec o7 e7 path B7 hl7 h7
  · simp only [↓reduceIte]
    exact (WP.spec_ok _).2 rfl

/-- **`Agreement.Primary.push`**: `primary_descriptor_push` (`Descriptor::push_bytes`) on the
64 KiB descriptor buffer whose first `len` bytes are written appends `src` where `Primary.push` of
those bytes is `some`, and returns `SizeLimit` where it is `none`. -/
theorem primary_descriptor_push_final (out : Slice Std.U8) (len : Std.Usize) (src : Slice Std.U8)
    (hout : out.length = 64 * 1024) (hlen : len.val ≤ out.length) :
    ∃ r out', primary_descriptor_push out len src = ok (r, out') ∧ out'.length = out.length ∧
      match Agreement.Primary.push ((toBytes out).take len.val) (toBytes src) with
      | some B => ∃ e, r = .Ok e ∧ e.val = B.length ∧ (toBytes out').take e.val = B
      | none => r = .Err .SizeLimit := by
  have hB : Holds out len ((toBytes out).take len.val) :=
    ⟨by simp [toBytes_length]; omega, rfl⟩
  obtain ⟨⟨r, out'⟩, hr, hp⟩ := wp_spec_to_exists (push_spec out len src _ hout hB)
  refine ⟨r, out', hr, ?_⟩
  cases hm : Agreement.Primary.push ((toBytes out).take len.val) (toBytes src) with
  | none => rw [hm] at hp; exact ⟨by rw [hp.1, hout], hp.2⟩
  | some B =>
    rw [hm] at hp
    obtain ⟨hl, e, he, hl', ht⟩ := hp
    exact ⟨by rw [hl, hout], e, he, hl', ht⟩

/-- **`Agreement.Primary.fields`**: `write_primary_descriptor`, called by `build_descriptor` on the
64 KiB descriptor buffer with the path bytes, the operation and type code, the global shape, the
extra shape, the process grid, the decomposition and permutation indices and the element width
(`c`'s fields), writes `(c.fields path).flatten` and returns its length when the path has no NUL
and the fields fit 64 KiB; otherwise `InvalidPath` for a NUL and `SizeLimit` above 64 KiB. -/
theorem write_primary_descriptor_fields_final (c : Agreement.Primary) (out path : Slice Std.U8)
    (operation : Std.U64) (shape extra grid decomposition permutation : Slice Std.Usize)
    (type_code : Std.U64) (width : Std.Usize) (hout : out.length = 64 * 1024)
    (hop : c.operation = operation.val) (hshape : c.shape = vals shape)
    (hextra : c.extra = vals extra) (hgrid : c.grid = vals grid)
    (hdecomp : c.decomp = vals decomposition) (hperm : c.perm = vals permutation)
    (htype : c.typeCode = type_code.val) (hwidth : c.width = width.val) :
    ∃ r out', write_primary_descriptor out path operation shape extra grid decomposition permutation
        type_code width = ok (r, out') ∧
      match r with
      | .Ok len => len.val = (c.fields (toBytes path)).flatten.length ∧
          (toBytes out').take len.val = (c.fields (toBytes path)).flatten
      | .Err .InvalidPath => (toBytes path).contains 0 = true
      | .Err .SizeLimit => (toBytes path).contains 0 = false ∧
          64 * 1024 < (c.fields (toBytes path)).flatten.length := by
  obtain ⟨⟨r, out'⟩, hr, hp⟩ := wp_spec_to_exists (write_fields_spec c out path operation shape
    extra grid decomposition permutation type_code width hout hop hshape hextra hgrid hdecomp hperm
    htype hwidth)
  refine ⟨r, out', hr, ?_⟩
  cases hnul : (toBytes path).contains 0
  · simp only [hnul, Bool.false_eq_true, ↓reduceIte] at hp
    obtain ⟨hok, hinv, hsize⟩ := pushed_fold _ r out' hp
    cases r with
    | Ok len => exact hok len rfl
    | Err e =>
      cases e with
      | InvalidPath => exact absurd rfl hinv
      | SizeLimit => exact ⟨rfl, hsize rfl⟩
  · simp only [hnul, ↓reduceIte] at hp
    subst hp
    rfl

/-- **`Agreement.Primary.build`**: `build_descriptor` on the call `c`. `path_bytes` failing (only
off Unix, `c.path = none`) returns `InvalidPath` before any buffer exists, which is `build`'s
`none` branch. Otherwise `write_primary_descriptor`, called on the 64 KiB descriptor buffer with the
path bytes and `c`'s fields, gives `build`: its `Ok` length selects the descriptor bytes, and
`InvalidPath` and `SizeLimit` are `build`'s `invalidPath` and `sizeLimit`. -/
theorem build_descriptor_build_final (c : Agreement.Primary) (operation : Std.U64)
    (shape extra grid decomposition permutation : Slice Std.Usize) (type_code : Std.U64)
    (width : Std.Usize) (hop : c.operation = operation.val) (hshape : c.shape = vals shape)
    (hextra : c.extra = vals extra) (hgrid : c.grid = vals grid)
    (hdecomp : c.decomp = vals decomposition) (hperm : c.perm = vals permutation)
    (htype : c.typeCode = type_code.val) (hwidth : c.width = width.val) :
    match c.path with
    | none => c.build = .error .invalidPath
    | some bytes => ∀ path out : Slice Std.U8, toBytes path = bytes → out.length = 64 * 1024 →
        ∃ r out', write_primary_descriptor out path operation shape extra grid decomposition
            permutation type_code width = ok (r, out') ∧
          c.build = match r with
            | .Ok len => .ok ((toBytes out').take len.val)
            | .Err .InvalidPath => .error .invalidPath
            | .Err .SizeLimit => .error .sizeLimit := by
  cases hp : c.path with
  | none => simp [Agreement.Primary.build, hp]
  | some bytes =>
    intro path out hpath hout
    obtain ⟨⟨r, out'⟩, hr, hw⟩ := wp_spec_to_exists (write_fields_spec c out path operation shape
      extra grid decomposition permutation type_code width hout hop hshape hextra hgrid hdecomp
      hperm htype hwidth)
    refine ⟨r, out', hr, ?_⟩
    subst hpath
    unfold Agreement.Primary.build
    rw [hp]
    dsimp only
    cases hnul : (toBytes path).contains 0
    · simp only [hnul, Bool.false_eq_true, ↓reduceIte] at hw ⊢
      cases hf : (c.fields (toBytes path)).foldlM Agreement.Primary.push [] with
      | none =>
        rw [hf] at hw
        obtain ⟨-, he1⟩ := pushed_none hw
        subst he1
        rfl
      | some B =>
        rw [hf] at hw
        obtain ⟨-, e, he1, he, ht⟩ := pushed_some hw
        subst he1
        exact congrArg Except.ok ht.symm
    · simp only [hnul, ↓reduceIte] at hw ⊢
      subst hw
      rfl

end PencilSpec.Impl.Io.AgreementLocalRefinement
