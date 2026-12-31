import Aeneas
import PencilSpec.Algorithm.Io.Agreement
import PencilSpec.Algorithm.Io.IoSession.NamedScan
import PencilSpec.Algorithm.Io.NamedCollections
import PencilSpec.Impl.MpiProtocolKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Io.IoCommon
import PencilSpec.Impl.Io.MpiProtocolKernelRefinement
import PencilSpec.Impl.Io.MpiOptionsAndCatalogRefinement

/-! Refinement of the named MPI catalog codec (`named_mpi::{encode_catalog, decode_catalog}`) and
name lookup (`named_mpi::find_record`) for both `usize` widths:
`NamedScan.{put, words, headerWords, wire, encodeCatalog}`,
`NamedScan.{get, readWords, readEntry, nextOffset, decodeFrom, decodeCatalog}`, and
`NamedCollections.MpiFile.find`. -/
namespace PencilSpec.Impl.Io.NamedCatalogCodecRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Algorithm.Io.IoSession PencilSpec.Algorithm.Io.IoFormat
open PencilSpec.Algorithm.Io.Agreement (le64 le64_length)
open PencilSpec.Impl.MpiProtocolKernel PencilSpec.Impl.RefinementCommon PencilSpec.Impl.Io.IoCommon
open PencilSpec.Impl.Io.MpiProtocolKernelRefinement PencilSpec.Impl.Io.MpiOptionsAndCatalogRefinement

/-! ## Little-endian 8-byte words (`NamedScan.put` and `NamedScan.get`) -/

private theorem put_eight_eq_le64 (v : ℕ) : NamedScan.put 8 v = le64 v := by
  simp only [NamedScan.put, le64, List.range_succ, List.range_zero, List.nil_append,
    List.map_cons, List.map_nil, List.cons_append, List.cons.injEq, and_true,
    Nat.div_div_eq_div_mul]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> exact UInt8.toNat_inj.mp (by simp)

private theorem put_eight_length (v : ℕ) : (NamedScan.put 8 v).length = 8 := by
  rw [put_eight_eq_le64]; exact le64_length v

private theorem words_length (xs : List ℕ) : (NamedScan.words xs).length = 8 * xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [NamedScan.words, List.flatMap_cons, List.length_append, List.length_cons,
      put_eight_length] at ih ⊢
    omega

private theorem wire_length_eq (r : NamedScan.Record) :
    (NamedScan.wire r).length =
      PencilSpec.Algorithm.Io.IoControls.catalogEntryBytes
        r.fields.name.length r.fields.global.length r.fields.extra.length := by
  simp only [NamedScan.wire, NamedScan.headerWords,
    PencilSpec.Algorithm.Io.IoControls.catalogEntryBytes, List.length_append, words_length,
    List.length_cons, List.length_nil]
  omega

private theorem put_word_at_ok (out : Slice Std.U8) (o : Std.Usize) (v : Std.U64)
    (h : o.val + 8 ≤ out.length) :
    ∃ out', put_word_at out o v = ok out' ∧ out'.length = out.length ∧
      out'.val = out.val.setSlice! o.val (core.num.U64.to_le_bytes v).val := by
  obtain ⟨e, he, hev⟩ := wp_spec_to_exists
    (Usize.add_spec (x := o) (y := 8#usize) (by have := slice_len_le_max out; scalar_tac))
  obtain ⟨sub, back, hix, hsub, hback⟩ := range_index_mut_ok out o e (by scalar_tac) (by scalar_tac)
  have hl : sub.val.length = 8 := by
    simp only [hsub, List.slice, List.length_take, List.length_drop, Slice.length] at hev h ⊢
    scalar_tac
  have hspec : put_word_at out o v ⦃ out' =>
      out'.length = out.length ∧
      out'.val = out.val.setSlice! o.val (core.num.U64.to_le_bytes v).val ⦄ := by
    unfold put_word_at
    simp only [lift, bind_ok, he, hix, uncurry_apply_pair]
    step* <;> try (subst_vars; simp only [Slice.set_length, Slice.length] at *; scalar_tac)
    refine ⟨by simp only [Slice.length, hback, List.length_setSlice!], ?_⟩
    rw [hback]
    congr 1
    subst_vars
    apply List.ext_getElem
    · simp [hl]
    · intro j h1 h2
      have hj : j < 8 := by simpa using h2
      simp only [Slice.set_val_eq, List.getElem_set]
      interval_cases j <;> simp
  exact wp_spec_to_exists hspec

private theorem catalog_put_u64_prefix (cur : Slice Std.U8) (o : Std.Usize) (v : Std.U64)
    (S T : Bytes) (hT : T.length = cur.length) (ho : o.val ≤ cur.length)
    (h : (toBytes cur).take o.val ++ (NamedScan.put 8 v.val ++ S) = T) :
    ∃ o' cur', catalog_put_u64 cur o v = ok (o', cur') ∧ o'.val = o.val + 8 ∧
      cur'.length = cur.length ∧ (toBytes cur').take o'.val ++ S = T := by
  have hfit := fits_of_prefix cur o.val _ S T hT ho h
  rw [put_eight_length] at hfit
  obtain ⟨b, hb, hbl, hv⟩ := put_word_at_ok cur o v hfit
  obtain ⟨o', ho', hov⟩ := wp_spec_to_exists
    (Usize.add_spec (x := o) (y := 8#usize) (by have := slice_len_le_max cur; scalar_tac))
  have hw : (core.num.U64.to_le_bytes v).val.length = 8 := by simp
  refine ⟨o', b, by simp [catalog_put_u64, hb, ho'], by scalar_tac, hbl, ?_⟩
  rw [show o'.val = o.val + 8 by scalar_tac, ← h, ← List.append_assoc, toBytes_take, toBytes_take,
    hv, take_setSlice _ _ _ 8 hw hfit, List.map_append, le64_to_le_bytes, ← put_eight_eq_le64]

/-- **`NamedScan.put`** (8-byte little-endian word): `catalog_put_u64` writes `NamedScan.put 8 v`
at `at` (preserving bytes before `at` and after `at + 8`) and returns `at + 8`. -/
theorem catalog_put_u64_final (out : Slice Std.U8) («at» : Std.Usize) (value : Std.U64)
    (hfit : «at».val + 8 ≤ out.length) :
    ∃ next out', catalog_put_u64 out «at» value = ok (next, out') ∧
      next.val = «at».val + 8 ∧ out'.length = out.length ∧
      (toBytes out').take «at».val = (toBytes out).take «at».val ∧
      ((toBytes out').drop «at».val).take 8 = NamedScan.put 8 value.val ∧
      (toBytes out').drop next.val = (toBytes out).drop next.val := by
  obtain ⟨b, hb, hbl, hv⟩ := put_word_at_ok out «at» value hfit
  obtain ⟨o', ho', hov⟩ := wp_spec_to_exists
    (Usize.add_spec (x := «at») (y := 8#usize) (by have := slice_len_le_max out; scalar_tac))
  have hov' : o'.val = «at».val + 8 := by scalar_tac
  have hw : (core.num.U64.to_le_bytes value).val.length = 8 := by simp
  have hle : «at».val ≤ out.val.length := by simp only [Slice.length] at hfit; omega
  have hmin : min (core.num.U64.to_le_bytes value).val.length (out.val.length - «at».val) = 8 := by
    rw [hw]; simp only [Slice.length] at hfit; omega
  have hb_eq : toBytes b =
      (toBytes out).take «at».val ++ NamedScan.put 8 value.val ++ (toBytes out).drop («at».val + 8) := by
    simp only [toBytes, hv, List.setSlice!, hmin, List.map_append, List.map_take, List.map_drop,
      le64_to_le_bytes, ← put_eight_eq_le64, List.append_assoc,
      List.take_of_length_le (le_of_eq (put_eight_length _))]
  have htlen : ((toBytes out).take «at».val).length = «at».val := by
    rw [List.length_take, toBytes_length]; omega
  refine ⟨o', b, by simp [catalog_put_u64, hb, ho'], hov', hbl, ?_, ?_, ?_⟩
  · rw [hb_eq, List.append_assoc, List.take_append, htlen, Nat.sub_self, List.take_zero,
      List.append_nil, List.take_of_length_le (le_of_eq htlen)]
  · rw [hb_eq, List.append_assoc, List.drop_append, htlen, Nat.sub_self, List.drop_of_length_le (le_of_eq htlen),
      List.nil_append, List.drop_zero, List.take_append, put_eight_length, Nat.sub_self,
      List.take_zero, List.append_nil, List.take_of_length_le (le_of_eq (put_eight_length _))]
  · rw [hov', hb_eq, List.drop_append, List.length_append, htlen, put_eight_length,
      Nat.sub_self, List.drop_zero, List.drop_of_length_le (by simp [htlen, put_eight_length]),
      List.nil_append]

private theorem catalog_put_usizes_prefix (cur : Slice Std.U8) (o : Std.Usize)
    (values : Slice Std.Usize) (S T : Bytes)
    (hT : T.length = cur.length) (ho : o.val ≤ cur.length)
    (h : (toBytes cur).take o.val ++ (NamedScan.words (values.val.map (·.val)) ++ S) = T) :
    catalog_put_usizes cur o values ⦃ r =>
      r.1.val = o.val + 8 * values.length ∧ r.2.length = cur.length ∧
      (toBytes r.2).take r.1.val ++ S = T ⦄ := by
  unfold catalog_put_usizes catalog_put_usizes_loop
  apply loop.spec_decr_nat
    (fun st : Slice Std.U8 × Std.Usize × Std.Usize => values.length - st.2.2.val)
    (fun st => st.2.2.val ≤ values.length ∧ st.1.length = cur.length ∧
      st.2.1.val = o.val + 8 * st.2.2.val ∧ st.2.1.val ≤ cur.length ∧
      (toBytes st.1).take st.2.1.val ++
        (NamedScan.words ((values.val.map (·.val)).drop st.2.2.val) ++ S) = T)
  · rintro ⟨c, a, i⟩ ⟨hi, hc, ha_eq, ha_le, he⟩
    dsimp only at *
    unfold catalog_put_usizes_loop.body
    by_cases hlt : i.val < values.length
    · simp only [show i < values.len by scalar_tac, ↓reduceIte]
      rw [slice_index_ok values i hlt, bind_ok]
      simp only [lift, bind_ok]
      have hdrop : (values.val.map (·.val)).drop i.val =
          (values.val[i.val]'hlt).val :: (values.val.map (·.val)).drop (i.val + 1) := by
        rw [List.drop_eq_getElem_cons (by simp [hlt]), List.getElem_map]
      rw [hdrop, NamedScan.words, List.flatMap_cons, List.append_assoc] at he
      have hcval : (UScalar.cast .U64 (values.val[i.val]'hlt)).val = (values.val[i.val]'hlt).val :=
        cast_u64_val _
      rw [← hcval] at he
      obtain ⟨a1, c1, hput, ha1, hc1, he1⟩ :=
        catalog_put_u64_prefix c a _ _ T (by rw [hT, hc]) (by rw [hc]; exact ha_le) he
      have hfit := fits_of_prefix c a.val _ _ T (by rw [hT, hc]) (by rw [hc]; exact ha_le) he
      rw [put_eight_length] at hfit
      rw [hput, bind_ok]
      apply WP.spec_bind (add_one_val_spec i (by scalar_tac))
      intro i1 hi1
      apply (WP.spec_ok _).2
      dsimp only
      refine ⟨⟨by omega, by rw [hc1, hc], by omega, by omega, ?_⟩, by omega⟩
      rw [hi1]; exact he1
    · have hge : values.length ≤ i.val := by omega
      have hie : i.val = values.length := by omega
      simp only [show ¬ i < values.len by scalar_tac, ↓reduceIte, WP.spec_ok]
      rw [List.drop_of_length_le (by simp [hge])] at he
      exact ⟨by omega, hc, by simpa [NamedScan.words] using he⟩
  · exact ⟨by simp, rfl, by simp, ho, by simpa using h⟩

/-- **`NamedScan.words`**: `catalog_put_usizes` writes `NamedScan.words` of `values` at `at`
into `out` and returns `at + 8 * values.length`. -/
theorem catalog_put_usizes_final (out : Slice Std.U8) («at» : Std.Usize)
    (values : Slice Std.Usize)
    (hfit : «at».val + 8 * values.length ≤ out.length) :
    ∃ next out', catalog_put_usizes out «at» values = ok (next, out') ∧
      next.val = «at».val + 8 * values.length ∧ out'.length = out.length ∧
      (toBytes out').take next.val =
        (toBytes out).take «at».val ++ NamedScan.words (values.val.map (·.val)) := by
  let S := (toBytes out).drop («at».val + 8 * values.length)
  let T := (toBytes out).take «at».val ++ (NamedScan.words (values.val.map (·.val)) ++ S)
  have hT : T.length = out.length := by
    simp only [T, S, List.length_append, List.length_take, List.length_drop, words_length,
      List.length_map, toBytes_length]
    simp only [Slice.length] at hfit ⊢
    omega
  obtain ⟨⟨next, out'⟩, hrun, hnext, hout, heq⟩ := wp_spec_to_exists
    (catalog_put_usizes_prefix out «at» values S T hT (by omega) rfl)
  refine ⟨next, out', hrun, hnext, hout, ?_⟩
  have hlen : ((toBytes out').take next.val).length =
      ((toBytes out).take «at».val ++ NamedScan.words (values.val.map (·.val))).length := by
    simp only [List.length_take, List.length_append, words_length, List.length_map, toBytes_length,
      hout, hnext]
    simp only [Slice.length] at hfit ⊢
    omega
  dsimp only [T] at heq
  rw [← List.append_assoc] at heq
  exact (List.append_inj heq hlen).1

private theorem catalog_put_header_prefix (cur : Slice Std.U8) (o : Std.Usize)
    (r : NamedScan.Record) (name_len : Std.Usize) (typ : Std.U64)
    (width global_len extra_len payload_offset : Std.Usize)
    (hnl : name_len.val = r.fields.name.length) (htyp : typ.val = r.fields.typ)
    (hw : width.val = r.fields.width) (hg : global_len.val = r.fields.global.length)
    (he : extra_len.val = r.fields.extra.length) (hoff : payload_offset.val = r.payloadOffset)
    (S T : Bytes) (hT : T.length = cur.length) (ho : o.val ≤ cur.length)
    (h : (toBytes cur).take o.val ++ (NamedScan.words (NamedScan.headerWords r) ++ S) = T) :
    ∃ o' cur', catalog_put_header cur o name_len typ width global_len extra_len payload_offset =
        ok (o', cur') ∧
      o'.val = o.val + 48 ∧ cur'.length = cur.length ∧ (toBytes cur').take o'.val ++ S = T := by
  have hhw : NamedScan.words (NamedScan.headerWords r) =
      NamedScan.put 8 (UScalar.cast .U64 name_len).val ++
      (NamedScan.put 8 typ.val ++
      (NamedScan.put 8 (UScalar.cast .U64 width).val ++
      (NamedScan.put 8 (UScalar.cast .U64 global_len).val ++
      (NamedScan.put 8 (UScalar.cast .U64 extra_len).val ++
      NamedScan.put 8 (UScalar.cast .U64 payload_offset).val)))) := by
    simp only [NamedScan.words, NamedScan.headerWords, List.flatMap_cons, List.flatMap_nil,
      List.append_nil, cast_u64_val, hnl, htyp, hw, hg, he, hoff]
  rw [hhw] at h
  simp only [List.append_assoc] at h
  obtain ⟨o1, c1, h1, ho1, hc1, he1⟩ := catalog_put_u64_prefix cur o _ _ T hT ho h
  have hf1 : o1.val ≤ c1.length := by
    have := fits_of_prefix cur o.val _ _ T hT ho h; rw [put_eight_length] at this; omega
  obtain ⟨o2, c2, h2, ho2, hc2, he2⟩ :=
    catalog_put_u64_prefix c1 o1 _ _ T (by rw [hT, hc1]) hf1 he1
  have hf2 : o2.val ≤ c2.length := by
    have := fits_of_prefix c1 o1.val _ _ T (by rw [hT, hc1]) hf1 he1; rw [put_eight_length] at this; omega
  obtain ⟨o3, c3, h3, ho3, hc3, he3⟩ :=
    catalog_put_u64_prefix c2 o2 _ _ T (by rw [hT, hc2, hc1]) hf2 he2
  have hf3 : o3.val ≤ c3.length := by
    have := fits_of_prefix c2 o2.val _ _ T (by rw [hT, hc2, hc1]) hf2 he2; rw [put_eight_length] at this; omega
  obtain ⟨o4, c4, h4, ho4, hc4, he4⟩ :=
    catalog_put_u64_prefix c3 o3 _ _ T (by rw [hT, hc3, hc2, hc1]) hf3 he3
  have hf4 : o4.val ≤ c4.length := by
    have := fits_of_prefix c3 o3.val _ _ T (by rw [hT, hc3, hc2, hc1]) hf3 he3; rw [put_eight_length] at this; omega
  obtain ⟨o5, c5, h5, ho5, hc5, he5⟩ :=
    catalog_put_u64_prefix c4 o4 _ _ T (by rw [hT, hc4, hc3, hc2, hc1]) hf4 he4
  have hf5 : o5.val ≤ c5.length := by
    have := fits_of_prefix c4 o4.val _ _ T (by rw [hT, hc4, hc3, hc2, hc1]) hf4 he4; rw [put_eight_length] at this; omega
  obtain ⟨o6, c6, h6, ho6, hc6, he6⟩ :=
    catalog_put_u64_prefix c5 o5 _ _ T (by rw [hT, hc5, hc4, hc3, hc2, hc1]) hf5 he5
  refine ⟨o6, c6, ?_, by omega, by rw [hc6, hc5, hc4, hc3, hc2, hc1], he6⟩
  unfold catalog_put_header
  simp only [lift, bind_ok, uncurry_apply_pair, h1, h2, h3, h4, h5, h6]

/-- **`NamedScan.headerWords`**: `catalog_put_header` writes the six little-endian header words
`NamedScan.words (NamedScan.headerWords r)` at `at` and returns `at + 48`. -/
theorem catalog_put_header_final (out : Slice Std.U8) («at» : Std.Usize)
    (r : NamedScan.Record) (name_len : Std.Usize) (typ : Std.U64)
    (width global_len extra_len payload_offset : Std.Usize)
    (hnl : name_len.val = r.fields.name.length) (htyp : typ.val = r.fields.typ)
    (hw : width.val = r.fields.width) (hg : global_len.val = r.fields.global.length)
    (he : extra_len.val = r.fields.extra.length) (hoff : payload_offset.val = r.payloadOffset)
    (hfit : «at».val + 48 ≤ out.length) :
    ∃ next out', catalog_put_header out «at» name_len typ width global_len extra_len payload_offset =
        ok (next, out') ∧
      next.val = «at».val + 48 ∧ out'.length = out.length ∧
      (toBytes out').take next.val =
        (toBytes out).take «at».val ++ NamedScan.words (NamedScan.headerWords r) := by
  let S := (toBytes out).drop («at».val + 48)
  let T := (toBytes out).take «at».val ++ (NamedScan.words (NamedScan.headerWords r) ++ S)
  have hwl : (NamedScan.words (NamedScan.headerWords r)).length = 48 := by
    rw [words_length]; rfl
  have hT : T.length = out.length := by
    simp only [T, S, List.length_append, List.length_take, List.length_drop, hwl, toBytes_length]
    omega
  obtain ⟨next, out', hrun, hnext, hout, heq⟩ := catalog_put_header_prefix out «at» r name_len typ
    width global_len extra_len payload_offset hnl htyp hw hg he hoff S T hT (by omega) rfl
  refine ⟨next, out', hrun, hnext, hout, ?_⟩
  have hlen : ((toBytes out').take next.val).length =
      ((toBytes out).take «at».val ++ NamedScan.words (NamedScan.headerWords r)).length := by
    simp only [List.length_take, List.length_append, hwl, toBytes_length, hout, hnext]; omega
  dsimp only [T] at heq
  rw [← List.append_assoc] at heq
  exact (List.append_inj heq hlen).1

private theorem catalog_put_entry_prefix (cur : Slice Std.U8) (o : Std.Usize)
    (r : NamedScan.Record) («name» : Slice Std.U8) (typ : Std.U64) (width : Std.Usize)
    (global extra : Slice Std.Usize) (payload_offset : Std.Usize)
    (hname : toBytes «name» = r.fields.name) (htyp : typ.val = r.fields.typ)
    (hw : width.val = r.fields.width) (hg : global.val.map (·.val) = r.fields.global)
    (he : extra.val.map (·.val) = r.fields.extra) (hoff : payload_offset.val = r.payloadOffset)
    (S T : Bytes) (hT : T.length = cur.length) (ho : o.val ≤ cur.length)
    (h : (toBytes cur).take o.val ++ (NamedScan.wire r ++ S) = T) :
    ∃ o' cur', catalog_put_entry cur o «name» typ width global extra payload_offset =
        ok (o', cur') ∧
      o'.val = o.val + (NamedScan.wire r).length ∧ cur'.length = cur.length ∧
      (toBytes cur').take o'.val ++ S = T := by
  have hnl : («name».len).val = r.fields.name.length := by
    rw [Slice.len_val, ← hname, toBytes_length]
  have hgl : (global.len).val = r.fields.global.length := by
    rw [Slice.len_val, ← hg, List.length_map]
  have hel : (extra.len).val = r.fields.extra.length := by
    rw [Slice.len_val, ← he, List.length_map]
  have hwire : NamedScan.wire r ++ S =
      NamedScan.words (NamedScan.headerWords r) ++
      (toBytes «name» ++
      (NamedScan.words (global.val.map (·.val)) ++
      (NamedScan.words (extra.val.map (·.val)) ++ S))) := by
    simp only [NamedScan.wire, hname, hg, he, List.append_assoc]
  rw [hwire] at h
  obtain ⟨o1, c1, h1, ho1, hc1, he1⟩ := catalog_put_header_prefix cur o r «name».len typ width
    global.len extra.len payload_offset hnl htyp hw hgl hel hoff _ T hT ho h
  have hf1 : o1.val ≤ c1.length := by
    have := fits_of_prefix cur o.val _ _ T hT ho h
    rw [words_length] at this; change o.val + 8 * 6 ≤ cur.length at this; omega
  obtain ⟨o2, c2, h2, ho2, hc2, he2⟩ :=
    put_bytes_prefix c1 o1 «name» _ T (by rw [hT, hc1]) hf1 he1
  have hf2 : o2.val ≤ c2.length := by
    have := fits_of_prefix c1 o1.val _ _ T (by rw [hT, hc1]) hf1 he1
    rw [toBytes_length] at this; omega
  obtain ⟨⟨o3, c3⟩, h3, ho3, hc3, he3⟩ := wp_spec_to_exists
    (catalog_put_usizes_prefix c2 o2 global _ T (by rw [hT, hc2, hc1]) hf2 he2)
  dsimp only at ho3 hc3 he3
  have hf3 : o3.val ≤ c3.length := by
    have := fits_of_prefix c2 o2.val _ _ T (by rw [hT, hc2, hc1]) hf2 he2
    rw [words_length, List.length_map] at this; change o2.val + 8 * global.length ≤ c2.length at this; omega
  obtain ⟨⟨o4, c4⟩, h4, ho4, hc4, he4⟩ := wp_spec_to_exists
    (catalog_put_usizes_prefix c3 o3 extra S T (by rw [hT, hc3, hc2, hc1]) hf3 he3)
  dsimp only at ho4 hc4 he4
  have hwlen : (NamedScan.wire r).length = 48 + «name».length + 8 * global.length + 8 * extra.length := by
    rw [wire_length_eq]
    simp only [PencilSpec.Algorithm.Io.IoControls.catalogEntryBytes, ← hname, toBytes_length,
      ← hg, ← he, List.length_map]
    simp only [Slice.length]
    omega
  refine ⟨o4, c4, ?_, by omega, by rw [hc4, hc3, hc2, hc1], he4⟩
  unfold catalog_put_entry
  simp only [bind_ok, uncurry_apply_pair, h1, h2, h3, h4]

/-- **`NamedScan.wire`**: `catalog_put_entry` writes `NamedScan.wire r` at `at` into `out` and
returns `at + (NamedScan.wire r).length`. -/
theorem catalog_put_entry_final (out : Slice Std.U8) («at» : Std.Usize)
    (r : NamedScan.Record) («name» : Slice Std.U8) (typ : Std.U64) (width : Std.Usize)
    (global extra : Slice Std.Usize) (payload_offset : Std.Usize)
    (hname : toBytes «name» = r.fields.name) (htyp : typ.val = r.fields.typ)
    (hw : width.val = r.fields.width) (hg : global.val.map (·.val) = r.fields.global)
    (he : extra.val.map (·.val) = r.fields.extra) (hoff : payload_offset.val = r.payloadOffset)
    (hfit : «at».val + (NamedScan.wire r).length ≤ out.length) :
    ∃ next out', catalog_put_entry out «at» «name» typ width global extra payload_offset =
        ok (next, out') ∧
      next.val = «at».val + (NamedScan.wire r).length ∧ out'.length = out.length ∧
      (toBytes out').take next.val = (toBytes out).take «at».val ++ NamedScan.wire r := by
  let S := (toBytes out).drop («at».val + (NamedScan.wire r).length)
  let T := (toBytes out).take «at».val ++ (NamedScan.wire r ++ S)
  have hT : T.length = out.length := by
    simp only [T, S, List.length_append, List.length_take, List.length_drop, toBytes_length]; omega
  obtain ⟨next, out', hrun, hnext, hout, heq⟩ := catalog_put_entry_prefix out «at» r «name» typ
    width global extra payload_offset hname htyp hw hg he hoff S T hT (by omega) rfl
  refine ⟨next, out', hrun, hnext, hout, ?_⟩
  have hlen : ((toBytes out').take next.val).length =
      ((toBytes out).take «at».val ++ NamedScan.wire r).length := by
    simp only [List.length_take, List.length_append, toBytes_length, hout, hnext]; omega
  dsimp only [T] at heq
  rw [← List.append_assoc] at heq
  exact (List.append_inj heq hlen).1

/-! ## Encoding a full catalog (`NamedScan.encodeCatalog`) -/

/-- Callback glue for `CatalogSlice`: `CatalogRecords` returns the fields of `rs[i]`. -/
def CatalogRecordsView {R : Type} (inst : CatalogRecords R) (recs : R)
    (rs : List NamedScan.Record) : Prop :=
  ∀ (i : Std.Usize) (hi : i.val < rs.length),
    (∃ s, inst.«name» recs i = ok s ∧ toBytes s = (rs[i.val]'hi).fields.name) ∧
    (∃ t, inst.typ recs i = ok t ∧ t.val = (rs[i.val]'hi).fields.typ) ∧
    (∃ w, inst.width recs i = ok w ∧ w.val = (rs[i.val]'hi).fields.width) ∧
    (∃ g, inst.global recs i = ok g ∧ g.val.map (·.val) = (rs[i.val]'hi).fields.global) ∧
    (∃ e, inst.extra recs i = ok e ∧ e.val.map (·.val) = (rs[i.val]'hi).fields.extra) ∧
    (∃ o, inst.payload_offset recs i = ok o ∧ o.val = (rs[i.val]'hi).payloadOffset)

private theorem encodable_of_view {R : Type} {inst : CatalogRecords R} {recs : R}
    {rs : List NamedScan.Record} (hview : CatalogRecordsView inst recs rs)
    (hcount : rs.length ≤ Usize.max) :
    ∀ r ∈ rs, NamedScan.Encodable r := by
  intro r hr
  obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem hr
  have hk_lt : k < 2 ^ UScalarTy.Usize.numBits := by
    have hmax : Usize.max < 2 ^ UScalarTy.Usize.numBits := by
      rcases System.Platform.numBits_eq with h | h <;>
        simp [Usize.max, Usize.numBits, UScalarTy.numBits, h]
    omega
  let idx : Std.Usize := UScalar.ofNatCore k hk_lt
  have hidx : idx.val = k := UScalar.ofNatCore_val_eq hk_lt
  have hki : idx.val < rs.length := by rw [hidx]; exact hk
  obtain ⟨⟨s, _, hs⟩, ⟨t, _, ht⟩, ⟨w, _, hw⟩, ⟨g, _, hg⟩, ⟨e, _, he⟩, ⟨o, _, ho⟩⟩ := hview idx hki
  have hrec_eq : rs[idx.val]'hki = rs[k]'hk := by congr 1
  rw [hrec_eq] at hs ht hw hg he ho
  have hU : Usize.max ≤ NamedScan.wordMax := usize_max_le
  have hu : ∀ u : Std.Usize, u.val ≤ NamedScan.wordMax := fun u => (usize_val_le_max u).trans hU
  have h64 : ∀ u : Std.U64, u.val ≤ NamedScan.wordMax := fun u => u64_val_le u
  have hsl : (rs[k]'hk).fields.name.length ≤ NamedScan.wordMax := by
    rw [← hs, toBytes_length]; exact (slice_len_le_max s).trans hU
  have hgl : (rs[k]'hk).fields.global.length ≤ NamedScan.wordMax := by
    rw [← hg, List.length_map]; exact (slice_len_le_max g).trans hU
  have hel : (rs[k]'hk).fields.extra.length ≤ NamedScan.wordMax := by
    rw [← he, List.length_map]; exact (slice_len_le_max e).trans hU
  intro x hx
  simp only [NamedScan.headerWords, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hx
  rcases hx with ((rfl | rfl | rfl | rfl | rfl | rfl) | hx) | hx
  · exact hsl
  · rw [← ht]; exact h64 t
  · rw [← hw]; exact hu w
  · exact hgl
  · exact hel
  · rw [← ho]; exact hu o
  · rw [← hg, List.mem_map] at hx; obtain ⟨u, _, rfl⟩ := hx; exact hu u
  · rw [← he, List.mem_map] at hx; obtain ⟨u, _, rfl⟩ := hx; exact hu u

private theorem named_catalog_len_spec {R : Type} (inst : CatalogRecords R) (recs : R)
    (rs : List NamedScan.Record) (count : Std.Usize) (hcount : count.val = rs.length)
    (hview : CatalogRecordsView inst recs rs)
    (hranks : ∀ r ∈ rs, r.fields.global.length + r.fields.extra.length ≤ Usize.max) :
    named_catalog_len inst recs count ⦃ r =>
      resultVal (·.val) r =
        if (rs.flatMap NamedScan.wire).length ≤ Usize.max
        then .Ok (rs.flatMap NamedScan.wire).length
        else .Err .CatalogBytesLimit ⦄ := by
  unfold named_catalog_len named_catalog_len_loop
  apply loop.spec_decr_nat (fun st : Std.U64 × Std.Usize => count.val - st.2.val)
    (fun st => st.2.val ≤ count.val ∧
      st.1.val = ((rs.take st.2.val).flatMap NamedScan.wire).length)
  · rintro ⟨tot, i⟩ ⟨hi, htot⟩
    dsimp only at *
    unfold named_catalog_len_loop.body
    by_cases hlt : i.val < count.val
    · have hri : i.val < rs.length := by omega
      obtain ⟨⟨s, hs, hsb⟩, -, -, ⟨g, hg, hgb⟩, ⟨e, he, heb⟩, -⟩ := hview i hri
      have hrl : (rs[i.val]'hri).fields.global.length + (rs[i.val]'hri).fields.extra.length ≤ Usize.max :=
        hranks _ (List.getElem_mem hri)
      have hsl : s.len.val = (rs[i.val]'hri).fields.name.length := by
        rw [Slice.len_val, ← hsb, toBytes_length]
      have hgl : g.len.val = (rs[i.val]'hri).fields.global.length := by
        rw [Slice.len_val, ← hgb, List.length_map]
      have hel : e.len.val = (rs[i.val]'hri).fields.extra.length := by
        rw [Slice.len_val, ← heb, List.length_map]
      obtain ⟨r0, hr0, hv0⟩ := named_catalog_add_entry_len_spec tot s.len g.len e.len
      have hstep : ((rs.take (i.val + 1)).flatMap NamedScan.wire).length =
          tot.val + PencilSpec.Algorithm.Io.IoControls.catalogEntryBytes s.len.val g.len.val e.len.val := by
        rw [List.take_succ_eq_append_getElem hri, List.flatMap_append, List.flatMap_singleton,
          List.length_append, htot, wire_length_eq, hsl, hgl, hel]
      have hprefix_le : ((rs.take (i.val + 1)).flatMap NamedScan.wire).length ≤
          (rs.flatMap NamedScan.wire).length := by
        have : rs = rs.take (i.val + 1) ++ rs.drop (i.val + 1) := (List.take_append_drop _ _).symm
        conv_rhs => rw [this, List.flatMap_append, List.length_append]
        omega
      simp only [show i < count by scalar_tac, ↓reduceIte, hs, hg, he, hr0, bind_ok]
      cases r0 with
      | Ok next =>
        simp only [resultVal, hgl, hel, hrl, true_and] at hv0
        split_ifs at hv0 with hle
        simp only [core.result.Result.Ok.injEq] at hv0
        apply WP.spec_bind (add_one_val_spec i (by scalar_tac))
        intro i1 hi1
        apply (WP.spec_ok _).2
        dsimp only
        refine ⟨⟨by omega, by rw [hi1, hstep, hv0, hgl, hel]⟩, by omega⟩
      | Err err =>
        simp only [resultVal, hgl, hel, hrl, true_and] at hv0
        split_ifs at hv0 with hgt
        simp only [core.result.Result.Err.injEq] at hv0
        have hU : Usize.max ≤ U64.max := by rw [U64.max_eq]; exact usize_max_le
        rw [← hgl, ← hel] at hgt
        have hover : Usize.max < (rs.flatMap NamedScan.wire).length := by omega
        simp only [WP.spec_ok, resultVal, hv0, not_le.mpr hover, ↓reduceIte]
    · have hie : i.val = rs.length := by omega
      simp only [show ¬ i < count by scalar_tac, ↓reduceIte]
      obtain ⟨r, hr, hv⟩ := checked_catalog_len_usize_spec tot
      simp only [hr, bind_ok, WP.spec_ok, hv, htot, hie, List.take_length]
  · exact ⟨by simp, by simp⟩

private theorem write_named_catalog_spec {R : Type} (inst : CatalogRecords R) (recs : R)
    (rs : List NamedScan.Record) (out : Slice Std.U8) (count : Std.Usize)
    (hcount : count.val = rs.length) (hview : CatalogRecordsView inst recs rs)
    (hlen : out.length = (rs.flatMap NamedScan.wire).length) :
    write_named_catalog inst out recs count ⦃ r =>
      r.1.val = out.length ∧ r.2.length = out.length ∧
      toBytes r.2 = rs.flatMap NamedScan.wire ⦄ := by
  let T := rs.flatMap NamedScan.wire
  have hT : T.length = out.length := hlen.symm
  unfold write_named_catalog write_named_catalog_loop
  apply loop.spec_decr_nat
    (fun st : Slice Std.U8 × Std.Usize × Std.Usize => count.val - st.2.2.val)
    (fun st => st.2.2.val ≤ count.val ∧ st.1.length = out.length ∧
      st.2.1.val ≤ out.length ∧
      (toBytes st.1).take st.2.1.val ++ (rs.drop st.2.2.val).flatMap NamedScan.wire = T)
  · rintro ⟨c, a, i⟩ ⟨hi, hc, ha, he⟩
    dsimp only at *
    unfold write_named_catalog_loop.body
    by_cases hlt : i.val < count.val
    · have hri : i.val < rs.length := by omega
      obtain ⟨⟨s, hs, hsb⟩, ⟨t, ht, htb⟩, ⟨w, hw, hwb⟩, ⟨g, hg, hgb⟩, ⟨e, he', heb⟩, ⟨o, ho, hob⟩⟩ :=
        hview i hri
      rw [List.drop_eq_getElem_cons hri, List.flatMap_cons] at he
      obtain ⟨a1, c1, hput, ha1, hc1, he1⟩ := catalog_put_entry_prefix c a (rs[i.val]'hri) s t w g e o
        hsb htb hwb hgb heb hob _ T (by rw [hT, hc]) (by rw [hc]; exact ha) he
      have hfit := fits_of_prefix c a.val _ _ T (by rw [hT, hc]) (by rw [hc]; exact ha) he
      simp only [show i < count by scalar_tac, ↓reduceIte, hs, ht, hw, hg, he', ho, hput, bind_ok]
      apply WP.spec_bind (add_one_val_spec i (by scalar_tac))
      intro i1 hi1
      apply (WP.spec_ok _).2
      dsimp only
      refine ⟨⟨by omega, by rw [hc1, hc], by omega, ?_⟩, by omega⟩
      rw [hi1]; exact he1
    · have hge : rs.length ≤ i.val := by omega
      simp only [show ¬ i < count by scalar_tac, ↓reduceIte, WP.spec_ok]
      rw [List.drop_of_length_le hge, List.flatMap_nil, List.append_nil] at he
      have hlen_eq := congrArg List.length he
      simp only [List.length_take, toBytes_length, hc, hT] at hlen_eq
      have ha_eq : a.val = out.length := by omega
      refine ⟨ha_eq, hc, ?_⟩
      rw [ha_eq, List.take_of_length_le (by rw [toBytes_length, hc])] at he
      exact he
  · exact ⟨by simp, rfl, by simp, by simp [T]⟩

/-- **`NamedScan.encodeCatalog`**: staged refinement of `named_mpi::encode_catalog` for both
`usize` widths. `named_catalog_len` returns `Ok size` iff the encoded catalog fits `usize` (on
64-bit, exactly `NamedScan.encodeCatalog rs = .ok _`); `Err` returns `STATUS_CATALOG_BYTES`
before any buffer is allocated (and equals `NamedScan.encodeCatalog rs = .error .catalogBytes`
whenever the catalog exceeds `wordMax` or `Usize.max = wordMax`). Inside `Ok size`, a failed
`try_reserve_exact` (`allocated = false`) returns `STATUS_CATALOG_ENCODING`, and on
`allocated = true`, `write_named_catalog` fills the zeroed `size`-byte buffer with the exact
bytes of `NamedScan.encodeCatalog rs`. -/
theorem encodeCatalog_final {R : Type} (inst : CatalogRecords R) (recs : R)
    (rs : List NamedScan.Record) (count : Std.Usize) (allocated : Bool)
    (hcount : count.val = rs.length) (hview : CatalogRecordsView inst recs rs)
    (hranks : ∀ r ∈ rs, r.fields.global.length + r.fields.extra.length ≤ Usize.max) :
    ∃ r, named_catalog_len inst recs count = ok r ∧
      match r with
      | .Err e => e = .CatalogBytesLimit ∧
          Usize.max < (rs.flatMap NamedScan.wire).length ∧
          (NamedScan.wordMax < (rs.flatMap NamedScan.wire).length →
            NamedScan.encodeCatalog rs = .error .catalogBytes)
      | .Ok size => size.val = (rs.flatMap NamedScan.wire).length ∧
          NamedScan.encodeCatalog rs = .ok (rs.flatMap NamedScan.wire) ∧
          (allocated = true → ∀ out : Slice Std.U8, out.length = size.val →
            ∃ written out', write_named_catalog inst out recs count = ok (written, out') ∧
              written.val = size.val ∧ NamedScan.encodeCatalog rs = .ok (toBytes out')) := by
  have henc : ∀ r ∈ rs, NamedScan.Encodable r :=
    encodable_of_view hview (by rw [← hcount]; exact usize_val_le_max count)
  have hU : Usize.max ≤ NamedScan.wordMax := by
    rw [show NamedScan.wordMax = 2 ^ 64 - 1 by rfl]
    exact usize_max_le
  obtain ⟨r, hr, hv⟩ := wp_spec_to_exists (named_catalog_len_spec inst recs rs count hcount hview hranks)
  refine ⟨r, hr, ?_⟩
  cases r with
  | Err e =>
    split_ifs at hv with hle
    · simp [resultVal] at hv
    · simp only [resultVal, core.result.Result.Err.injEq] at hv
      refine ⟨hv, by omega, fun hbig => ?_⟩
      unfold NamedScan.encodeCatalog
      exact ite_eq_right (fun c => by omega)
  | Ok size =>
    split_ifs at hv with hle
    · simp only [resultVal, core.result.Result.Ok.injEq] at hv
      have heq : NamedScan.encodeCatalog rs = .ok (rs.flatMap NamedScan.wire) := by
        unfold NamedScan.encodeCatalog
        exact ite_eq_left ⟨henc, hle.trans hU⟩
      refine ⟨hv, heq, fun _ out hout => ?_⟩
      obtain ⟨⟨written, out'⟩, hrun, hw, _, hbytes⟩ := wp_spec_to_exists
        (write_named_catalog_spec inst recs rs out count hcount hview (by omega))
      exact ⟨written, out', hrun, hw.trans hout, by rw [hbytes, heq]⟩
    · simp [resultVal] at hv

/-! ## Decoding a catalog (`NamedScan.{get, readWords, readEntry, nextOffset, decodeFrom, decodeCatalog}`) -/

private theorem get_eight_eq (bs : Bytes) :
    NamedScan.get 8 bs =
      if 8 ≤ bs.length then
        some (leValue ((bs.take 8).map UInt8.toNat), bs.drop 8)
      else none := by
  rcases bs with _|⟨b0,_|⟨b1,_|⟨b2,_|⟨b3,_|⟨b4,_|⟨b5,_|⟨b6,_|⟨b7,rest⟩⟩⟩⟩⟩⟩⟩⟩
  all_goals simp [NamedScan.get, leValue]

private theorem get_eight_drop (bytes : Slice Std.U8) (o : ℕ) (h : o + 8 ≤ bytes.length) :
    NamedScan.get 8 ((toBytes bytes).drop o) =
      some (wordAt bytes.val o, (toBytes bytes).drop (o + 8)) := by
  have hl : 8 ≤ ((toBytes bytes).drop o).length := by
    rw [List.length_drop, toBytes_length]; omega
  rw [get_eight_eq, ite_eq_left hl, List.drop_drop]
  congr 1
  simp only [Prod.mk.injEq, and_true]
  have htake : (((toBytes bytes).drop o).take 8).map UInt8.toNat =
      (List.range 8).map (fun i => (bytes.val[o + i]!).val) := by
    apply List.ext_getElem
    · simp [toBytes_length]; simp only [Slice.length] at h; omega
    · intro j h1 h2
      have hj : j < 8 := by simpa using h2
      have hidx : o + j < bytes.val.length := by simp only [Slice.length] at h; omega
      simp only [List.getElem_map, List.getElem_take, List.getElem_drop, toBytes,
        List.getElem_range, List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hidx,
        Option.getD_some, UInt8.toNat_ofNat']
      have hb : (bytes.val[o + j]'hidx).val < 256 := by scalar_tac
      exact Nat.mod_eq_of_lt hb
  rw [htake]; rfl

/-- **`NamedScan.get`** (8-byte little-endian word): `catalog_get_u64` reads the word at `at`
and advances by 8 iff `at + 8 ≤ bytes.length`, matching `NamedScan.get 8`. -/
theorem catalog_get_u64_final (bytes : Slice Std.U8) («at» : Std.Usize) :
    ∃ r, catalog_get_u64 bytes «at» = ok r ∧
      match r with
      | none => NamedScan.get 8 ((toBytes bytes).drop «at».val) = none
      | some (w, next) => next.val = «at».val + 8 ∧ next.val ≤ bytes.length ∧
          NamedScan.get 8 ((toBytes bytes).drop «at».val) =
            some (w.val, (toBytes bytes).drop next.val) := by
  apply wp_spec_to_exists
  unfold catalog_get_u64
  simp only [lift, bind_ok]
  by_cases hlen : bytes.length < 8
  · step*
    rw [get_eight_eq, ite_eq_right (by rw [List.length_drop, toBytes_length]; omega)]
  · by_cases hfit : «at».val + 8 ≤ bytes.length
    · step*
      have hnv : i17.val = «at».val + 8 := by scalar_tac
      have hword : (core.num.U64.from_le_bytes
            (Array.make 8#usize [i4, i6, i8, i10, i12, i14, i16, last])).val =
          wordAt bytes.val «at».val := by
        rw [from_le_bytes_val]
        have hl : «at».val + 8 ≤ bytes.val.length := hfit
        simp only [wordAt, Array.make, last_post, i3_post, i4_post,
          i5_post, i6_post, i7_post, i8_post, i9_post, i10_post, i11_post, i12_post, i13_post,
          i14_post, i15_post, i16_post]
        simp (disch := omega) [List.range_succ]
      refine ⟨hnv, by omega, ?_⟩
      rw [get_eight_drop bytes «at».val hfit, hword, hnv]
    · step*
      rw [get_eight_eq, ite_eq_right (by rw [List.length_drop, toBytes_length]; omega)]

private theorem catalog_get_usize_spec (bytes : Slice Std.U8) («at» : Std.Usize) :
    ∃ r, catalog_get_usize bytes «at» = ok r ∧
      match r with
      | none => match NamedScan.get 8 ((toBytes bytes).drop «at».val) with
          | none => True
          | some (w, _) => Usize.max < w
      | some (w, next) => next.val = «at».val + 8 ∧ next.val ≤ bytes.length ∧
          NamedScan.get 8 ((toBytes bytes).drop «at».val) =
            some (w.val, (toBytes bytes).drop next.val) := by
  obtain ⟨r, hr, hv⟩ := catalog_get_u64_final bytes «at»
  unfold catalog_get_usize
  rw [hr, bind_ok]
  cases r with
  | none => exact ⟨none, rfl, by simp [hv]⟩
  | some p =>
    obtain ⟨w, next⟩ := p
    obtain ⟨hn, hle, hget⟩ := hv
    have hmax := cast_u64_usize_max
    simp only [lift, bind_ok, uncurry_apply_pair]
    by_cases hgt : w > UScalar.cast .U64 core.num.Usize.MAX
    · have hw : Usize.max < w.val := by
        have : (UScalar.cast .U64 core.num.Usize.MAX).val < w.val := hgt
        omega
      refine ⟨none, ?_, by rw [hget]; exact hw⟩
      rw [ite_eq_left hgt]
    · have hw : w.val ≤ Usize.max := by
        have : ¬ (UScalar.cast .U64 core.num.Usize.MAX).val < w.val := hgt
        omega
      refine ⟨some (UScalar.cast .Usize w, next), ?_, hn, hle, ?_⟩
      · rw [ite_eq_right hgt]
      · rw [hget, cast_to_usize_val w hw]

private theorem readWords_eq_iff (n : ℕ) (bytes : Slice Std.U8) (o : ℕ) (ho : o ≤ bytes.length) :
    (NamedScan.readWords n ((toBytes bytes).drop o) = none ↔ bytes.length < o + 8 * n) ∧
    (o + 8 * n ≤ bytes.length →
      NamedScan.readWords n ((toBytes bytes).drop o) =
        some ((List.range n).map (fun k => wordAt bytes.val (o + 8 * k)),
              (toBytes bytes).drop (o + 8 * n))) := by
  induction n generalizing o with
  | zero =>
    constructor
    · constructor
      · intro h; simp [NamedScan.readWords] at h
      · intro h; omega
    · intro _; simp [NamedScan.readWords]
  | succ n ih =>
    constructor
    · constructor
      · intro h
        unfold NamedScan.readWords at h
        simp only [Bind.bind, Pure.pure, Option.bind] at h
        by_cases h8 : o + 8 ≤ bytes.length
        · rw [get_eight_drop bytes o h8] at h
          dsimp only at h
          cases hr : NamedScan.readWords n ((toBytes bytes).drop (o + 8)) with
          | none =>
            have := (ih (o + 8) h8).1.mp hr; omega
          | some p => rw [hr] at h; cases h
        · omega
      · intro h
        unfold NamedScan.readWords
        simp only [Bind.bind, Pure.pure, Option.bind]
        by_cases h8 : o + 8 ≤ bytes.length
        · rw [get_eight_drop bytes o h8]; dsimp only
          rw [(ih (o + 8) h8).1.mpr (by omega)]
        · rw [get_eight_eq, ite_eq_right (by rw [List.length_drop, toBytes_length]; omega)]
    · intro hle
      have h8 : o + 8 ≤ bytes.length := by omega
      unfold NamedScan.readWords
      simp only [Bind.bind, Pure.pure, Option.bind]
      rw [get_eight_drop bytes o h8]; dsimp only
      rw [(ih (o + 8) h8).2 (by omega)]
      simp only [Option.some.injEq, Prod.mk.injEq,
        show o + 8 + 8 * n = o + 8 * (n + 1) by omega, and_true]
      apply List.ext_getElem
      · simp
      · intro k hk1 hk2
        cases k with
        | zero => simp
        | succ k =>
          simp only [List.getElem_cons_succ, List.getElem_map, List.getElem_range]
          congr 1; omega

/-- **`NamedScan.readWords`**: `catalog_read_usizes` reads `dst.length` little-endian `u64` words
at `at` into `dst` and returns `at + 8 * dst.length` iff `NamedScan.readWords` succeeds and every
word fits `usize` (on 64-bit, exact iff with `NamedScan.readWords`). -/
theorem catalog_read_usizes_final (bytes : Slice Std.U8) («at» : Std.Usize)
    (dst : Slice Std.Usize) :
    ∃ r dst', catalog_read_usizes bytes «at» dst = ok (r, dst') ∧
      dst'.length = dst.length ∧
      match r with
      | none => match NamedScan.readWords dst.length ((toBytes bytes).drop «at».val) with
          | none => True
          | some (xs, _) => ∃ x ∈ xs, Usize.max < x
      | some next => next.val = «at».val + 8 * dst.length ∧
          («at».val ≤ bytes.length → next.val ≤ bytes.length) ∧
          NamedScan.readWords dst.length ((toBytes bytes).drop «at».val) =
            some (dst'.val.map (·.val), (toBytes bytes).drop next.val) := by
  have hspec : catalog_read_usizes bytes «at» dst ⦃ res =>
      res.2.length = dst.length ∧
      match res.1 with
      | none => match NamedScan.readWords dst.length ((toBytes bytes).drop «at».val) with
          | none => True
          | some (xs, _) => ∃ x ∈ xs, Usize.max < x
      | some next => next.val = «at».val + 8 * dst.length ∧
          («at».val ≤ bytes.length → next.val ≤ bytes.length) ∧
          NamedScan.readWords dst.length ((toBytes bytes).drop «at».val) =
            some (res.2.val.map (·.val), (toBytes bytes).drop next.val) ⦄ := by
    unfold catalog_read_usizes catalog_read_usizes_loop
    apply loop.spec_decr_nat
      (fun st : Slice Std.Usize × Std.Usize × Std.Usize => dst.length - st.2.2.val)
      (fun st => st.2.2.val ≤ dst.length ∧ st.1.length = dst.length ∧
        st.2.1.val = «at».val + 8 * st.2.2.val ∧
        (st.2.2.val > 0 → st.2.1.val ≤ bytes.length) ∧
        ∀ k, k < st.2.2.val →
          (st.1.val.getD k 0#usize).val = wordAt bytes.val («at».val + 8 * k))
    · rintro ⟨d, pos, i⟩ ⟨hi, hd, hpos, hple, hprev⟩
      dsimp only at *
      unfold catalog_read_usizes_loop.body
      by_cases hlt : i.val < dst.length
      · simp only [show i < d.len by scalar_tac, ↓reduceIte]
        obtain ⟨g, hg, hgv⟩ := catalog_get_u64_final bytes pos
        rw [hg, bind_ok]
        cases g with
        | none =>
          rw [WP.spec_ok]
          refine ⟨hd, ?_⟩
          by_cases hat_le : «at».val ≤ bytes.length
          · have hshort : bytes.length < «at».val + 8 * dst.length := by
              rw [get_eight_eq] at hgv
              split_ifs at hgv with hle
              · simp at hgv
              · rw [List.length_drop, toBytes_length] at hle; omega
            rw [(readWords_eq_iff dst.length bytes «at».val hat_le).1.mpr hshort]; trivial
          · have hnil : (toBytes bytes).drop «at».val = [] :=
              List.drop_eq_nil_iff.mpr (by rw [toBytes_length]; omega)
            obtain ⟨m, hm⟩ : ∃ m, dst.length = m + 1 := ⟨dst.length - 1, by omega⟩
            rw [hnil, hm]; simp only [NamedScan.readWords, NamedScan.get, Bind.bind, Pure.pure,
              Option.bind]
        | some p =>
          obtain ⟨word, next⟩ := p
          obtain ⟨hn, hnle, hget⟩ := hgv
          have hmax := cast_u64_usize_max
          simp only [lift, bind_ok, uncurry_apply_pair]
          by_cases hle : word ≤ UScalar.cast .U64 core.num.Usize.MAX
          · simp only [hle, ↓reduceIte]
            have hw : word.val ≤ Usize.max := by
              have : word.val ≤ (UScalar.cast .U64 core.num.Usize.MAX).val := hle; omega
            rw [slice_update_ok d i _ (by simp only [Slice.length] at *; omega), bind_ok]
            apply WP.spec_bind (add_one_val_spec i (by scalar_tac))
            intro i1 hi1
            apply (WP.spec_ok _).2
            dsimp only
            refine ⟨⟨by omega, by simp [Slice.set, hd], by omega, fun _ => hnle,
              fun k hk => ?_⟩, by omega⟩
            simp only [Slice.set_val_eq, List.getD_eq_getElem?_getD]
            by_cases hki : k = i.val
            · subst hki
              rw [List.getElem?_set_self (by simp only [Slice.length] at *; omega),
                Option.getD_some, cast_to_usize_val word hw]
              have hfit8 : pos.val + 8 ≤ bytes.length := by omega
              rw [get_eight_drop bytes pos.val hfit8] at hget
              simp only [Option.some.injEq, Prod.mk.injEq] at hget
              rw [← hpos, hget.1]
            · rw [List.getElem?_set_ne (by omega)]
              simpa [List.getD_eq_getElem?_getD] using hprev k (by omega)
          · simp only [hle, ↓reduceIte, WP.spec_ok]
            refine ⟨hd, ?_⟩
            have hw : Usize.max < word.val := by
              have : ¬ word.val ≤ (UScalar.cast .U64 core.num.Usize.MAX).val := hle; omega
            have hat_le : «at».val ≤ bytes.length := by omega
            by_cases hall : «at».val + 8 * dst.length ≤ bytes.length
            · rw [(readWords_eq_iff dst.length bytes «at».val hat_le).2 hall]
              refine ⟨word.val, List.mem_map.mpr ⟨i.val, List.mem_range.mpr hlt, ?_⟩, hw⟩
              have hfit8 : pos.val + 8 ≤ bytes.length := by omega
              rw [get_eight_drop bytes pos.val hfit8] at hget
              simp only [Option.some.injEq, Prod.mk.injEq] at hget
              rw [← hpos, hget.1]
            · rw [(readWords_eq_iff dst.length bytes «at».val hat_le).1.mpr (by omega)]; trivial
      · have hie : i.val = dst.length := by omega
        simp only [show ¬ i < d.len by scalar_tac, ↓reduceIte, WP.spec_ok]
        refine ⟨hd, ?_⟩
        by_cases hz : dst.length = 0
        · have hne : pos.val = «at».val + 8 * dst.length := by omega
          have hd0 : d.val = [] := List.eq_nil_of_length_eq_zero (by simp only [Slice.length] at *; omega)
          refine ⟨hne, fun h => by omega, ?_⟩
          rw [hz, hd0, hne, hz]
          simp [NamedScan.readWords]
        · have hle : «at».val + 8 * dst.length ≤ bytes.length := by
            have := hple (by omega); omega
          refine ⟨by omega, fun _ => by omega, ?_⟩
          rw [(readWords_eq_iff dst.length bytes «at».val (by omega)).2 hle,
            show pos.val = «at».val + 8 * dst.length by omega]
          congr 2
          apply List.ext_getElem
          · simp only [List.length_map, List.length_range]; exact hd.symm
          · intro k hk1 hk2
            simp only [List.getElem_map, List.getElem_range]
            have hk1' : k < dst.length := by simpa [List.length_map, List.length_range] using hk1
            have hk2' : k < d.val.length := by simpa [List.length_map] using hk2
            have hget := hprev k (by omega)
            rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hk2', Option.getD_some] at hget
            exact hget.symm
    · exact ⟨by simp, rfl, by simp, fun h => by dsimp only at h; simp at h,
        fun k hk => by dsimp only at hk; simp at hk⟩
  obtain ⟨⟨r, dst'⟩, hr, hdl, hv⟩ := wp_spec_to_exists hspec
  exact ⟨r, dst', hr, hdl, hv⟩

private theorem readWords_add (n e : ℕ) (bs : Bytes) :
    NamedScan.readWords (n + e) bs =
      (NamedScan.readWords n bs).bind fun p =>
        (NamedScan.readWords e p.2).map fun q => (p.1 ++ q.1, q.2) := by
  induction n generalizing bs with
  | zero => simp [NamedScan.readWords]
  | succ n ih =>
    rw [Nat.succ_add]
    conv_lhs => unfold NamedScan.readWords
    conv_rhs => arg 1; unfold NamedScan.readWords
    cases h0 : NamedScan.get 8 bs with
    | none => simp
    | some p =>
      simp only [Bind.bind, Pure.pure, Option.bind]
      rw [ih]
      cases h1 : NamedScan.readWords n p.2 with
      | none => simp
      | some q =>
        simp only [Option.bind_some]
        cases NamedScan.readWords e q.2 <;> rfl

/-- The structural constraints `catalog_read_entry` enforces before accepting a decoded entry.
Every one of them except the host `usize` bound on dimensions (vacuous on 64-bit) is already
required by `NamedScan.nextOffset`. -/
def EntryFitsUsize (r : NamedScan.Record) : Prop :=
  0 < r.fields.name.length ∧ r.fields.name.length ≤ 1024 ∧
  NamedScan.recordLayout r.fields.global.length r.fields.extra.length r.fields.meta = true ∧
  r.fields.width ≤ Usize.max ∧ r.payloadOffset ≤ Usize.max ∧
  ∀ d ∈ r.fields.global ++ r.fields.extra, d ≤ Usize.max

private theorem rangeTo_index_mut_ok {α : Type} (s : Slice α) (e : Std.Usize) (h : e.val ≤ s.length) :
    ∃ sub back, core.slice.index.Slice.index_mut
      (core.slice.index.SliceIndexRangeToUsizeSlice α) s { «end» := e } = ok (sub, back) ∧
      sub.length = e.val ∧ sub.val = s.val.take e.val ∧
      ∀ d : Slice α, d.length = e.val →
        (back d).length = s.length ∧ (back d).val.take e.val = d.val := by
  simp only [core.slice.index.Slice.index_mut, core.slice.index.SliceIndexRangeToUsizeSlice.index_mut]
  rw [ite_eq_left (by scalar_tac)]
  refine ⟨_, _, rfl, by simp [Slice.length]; omega, by simp [List.slice], fun d hd => ?_⟩
  have hdl : d.val.length = e.val := hd
  refine ⟨by simp [Slice.length, List.setSlice!, hdl], ?_⟩
  simpa using take_setSlice s.val d.val 0 e.val hdl (by simp only [Slice.length] at h; omega)

private theorem readWords_six_unfold (bs : Bytes) :
    NamedScan.readWords 6 bs =
      (NamedScan.get 8 bs).bind fun p0 =>
      (NamedScan.get 8 p0.2).bind fun p1 =>
      (NamedScan.get 8 p1.2).bind fun p2 =>
      (NamedScan.get 8 p2.2).bind fun p3 =>
      (NamedScan.get 8 p3.2).bind fun p4 =>
      (NamedScan.get 8 p4.2).map fun p5 =>
        ([p0.1, p1.1, p2.1, p3.1, p4.1, p5.1], p5.2) := by
  cases h0 : NamedScan.get 8 bs with | none => simp [NamedScan.readWords, h0] | some p0 =>
  cases h1 : NamedScan.get 8 p0.2 with | none => simp [NamedScan.readWords, h0, h1] | some p1 =>
  cases h2 : NamedScan.get 8 p1.2 with | none => simp [NamedScan.readWords, h0, h1, h2] | some p2 =>
  cases h3 : NamedScan.get 8 p2.2 with | none => simp [NamedScan.readWords, h0, h1, h2, h3] | some p3 =>
  cases h4 : NamedScan.get 8 p3.2 with | none => simp [NamedScan.readWords, h0, h1, h2, h3, h4] | some p4 =>
  cases h5 : NamedScan.get 8 p4.2 with
  | none => simp [NamedScan.readWords, h0, h1, h2, h3, h4, h5]
  | some p5 => simp [NamedScan.readWords, h0, h1, h2, h3, h4, h5]

private theorem readWords_length {n : ℕ} {bs : Bytes} {l : List ℕ} {t : Bytes}
    (h : NamedScan.readWords n bs = some (l, t)) : l.length = n := by
  induction n generalizing bs l t with
  | zero => simp [NamedScan.readWords] at h; exact h.1 ▸ rfl
  | succ n ih =>
    unfold NamedScan.readWords at h
    simp only [Bind.bind, Pure.pure, Option.bind] at h
    cases hgx : NamedScan.get 8 bs with
    | none => rw [hgx] at h; cases h
    | some px =>
      rw [hgx] at h; dsimp only at h
      cases hrx : NamedScan.readWords n px.2 with
      | none => rw [hrx] at h; cases h
      | some rx =>
        rw [hrx] at h; simp only [Option.some.injEq, Prod.mk.injEq] at h
        rw [← h.1, List.length_cons, ih hrx]

/-- Helper for the `none` cases of `catalog_read_entry_final`: whenever `readEntry` succeeds on
`bs`, its six header words are the first six `get 8` reads, and `global`/`extra` have the lengths
of the 4th and 5th words. -/
private theorem readEntry_some_elim {bs : Bytes} {r : NamedScan.Record} {tail : Bytes}
    (h : NamedScan.readEntry bs = some (r, tail)) :
    ∃ p0 p1 p2 p3 p4 p5,
      NamedScan.get 8 bs = some p0 ∧
      NamedScan.get 8 p0.2 = some p1 ∧
      NamedScan.get 8 p1.2 = some p2 ∧
      NamedScan.get 8 p2.2 = some p3 ∧
      NamedScan.get 8 p3.2 = some p4 ∧
      NamedScan.get 8 p4.2 = some p5 ∧
      p0.1 ≤ p5.2.length ∧
      r.fields.name = p5.2.take p0.1 ∧
      r.fields.typ = p1.1 ∧
      r.fields.width = p2.1 ∧
      r.fields.global.length = p3.1 ∧
      r.fields.extra.length = p4.1 ∧
      r.payloadOffset = p5.1 := by
  unfold NamedScan.readEntry at h
  rw [readWords_six_unfold] at h
  simp only [Bind.bind, Pure.pure, guard, Option.bind] at h
  cases hg0 : NamedScan.get 8 bs with | none => rw [hg0] at h; cases h | some p0 =>
  rw [hg0] at h; dsimp only at h
  cases hg1 : NamedScan.get 8 p0.2 with | none => rw [hg1] at h; cases h | some p1 =>
  rw [hg1] at h; dsimp only at h
  cases hg2 : NamedScan.get 8 p1.2 with | none => rw [hg2] at h; cases h | some p2 =>
  rw [hg2] at h; dsimp only at h
  cases hg3 : NamedScan.get 8 p2.2 with | none => rw [hg3] at h; cases h | some p3 =>
  rw [hg3] at h; dsimp only at h
  cases hg4 : NamedScan.get 8 p3.2 with | none => rw [hg4] at h; cases h | some p4 =>
  rw [hg4] at h; dsimp only at h
  cases hg5 : NamedScan.get 8 p4.2 with | none => rw [hg5] at h; cases h | some p5 =>
  rw [hg5] at h; dsimp only [Option.map_some] at h
  by_cases hnl : p0.1 ≤ p5.2.length
  · rw [ite_eq_left hnl] at h; dsimp only at h
    cases hq1 : NamedScan.readWords p3.1 (p5.2.drop p0.1) with | none => rw [hq1] at h; cases h | some q1 =>
    rw [hq1] at h; dsimp only at h
    cases hq2 : NamedScan.readWords p4.1 q1.2 with | none => rw [hq2] at h; cases h | some q2 =>
    rw [hq2] at h; simp only [Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, _⟩ := h
    refine ⟨p0, p1, p2, p3, p4, p5, ?_, ?_, ?_, ?_, ?_, ?_, hnl, rfl, rfl, rfl,
      readWords_length hq1, readWords_length hq2, rfl⟩
    all_goals first | rfl | assumption
  · rw [ite_eq_right hnl] at h; cases h

/-- **`NamedScan.readEntry`**: for a `dims` scratch slice of at least 1024 elements,
`catalog_read_entry` parses one entry iff `NamedScan.readEntry` succeeds and satisfies
`EntryFitsUsize`, filling `dims'[..spatial]` with `global` and `dims'[spatial..spatial+extra_rank]`
with `extra`. -/
theorem catalog_read_entry_final (bytes : Slice Std.U8) («at» : Std.Usize)
    (dims : Slice Std.Usize) (hdims : 1024 ≤ dims.length) :
    ∃ res dims', catalog_read_entry bytes «at» dims = ok (res, dims') ∧
      dims'.length = dims.length ∧
      match res with
      | none => match NamedScan.readEntry ((toBytes bytes).drop «at».val) with
          | none => True
          | some (r, _) => ¬ EntryFitsUsize r
      | some h =>
          h.name_start.val + h.name_len.val ≤ bytes.length ∧
          h.next_at.val ≤ bytes.length ∧
          h.spatial.val + h.extra_rank.val ≤ 1024 ∧
          h.metadata_len.val = 16 + (h.spatial.val + h.extra_rank.val) * 8 ∧
          let nm := ((toBytes bytes).drop h.name_start.val).take h.name_len.val
          let global := (dims'.val.take h.spatial.val).map (·.val)
          let extra := ((dims'.val.drop h.spatial.val).take h.extra_rank.val).map (·.val)
          let entryRec : NamedScan.Record :=
            ⟨⟨nm, h.typ.val, h.width.val, global, extra⟩, h.payload_offset.val⟩
          EntryFitsUsize entryRec ∧
          NamedScan.readEntry ((toBytes bytes).drop «at».val) =
            some (entryRec, (toBytes bytes).drop h.next_at.val) := by
  have hU := usize_max_ge
  have hmaxN : MAX_NAME.val = 1024 := by unfold MAX_NAME; rfl
  unfold catalog_read_entry
  obtain ⟨r0, hr0, hv0⟩ := catalog_get_usize_spec bytes «at»
  rw [hr0, bind_ok]
  cases r0 with
  | none =>
    refine ⟨none, dims, rfl, rfl, ?_⟩
    cases hre : NamedScan.readEntry ((toBytes bytes).drop «at».val) with
    | none => trivial
    | some rt =>
      obtain ⟨p0, _, _, _, _, p5, hg0, _, _, _, _, _, hnl, hnm, _, _, _, _, _⟩ := readEntry_some_elim hre
      rw [hg0] at hv0
      rintro ⟨_, hle, _⟩
      rw [hnm, List.length_take, Nat.min_eq_left hnl] at hle; omega
  | some p0 =>
    obtain ⟨nl, a1⟩ := p0
    obtain ⟨ha1, ha1le, hg0⟩ := hv0
    simp only [lift, bind_ok, uncurry_apply_pair]
    by_cases hnl_zero : nl = 0#usize
    · refine ⟨none, dims, by simp [hnl_zero], rfl, ?_⟩
      cases hre : NamedScan.readEntry ((toBytes bytes).drop «at».val) with
      | none => trivial
      | some rt =>
        obtain ⟨q0, _, _, _, _, q5, hq0, _, _, _, _, _, hnl, hnm, _, _, _, _, _⟩ := readEntry_some_elim hre
        rw [hg0] at hq0; cases hq0
        rintro ⟨hpos, _⟩
        rw [hnm, List.length_take, Nat.min_eq_left hnl, hnl_zero] at hpos; simp at hpos
    · rw [ite_eq_right hnl_zero]
      by_cases hnl_gt : UScalar.cast .U64 nl > MAX_NAME
      · refine ⟨none, dims, by rw [ite_eq_left hnl_gt], rfl, ?_⟩
        cases hre : NamedScan.readEntry ((toBytes bytes).drop «at».val) with
        | none => trivial
        | some rt =>
          obtain ⟨q0, _, _, _, _, q5, hq0, _, _, _, _, _, hnl, hnm, _, _, _, _, _⟩ := readEntry_some_elim hre
          rw [hg0] at hq0; cases hq0
          have hgt : 1024 < nl.val := by
            have : MAX_NAME.val < (UScalar.cast .U64 nl).val := hnl_gt
            rw [cast_u64_val, hmaxN] at this; exact this
          rintro ⟨_, hle, _⟩
          rw [hnm, List.length_take, Nat.min_eq_left hnl] at hle; omega
      · rw [ite_eq_right hnl_gt]
        have hnl_bounds : 0 < nl.val ∧ nl.val ≤ 1024 := by
          have h1 : nl.val ≠ 0 := fun e => hnl_zero (UScalar.eq_of_val_eq e)
          have h2 : ¬ MAX_NAME.val < (UScalar.cast .U64 nl).val := hnl_gt
          rw [cast_u64_val, hmaxN] at h2; omega
        obtain ⟨r1, hr1, hv1⟩ := catalog_get_u64_final bytes a1
        rw [hr1, bind_ok]
        cases r1 with
        | none =>
          refine ⟨none, dims, rfl, rfl, ?_⟩
          cases hre : NamedScan.readEntry ((toBytes bytes).drop «at».val) with
          | none => trivial
          | some rt =>
            obtain ⟨q0, q1, _, _, _, _, hq0, hq1, _⟩ := readEntry_some_elim hre
            rw [hg0] at hq0; cases hq0; rw [hv1] at hq1; cases hq1
        | some p1 =>
        obtain ⟨typ, a2⟩ := p1; obtain ⟨ha2, ha2le, hg1⟩ := hv1
        simp only [uncurry_apply_pair]
        obtain ⟨r2, hr2, hv2⟩ := catalog_get_usize_spec bytes a2
        rw [hr2, bind_ok]
        cases r2 with
        | none =>
          refine ⟨none, dims, rfl, rfl, ?_⟩
          cases hre : NamedScan.readEntry ((toBytes bytes).drop «at».val) with
          | none => trivial
          | some rt =>
            obtain ⟨q0, q1, q2, _, _, _, hq0, hq1, hq2, _, _, _, _, _, _, hw, _, _, _⟩ := readEntry_some_elim hre
            rw [hg0] at hq0; cases hq0; rw [hg1] at hq1; cases hq1; rw [hq2] at hv2
            rintro ⟨_, _, _, hwf, _⟩; omega
        | some p2 =>
        obtain ⟨width, a3⟩ := p2; obtain ⟨ha3, ha3le, hg2⟩ := hv2
        simp only [uncurry_apply_pair]
        obtain ⟨r3, hr3, hv3⟩ := catalog_get_usize_spec bytes a3
        rw [hr3, bind_ok]
        cases r3 with
        | none =>
          refine ⟨none, dims, rfl, rfl, ?_⟩
          cases hre : NamedScan.readEntry ((toBytes bytes).drop «at».val) with
          | none => trivial
          | some rt =>
            obtain ⟨q0, q1, q2, q3, _, _, hq0, hq1, hq2, hq3, _, _, _, _, _, _, hgl, _, _⟩ := readEntry_some_elim hre
            rw [hg0] at hq0; cases hq0; rw [hg1] at hq1; cases hq1; rw [hg2] at hq2; cases hq2; rw [hq3] at hv3
            rintro ⟨_, _, hlay, _⟩
            obtain ⟨_, hsum, _⟩ := of_decide_eq_true hlay; omega
        | some p3 =>
        obtain ⟨spatial, a4⟩ := p3; obtain ⟨ha4, ha4le, hg3⟩ := hv3
        simp only [uncurry_apply_pair]
        obtain ⟨r4, hr4, hv4⟩ := catalog_get_usize_spec bytes a4
        rw [hr4, bind_ok]
        cases r4 with
        | none =>
          refine ⟨none, dims, rfl, rfl, ?_⟩
          cases hre : NamedScan.readEntry ((toBytes bytes).drop «at».val) with
          | none => trivial
          | some rt =>
            obtain ⟨q0, q1, q2, q3, q4, _, hq0, hq1, hq2, hq3, hq4, _, _, _, _, _, _, hel, _⟩ := readEntry_some_elim hre
            rw [hg0] at hq0; cases hq0; rw [hg1] at hq1; cases hq1; rw [hg2] at hq2; cases hq2
            rw [hg3] at hq3; cases hq3; rw [hq4] at hv4
            rintro ⟨_, _, hlay, _⟩
            obtain ⟨_, hsum, _⟩ := of_decide_eq_true hlay; omega
        | some p4 =>
        obtain ⟨extra_rank, a5⟩ := p4; obtain ⟨ha5, ha5le, hg4⟩ := hv4
        simp only [uncurry_apply_pair]
        obtain ⟨r5, hr5, hv5⟩ := catalog_get_usize_spec bytes a5
        rw [hr5, bind_ok]
        cases r5 with
        | none =>
          refine ⟨none, dims, rfl, rfl, ?_⟩
          cases hre : NamedScan.readEntry ((toBytes bytes).drop «at».val) with
          | none => trivial
          | some rt =>
            obtain ⟨q0, q1, q2, q3, q4, q5, hq0, hq1, hq2, hq3, hq4, hq5, _, _, _, _, _, _, hoff⟩ := readEntry_some_elim hre
            rw [hg0] at hq0; cases hq0; rw [hg1] at hq1; cases hq1; rw [hg2] at hq2; cases hq2
            rw [hg3] at hq3; cases hq3; rw [hg4] at hq4; cases hq4; rw [hq5] at hv5
            rintro ⟨_, _, _, _, hoffle, _⟩; omega
        | some p5 =>
        obtain ⟨payload_offset, a6⟩ := p5; obtain ⟨ha6, ha6le, hg5⟩ := hv5
        simp only [uncurry_apply_pair]
        have hread6 : NamedScan.readWords 6 ((toBytes bytes).drop «at».val) =
            some ([nl.val, typ.val, width.val, spatial.val, extra_rank.val, payload_offset.val],
                  (toBytes bytes).drop a6.val) := by
          rw [readWords_six_unfold, hg0, Option.bind_some, hg1, Option.bind_some, hg2, Option.bind_some,
            hg3, Option.bind_some, hg4, Option.bind_some, hg5]; rfl
        have hbad_layout (hnot : ¬ (0 < spatial.val ∧ spatial.val + extra_rank.val ≤ 1024)) :
            match NamedScan.readEntry ((toBytes bytes).drop «at».val) with
            | none => True
            | some (r, _) => ¬ EntryFitsUsize r := by
          cases hre : NamedScan.readEntry ((toBytes bytes).drop «at».val) with
          | none => trivial
          | some rt =>
            obtain ⟨q0, q1, q2, q3, q4, q5, hq0, hq1, hq2, hq3, hq4, hq5, _, _, _, _, hgl, hel, _⟩ := readEntry_some_elim hre
            rw [hg0] at hq0; cases hq0; rw [hg1] at hq1; cases hq1; rw [hg2] at hq2; cases hq2
            rw [hg3] at hq3; cases hq3; rw [hg4] at hq4; cases hq4; rw [hg5] at hq5; cases hq5
            rintro ⟨_, _, hlay, _⟩
            obtain ⟨hpos, hsum, _⟩ := of_decide_eq_true hlay; omega
        by_cases hlay_ok : 0 < spatial.val ∧ spatial.val + extra_rank.val ≤ 1024
        · obtain ⟨n1, hn1, hn1v⟩ : ∃ n1 : Std.Usize, Usize.checked_add spatial extra_rank = some n1 ∧
              n1.val = spatial.val + extra_rank.val := by
            have hs := Usize.checked_add_bv_spec spatial extra_rank
            cases hc : Usize.checked_add spatial extra_rank with
            | none => rw [hc] at hs; omega
            | some z => rw [hc] at hs; exact ⟨z, rfl, hs.2.1⟩
          obtain ⟨n2, hn2, hn2v⟩ : ∃ n2 : Std.Usize, Usize.checked_mul n1 8#usize = some n2 ∧
              n2.val = (spatial.val + extra_rank.val) * 8 := by
            have hs := Usize.checked_mul_bv_spec n1 8#usize
            cases hc : Usize.checked_mul n1 8#usize with
            | none => rw [hc] at hs; simp only [UScalar.ofNatCore_val_eq] at hs; omega
            | some z => rw [hc] at hs; exact ⟨z, rfl, by simp only [UScalar.ofNatCore_val_eq] at hs; omega⟩
          obtain ⟨ml, hml, hmlv⟩ : ∃ ml : Std.Usize, Usize.checked_add 16#usize n2 = some ml ∧
              ml.val = 16 + (spatial.val + extra_rank.val) * 8 := by
            have hs := Usize.checked_add_bv_spec 16#usize n2
            cases hc : Usize.checked_add 16#usize n2 with
            | none => rw [hc] at hs; simp only [UScalar.ofNatCore_val_eq] at hs; omega
            | some z => rw [hc] at hs; exact ⟨z, rfl, by simp only [UScalar.ofNatCore_val_eq] at hs; omega⟩
          obtain ⟨rl, hrl, hrlv⟩ := named_record_layout_spec spatial extra_rank ml
          have hlay_t : NamedScan.recordLayout spatial.val extra_rank.val ml.val = true := by
            unfold NamedScan.recordLayout; exact decide_eq_true ⟨hlay_ok.1, hlay_ok.2, hmlv⟩
          rw [hlay_t] at hrlv; simp only [↓reduceIte] at hrlv
          cases rl with
          | none => simp at hrlv
          | some rank =>
            simp only [Option.map_some, Option.some.injEq] at hrlv
            have hrank_le : ¬ rank > dims.len := by scalar_tac
            simp only [hn1, hn2, hml, hrl, hrank_le, ↓reduceIte, bind_ok]
            obtain ⟨rem, hrem, hremv⟩ := wp_spec_to_exists
              (Usize.sub_spec (x := bytes.len) (y := a6) (by scalar_tac))
            have hremv' : rem.val = bytes.length - a6.val := by
              simp only [Slice.len_val] at hremv; omega
            rw [hrem, bind_ok]
            by_cases hnl_fit : rem < nl
            · simp only [hnl_fit, ↓reduceIte]
              refine ⟨none, dims, rfl, rfl, ?_⟩
              unfold NamedScan.readEntry; rw [hread6]
              simp only [guard, Bind.bind, Pure.pure, Option.bind, failure]
              have hlt : ¬ nl.val ≤ ((toBytes bytes).drop a6.val).length := by
                rw [List.length_drop, toBytes_length]
                have : rem.val < nl.val := hnl_fit; omega
              rw [ite_eq_right hlt]; trivial
            · simp only [hnl_fit, ↓reduceIte]
              have hnl_le : a6.val + nl.val ≤ bytes.length := by
                have : ¬ rem.val < nl.val := hnl_fit; omega
              obtain ⟨ds, hds, hdsv⟩ := wp_spec_to_exists
                (Usize.add_spec (x := a6) (y := nl) (by have := slice_len_le_max bytes; scalar_tac))
              have hdsv' : ds.val = a6.val + nl.val := by scalar_tac
              rw [hds, bind_ok]
              obtain ⟨sub, back, hix, hsubl, _, hback⟩ := rangeTo_index_mut_ok dims rank (by omega)
              rw [hix, bind_ok, uncurry_apply_pair]
              obtain ⟨ro, s1, hro, hs1l, hrov⟩ := catalog_read_usizes_final bytes ds sub
              rw [hro, bind_ok, uncurry_apply_pair]
              have hsub_len : sub.length = spatial.val + extra_rank.val := by omega
              have hdrop_ds : ((toBytes bytes).drop a6.val).drop nl.val = (toBytes bytes).drop ds.val := by
                rw [List.drop_drop, hdsv']
              cases ro with
              | none =>
                obtain ⟨hbl, _⟩ := hback s1 (by omega)
                refine ⟨none, back s1, rfl, hbl, ?_⟩
                unfold NamedScan.readEntry
                rw [hread6]; simp only [guard, Bind.bind, Pure.pure, Option.bind, failure]
                rw [ite_eq_left (by rw [List.length_drop, toBytes_length]; omega)]
                dsimp only
                rw [hdrop_ds]
                cases hq1 : NamedScan.readWords spatial.val ((toBytes bytes).drop ds.val) with
                | none => trivial
                | some q1 =>
                  dsimp only
                  cases hq2 : NamedScan.readWords extra_rank.val q1.2 with
                  | none => trivial
                  | some q2 =>
                    dsimp only
                    rw [hsub_len, readWords_add, hq1, Option.bind_some, hq2, Option.map_some] at hrov
                    obtain ⟨x, hx, hgt⟩ := hrov
                    rintro ⟨_, _, _, _, _, hdims_fit⟩
                    have := hdims_fit x hx
                    omega
              | some next =>
                obtain ⟨hnx, hnxle, hread_all⟩ := hrov
                have hnxle' : next.val ≤ bytes.length := hnxle (by omega)
                obtain ⟨hbl, hbtake⟩ := hback s1 (by omega)
                refine ⟨some {
                  name_start := a6, name_len := nl, typ, width, spatial, extra_rank,
                  metadata_len := ml, payload_offset, next_at := next
                }, back s1, rfl, hbl, hnl_le, hnxle', hlay_ok.2, hmlv, ?_⟩
                dsimp only
                have hsplit : NamedScan.readWords (spatial.val + extra_rank.val) ((toBytes bytes).drop ds.val) =
                    some (s1.val.map (·.val), (toBytes bytes).drop next.val) := by
                  rw [← hsub_len]; exact hread_all
                rw [readWords_add] at hsplit
                cases hq1 : NamedScan.readWords spatial.val ((toBytes bytes).drop ds.val) with
                | none => rw [hq1] at hsplit; simp at hsplit
                | some q1 =>
                  rw [hq1] at hsplit; simp only [Option.bind_some] at hsplit
                  cases hq2 : NamedScan.readWords extra_rank.val q1.2 with
                  | none => rw [hq2] at hsplit; simp at hsplit
                  | some q2 =>
                    rw [hq2] at hsplit
                    simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at hsplit
                    obtain ⟨hq_app, hq_tail⟩ := hsplit
                    have hq1_len : q1.1.length = spatial.val := readWords_length hq1
                    have hq2_len : q2.1.length = extra_rank.val := readWords_length hq2
                    have hdims_g : ((back s1).val.take spatial.val).map (·.val) = q1.1 := by
                      have ht : (back s1).val.take spatial.val = s1.val.take spatial.val := by
                        rw [← hbtake, List.take_take, Nat.min_eq_left (by omega)]
                      rw [ht, List.map_take, ← hq_app, List.take_left' hq1_len]
                    have hdims_e : (((back s1).val.drop spatial.val).take extra_rank.val).map (·.val) = q2.1 := by
                      have ht : ((back s1).val.drop spatial.val).take extra_rank.val = s1.val.drop spatial.val := by
                        have h1 : ((back s1).val.take (spatial.val + extra_rank.val)).drop spatial.val =
                            ((back s1).val.drop spatial.val).take extra_rank.val := by
                          rw [List.drop_take, Nat.add_sub_cancel_left]
                        rw [← h1, ← hrlv, hbtake]
                      rw [ht, List.map_drop, ← hq_app, List.drop_left' hq1_len]
                    have hname_len : (((toBytes bytes).drop a6.val).take nl.val).length = nl.val := by
                      rw [List.length_take, List.length_drop, toBytes_length]; omega
                    refine ⟨⟨?_, ?_, ?_, usize_val_le_max width, usize_val_le_max payload_offset, ?_⟩, ?_⟩
                    · dsimp only; omega
                    · dsimp only; omega
                    · dsimp only
                      rw [hdims_g, hdims_e]
                      unfold NamedScan.Fields.meta NamedScan.recordLayout
                      dsimp only; rw [hq1_len, hq2_len]
                      exact decide_eq_true ⟨hlay_ok.1, hlay_ok.2, rfl⟩
                    · intro d hd
                      dsimp only at hd
                      rw [hdims_g, hdims_e, hq_app, List.mem_map] at hd
                      obtain ⟨u, _, rfl⟩ := hd; exact usize_val_le_max u
                    · unfold NamedScan.readEntry
                      rw [hread6]; simp only [guard, Bind.bind, Pure.pure, Option.bind, failure]
                      rw [ite_eq_left (by rw [List.length_drop, toBytes_length]; omega)]
                      dsimp only
                      rw [hdrop_ds, hq1]
                      dsimp only
                      rw [hq2]
                      simp only [hdims_g, hdims_e, hq_tail]
        · cases hc1 : Usize.checked_add spatial extra_rank with
          | none => exact ⟨none, dims, rfl, rfl, hbad_layout hlay_ok⟩
          | some n1 =>
            cases hc2 : Usize.checked_mul n1 8#usize with
            | none => exact ⟨none, dims, by simp only [hc2], rfl, hbad_layout hlay_ok⟩
            | some n2 =>
              cases hc3 : Usize.checked_add 16#usize n2 with
              | none => exact ⟨none, dims, by simp only [hc2, hc3], rfl, hbad_layout hlay_ok⟩
              | some ml =>
                obtain ⟨rl, hrl, hrlv⟩ := named_record_layout_spec spatial extra_rank ml
                have hlf : NamedScan.recordLayout spatial.val extra_rank.val ml.val = false := by
                  unfold NamedScan.recordLayout; exact decide_eq_false (fun ⟨h1, h2, _⟩ => hlay_ok ⟨h1, h2⟩)
                rw [hlf] at hrlv; simp only [Bool.false_eq_true, ↓reduceIte] at hrlv
                cases rl with
                | some _ => simp at hrlv
                | none => exact ⟨none, dims, by simp only [hc2, hc3, hrl, bind_ok], rfl, hbad_layout hlay_ok⟩

/-- **`NamedScan.nextOffset`**: staged over `NamedScan.acceptRecord r.fields` (which `decode_catalog`
computes via `accept_record` before calling `catalog_next_offset`). On `none`, `nextOffset` is
`none` and `catalog_next_offset` is not called; on `some bytes`, `catalog_next_offset` equals
`NamedScan.nextOffset` on both 32-bit and 64-bit `usize`. -/
theorem catalog_next_offset_final (size start name_len metadata_len payload_offset : Std.Usize)
    (r : NamedScan.Record)
    (hname : r.fields.name.length = name_len.val)
    (hmeta : r.fields.meta = metadata_len.val)
    (hoff : r.payloadOffset = payload_offset.val) :
    match NamedScan.acceptRecord r.fields with
    | none => NamedScan.nextOffset size.val start.val r = none
    | some bytes => ∀ payload : Std.U64, payload.val = bytes →
        ∃ res, catalog_next_offset size start name_len metadata_len payload_offset payload = ok res ∧
          res.map (·.val) = NamedScan.nextOffset size.val start.val r := by
  cases hacc : NamedScan.acceptRecord r.fields with
  | none =>
    dsimp only
    unfold NamedScan.nextOffset; dsimp only; rw [hacc]; simp only [guard]; split_ifs <;> rfl
  | some bytes =>
    dsimp only
    intro payload hpay
    have hrh : (UScalar.cast .Usize NAMED_RECORD_HEADER_BYTES).val = 72 := by
      have : NAMED_RECORD_HEADER_BYTES.val = 72 := by unfold NAMED_RECORD_HEADER_BYTES; rfl
      have hU := usize_max_ge
      rw [cast_to_usize_val _ (by omega), this]
    have hi64 : (IScalar.hcast .U64 core.num.I64.MAX).val = 2 ^ 63 - 1 := by decide
    have hmax := cast_u64_usize_max
    have hnext_eq : NamedScan.nextOffset size.val start.val r =
        if payload_offset.val = start.val + 72 + name_len.val + metadata_len.val ∧
            payload_offset.val + payload.val + 8 ≤ size.val ∧
            payload_offset.val + payload.val + 8 < 2 ^ 63
        then some (payload_offset.val + payload.val + 8) else none := by
      unfold NamedScan.nextOffset; dsimp only
      rw [hname, hmeta, hoff, hacc, hpay]
      simp only [guard, Bind.bind, Pure.pure, Option.bind]
      split_ifs <;> first | rfl | omega
    rw [hnext_eq]
    unfold catalog_next_offset
    simp only [lift, bind_ok]
    have hsize_le := usize_val_le_max size
    have hpo_le := usize_val_le_max payload_offset
    cases h1 : Usize.checked_add (UScalar.cast .Usize NAMED_RECORD_HEADER_BYTES) name_len with
    | none =>
      have hs := Usize.checked_add_bv_spec (UScalar.cast .Usize NAMED_RECORD_HEADER_BYTES) name_len
      rw [h1, hrh] at hs; dsimp only at hs
      refine ⟨none, rfl, ?_⟩
      rw [ite_eq_right (fun h => by omega)]; rfl
    | some n =>
      dsimp only
      have hn : n.val = 72 + name_len.val := by
        have hs := Usize.checked_add_bv_spec (UScalar.cast .Usize NAMED_RECORD_HEADER_BYTES) name_len
        rw [h1, hrh] at hs; exact hs.2.1
      cases h2 : Usize.checked_add n metadata_len with
      | none =>
        have hs := Usize.checked_add_bv_spec n metadata_len; rw [h2] at hs; dsimp only at hs
        refine ⟨none, rfl, ?_⟩
        rw [ite_eq_right (fun h => by omega)]; rfl
      | some n1 =>
        dsimp only
        have hn1 : n1.val = 72 + name_len.val + metadata_len.val := by
          have hs := Usize.checked_add_bv_spec n metadata_len; rw [h2] at hs; omega
        cases h3 : Usize.checked_sub payload_offset n1 with
        | none =>
          have hs := Usize.checked_sub_bv_spec payload_offset n1; rw [h3] at hs; dsimp only at hs
          refine ⟨none, rfl, ?_⟩
          rw [ite_eq_right (fun h => by omega)]; rfl
        | some expected =>
          dsimp only
          have hexp : expected.val = payload_offset.val - n1.val ∧ n1.val ≤ payload_offset.val := by
            have hs := Usize.checked_sub_bv_spec payload_offset n1; rw [h3] at hs; exact ⟨hs.2.1, hs.1⟩
          by_cases hneq : (expected != start) = true
          · rw [ite_eq_left hneq]
            have hne : expected.val ≠ start.val := by
              intro e; exact absurd (UScalar.eq_of_val_eq e) (by simpa using hneq)
            refine ⟨none, rfl, ?_⟩
            rw [ite_eq_right (fun h => by omega)]; rfl
          · rw [ite_eq_right hneq]
            have heq : expected.val = start.val := by simpa using hneq
            by_cases hpgt : payload > UScalar.cast .U64 core.num.Usize.MAX
            · rw [ite_eq_left hpgt]
              have hp : Usize.max < payload.val := by
                have : (UScalar.cast .U64 core.num.Usize.MAX).val < payload.val := hpgt; omega
              refine ⟨none, rfl, ?_⟩
              rw [ite_eq_right (fun h => by omega)]; rfl
            · rw [ite_eq_right hpgt]
              have hp : payload.val ≤ Usize.max := by
                have : ¬ (UScalar.cast .U64 core.num.Usize.MAX).val < payload.val := hpgt; omega
              have hpc : (UScalar.cast .Usize payload).val = payload.val := cast_to_usize_val payload hp
              cases h4 : Usize.checked_add payload_offset (UScalar.cast .Usize payload) with
              | none =>
                have hs := Usize.checked_add_bv_spec payload_offset (UScalar.cast .Usize payload)
                rw [h4, hpc] at hs; dsimp only at hs
                refine ⟨none, rfl, ?_⟩
                rw [ite_eq_right (fun h => by omega)]; rfl
              | some n2 =>
                dsimp only
                have hn2 : n2.val = payload_offset.val + payload.val := by
                  have hs := Usize.checked_add_bv_spec payload_offset (UScalar.cast .Usize payload)
                  rw [h4, hpc] at hs; exact hs.2.1
                cases h5 : Usize.checked_add n2 8#usize with
                | none =>
                  have hs := Usize.checked_add_bv_spec n2 8#usize; rw [h5] at hs
                  simp only [UScalar.ofNatCore_val_eq] at hs
                  refine ⟨none, rfl, ?_⟩
                  rw [ite_eq_right (fun h => by omega)]; rfl
                | some n3 =>
                  dsimp only
                  have hn3 : n3.val = payload_offset.val + payload.val + 8 := by
                    have hs := Usize.checked_add_bv_spec n2 8#usize; rw [h5] at hs
                    simp only [UScalar.ofNatCore_val_eq] at hs; omega
                  by_cases hsz : n3 ≤ size
                  · rw [ite_eq_left hsz]
                    by_cases hi : UScalar.cast .U64 n3 ≤ IScalar.hcast .U64 core.num.I64.MAX
                    · rw [ite_eq_left hi]
                      have hi' : n3.val < 2 ^ 63 := by
                        have : (UScalar.cast .U64 n3).val ≤ (IScalar.hcast .U64 core.num.I64.MAX).val := hi
                        rw [cast_u64_val, hi64] at this; omega
                      have hsz' : n3.val ≤ size.val := hsz
                      refine ⟨some n3, rfl, ?_⟩
                      rw [ite_eq_left ⟨by omega, by omega, by omega⟩]; simp [hn3]
                    · rw [ite_eq_right hi]
                      have hi' : ¬ n3.val < 2 ^ 63 := by
                        have : ¬ (UScalar.cast .U64 n3).val ≤ (IScalar.hcast .U64 core.num.I64.MAX).val := hi
                        rw [cast_u64_val, hi64] at this; omega
                      refine ⟨none, rfl, ?_⟩
                      rw [ite_eq_right (fun h => by omega)]; rfl
                  · rw [ite_eq_right hsz]
                    have hsz' : ¬ n3.val ≤ size.val := hsz
                    refine ⟨none, rfl, ?_⟩
                    rw [ite_eq_right (fun h => by omega)]; rfl

/-- Callback model for `CatalogDecodeSink` (`VecCatalogSink` in `named_mpi.rs`). -/
structure DecodeSinkModel {S : Type} (inst : CatalogDecodeSink S) where
  records : S → List NamedScan.Record
  accept_ok : ∀ (s : S) («name» : Slice Std.U8) (typ : Std.U64) (width metaLen : Std.Usize)
      (global extra : Slice Std.Usize),
    metaLen.val = 16 + (global.length + extra.length) * 8 →
    ∃ r, inst.accept_record s «name» typ width metaLen global extra = ok r ∧
      r.map (·.val) = NamedScan.acceptRecord
        ⟨toBytes «name», typ.val, width.val, global.val.map (·.val), extra.val.map (·.val)⟩
  push_ok : ∀ (s : S) («name» : Slice Std.U8) (typ : Std.U64) (width : Std.Usize)
      (global extra : Slice Std.Usize) (payload_offset : Std.Usize),
    ∃ b s', inst.push_record s «name» typ width global extra payload_offset = ok (b, s') ∧
      (b = true → records s' = records s ++
        [⟨⟨toBytes «name», typ.val, width.val, global.val.map (·.val), extra.val.map (·.val)⟩,
          payload_offset.val⟩])

/-- Every dimension in every record fits `usize` (automatic on 64-bit `usize`, where
`Usize.max = wordMax`). -/
def RecordsFitUsize (rs : List NamedScan.Record) : Prop :=
  ∀ r ∈ rs, ∀ d ∈ r.fields.global ++ r.fields.extra, d ≤ Usize.max

private theorem entryFitsUsize_of_nextOffset {size p q : ℕ} {r : NamedScan.Record}
    (hsize : size ≤ Usize.max) (hnext : NamedScan.nextOffset size p r = some q)
    (hdims : ∀ d ∈ r.fields.global ++ r.fields.extra, d ≤ Usize.max) :
    EntryFitsUsize r := by
  have hU := usize_max_ge
  unfold NamedScan.nextOffset at hnext
  simp only [guard, Bind.bind, Pure.pure, Option.bind, failure] at hnext
  split_ifs at hnext with hoff
  · dsimp only at hnext
    cases hacc : NamedScan.acceptRecord r.fields with
    | none => rw [hacc] at hnext; cases hnext
    | some bytes =>
      rw [hacc] at hnext; dsimp only at hnext
      split_ifs at hnext with hstop
      · unfold NamedScan.acceptRecord at hacc
        simp only [guard, Bind.bind, Pure.pure, Option.bind, failure] at hacc
        cases hcr : NamedScan.checkRecord r.fields r.fields.meta none with
        | none => rw [hcr] at hacc; cases hacc
        | some pair =>
          obtain ⟨b0, sup⟩ := pair
          rw [hcr] at hacc; dsimp only at hacc
          split_ifs at hacc with hsup
          · unfold NamedScan.checkRecord NamedScan.checkedScalar at hcr
            cases hcp : PencilSpec.Spec.Io.IoPersistence.checkedPrefixProduct NamedScan.wordMax 1
                (r.fields.global ++ r.fields.extra) with
            | none =>
              rw [hcp] at hcr
              simp only [guard, Bind.bind, Pure.pure, Option.bind, failure] at hcr
              split_ifs at hcr
            | some elems =>
              rw [hcp] at hcr
              simp only [guard, Bind.bind, Pure.pure, Option.bind, failure] at hcr
              split_ifs at hcr with hlay hvn htw hall
              · simp at hcr
                have hst' : scalarStatusImpl .namedMpi r.fields.typ r.fields.width = .supported := by
                  have hs : (scalarStatusImpl .namedMpi r.fields.typ r.fields.width == .supported) = true := by
                    rw [hcr.2]; exact hsup
                  simpa using hs
                have hname_pos : 0 < r.fields.name.length := by
                  unfold NamedScan.validName at hvn
                  simp only [Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff, decide_eq_true_eq] at hvn
                  cases h : r.fields.name with
                  | nil => simp [h] at hvn
                  | cons _ _ => simp
                have hname_le : r.fields.name.length ≤ 1024 := by
                  unfold NamedScan.validName at hvn
                  simp only [Bool.and_eq_true, decide_eq_true_eq] at hvn
                  exact hvn.1.1.2
                have hw_le : r.fields.width ≤ Usize.max := by
                  unfold scalarStatusImpl at hst'
                  split_ifs at hst' with hs
                  · revert hs
                    match r.fields.typ with
                    | 5 | 7 | 9 | 10 | 11 | 12 =>
                      simp [PencilSpec.Algorithm.Io.IoFormat.supported, List.lookup_cons]; omega
                    | 0 | 1 | 2 | 3 | 4 | 6 | 8 | _ + 13 =>
                      simp [PencilSpec.Algorithm.Io.IoFormat.supported, List.lookup_cons]
                  · cases hret : PencilSpec.Algorithm.Io.IoFormat.retired.lookup r.fields.typ with
                    | none => rw [hret] at hst'; cases hst'
                    | some historical =>
                      rw [hret] at hst'; dsimp only at hst'
                      split_ifs at hst'
                exact ⟨hname_pos, hname_le, hlay, hw_le, by omega, hdims⟩

/-- **`NamedScan.decodeFrom`**: for any `CatalogDecodeSink` matching `DecodeSinkModel`,
`decode_named_catalog_from` is sound on every input (when it returns `true`, `NamedScan.decodeFrom`
succeeds with `rs` and `sink'` holds `sink ++ rs` with `RecordsFitUsize rs`), and when per-record
allocations succeed (`noAllocFail`), returns `true` iff `NamedScan.decodeFrom` succeeds with
`RecordsFitUsize rs` (exact iff on 64-bit `usize`). -/
theorem decodeFrom_final {S : Type} (inst : CatalogDecodeSink S) (model : DecodeSinkModel inst)
    (bytes : Slice Std.U8) (count «at» start tail size : Std.Usize) (sink : S)
    (hat : «at».val ≤ bytes.length) :
    ∃ okFlag sink',
      decode_named_catalog_from inst bytes count «at» start tail size sink = ok (okFlag, sink') ∧
      (okFlag = true → ∃ rs,
        NamedScan.decodeFrom size.val tail.val count.val start.val ((toBytes bytes).drop «at».val) =
          some rs ∧
        model.records sink' = model.records sink ++ rs ∧ RecordsFitUsize rs) ∧
      ((∀ s n t w g e o b s', inst.push_record s n t w g e o = ok (b, s') → b = true) →
        okFlag = false →
        match NamedScan.decodeFrom size.val tail.val count.val start.val
            ((toBytes bytes).drop «at».val) with
        | none => True
        | some rs => ¬ RecordsFitUsize rs) := by
  have hspec : decode_named_catalog_from inst bytes count «at» start tail size sink ⦃ res =>
      (res.1 = true → ∃ rs,
        NamedScan.decodeFrom size.val tail.val count.val start.val ((toBytes bytes).drop «at».val) =
          some rs ∧
        model.records res.2 = model.records sink ++ rs ∧ RecordsFitUsize rs) ∧
      ((∀ s n t w g e o b s', inst.push_record s n t w g e o = ok (b, s') → b = true) →
        res.1 = false →
        match NamedScan.decodeFrom size.val tail.val count.val start.val
            ((toBytes bytes).drop «at».val) with
        | none => True
        | some rs => ¬ RecordsFitUsize rs) ⦄ := by
    unfold decode_named_catalog_from decode_named_catalog_from_loop
    let pre : S → List NamedScan.Record := fun s => (model.records s).drop (model.records sink).length
    apply loop.spec_decr_nat
      (fun st : S × Std.Usize × Std.Usize × Std.Usize × Array Std.Usize 1024#usize => st.2.2.2.1.val)
      (fun st => st.2.1.val ≤ bytes.length ∧
        ∃ acc : List NamedScan.Record,
          model.records st.1 = model.records sink ++ acc ∧ RecordsFitUsize acc ∧
          (∀ rs, NamedScan.decodeFrom size.val tail.val st.2.2.2.1.val st.2.2.1.val
              ((toBytes bytes).drop st.2.1.val) = some rs ↔
            NamedScan.decodeFrom size.val tail.val count.val start.val
              ((toBytes bytes).drop «at».val) = some (acc ++ rs)) ∧
          (NamedScan.decodeFrom size.val tail.val st.2.2.2.1.val st.2.2.1.val
              ((toBytes bytes).drop st.2.1.val) = none →
            NamedScan.decodeFrom size.val tail.val count.val start.val
              ((toBytes bytes).drop «at».val) = none))
    · rintro ⟨sk, a, st, rem, dims⟩ ⟨hale, acc, hrec, hdone_fit, hiff, hnone⟩
      dsimp only at *
      unfold decode_named_catalog_from_loop.body
      by_cases hrem : rem > 0#usize
      · simp only [hrem, ↓reduceIte, lift, bind_ok]
        have hrem_pos : 0 < rem.val := hrem
        obtain ⟨k, hk⟩ : ∃ k, rem.val = k + 1 := ⟨rem.val - 1, by omega⟩
        have hdims_len : (Array.to_slice_mut dims).1.length = 1024 := by
          simp [Array.to_slice_mut, Slice.length]
        obtain ⟨ro, s1, hro, hs1l, hrov⟩ :=
          catalog_read_entry_final bytes a (Array.to_slice_mut dims).1 (by omega)
        change (do
          let (o, s1) ← catalog_read_entry bytes a (Array.to_slice_mut dims).1
          match o with
          | none => ok (ControlFlow.done (false, sk))
          | some entry => do
            let i ← entry.name_start + entry.name_len
            let «name» ← core.slice.index.Slice.index
              (core.slice.index.SliceIndexRangeUsizeSlice Std.U8) bytes
              { start := entry.name_start, «end» := i }
            let dims1 := (Array.to_slice_mut dims).2 s1
            let global ← core.array.Array.index (core.ops.index.IndexSlice
              (core.slice.index.SliceIndexRangeToUsizeSlice Std.Usize)) dims1
              { «end» := entry.spatial }
            let i1 ← entry.spatial + entry.extra_rank
            let extra ← core.array.Array.index (core.ops.index.IndexSlice
              (core.slice.index.SliceIndexRangeUsizeSlice Std.Usize)) dims1
              { start := entry.spatial, «end» := i1 }
            let o1 ← inst.accept_record sk «name» entry.typ entry.width entry.metadata_len global extra
            match o1 with
            | none => ok (ControlFlow.done (false, sk))
            | some payload => do
              let o2 ← catalog_next_offset size st entry.name_len entry.metadata_len entry.payload_offset payload
              match o2 with
              | none => ok (ControlFlow.done (false, sk))
              | some next => do
                let (b, sink1) ← inst.push_record sk «name» entry.typ entry.width global extra entry.payload_offset
                if b then do
                  let remaining1 ← rem - 1#usize
                  ok (cont (sink1, entry.next_at, next, remaining1, dims1))
                else ok (ControlFlow.done (false, sink1))) ⦃ _ ⦄
        rw [hro, bind_ok]
        cases ro with
        | none =>
          change ok (ControlFlow.done (false, sk)) ⦃ _ ⦄
          rw [WP.spec_ok]
          refine ⟨(fun h => by cases h), fun _ _ => ?_⟩
          cases hdec : NamedScan.decodeFrom size.val tail.val rem.val st.val ((toBytes bytes).drop a.val) with
          | none => rw [hnone hdec]; trivial
          | some rs =>
            rw [(hiff rs).mp hdec]
            rw [hk, NamedScan.decodeFrom] at hdec
            cases hre : NamedScan.readEntry ((toBytes bytes).drop a.val) with
            | none => rw [hre] at hdec; simp [Bind.bind, Option.bind] at hdec
            | some p =>
              rw [hre] at hdec; rw [hre] at hrov
              simp only [Bind.bind, Pure.pure, Option.bind] at hdec
              cases hnx : NamedScan.nextOffset size.val st.val p.1 with
              | none => rw [hnx] at hdec; cases hdec
              | some q =>
                rw [hnx] at hdec; dsimp only at hdec
                cases hrest : NamedScan.decodeFrom size.val tail.val k q p.2 with
                | none => rw [hrest] at hdec; cases hdec
                | some rs' =>
                  rw [hrest] at hdec; simp only [Option.some.injEq] at hdec
                  subst hdec
                  intro hfit
                  exact hrov (entryFitsUsize_of_nextOffset (usize_val_le_max size) hnx
                    (hfit p.1 (List.mem_append_right _ List.mem_cons_self)))
        | some entry =>
          change (do
            let i ← entry.name_start + entry.name_len
            let «name» ← core.slice.index.Slice.index
              (core.slice.index.SliceIndexRangeUsizeSlice Std.U8) bytes
              { start := entry.name_start, «end» := i }
            let dims1 := (Array.to_slice_mut dims).2 s1
            let global ← core.array.Array.index (core.ops.index.IndexSlice
              (core.slice.index.SliceIndexRangeToUsizeSlice Std.Usize)) dims1
              { «end» := entry.spatial }
            let i1 ← entry.spatial + entry.extra_rank
            let extra ← core.array.Array.index (core.ops.index.IndexSlice
              (core.slice.index.SliceIndexRangeUsizeSlice Std.Usize)) dims1
              { start := entry.spatial, «end» := i1 }
            let o1 ← inst.accept_record sk «name» entry.typ entry.width entry.metadata_len global extra
            match o1 with
            | none => ok (ControlFlow.done (false, sk))
            | some payload => do
              let o2 ← catalog_next_offset size st entry.name_len entry.metadata_len entry.payload_offset payload
              match o2 with
              | none => ok (ControlFlow.done (false, sk))
              | some next => do
                let (b, sink1) ← inst.push_record sk «name» entry.typ entry.width global extra entry.payload_offset
                if b then do
                  let remaining1 ← rem - 1#usize
                  ok (cont (sink1, entry.next_at, next, remaining1, dims1))
                else ok (ControlFlow.done (false, sink1))) ⦃ _ ⦄
          obtain ⟨hname_le, hnext_le, hrank_le, hmlv, hentry_fit, hre_eq⟩ := hrov
          have hs1_1024 : s1.val.length = 1024 := by
            have : s1.length = 1024 := hs1l.trans hdims_len
            simpa [Slice.length] using this
          obtain ⟨ne, hne, hnev⟩ := wp_spec_to_exists
            (Usize.add_spec (x := entry.name_start) (y := entry.name_len)
              (by have := slice_len_le_max bytes; scalar_tac))
          have hnev' : ne.val = entry.name_start.val + entry.name_len.val := by scalar_tac
          have hname_ix : ∃ ns, core.slice.index.Slice.index
              (core.slice.index.SliceIndexRangeUsizeSlice Std.U8) bytes
              { start := entry.name_start, «end» := ne } = ok ns ∧
              toBytes ns = ((toBytes bytes).drop entry.name_start.val).take entry.name_len.val := by
            simp only [core.slice.index.Slice.index, core.slice.index.SliceIndexRangeUsizeSlice.index]
            rw [ite_eq_left (by scalar_tac)]
            refine ⟨_, rfl, ?_⟩
            simp only [toBytes, List.slice, Slice.from_val, List.map_take, List.map_drop, hnev',
              Nat.add_sub_cancel_left]
          obtain ⟨ns, hns, hnsb⟩ := hname_ix
          let dims1 := (Array.to_slice_mut dims).2 s1
          have hdims1_val : dims1.val = s1.val := Array.from_slice_val dims s1 hs1_1024
          have hg_ix : ∃ gs, core.array.Array.index (core.ops.index.IndexSlice
              (core.slice.index.SliceIndexRangeToUsizeSlice Std.Usize)) dims1
              { «end» := entry.spatial } = ok gs ∧
              gs.val = s1.val.take entry.spatial.val := by
            simp only [core.array.Array.index, core.ops.index.IndexSlice,
              core.slice.index.Slice.index, core.slice.index.SliceIndexRangeToUsizeSlice.index,
              Array.to_slice, Slice.from_val]
            rw [ite_eq_left (by simp only [Slice.length, Slice.from_val, hdims1_val, hs1_1024]; omega)]
            exact ⟨_, rfl, by simp [List.slice, Slice.from_val, hdims1_val]⟩
          obtain ⟨gs, hgs, hgsval⟩ := hg_ix
          obtain ⟨rk, hrk, hrkv⟩ := wp_spec_to_exists
            (Usize.add_spec (x := entry.spatial) (y := entry.extra_rank)
              (by have := usize_max_ge; scalar_tac))
          have hrkv' : rk.val = entry.spatial.val + entry.extra_rank.val := by scalar_tac
          have he_ix : ∃ es, core.array.Array.index (core.ops.index.IndexSlice
              (core.slice.index.SliceIndexRangeUsizeSlice Std.Usize)) dims1
              { start := entry.spatial, «end» := rk } = ok es ∧
              es.val = (s1.val.drop entry.spatial.val).take entry.extra_rank.val := by
            simp only [core.array.Array.index, core.ops.index.IndexSlice,
              core.slice.index.Slice.index, core.slice.index.SliceIndexRangeUsizeSlice.index,
              Array.to_slice, Slice.from_val]
            rw [ite_eq_left (by simp only [UScalar.le_equiv, Slice.length, Slice.from_val,
              hdims1_val, hs1_1024, hrkv']; omega)]
            exact ⟨_, rfl, by simp [List.slice, Slice.from_val, hdims1_val, hrkv']⟩
          obtain ⟨es, hes, hesval⟩ := he_ix
          have hgsl : gs.length = entry.spatial.val := by
            simp only [Slice.length, hgsval, List.length_take]; omega
          have hesl : es.length = entry.extra_rank.val := by
            simp only [Slice.length, hesval, List.length_take, List.length_drop]; omega
          let entryRec : NamedScan.Record :=
            ⟨⟨toBytes ns, entry.typ.val, entry.width.val, gs.val.map (·.val), es.val.map (·.val)⟩,
              entry.payload_offset.val⟩
          have hre_rec : NamedScan.readEntry ((toBytes bytes).drop a.val) =
              some (entryRec, (toBytes bytes).drop entry.next_at.val) := by
            simpa only [entryRec, hnsb, hgsval, hesval] using hre_eq
          obtain ⟨oa, hoa, hoav⟩ := model.accept_ok sk ns entry.typ entry.width entry.metadata_len gs es
            (by rw [hgsl, hesl]; exact hmlv)
          have hname_l : entryRec.fields.name.length = entry.name_len.val := by
            simp only [entryRec, hnsb, List.length_take, List.length_drop, toBytes_length]; omega
          have hmeta_l : entryRec.fields.meta = entry.metadata_len.val := by
            simp only [entryRec, NamedScan.Fields.meta, List.length_map, hgsval, hesval, List.length_take,
              List.length_drop]; omega
          rw [hne, bind_ok, hns, bind_ok]
          change (do
            let global ← core.array.Array.index (core.ops.index.IndexSlice
              (core.slice.index.SliceIndexRangeToUsizeSlice Std.Usize)) dims1
              { «end» := entry.spatial }
            let i1 ← entry.spatial + entry.extra_rank
            let extra ← core.array.Array.index (core.ops.index.IndexSlice
              (core.slice.index.SliceIndexRangeUsizeSlice Std.Usize)) dims1
              { start := entry.spatial, «end» := i1 }
            let o1 ← inst.accept_record sk ns entry.typ entry.width entry.metadata_len global extra
            match o1 with
            | none => ok (ControlFlow.done (false, sk))
            | some payload => do
              let o2 ← catalog_next_offset size st entry.name_len entry.metadata_len entry.payload_offset payload
              match o2 with
              | none => ok (ControlFlow.done (false, sk))
              | some next => do
                let (b, sink1) ← inst.push_record sk ns entry.typ entry.width global extra entry.payload_offset
                if b then do
                  let remaining1 ← rem - 1#usize
                  ok (cont (sink1, entry.next_at, next, remaining1, dims1))
                else ok (ControlFlow.done (false, sink1))) ⦃ _ ⦄
          rw [hgs, bind_ok, hrk, bind_ok, hes, bind_ok, hoa, bind_ok]
          cases oa with
          | none =>
            have hacc_none : NamedScan.acceptRecord entryRec.fields = none := by
              simpa [entryRec] using hoav.symm
            have hnx_none : NamedScan.nextOffset size.val st.val entryRec = none := by
              have h := catalog_next_offset_final size st entry.name_len entry.metadata_len
                entry.payload_offset entryRec hname_l hmeta_l rfl
              rw [hacc_none] at h; exact h
            have hdec_none : NamedScan.decodeFrom size.val tail.val rem.val st.val
                ((toBytes bytes).drop a.val) = none := by
              rw [hk, NamedScan.decodeFrom, hre_rec]
              simp only [Bind.bind, Pure.pure, Option.bind, hnx_none]
            change ok (ControlFlow.done (false, sk)) ⦃ _ ⦄
            rw [WP.spec_ok]
            exact ⟨(fun h => by cases h), fun _ _ => by rw [hnone hdec_none]; trivial⟩
          | some payload =>
            have hacc_some : NamedScan.acceptRecord entryRec.fields = some payload.val := by
              simpa [entryRec] using hoav.symm
            have hnx_spec := catalog_next_offset_final size st entry.name_len entry.metadata_len
              entry.payload_offset entryRec hname_l hmeta_l rfl
            rw [hacc_some] at hnx_spec
            obtain ⟨onx, honx, honxv⟩ := hnx_spec payload rfl
            change (do
              let o2 ← catalog_next_offset size st entry.name_len entry.metadata_len entry.payload_offset payload
              match o2 with
              | none => ok (ControlFlow.done (false, sk))
              | some next => do
                let (b, sink1) ← inst.push_record sk ns entry.typ entry.width gs es entry.payload_offset
                if b then do
                  let remaining1 ← rem - 1#usize
                  ok (cont (sink1, entry.next_at, next, remaining1, dims1))
                else ok (ControlFlow.done (false, sink1))) ⦃ _ ⦄
            rw [honx, bind_ok]
            cases onx with
            | none =>
              have hnx_none : NamedScan.nextOffset size.val st.val entryRec = none := honxv.symm
              have hdec_none : NamedScan.decodeFrom size.val tail.val rem.val st.val
                  ((toBytes bytes).drop a.val) = none := by
                rw [hk, NamedScan.decodeFrom, hre_rec]
                simp only [Bind.bind, Pure.pure, Option.bind, hnx_none]
              change ok (ControlFlow.done (false, sk)) ⦃ _ ⦄
              rw [WP.spec_ok]
              exact ⟨(fun h => by cases h), fun _ _ => by rw [hnone hdec_none]; trivial⟩
            | some next_st =>
              have hnx_some : NamedScan.nextOffset size.val st.val entryRec = some next_st.val := honxv.symm
              obtain ⟨b, sk1, hpush, hpushv⟩ :=
                model.push_ok sk ns entry.typ entry.width gs es entry.payload_offset
              change (do
                let (b, sink1) ← inst.push_record sk ns entry.typ entry.width gs es entry.payload_offset
                if b then do
                  let remaining1 ← rem - 1#usize
                  ok (cont (sink1, entry.next_at, next_st, remaining1, dims1))
                else ok (ControlFlow.done (false, sink1))) ⦃ _ ⦄
              rw [hpush, bind_ok]
              cases b with
              | false =>
                change ok (ControlFlow.done (false, sk1)) ⦃ _ ⦄
                rw [WP.spec_ok]
                exact ⟨(fun h => by cases h), fun hall _ => absurd (hall _ _ _ _ _ _ _ _ _ hpush) (by decide)⟩
              | true =>
                change (do
                  let remaining1 ← rem - 1#usize
                  ok (cont (sk1, entry.next_at, next_st, remaining1, dims1))) ⦃ _ ⦄
                obtain ⟨rem1, hrem1, hrem1v⟩ := wp_spec_to_exists
                  (Usize.sub_spec (x := rem) (y := 1#usize) (by scalar_tac))
                have hrem1v' : rem1.val = k := by simp only [UScalar.ofNatCore_val_eq] at hrem1v; omega
                rw [hrem1, bind_ok, WP.spec_ok]
                dsimp only
                have hrec_fit : ∀ d ∈ entryRec.fields.global ++ entryRec.fields.extra, d ≤ Usize.max := by
                  intro d hd
                  simp only [entryRec, List.mem_append, List.mem_map] at hd
                  rcases hd with ⟨u, _, rfl⟩ | ⟨u, _, rfl⟩ <;> exact usize_val_le_max u
                refine ⟨⟨hnext_le, acc ++ [entryRec], ?_, ?_, ?_, ?_⟩, by omega⟩
                · rw [hpushv rfl, hrec, List.append_assoc]
                · intro r' hr'
                  rcases List.mem_append.mp hr' with h | h
                  · exact hdone_fit r' h
                  · rw [List.mem_singleton.mp h]; exact hrec_fit
                · intro rs
                  rw [List.append_assoc, List.singleton_append, ← hiff (entryRec :: rs),
                    hk, NamedScan.decodeFrom, hre_rec]
                  simp only [Bind.bind, Pure.pure, Option.bind, hnx_some, hrem1v']
                  cases NamedScan.decodeFrom size.val tail.val k next_st.val
                      ((toBytes bytes).drop entry.next_at.val) with
                  | none => simp
                  | some rs' => simp
                · intro hn
                  apply hnone
                  rw [hk, NamedScan.decodeFrom, hre_rec]
                  simp only [Bind.bind, Pure.pure, Option.bind, hnx_some, ← hrem1v', hn]
      · have hrem0 : rem.val = 0 := by have : ¬ 0 < rem.val := hrem; omega
        simp only [hrem, ↓reduceIte]
        have hemp : ((toBytes bytes).drop a.val).isEmpty = decide (a = bytes.len) := by
          rw [Bool.eq_iff_iff, List.isEmpty_iff, List.drop_eq_nil_iff, toBytes_length,
            decide_eq_true_eq, UScalar.eq_equiv, Slice.len_val]
          omega
        by_cases ha_eq : a = bytes.len
        · simp only [ha_eq, ↓reduceIte, WP.spec_ok]
          by_cases hst_eq : st = tail
          · simp only [hst_eq, decide_true]
            have hdec0 : NamedScan.decodeFrom size.val tail.val rem.val st.val
                ((toBytes bytes).drop a.val) = some [] := by
              rw [hrem0, NamedScan.decodeFrom, hemp, ha_eq, hst_eq]; simp
            exact ⟨fun _ => ⟨acc, by simpa using (hiff []).mp hdec0, hrec, hdone_fit⟩,
              fun _ h => by cases h⟩
          · simp only [hst_eq, decide_false]
            have hst_ne : st.val ≠ tail.val := fun e => hst_eq (UScalar.eq_of_val_eq e)
            have hdec0 : NamedScan.decodeFrom size.val tail.val rem.val st.val
                ((toBytes bytes).drop a.val) = none := by
              rw [hrem0, NamedScan.decodeFrom, ite_eq_right (fun h => hst_ne h.1)]
            exact ⟨(fun h => by cases h), fun _ _ => by rw [hnone hdec0]; trivial⟩
        · simp only [ha_eq, ↓reduceIte, WP.spec_ok]
          have hdec0 : NamedScan.decodeFrom size.val tail.val rem.val st.val
              ((toBytes bytes).drop a.val) = none := by
            rw [hrem0, NamedScan.decodeFrom, hemp, decide_eq_false ha_eq]; simp
          exact ⟨(fun h => by cases h), fun _ _ => by rw [hnone hdec0]; trivial⟩
    · exact ⟨hat, [], by simp, (fun _ h => by cases h), (fun rs => by simp), fun h => h⟩
  obtain ⟨⟨okFlag, sink'⟩, hr, hsnd, hcmp⟩ := wp_spec_to_exists hspec
  exact ⟨okFlag, sink', hr, hsnd, hcmp⟩

/-- **`NamedScan.decodeCatalog`**: staged refinement of `named_mpi::decode_catalog`. When
`out.try_reserve_exact(count)` fails (`countAllocated = false`), `decode_catalog` returns `None`
before calling `decode_named_catalog`. When `countAllocated = true`, `decode_named_catalog` starts
at byte 0 and container offset 32 with empty `sink` and matches `NamedScan.decodeCatalog`. -/
theorem decodeCatalog_final {S : Type} (inst : CatalogDecodeSink S) (model : DecodeSinkModel inst)
    (bytes : Slice Std.U8) (count tail size : Std.Usize) (countAllocated : Bool) (sink : S)
    (hempty : model.records sink = []) :
    countAllocated = true →
    ∃ okFlag sink',
      decode_named_catalog inst bytes count tail size sink = ok (okFlag, sink') ∧
      (okFlag = true → ∃ rs,
        NamedScan.decodeCatalog (toBytes bytes) count.val tail.val size.val = some rs ∧
        model.records sink' = rs ∧ RecordsFitUsize rs) ∧
      ((∀ s n t w g e o b s', inst.push_record s n t w g e o = ok (b, s') → b = true) →
        okFlag = false →
        match NamedScan.decodeCatalog (toBytes bytes) count.val tail.val size.val with
        | none => True
        | some rs => ¬ RecordsFitUsize rs) := by
  intro _
  have h32 : (UScalar.cast .Usize NAMED_CONTAINER_BYTES).val = 32 := by
    have : NAMED_CONTAINER_BYTES.val = 32 := by unfold NAMED_CONTAINER_BYTES; rfl
    have hU := usize_max_ge
    rw [cast_to_usize_val _ (by omega), this]
  obtain ⟨okFlag, sink', hr, hsnd, hcmp⟩ := decodeFrom_final inst model bytes count 0#usize
    (UScalar.cast .Usize NAMED_CONTAINER_BYTES) tail size sink (by simp)
  unfold decode_named_catalog NamedScan.decodeCatalog
  simp only [lift, bind_ok]
  refine ⟨okFlag, sink', hr, ?_, ?_⟩
  · intro ht
    obtain ⟨rs, hdec, hrec, hfit⟩ := hsnd ht
    rw [h32, show (0#usize).val = 0 from rfl, List.drop_zero] at hdec
    rw [hempty, List.nil_append] at hrec
    exact ⟨rs, hdec, hrec, hfit⟩
  · intro hall hf
    have h := hcmp hall hf
    rwa [h32, show (0#usize).val = 0 from rfl, List.drop_zero] at h

/-! ## Name lookup (`NamedCollections.MpiFile.find`) -/

/-- **`NamedCollections.MpiFile.find`**: `find_record_by_name`, called by `named_mpi::find_record`
with `NameMatches(&records, name.as_bytes())` and `records.len()`, returns the first matching
record index iff `MpiFile.find` finds that entry, and `none` iff `MpiFile.find` returns
`.error .notFound`. -/
theorem mpiFileFind_final {α N : Type} (inst : RecordNames N) (names : N)
    (file : PencilSpec.Algorithm.Io.NamedCollections.MpiFile α) (key : String) (count : Std.Usize)
    (hcount : count.val = file.entries.length)
    (hname : ∀ (i : Std.Usize) (hi : i.val < file.entries.length),
      inst.«matches» names i = ok ((file.entries[i.val]'hi).1 == key)) :
    ∃ idx, find_record_by_name inst names count = ok idx ∧
      match idx with
      | none => PencilSpec.Algorithm.Io.NamedCollections.MpiFile.find file key = .error .notFound
      | some i => ∃ hi : i.val < file.entries.length,
          PencilSpec.Algorithm.Io.NamedCollections.MpiFile.find file key =
            .ok (file.entries[i.val]'hi).2 := by
  have hspec : find_record_by_name inst names count ⦃ idx =>
      match idx with
      | none => PencilSpec.Algorithm.Io.NamedCollections.MpiFile.find file key = .error .notFound
      | some i => ∃ hi : i.val < file.entries.length,
          PencilSpec.Algorithm.Io.NamedCollections.MpiFile.find file key =
            .ok (file.entries[i.val]'hi).2 ⦄ := by
    unfold find_record_by_name find_record_by_name_loop
    apply loop.spec_decr_nat (fun i : Std.Usize => count.val - i.val)
      (fun i => i.val ≤ file.entries.length ∧
        (file.entries.find? fun e => e.1 == key) =
          ((file.entries.drop i.val).find? fun e => e.1 == key))
    · intro i ⟨hi, hfind⟩
      unfold find_record_by_name_loop.body
      by_cases hlt : i.val < file.entries.length
      · simp only [show i < count by scalar_tac, ↓reduceIte, hname i hlt, bind_ok]
        rw [List.drop_eq_getElem_cons hlt, List.find?_cons] at hfind
        cases hm : ((file.entries[i.val]'hlt).1 == key)
        · simp only [hm, Bool.false_eq_true, ↓reduceIte] at hfind ⊢
          apply WP.spec_bind (add_one_val_spec i (by scalar_tac))
          intro i1 hi1
          apply (WP.spec_ok _).2
          exact ⟨⟨by omega, by rw [hi1]; exact hfind⟩, by omega⟩
        · simp only [hm, ↓reduceIte, WP.spec_ok] at hfind ⊢
          refine ⟨hlt, ?_⟩
          unfold PencilSpec.Algorithm.Io.NamedCollections.MpiFile.find
          rw [hfind]
      · simp only [show ¬ i < count by scalar_tac, ↓reduceIte, WP.spec_ok]
        rw [List.drop_of_length_le (by omega), List.find?_nil] at hfind
        unfold PencilSpec.Algorithm.Io.NamedCollections.MpiFile.find
        rw [hfind]
    · exact ⟨by simp, by simp⟩
  exact wp_spec_to_exists hspec

end PencilSpec.Impl.Io.NamedCatalogCodecRefinement
