import Aeneas
import PencilSpec.Algorithm.Io.Agreement
import PencilSpec.Algorithm.Io.IoControls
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
open PencilSpec.Algorithm.Io.IoControls (encodeNamedStatus)
open PencilSpec.Impl.MpiProtocolKernel PencilSpec.Impl.RefinementCommon PencilSpec.Impl.Io.IoCommon
open PencilSpec.Impl.Io.MpiProtocolKernelRefinement PencilSpec.Impl.Io.MpiOptionsAndCatalogRefinement

private theorem status_catalog_bytes_val :
    STATUS_CATALOG_BYTES.val = encodeNamedStatus .catalogBytes := by
  unfold STATUS_CATALOG_BYTES encodeNamedStatus; decide

private theorem status_catalog_encoding_val :
    STATUS_CATALOG_ENCODING.val = encodeNamedStatus .catalogEncoding := by
  unfold STATUS_CATALOG_ENCODING encodeNamedStatus; decide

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

/-- Callback model for `CatalogByteSink` (`Vec<u8>::extend_from_slice` in
`named_mpi::encode_catalog`, operating on a `Vec<u8>` pre-reserved with
`try_reserve_exact(catalog_len)`). -/
structure CatalogByteSinkModel {W : Type} (inst : CatalogByteSink W) where
  bytesOf : W → Bytes
  push_ok : ∀ (w : W) (bs : Slice Std.U8),
    ∃ w', inst.push_bytes w bs = ok w' ∧ bytesOf w' = bytesOf w ++ toBytes bs

/-- **`NamedScan.put`** (8-byte little-endian word): `catalog_put_u64` appends
`NamedScan.put 8 value` to the byte sink `out`. -/
theorem catalog_put_u64_final {W : Type} (inst : CatalogByteSink W)
    (model : CatalogByteSinkModel inst) (out : W) (value : Std.U64) :
    ∃ out', catalog_put_u64 inst out value = ok out' ∧
      model.bytesOf out' = model.bytesOf out ++ NamedScan.put 8 value.val := by
  unfold catalog_put_u64
  simp only [lift, bind_ok]
  obtain ⟨out', hpush, hbytes⟩ := model.push_ok out (Array.to_slice (core.num.U64.to_le_bytes value))
  refine ⟨out', hpush, ?_⟩
  rw [hbytes, put_eight_eq_le64]
  congr 1
  simpa [toBytes] using le64_to_le_bytes value

/-- **`NamedScan.words`**: `catalog_put_usizes` appends `NamedScan.words (values.map (·.val))`
to the byte sink `out`. -/
theorem catalog_put_usizes_final {W : Type} (inst : CatalogByteSink W)
    (model : CatalogByteSinkModel inst) (out : W) (values : Slice Std.Usize) :
    ∃ out', catalog_put_usizes inst out values = ok out' ∧
      model.bytesOf out' = model.bytesOf out ++ NamedScan.words (values.val.map (·.val)) := by
  have hspec : catalog_put_usizes inst out values ⦃ out' =>
      model.bytesOf out' = model.bytesOf out ++ NamedScan.words (values.val.map (·.val)) ⦄ := by
    unfold catalog_put_usizes catalog_put_usizes_loop
    apply loop.spec_decr_nat (fun st : W × Std.Usize => values.length - st.2.val)
      (fun st => st.2.val ≤ values.length ∧
        model.bytesOf st.1 =
          model.bytesOf out ++ NamedScan.words ((values.val.take st.2.val).map (·.val)))
    · rintro ⟨cur, i⟩ ⟨hi, hcur⟩
      dsimp only at *
      unfold catalog_put_usizes_loop.body
      by_cases hlt : i.val < values.length
      · have hlt_u : i < values.len := by scalar_tac
        simp only [hlt_u, ↓reduceIte]
        have hix : Slice.index_usize values i = ok (values.val[i.val]'hlt) := by
          unfold Slice.index_usize
          have hget : values[i]? = some (values.val[i.val]'hlt) := by
            simp only [Slice.getElem?_Usize_eq, List.getElem?_eq_getElem hlt]
          rw [hget]
        rw [hix, bind_ok]
        simp only [lift, bind_ok]
        obtain ⟨cur1, hput, hput_bytes⟩ := catalog_put_u64_final inst model cur
          (UScalar.cast .U64 (values.val[i.val]'hlt))
        rw [hput, bind_ok]
        apply WP.spec_bind (add_one_val_spec i (by scalar_tac))
        intro i1 hi1
        apply (WP.spec_ok _).2
        dsimp only
        refine ⟨⟨by omega, ?_⟩, by omega⟩
        rw [hput_bytes, hcur, hi1, List.take_succ_eq_append_getElem hlt, List.map_append,
          List.map_singleton]
        simp only [NamedScan.words, List.flatMap_append, List.flatMap_singleton,
          cast_u64_val, List.append_assoc]
      · have hge : values.length ≤ i.val := by omega
        have hnot : ¬ i < values.len := by scalar_tac
        simp only [hnot, ↓reduceIte, WP.spec_ok]
        rw [hcur, List.take_of_length_le hge]
    · exact ⟨by simp, by simp [NamedScan.words]⟩
  exact wp_spec_to_exists hspec

/-- **`NamedScan.headerWords`**: `catalog_put_header` appends the six little-endian header words
`NamedScan.words (NamedScan.headerWords r)` to the byte sink `out`. -/
theorem catalog_put_header_final {W : Type} (inst : CatalogByteSink W)
    (model : CatalogByteSinkModel inst) (out : W)
    (r : NamedScan.Record) (name_len : Std.Usize) (typ : Std.U64)
    (width global_len extra_len payload_offset : Std.Usize)
    (hnl : name_len.val = r.fields.name.length) (htyp : typ.val = r.fields.typ)
    (hw : width.val = r.fields.width) (hg : global_len.val = r.fields.global.length)
    (he : extra_len.val = r.fields.extra.length) (hoff : payload_offset.val = r.payloadOffset) :
    ∃ out', catalog_put_header inst out name_len typ width global_len extra_len payload_offset =
        ok out' ∧
      model.bytesOf out' = model.bytesOf out ++ NamedScan.words (NamedScan.headerWords r) := by
  unfold catalog_put_header
  simp only [lift, bind_ok]
  obtain ⟨o1, h1, b1⟩ := catalog_put_u64_final inst model out (UScalar.cast .U64 name_len)
  obtain ⟨o2, h2, b2⟩ := catalog_put_u64_final inst model o1 typ
  obtain ⟨o3, h3, b3⟩ := catalog_put_u64_final inst model o2 (UScalar.cast .U64 width)
  obtain ⟨o4, h4, b4⟩ := catalog_put_u64_final inst model o3 (UScalar.cast .U64 global_len)
  obtain ⟨o5, h5, b5⟩ := catalog_put_u64_final inst model o4 (UScalar.cast .U64 extra_len)
  obtain ⟨o6, h6, b6⟩ := catalog_put_u64_final inst model o5 (UScalar.cast .U64 payload_offset)
  refine ⟨o6, by simp only [h1, h2, h3, h4, h5, h6, bind_ok], ?_⟩
  rw [b6, b5, b4, b3, b2, b1]
  simp only [NamedScan.words, NamedScan.headerWords, List.flatMap_cons, List.flatMap_nil,
    List.append_nil, List.append_assoc, cast_u64_val, hnl, htyp, hw, hg, he, hoff]

/-- **`NamedScan.wire`**: `catalog_put_entry` appends `NamedScan.wire r` to the byte sink `out`. -/
theorem catalog_put_entry_final {W : Type} (inst : CatalogByteSink W)
    (model : CatalogByteSinkModel inst) (out : W) (r : NamedScan.Record)
    («name» : Slice Std.U8) (typ : Std.U64) (width : Std.Usize)
    (global extra : Slice Std.Usize) (payload_offset : Std.Usize)
    (hname : toBytes «name» = r.fields.name) (htyp : typ.val = r.fields.typ)
    (hw : width.val = r.fields.width) (hg : global.val.map (·.val) = r.fields.global)
    (he : extra.val.map (·.val) = r.fields.extra) (hoff : payload_offset.val = r.payloadOffset) :
    ∃ out', catalog_put_entry inst out «name» typ width global extra payload_offset = ok out' ∧
      model.bytesOf out' = model.bytesOf out ++ NamedScan.wire r := by
  have hnl : (Slice.len «name»).val = r.fields.name.length := by
    rw [Slice.len_val, ← hname, toBytes_length]
  have hgl : (Slice.len global).val = r.fields.global.length := by
    rw [Slice.len_val, ← hg, List.length_map]
  have hel : (Slice.len extra).val = r.fields.extra.length := by
    rw [Slice.len_val, ← he, List.length_map]
  unfold catalog_put_entry
  obtain ⟨o1, h1, b1⟩ := catalog_put_header_final inst model out r
    (Slice.len «name») typ width (Slice.len global) (Slice.len extra) payload_offset
    hnl htyp hw hgl hel hoff
  obtain ⟨o2, h2, b2⟩ := model.push_ok o1 «name»
  obtain ⟨o3, h3, b3⟩ := catalog_put_usizes_final inst model o2 global
  obtain ⟨o4, h4, b4⟩ := catalog_put_usizes_final inst model o3 extra
  refine ⟨o4, by simp only [h1, h2, h3, h4, bind_ok], ?_⟩
  rw [b4, b3, b2, b1, hname, hg, he]
  simp only [NamedScan.wire, List.append_assoc]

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

private theorem write_named_catalog_spec {W R : Type} (winst : CatalogByteSink W)
    (wmodel : CatalogByteSinkModel winst) (inst : CatalogRecords R) (recs : R)
    (rs : List NamedScan.Record) (out : W) (count : Std.Usize)
    (hcount : count.val = rs.length) (hview : CatalogRecordsView inst recs rs) :
    write_named_catalog winst inst out recs count ⦃ out' =>
      wmodel.bytesOf out' = wmodel.bytesOf out ++ rs.flatMap NamedScan.wire ⦄ := by
  unfold write_named_catalog write_named_catalog_loop
  apply loop.spec_decr_nat
    (fun st : W × Std.Usize => count.val - st.2.val)
    (fun st => st.2.val ≤ count.val ∧
      wmodel.bytesOf st.1 = wmodel.bytesOf out ++ (rs.take st.2.val).flatMap NamedScan.wire)
  · rintro ⟨cur, i⟩ ⟨hi, hcur⟩
    dsimp only at *
    unfold write_named_catalog_loop.body
    by_cases hlt : i.val < count.val
    · have hri : i.val < rs.length := by omega
      obtain ⟨⟨s, hs, hsb⟩, ⟨t, ht, htb⟩, ⟨w, hw, hwb⟩, ⟨g, hg, hgb⟩, ⟨e, he', heb⟩, ⟨o, ho, hob⟩⟩ :=
        hview i hri
      obtain ⟨cur1, hput, hput_bytes⟩ := catalog_put_entry_final winst wmodel cur
        (rs[i.val]'hri) s t w g e o hsb htb hwb hgb heb hob
      simp only [show i < count by scalar_tac, ↓reduceIte, hs, ht, hw, hg, he', ho, hput, bind_ok]
      apply WP.spec_bind (add_one_val_spec i (by scalar_tac))
      intro i1 hi1
      apply (WP.spec_ok _).2
      dsimp only
      refine ⟨⟨by omega, ?_⟩, by omega⟩
      rw [hput_bytes, hcur, hi1, List.take_succ_eq_append_getElem hri, List.flatMap_append,
        List.flatMap_singleton, List.append_assoc]
    · have hge : rs.length ≤ i.val := by omega
      simp only [show ¬ i < count by scalar_tac, ↓reduceIte, WP.spec_ok]
      rw [hcur, List.take_of_length_le hge]
  · exact ⟨by simp, by simp⟩

/-- **`NamedScan.encodeCatalog`**: staged refinement of `named_mpi::encode_catalog` for both
`usize` widths. `named_catalog_len` returns `Ok size` iff the encoded catalog fits `usize` (on
64-bit, exactly `NamedScan.encodeCatalog rs = .ok _`); `Err` returns `STATUS_CATALOG_BYTES`
before any buffer is reserved. Inside `Ok size`, `out.try_reserve_exact(size)` either fails
(`reserved = none`), returning `Err STATUS_CATALOG_ENCODING` before constructing the byte sink, or
succeeds (`reserved = some ⟨W, winst, wmodel, ⟨out, _⟩⟩`), in which case `write_named_catalog`
appends the exact bytes of `NamedScan.encodeCatalog rs` into `out` without pre-zeroing. -/
theorem encodeCatalog_final {R : Type} (inst : CatalogRecords R) (recs : R)
    (rs : List NamedScan.Record) (count : Std.Usize)
    (hcount : count.val = rs.length) (hview : CatalogRecordsView inst recs rs)
    (hranks : ∀ r ∈ rs, r.fields.global.length + r.fields.extra.length ≤ Usize.max) :
    ∃ r, named_catalog_len inst recs count = ok r ∧
      match r with
      | .Err e =>
          e = .CatalogBytesLimit ∧
          STATUS_CATALOG_BYTES.val = encodeNamedStatus .catalogBytes ∧
          Usize.max < (rs.flatMap NamedScan.wire).length ∧
          (NamedScan.wordMax < (rs.flatMap NamedScan.wire).length →
            NamedScan.encodeCatalog rs = .error .catalogBytes)
      | .Ok size =>
          size.val = (rs.flatMap NamedScan.wire).length ∧
          NamedScan.encodeCatalog rs = .ok (rs.flatMap NamedScan.wire) ∧
          ∀ (reserved : Option (Σ W : Type, Σ winst : CatalogByteSink W,
              Σ wmodel : CatalogByteSinkModel winst, { out : W // wmodel.bytesOf out = [] })),
            ∃ wrapperRes : Except Std.U64 Bytes,
              match reserved with
              | none =>
                  wrapperRes = .error STATUS_CATALOG_ENCODING ∧
                  STATUS_CATALOG_ENCODING.val = encodeNamedStatus .catalogEncoding
              | some ⟨_, winst, wmodel, ⟨out, _⟩⟩ =>
                  ∃ out', write_named_catalog winst inst out recs count = ok out' ∧
                    wrapperRes = .ok (wmodel.bytesOf out') ∧
                    (wmodel.bytesOf out').length = size.val ∧
                    NamedScan.encodeCatalog rs = .ok (wmodel.bytesOf out') := by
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
      refine ⟨hv, status_catalog_bytes_val, by omega, fun hbig => ?_⟩
      unfold NamedScan.encodeCatalog
      exact ite_eq_right (fun c => by omega)
  | Ok size =>
    split_ifs at hv with hle
    · simp only [resultVal, core.result.Result.Ok.injEq] at hv
      have heq : NamedScan.encodeCatalog rs = .ok (rs.flatMap NamedScan.wire) := by
        unfold NamedScan.encodeCatalog
        exact ite_eq_left ⟨henc, hle.trans hU⟩
      refine ⟨hv, heq, ?_⟩
      intro reserved
      cases reserved with
      | none =>
        exact ⟨.error STATUS_CATALOG_ENCODING, rfl, status_catalog_encoding_val⟩
      | some pack =>
        rcases pack with ⟨W, winst, wmodel, ⟨out, hempty⟩⟩
        obtain ⟨out', hrun, hbytes⟩ := wp_spec_to_exists
          (write_named_catalog_spec winst wmodel inst recs rs out count hcount hview)
        rw [hempty, List.nil_append] at hbytes
        refine ⟨.ok (wmodel.bytesOf out'), out', hrun, rfl, by rw [hbytes, hv], by rw [hbytes, heq]⟩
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

/-- **`NamedScan.readEntry`**: `catalog_read_entry` matches `NamedScan.readEntry` identically on
every byte slice and offset for both 32-bit and 64-bit `usize`, with no extra structural filtering. -/
theorem catalog_read_entry_final (bytes : Slice Std.U8) («at» : Std.Usize) :
    ∃ res, catalog_read_entry bytes «at» = ok res ∧
      match res with
      | none => NamedScan.readEntry ((toBytes bytes).drop «at».val) = none
      | some h =>
          h.name_start.val + h.name_len.val ≤ bytes.length ∧
          h.dims_start.val = h.name_start.val + h.name_len.val ∧
          h.next_at.val = h.dims_start.val + 8 * (h.spatial.val + h.extra_rank.val) ∧
          h.next_at.val ≤ bytes.length ∧
          let nm := ((toBytes bytes).drop h.name_start.val).take h.name_len.val
          let global := (List.range h.spatial.val).map
            (fun k => wordAt bytes.val (h.dims_start.val + 8 * k))
          let extra := (List.range h.extra_rank.val).map
            (fun k => wordAt bytes.val (h.dims_start.val + 8 * (h.spatial.val + k)))
          NamedScan.readEntry ((toBytes bytes).drop «at».val) =
            some (⟨⟨nm, h.typ.val, h.width.val, global, extra⟩, h.payload_offset.val⟩,
                  (toBytes bytes).drop h.next_at.val) := by
  have hbytes_max := slice_len_le_max bytes
  unfold catalog_read_entry
  obtain ⟨r0, hr0, hv0⟩ := catalog_get_u64_final bytes «at»
  rw [hr0, bind_ok]
  cases r0 with
  | none =>
    refine ⟨none, rfl, ?_⟩
    unfold NamedScan.readEntry; rw [readWords_six_unfold, hv0]; rfl
  | some p0 =>
  obtain ⟨nl_u64, a1⟩ := p0; obtain ⟨ha1, ha1le, hg0⟩ := hv0
  simp only [uncurry_apply_pair]
  obtain ⟨r1, hr1, hv1⟩ := catalog_get_u64_final bytes a1
  rw [hr1, bind_ok]
  cases r1 with
  | none =>
    refine ⟨none, rfl, ?_⟩
    unfold NamedScan.readEntry; rw [readWords_six_unfold, hg0]; simp [hv1]
  | some p1 =>
  obtain ⟨typ, a2⟩ := p1; obtain ⟨ha2, ha2le, hg1⟩ := hv1
  simp only [uncurry_apply_pair]
  obtain ⟨r2, hr2, hv2⟩ := catalog_get_u64_final bytes a2
  rw [hr2, bind_ok]
  cases r2 with
  | none =>
    refine ⟨none, rfl, ?_⟩
    unfold NamedScan.readEntry; rw [readWords_six_unfold, hg0]; simp [hg1, hv2]
  | some p2 =>
  obtain ⟨width, a3⟩ := p2; obtain ⟨ha3, ha3le, hg2⟩ := hv2
  simp only [uncurry_apply_pair]
  obtain ⟨r3, hr3, hv3⟩ := catalog_get_u64_final bytes a3
  rw [hr3, bind_ok]
  cases r3 with
  | none =>
    refine ⟨none, rfl, ?_⟩
    unfold NamedScan.readEntry; rw [readWords_six_unfold, hg0]; simp [hg1, hg2, hv3]
  | some p3 =>
  obtain ⟨spatial_u64, a4⟩ := p3; obtain ⟨ha4, ha4le, hg3⟩ := hv3
  simp only [uncurry_apply_pair]
  obtain ⟨r4, hr4, hv4⟩ := catalog_get_u64_final bytes a4
  rw [hr4, bind_ok]
  cases r4 with
  | none =>
    refine ⟨none, rfl, ?_⟩
    unfold NamedScan.readEntry; rw [readWords_six_unfold, hg0]; simp [hg1, hg2, hg3, hv4]
  | some p4 =>
  obtain ⟨extra_u64, a5⟩ := p4; obtain ⟨ha5, ha5le, hg4⟩ := hv4
  simp only [uncurry_apply_pair]
  obtain ⟨r5, hr5, hv5⟩ := catalog_get_u64_final bytes a5
  rw [hr5, bind_ok]
  cases r5 with
  | none =>
    refine ⟨none, rfl, ?_⟩
    unfold NamedScan.readEntry; rw [readWords_six_unfold, hg0]; simp [hg1, hg2, hg3, hg4, hv5]
  | some p5 =>
  obtain ⟨payload_offset, a6⟩ := p5; obtain ⟨ha6, ha6le, hg5⟩ := hv5
  simp only [uncurry_apply_pair]
  have hread6 : NamedScan.readWords 6 ((toBytes bytes).drop «at».val) =
      some ([nl_u64.val, typ.val, width.val, spatial_u64.val, extra_u64.val, payload_offset.val],
            (toBytes bytes).drop a6.val) := by
    rw [readWords_six_unfold, hg0]; simp [hg1, hg2, hg3, hg4, hg5]
  obtain ⟨rem_h, hrem_h, hrem_hv⟩ := wp_spec_to_exists
    (Usize.sub_spec (x := bytes.len) (y := a6) (by simp only [Slice.len_val]; omega))
  have hrem_hv' : rem_h.val = bytes.length - a6.val := by simp only [Slice.len_val] at hrem_hv; omega
  rw [hrem_h, bind_ok]
  simp only [lift, bind_ok]
  by_cases hnl_gt : nl_u64 > UScalar.cast .U64 rem_h
  · simp only [hnl_gt, ↓reduceIte]
    have hgt : bytes.length - a6.val < nl_u64.val := by
      have : (UScalar.cast .U64 rem_h).val < nl_u64.val := hnl_gt
      rw [cast_u64_val] at this; omega
    refine ⟨none, rfl, ?_⟩
    unfold NamedScan.readEntry
    rw [hread6]
    simp only [guard, Bind.bind, Pure.pure, Option.bind, failure]
    rw [ite_eq_right (by rw [List.length_drop, toBytes_length]; omega)]
  · simp only [hnl_gt, ↓reduceIte]
    have hnl_le : nl_u64.val ≤ bytes.length - a6.val := by
      have : ¬ (UScalar.cast .U64 rem_h).val < nl_u64.val := hnl_gt
      rw [cast_u64_val] at this; omega
    have hnl_u : (UScalar.cast .Usize nl_u64).val = nl_u64.val :=
      cast_to_usize_val nl_u64 (by omega)
    obtain ⟨ds, hds, hdsv⟩ := wp_spec_to_exists
      (Usize.add_spec (x := a6) (y := UScalar.cast .Usize nl_u64) (by omega))
    have hdsv' : ds.val = a6.val + nl_u64.val := by omega
    obtain ⟨rem_d, hrem_d, hrem_dv⟩ := wp_spec_to_exists
      (Usize.sub_spec (x := bytes.len) (y := ds) (by simp only [Slice.len_val]; omega))
    have hrem_dv' : rem_d.val = bytes.length - ds.val := by
      simp only [Slice.len_val] at hrem_dv; omega
    obtain ⟨rw_u, hrw_u, hrw_uv⟩ := wp_spec_to_exists
      (U64.div_spec (x := UScalar.cast .U64 rem_d) (y := 8#u64) (by decide))
    have hrw_uv' : rw_u.val = (bytes.length - ds.val) / 8 := by
      simp only [UScalar.ofNatCore_val_eq, cast_u64_val] at hrw_uv; omega
    simp only [hds, hrem_d, hrw_u, bind_ok]
    have hdrop_ds : ((toBytes bytes).drop a6.val).drop nl_u64.val = (toBytes bytes).drop ds.val := by
      rw [List.drop_drop, hdsv']
    by_cases hsp_gt : spatial_u64 > rw_u
    · simp only [hsp_gt, ↓reduceIte]
      have hgt : bytes.length < ds.val + 8 * spatial_u64.val := by
        have : rw_u.val < spatial_u64.val := hsp_gt; omega
      refine ⟨none, rfl, ?_⟩
      unfold NamedScan.readEntry
      rw [hread6]
      simp only [guard, Bind.bind, Pure.pure, Option.bind, failure]
      rw [ite_eq_left (by rw [List.length_drop, toBytes_length]; omega)]
      dsimp only
      rw [hdrop_ds, (readWords_eq_iff spatial_u64.val bytes ds.val (by omega)).1.mpr hgt]
    · simp only [hsp_gt, ↓reduceIte]
      have hsp_le : spatial_u64.val ≤ rw_u.val := by
        have : ¬ rw_u.val < spatial_u64.val := hsp_gt; omega
      obtain ⟨rw_rem, hrw_rem, hrw_remv⟩ := wp_spec_to_exists
        (U64.sub_spec (x := rw_u) (y := spatial_u64) (by omega))
      have hrw_remv' : rw_rem.val = rw_u.val - spatial_u64.val := by omega
      rw [hrw_rem, bind_ok]
      by_cases hex_gt : extra_u64 > rw_rem
      · simp only [hex_gt, ↓reduceIte]
        have hgt_e : bytes.length < ds.val + 8 * spatial_u64.val + 8 * extra_u64.val := by
          have : rw_rem.val < extra_u64.val := hex_gt; omega
        refine ⟨none, rfl, ?_⟩
        unfold NamedScan.readEntry
        rw [hread6]
        simp only [guard, Bind.bind, Pure.pure, Option.bind, failure]
        rw [ite_eq_left (by rw [List.length_drop, toBytes_length]; omega)]
        dsimp only
        rw [hdrop_ds, (readWords_eq_iff spatial_u64.val bytes ds.val (by omega)).2 (by omega)]
        dsimp only
        rw [(readWords_eq_iff extra_u64.val bytes (ds.val + 8 * spatial_u64.val) (by omega)).1.mpr hgt_e]
      · simp only [hex_gt, ↓reduceIte]
        have hex_le : extra_u64.val ≤ rw_rem.val := by
          have : ¬ rw_rem.val < extra_u64.val := hex_gt; omega
        have hsum_fit : ds.val + 8 * (spatial_u64.val + extra_u64.val) ≤ bytes.length := by omega
        have hsp_u : (UScalar.cast .Usize spatial_u64).val = spatial_u64.val :=
          cast_to_usize_val spatial_u64 (by omega)
        have hex_u : (UScalar.cast .Usize extra_u64).val = extra_u64.val :=
          cast_to_usize_val extra_u64 (by omega)
        obtain ⟨rk, hrk, hrkv⟩ := wp_spec_to_exists
          (Usize.add_spec (x := UScalar.cast .Usize spatial_u64) (y := UScalar.cast .Usize extra_u64)
            (by omega))
        have hrkv' : rk.val = spatial_u64.val + extra_u64.val := by omega
        obtain ⟨rb, hrb, hrbv⟩ := wp_spec_to_exists
          (Usize.mul_spec (x := rk) (y := 8#usize) (by simp only [UScalar.ofNatCore_val_eq]; omega))
        have hrbv' : rb.val = 8 * (spatial_u64.val + extra_u64.val) := by
          simp only [UScalar.ofNatCore_val_eq] at hrbv; omega
        obtain ⟨na, hna, hnav⟩ := wp_spec_to_exists
          (Usize.add_spec (x := ds) (y := rb) (by omega))
        have hnav' : na.val = ds.val + 8 * (spatial_u64.val + extra_u64.val) := by omega
        simp only [hrk, hrb, hna, bind_ok]
        refine ⟨some {
          name_start := a6,
          name_len := UScalar.cast .Usize nl_u64,
          typ, width,
          spatial := UScalar.cast .Usize spatial_u64,
          extra_rank := UScalar.cast .Usize extra_u64,
          dims_start := ds,
          payload_offset,
          next_at := na
        }, rfl, by dsimp; simp only [Slice.length] at *; omega, by dsimp; omega,
          by dsimp; omega, by dsimp; simp only [Slice.length] at *; omega, ?_⟩
        dsimp only
        rw [hnl_u, hsp_u, hex_u, hnav']
        unfold NamedScan.readEntry
        rw [hread6]
        simp only [guard, Bind.bind, Pure.pure, Option.bind, failure]
        rw [ite_eq_left (by rw [List.length_drop, toBytes_length]; omega)]
        dsimp only
        rw [hdrop_ds, (readWords_eq_iff spatial_u64.val bytes ds.val (by omega)).2 (by omega)]
        dsimp only
        rw [(readWords_eq_iff extra_u64.val bytes (ds.val + 8 * spatial_u64.val) (by omega)).2 (by omega)]
        simp only [Option.some.injEq, Prod.mk.injEq, NamedScan.Record.mk.injEq,
          NamedScan.Fields.mk.injEq, true_and, and_true]
        refine ⟨?_, by rw [show ds.val + 8 * spatial_u64.val + 8 * extra_u64.val =
            ds.val + 8 * (spatial_u64.val + extra_u64.val) by omega]⟩
        apply List.ext_getElem
        · simp
        · intro k hk1 hk2
          simp only [List.getElem_map, List.getElem_range]
          congr 1; omega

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

private theorem nextOffset_record_facts {size p q : ℕ} {r : NamedScan.Record}
    (hsize : size ≤ Usize.max) (hnext : NamedScan.nextOffset size p r = some q) :
    NamedScan.recordLayout r.fields.global.length r.fields.extra.length r.fields.meta = true ∧
    r.fields.width ≤ Usize.max ∧ r.payloadOffset ≤ Usize.max := by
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
                exact ⟨hlay, hw_le, by omega⟩

/-- **`NamedScan.decodeFrom`**: for any `CatalogDecodeSink` matching `DecodeSinkModel`,
`decode_named_catalog_from` is sound on every input (when it returns `true`, `NamedScan.decodeFrom`
succeeds with `rs` and `sink'` holds `sink ++ rs` with `RecordsFitUsize rs`), and when per-record
`push_record` allocations succeed, it returns `false` only when `NamedScan.decodeFrom` returns
`none` or some decoded record has a dimension exceeding `Usize.max` (impossible on 64-bit). -/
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
  have hU := usize_max_ge
  have hmax := cast_u64_usize_max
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
        obtain ⟨ro, hro, hrov⟩ := catalog_read_entry_final bytes a
        rw [hro, bind_ok]
        cases ro with
        | none =>
          rw [WP.spec_ok]
          have hdec_none : NamedScan.decodeFrom size.val tail.val rem.val st.val
              ((toBytes bytes).drop a.val) = none := by
            rw [hk, NamedScan.decodeFrom, hrov]; rfl
          exact ⟨(fun h => by cases h), fun _ _ => by rw [hnone hdec_none]; trivial⟩
        | some entry =>
          obtain ⟨hnl_le, hds_eq, hna_eq, hna_le, hre_eq⟩ := hrov
          let rawRec : NamedScan.Record :=
            ⟨⟨((toBytes bytes).drop entry.name_start.val).take entry.name_len.val,
              entry.typ.val, entry.width.val,
              (List.range entry.spatial.val).map (fun j => wordAt bytes.val (entry.dims_start.val + 8 * j)),
              (List.range entry.extra_rank.val).map (fun j => wordAt bytes.val (entry.dims_start.val + 8 * (entry.spatial.val + j)))⟩,
             entry.payload_offset.val⟩
          have hre_raw : NamedScan.readEntry ((toBytes bytes).drop a.val) =
              some (rawRec, (toBytes bytes).drop entry.next_at.val) := hre_eq
          have hfail_of_next_none :
              NamedScan.nextOffset size.val st.val rawRec = none →
              NamedScan.decodeFrom size.val tail.val count.val start.val
                ((toBytes bytes).drop «at».val) = none := by
            intro hnx_none
            apply hnone
            rw [hk, NamedScan.decodeFrom, hre_raw]
            simp only [Bind.bind, Pure.pure, Option.bind, hnx_none]
          by_cases hw_gt : entry.width > UScalar.cast .U64 core.num.Usize.MAX
          · simp only [hw_gt, ↓reduceIte, WP.spec_ok]
            refine ⟨(fun h => by cases h), fun _ _ => ?_⟩
            rw [hfail_of_next_none]
            · trivial
            · cases hnx : NamedScan.nextOffset size.val st.val rawRec with
              | none => rfl
              | some q =>
                have hwf := (nextOffset_record_facts (usize_val_le_max size) hnx).2.1
                have : (UScalar.cast .U64 core.num.Usize.MAX).val < entry.width.val := hw_gt
                simp only [rawRec] at hwf; omega
          · simp only [hw_gt, ↓reduceIte]
            have hw_fit : entry.width.val ≤ Usize.max := by
              have : ¬ (UScalar.cast .U64 core.num.Usize.MAX).val < entry.width.val := hw_gt; omega
            by_cases hpo_gt : entry.payload_offset > UScalar.cast .U64 core.num.Usize.MAX
            · simp only [hpo_gt, ↓reduceIte, WP.spec_ok]
              refine ⟨(fun h => by cases h), fun _ _ => ?_⟩
              rw [hfail_of_next_none]
              · trivial
              · cases hnx : NamedScan.nextOffset size.val st.val rawRec with
                | none => rfl
                | some q =>
                  have hpof := (nextOffset_record_facts (usize_val_le_max size) hnx).2.2
                  have : (UScalar.cast .U64 core.num.Usize.MAX).val < entry.payload_offset.val := hpo_gt
                  simp only [rawRec] at hpof; omega
            · simp only [hpo_gt, ↓reduceIte]
              have hpo_fit : entry.payload_offset.val ≤ Usize.max := by
                have : ¬ (UScalar.cast .U64 core.num.Usize.MAX).val < entry.payload_offset.val := hpo_gt; omega
              by_cases hlay_ok : 0 < entry.spatial.val ∧ entry.spatial.val + entry.extra_rank.val ≤ 1024
              · cases h_c1 : Usize.checked_add entry.spatial entry.extra_rank with
                | none =>
                  have hs := Usize.checked_add_bv_spec entry.spatial entry.extra_rank
                  rw [h_c1] at hs; dsimp only at hs; omega
                | some n =>
                  have hn : n.val = entry.spatial.val + entry.extra_rank.val := by
                    have hs := Usize.checked_add_bv_spec entry.spatial entry.extra_rank
                    rw [h_c1] at hs; exact hs.2.1
                  dsimp only
                  cases h_c2 : Usize.checked_mul n 8#usize with
                  | none =>
                    have hs := Usize.checked_mul_bv_spec n 8#usize
                    rw [h_c2] at hs; simp only [UScalar.ofNatCore_val_eq] at hs; omega
                  | some n1 =>
                    have hn1 : n1.val = (entry.spatial.val + entry.extra_rank.val) * 8 := by
                      have hs := Usize.checked_mul_bv_spec n 8#usize
                      rw [h_c2] at hs; simp only [UScalar.ofNatCore_val_eq] at hs; omega
                    dsimp only
                    cases h_c3 : Usize.checked_add 16#usize n1 with
                    | none =>
                      have hs := Usize.checked_add_bv_spec 16#usize n1
                      rw [h_c3] at hs; simp only [UScalar.ofNatCore_val_eq] at hs; omega
                    | some ml =>
                      have hmlv : ml.val = 16 + (entry.spatial.val + entry.extra_rank.val) * 8 := by
                        have hs := Usize.checked_add_bv_spec 16#usize n1
                        rw [h_c3] at hs; simp only [UScalar.ofNatCore_val_eq] at hs; omega
                      dsimp only
                      obtain ⟨rl, hrl, hrlv⟩ := named_record_layout_spec entry.spatial entry.extra_rank ml
                      have hlay_t : NamedScan.recordLayout entry.spatial.val entry.extra_rank.val ml.val = true := by
                        unfold NamedScan.recordLayout; exact decide_eq_true ⟨hlay_ok.1, hlay_ok.2, hmlv⟩
                      rw [hlay_t] at hrlv; simp only [↓reduceIte] at hrlv
                      cases rl with
                      | none => simp at hrlv
                      | some rank =>
                        simp only [Option.map_some, Option.some.injEq] at hrlv
                        rw [hrl, bind_ok]
                        have hrk_not_gt : ¬ rank > Slice.len (Array.to_slice dims) := by
                          have hdl : (Array.to_slice dims).length = 1024 := by
                            simp [Array.to_slice, Slice.length]
                          have : (Slice.len (Array.to_slice dims)).val = 1024 := by
                            rw [Slice.len_val, hdl]
                          scalar_tac
                        simp only [hrk_not_gt, ↓reduceIte]
                        have hsub_ex : ∃ sub back,
                            core.array.Array.index_mut (core.ops.index.IndexMutSlice
                              (core.slice.index.SliceIndexRangeToUsizeSlice Std.Usize))
                              dims { «end» := rank } = ok (sub, back) ∧
                            sub.length = rank.val ∧
                            ∀ d : Slice Std.Usize, d.length = rank.val →
                              (back d).val.take rank.val = d.val := by
                          have hdl : dims.to_slice.length = 1024 := by
                            simp [Array.to_slice, Slice.length]
                          obtain ⟨sub, backS, hix, hsubl, _, hbackS⟩ :=
                            rangeTo_index_mut_ok dims.to_slice rank (by omega)
                          refine ⟨sub, fun d => dims.from_slice (backS d), ?_, hsubl, fun d hd => ?_⟩
                          · simp [core.array.Array.index_mut, core.ops.index.IndexMutSlice, hix]
                          · obtain ⟨hbl, hbtake⟩ := hbackS d hd
                            have hb1024 : (backS d).val.length = 1024 := by
                              simpa [Slice.length, hdl] using hbl
                            dsimp only
                            rw [Array.from_slice_val dims (backS d) hb1024]
                            exact hbtake
                        obtain ⟨sub, back, hsub_ok, htake_len, hback_take⟩ := hsub_ex
                        rw [hsub_ok, bind_ok, uncurry_apply_pair]
                        obtain ⟨ro5, s2, hro5, hs2l, hro5v⟩ :=
                          catalog_read_usizes_final bytes entry.dims_start sub
                        rw [hro5, bind_ok, uncurry_apply_pair]
                        have hread_all :
                            NamedScan.readWords (entry.spatial.val + entry.extra_rank.val)
                              ((toBytes bytes).drop entry.dims_start.val) =
                            some (rawRec.fields.global ++ rawRec.fields.extra,
                                  (toBytes bytes).drop entry.next_at.val) := by
                          rw [readWords_add,
                            (readWords_eq_iff entry.spatial.val bytes entry.dims_start.val (by omega)).2 (by omega)]
                          rw [Option.bind_some, (readWords_eq_iff entry.extra_rank.val bytes
                            (entry.dims_start.val + 8 * entry.spatial.val) (by omega)).2 (by omega)]
                          simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq]
                          refine ⟨?_, by rw [hna_eq]; congr 1; omega⟩
                          simp only [rawRec, List.append_cancel_left_eq]
                          apply List.ext_getElem
                          · simp
                          · intro j hj1 hj2
                            simp only [List.getElem_map, List.getElem_range]
                            congr 1; omega
                        cases ro5 with
                        | none =>
                          simp only [core.option.Option.is_none, Option.isNone, ↓reduceIte, WP.spec_ok]
                          rw [htake_len, hrlv, hread_all] at hro5v
                          obtain ⟨x, hx, hxgt⟩ := hro5v
                          refine ⟨(fun h => by cases h), fun _ _ => ?_⟩
                          cases hdec : NamedScan.decodeFrom size.val tail.val rem.val st.val
                              ((toBytes bytes).drop a.val) with
                          | none => rw [hnone hdec]; trivial
                          | some rs =>
                            rw [(hiff rs).mp hdec]
                            rw [hk, NamedScan.decodeFrom, hre_raw] at hdec
                            simp only [Bind.bind, Pure.pure, Option.bind] at hdec
                            cases hnx : NamedScan.nextOffset size.val st.val rawRec with
                            | none => rw [hnx] at hdec; cases hdec
                            | some q =>
                              rw [hnx] at hdec; dsimp only at hdec
                              cases hrest : NamedScan.decodeFrom size.val tail.val k q
                                  ((toBytes bytes).drop entry.next_at.val) with
                              | none => rw [hrest] at hdec; cases hdec
                              | some rs' =>
                                rw [hrest] at hdec; simp only [Option.some.injEq] at hdec
                                subst hdec
                                intro hfit
                                have := hfit rawRec (List.mem_append_right _ List.mem_cons_self) x hx
                                omega
                        | some next_pos =>
                          simp only [core.option.Option.is_none, Option.isNone, Bool.false_eq_true, ↓reduceIte]
                          rw [htake_len, hrlv, hread_all] at hro5v
                          obtain ⟨_, _, hmap_eq⟩ := hro5v
                          simp only [Option.some.injEq, Prod.mk.injEq] at hmap_eq
                          obtain ⟨hs2_map, _⟩ := hmap_eq
                          obtain ⟨ne, hne, hnev⟩ := wp_spec_to_exists
                            (Usize.add_spec (x := entry.name_start) (y := entry.name_len)
                              (by have := slice_len_le_max bytes; omega))
                          have hnev' : ne.val = entry.name_start.val + entry.name_len.val := by omega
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
                          let dims1 : Array Std.Usize 1024#usize := back s2
                          have hdims1_take : dims1.val.take (entry.spatial.val + entry.extra_rank.val) = s2.val := by
                            rw [← hrlv]
                            exact hback_take s2 (hs2l.trans htake_len)
                          have hg_ix : ∃ gs, core.array.Array.index (core.ops.index.IndexSlice
                              (core.slice.index.SliceIndexRangeToUsizeSlice Std.Usize)) dims1
                              { «end» := entry.spatial } = ok gs ∧
                              gs.val = dims1.val.take entry.spatial.val := by
                            simp only [core.array.Array.index, core.ops.index.IndexSlice,
                              core.slice.index.Slice.index, core.slice.index.SliceIndexRangeToUsizeSlice.index,
                              Array.to_slice, Slice.from_val]
                            have hd1_1024 : dims1.val.length = 1024 := by simp
                            rw [ite_eq_left (by simp only [Slice.length, Slice.from_val, hd1_1024]; omega)]
                            exact ⟨_, rfl, by simp [List.slice, Slice.from_val]⟩
                          obtain ⟨gs, hgs_ok, hgs_val⟩ := hg_ix
                          have he_ix : ∃ es, core.array.Array.index (core.ops.index.IndexSlice
                              (core.slice.index.SliceIndexRangeUsizeSlice Std.Usize)) dims1
                              { start := entry.spatial, «end» := rank } = ok es ∧
                              es.val = (dims1.val.drop entry.spatial.val).take entry.extra_rank.val := by
                            simp only [core.array.Array.index, core.ops.index.IndexSlice,
                              core.slice.index.Slice.index, core.slice.index.SliceIndexRangeUsizeSlice.index,
                              Array.to_slice, Slice.from_val]
                            have hd1_1024 : dims1.val.length = 1024 := by simp
                            rw [ite_eq_left (by simp only [UScalar.le_equiv, Slice.length, Slice.from_val, hd1_1024, hrlv]; omega)]
                            exact ⟨_, rfl, by simp [List.slice, Slice.from_val, hrlv]⟩
                          obtain ⟨es, hes_ok, hes_val⟩ := he_ix
                          have hgsl : gs.length = entry.spatial.val := by
                            simp only [Slice.length, hgs_val, List.length_take]
                            have : dims1.val.length = 1024 := by simp
                            omega
                          have hesl : es.length = entry.extra_rank.val := by
                            simp only [Slice.length, hes_val, List.length_take, List.length_drop]
                            have : dims1.val.length = 1024 := by simp
                            omega
                          have hgs_map : gs.val.map (·.val) = rawRec.fields.global := by
                            have ht : gs.val = s2.val.take entry.spatial.val := by
                              rw [hgs_val, ← hdims1_take, List.take_take, Nat.min_eq_left (by omega)]
                            rw [ht, List.map_take, ← hs2_map, List.take_left' (by simp [rawRec])]
                          have hes_map : es.val.map (·.val) = rawRec.fields.extra := by
                            have ht : es.val = s2.val.drop entry.spatial.val := by
                              have h1 : (dims1.val.take (entry.spatial.val + entry.extra_rank.val)).drop entry.spatial.val =
                                  (dims1.val.drop entry.spatial.val).take entry.extra_rank.val := by
                                rw [List.drop_take, Nat.add_sub_cancel_left]
                              rw [hes_val, ← h1, hdims1_take]
                            rw [ht, List.map_drop, ← hs2_map, List.drop_left' (by simp [rawRec])]
                          have hw_u : (UScalar.cast .Usize entry.width).val = entry.width.val :=
                            cast_to_usize_val entry.width hw_fit
                          have hpo_u : (UScalar.cast .Usize entry.payload_offset).val = entry.payload_offset.val :=
                            cast_to_usize_val entry.payload_offset hpo_fit
                          have hrec_eq :
                              (⟨⟨toBytes ns, entry.typ.val, (UScalar.cast .Usize entry.width).val,
                                 gs.val.map (·.val), es.val.map (·.val)⟩,
                                (UScalar.cast .Usize entry.payload_offset).val⟩ : NamedScan.Record) = rawRec := by
                            simp only [rawRec, hnsb, hw_u, hpo_u, hgs_map, hes_map]
                          have hname_l : rawRec.fields.name.length = entry.name_len.val := by
                            simp only [rawRec, List.length_take, List.length_drop, toBytes_length]; omega
                          have hmeta_l : rawRec.fields.meta = ml.val := by
                            simp only [rawRec, NamedScan.Fields.meta, List.length_map, List.length_range]; omega
                          obtain ⟨oa, hoa, hoav⟩ := model.accept_ok sk ns entry.typ
                            (UScalar.cast .Usize entry.width) ml gs es (by rw [hgsl, hesl]; exact hmlv)
                          have hfields_eq :
                              (⟨toBytes ns, entry.typ.val, (UScalar.cast .Usize entry.width).val,
                                gs.val.map (·.val), es.val.map (·.val)⟩ : NamedScan.Fields) = rawRec.fields :=
                            congrArg NamedScan.Record.fields hrec_eq
                          rw [hfields_eq] at hoav
                          rw [hne, bind_ok, hns, bind_ok, hgs_ok, bind_ok, hes_ok, bind_ok, hoa, bind_ok]
                          cases oa with
                          | none =>
                            have hacc_none : NamedScan.acceptRecord rawRec.fields = none := by
                              simpa using hoav.symm
                            have hnx_none : NamedScan.nextOffset size.val st.val rawRec = none := by
                              have h := catalog_next_offset_final size st entry.name_len ml
                                (UScalar.cast .Usize entry.payload_offset) rawRec hname_l hmeta_l hpo_u.symm
                              rw [hacc_none] at h; exact h
                            rw [WP.spec_ok]
                            exact ⟨(fun h => by cases h),
                              fun _ _ => by rw [hfail_of_next_none hnx_none]; trivial⟩
                          | some payload =>
                            have hacc_some : NamedScan.acceptRecord rawRec.fields = some payload.val := by
                              simpa using hoav.symm
                            have hnx_spec := catalog_next_offset_final size st entry.name_len ml
                              (UScalar.cast .Usize entry.payload_offset) rawRec hname_l hmeta_l hpo_u.symm
                            rw [hacc_some] at hnx_spec
                            obtain ⟨onx, honx, honxv⟩ := hnx_spec payload rfl
                            dsimp only
                            rw [honx, bind_ok]
                            cases onx with
                            | none =>
                              rw [WP.spec_ok]
                              exact ⟨(fun h => by cases h),
                                fun _ _ => by rw [hfail_of_next_none honxv.symm]; trivial⟩
                            | some next_st =>
                              have hnx_some : NamedScan.nextOffset size.val st.val rawRec = some next_st.val :=
                                honxv.symm
                              obtain ⟨b, sk1, hpush, hpushv⟩ := model.push_ok sk ns entry.typ
                                (UScalar.cast .Usize entry.width) gs es
                                (UScalar.cast .Usize entry.payload_offset)
                              dsimp only
                              rw [hpush, bind_ok, uncurry_apply_pair]
                              cases b with
                              | false =>
                                simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                                exact ⟨(fun h => by cases h),
                                  fun hall _ => absurd (hall _ _ _ _ _ _ _ _ _ hpush) (by decide)⟩
                              | true =>
                                simp only [↓reduceIte]
                                obtain ⟨rem1, hrem1, hrem1v⟩ := wp_spec_to_exists
                                  (Usize.sub_spec (x := rem) (y := 1#usize) (by scalar_tac))
                                have hrem1v' : rem1.val = k := by
                                  simp only [UScalar.ofNatCore_val_eq] at hrem1v; omega
                                rw [hrem1, bind_ok, WP.spec_ok]
                                dsimp only
                                have hrec_fit : ∀ d ∈ rawRec.fields.global ++ rawRec.fields.extra,
                                    d ≤ Usize.max := by
                                  intro d hd
                                  rw [hs2_map, List.mem_map] at hd
                                  obtain ⟨u, _, rfl⟩ := hd; exact usize_val_le_max u
                                refine ⟨⟨hna_le, acc ++ [rawRec], ?_, ?_, ?_, ?_⟩, by omega⟩
                                · rw [hpushv rfl, hrec_eq, hrec, List.append_assoc]
                                · intro r' hr'
                                  rcases List.mem_append.mp hr' with h | h
                                  · exact hdone_fit r' h
                                  · rw [List.mem_singleton.mp h]; exact hrec_fit
                                · intro rs
                                  rw [List.append_assoc, List.singleton_append, ← hiff (rawRec :: rs),
                                    hk, NamedScan.decodeFrom, hre_raw]
                                  simp only [Bind.bind, Pure.pure, Option.bind, hnx_some, hrem1v']
                                  cases NamedScan.decodeFrom size.val tail.val k next_st.val
                                      ((toBytes bytes).drop entry.next_at.val) with
                                  | none => simp
                                  | some rs' => simp
                                · intro hn
                                  apply hnone
                                  rw [hk, NamedScan.decodeFrom, hre_raw]
                                  simp only [Bind.bind, Pure.pure, Option.bind, hnx_some, ← hrem1v', hn]
              · have hbad_nx : NamedScan.nextOffset size.val st.val rawRec = none := by
                  cases hnx : NamedScan.nextOffset size.val st.val rawRec with
                  | none => rfl
                  | some q =>
                    have hlay := (nextOffset_record_facts (usize_val_le_max size) hnx).1
                    obtain ⟨h1, h2, _⟩ := of_decide_eq_true hlay
                    simp only [rawRec, List.length_map, List.length_range] at h1 h2
                    exact absurd ⟨h1, h2⟩ hlay_ok
                cases hc1 : Usize.checked_add entry.spatial entry.extra_rank with
                | none =>
                  rw [WP.spec_ok]
                  exact ⟨(fun h => by cases h), fun _ _ => by rw [hfail_of_next_none hbad_nx]; trivial⟩
                | some n =>
                  dsimp only
                  cases hc2 : Usize.checked_mul n 8#usize with
                  | none =>
                    rw [WP.spec_ok]
                    exact ⟨(fun h => by cases h), fun _ _ => by rw [hfail_of_next_none hbad_nx]; trivial⟩
                  | some n1 =>
                    dsimp only
                    cases hc3 : Usize.checked_add 16#usize n1 with
                    | none =>
                      rw [WP.spec_ok]
                      exact ⟨(fun h => by cases h), fun _ _ => by rw [hfail_of_next_none hbad_nx]; trivial⟩
                    | some ml =>
                      dsimp only
                      obtain ⟨rl, hrl, hrlv⟩ := named_record_layout_spec entry.spatial entry.extra_rank ml
                      have hlf : NamedScan.recordLayout entry.spatial.val entry.extra_rank.val ml.val = false := by
                        unfold NamedScan.recordLayout
                        exact decide_eq_false (fun ⟨h1, h2, _⟩ => hlay_ok ⟨h1, h2⟩)
                      rw [hlf] at hrlv; simp only [Bool.false_eq_true, ↓reduceIte] at hrlv
                      cases rl with
                      | some _ => simp at hrlv
                      | none =>
                        rw [hrl, bind_ok, WP.spec_ok]
                        exact ⟨(fun h => by cases h), fun _ _ => by rw [hfail_of_next_none hbad_nx]; trivial⟩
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
`out.try_reserve_exact(count)` fails (`reserved = none`), `decode_catalog` returns `None` before
constructing `VecCatalogSink` or calling `decode_named_catalog`. When `try_reserve_exact(count)`
succeeds (`reserved = some ⟨S, inst, model, ⟨sink, _⟩⟩`), `decode_named_catalog` starts at byte 0
and container offset 32 with empty `sink` and returns `some (model.records sink')` on `true` and
`none` on `false`, matching `NamedScan.decodeCatalog`. -/
theorem decodeCatalog_final (bytes : Slice Std.U8) (count tail size : Std.Usize)
    (reserved : Option (Σ S : Type, Σ inst : CatalogDecodeSink S,
      Σ model : DecodeSinkModel inst, { sink : S // model.records sink = [] })) :
    ∃ wrapperRes : Option (List NamedScan.Record),
      match reserved with
      | none => wrapperRes = none
      | some ⟨_, inst, model, ⟨sink, _⟩⟩ =>
          ∃ okFlag sink',
            decode_named_catalog inst bytes count tail size sink = ok (okFlag, sink') ∧
            wrapperRes = (if okFlag then some (model.records sink') else none) ∧
            (∀ rs, wrapperRes = some rs →
              NamedScan.decodeCatalog (toBytes bytes) count.val tail.val size.val = some rs ∧
              RecordsFitUsize rs) ∧
            ((∀ s n t w g e o b s', inst.push_record s n t w g e o = ok (b, s') → b = true) →
              wrapperRes = none →
              match NamedScan.decodeCatalog (toBytes bytes) count.val tail.val size.val with
              | none => True
              | some rs => ¬ RecordsFitUsize rs) := by
  cases reserved with
  | none => exact ⟨none, rfl⟩
  | some pack =>
    rcases pack with ⟨S, inst, model, ⟨sink, hempty⟩⟩
    have h32 : (UScalar.cast .Usize NAMED_CONTAINER_BYTES).val = 32 := by
      have : NAMED_CONTAINER_BYTES.val = 32 := by unfold NAMED_CONTAINER_BYTES; rfl
      have hU := usize_max_ge
      rw [cast_to_usize_val _ (by omega), this]
    obtain ⟨okFlag, sink', hr, hsnd, hcmp⟩ := decodeFrom_final inst model bytes count 0#usize
      (UScalar.cast .Usize NAMED_CONTAINER_BYTES) tail size sink (by simp)
    refine ⟨if okFlag then some (model.records sink') else none, okFlag, sink', ?_, rfl, ?_, ?_⟩
    · unfold decode_named_catalog; simp only [lift, bind_ok]; exact hr
    · intro rs hres
      cases okFlag with
      | false => cases hres
      | true =>
        simp only [↓reduceIte, Option.some.injEq] at hres
        obtain ⟨rs0, hdec, hrec, hfit⟩ := hsnd rfl
        rw [hempty, List.nil_append] at hrec
        rw [← hres, hrec]
        unfold NamedScan.decodeCatalog
        rw [h32, show (0#usize).val = 0 from rfl, List.drop_zero] at hdec
        exact ⟨hdec, hfit⟩
    · intro hall hres
      cases okFlag with
      | true => cases hres
      | false =>
        have h := hcmp hall rfl
        unfold NamedScan.decodeCatalog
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
