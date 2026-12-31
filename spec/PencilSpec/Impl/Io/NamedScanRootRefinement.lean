import Aeneas
import PencilSpec.Algorithm.Io.IoControls
import PencilSpec.Algorithm.Io.IoSession.NamedScan
import PencilSpec.Algorithm.Io.IoSession.ScanContracts
import PencilSpec.Impl.MpiProtocolKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Io.IoCommon
import PencilSpec.Impl.Io.MpiProtocolKernelRefinement
import PencilSpec.Impl.Io.MpiOptionsAndCatalogRefinement
import PencilSpec.Impl.Io.NamedRecordRefinement
import PencilSpec.Impl.Io.NamedCatalogCodecRefinement

/-! Refinement of the named MPI root scanner (`named_mpi::scan_root`) for both `usize` widths:
`NamedScan.{inspect, scan, scanRoot}` and `ScanContracts.{scanStep, scanLoop}`. -/
namespace PencilSpec.Impl.Io.NamedScanRootRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Algorithm.Io.IoSession PencilSpec.Algorithm.Io.IoFormat
open PencilSpec.Algorithm.Io.IoControls (encodeNamedStatus)
open PencilSpec.Impl.MpiProtocolKernel PencilSpec.Impl.RefinementCommon PencilSpec.Impl.Io.IoCommon
open PencilSpec.Impl.Io.MpiProtocolKernelRefinement PencilSpec.Impl.Io.MpiOptionsAndCatalogRefinement
open PencilSpec.Impl.Io.NamedRecordRefinement PencilSpec.Impl.Io.NamedCatalogCodecRefinement

/-! ## Status words and scalar width bound -/

/-- The `u64` status word corresponding to a `NamedScan.ScanStatus`. -/
def scanStatusWord : NamedScan.ScanStatus → ℕ
  | .containerHeader => encodeNamedStatus .containerHeader
  | .metadataRead => encodeNamedStatus .metadataRead
  | .recordLimit => encodeNamedStatus .recordLimit
  | .unsupportedScalar code => encodeNamedStatus (.unsupportedScalar code)
  | .catalogBytes => encodeNamedStatus .catalogBytes
  | .decode => encodeNamedStatus .catalogEncoding
  | .agreement => encodeNamedStatus .allocation

private theorem status_container_header_val :
    STATUS_CONTAINER_HEADER.val = scanStatusWord .containerHeader := by
  have h := (encodeNamedStatus_final 0#u64).2
  simpa [scanStatusWord] using congrArg (·[0]!) h

private theorem status_record_limit_val :
    STATUS_RECORD_LIMIT.val = scanStatusWord .recordLimit := by
  have h := (encodeNamedStatus_final 0#u64).2
  simpa [scanStatusWord] using congrArg (·[2]!) h

private theorem status_metadata_read_val :
    STATUS_METADATA_READ.val = scanStatusWord .metadataRead := by
  have h := (encodeNamedStatus_final 0#u64).2
  simpa [scanStatusWord] using congrArg (·[3]!) h

private theorem status_allocation_ne_zero : STATUS_ALLOCATION ≠ 0#u64 := by
  have h := (encodeNamedStatus_final 0#u64).2
  have hv : STATUS_ALLOCATION.val = encodeNamedStatus .allocation := by
    simpa using congrArg (·[4]!) h
  intro heq
  rw [heq] at hv
  exact absurd hv (by decide)

private theorem status_metadata_read_ne_zero : STATUS_METADATA_READ ≠ 0#u64 := by
  have hv := status_metadata_read_val
  intro heq
  rw [heq] at hv
  exact absurd hv (by decide)

/-- Every scalar accepted by `NamedScan.checkRecord` (whether supported or retired) has
`width ≤ 16 ≤ Usize.max` on both 32-bit and 64-bit targets. -/
private theorem checkRecord_some_width_le_usize_max {f : NamedScan.Fields} {ml : ℕ}
    {pl : Option ℕ} {bytes : ℕ} {sup : Bool}
    (hcr : NamedScan.checkRecord f ml pl = some (bytes, sup)) :
    f.width ≤ Usize.max := by
  have hU := usize_max_ge
  unfold NamedScan.checkRecord NamedScan.checkedScalar at hcr
  cases hcp : PencilSpec.Spec.Io.IoPersistence.checkedPrefixProduct NamedScan.wordMax 1
      (f.global ++ f.extra) with
  | none =>
    rw [hcp] at hcr
    simp only [guard, Bind.bind, Pure.pure, Option.bind, failure] at hcr
    split_ifs at hcr
  | some elems =>
    rw [hcp] at hcr
    simp only [guard, Bind.bind, Pure.pure, Option.bind, failure] at hcr
    split_ifs at hcr with hlay hvn htw hall hkn
    · unfold scalarStatusImpl at hkn
      split_ifs at hkn with hs
      · revert hs
        match f.typ with
        | 5 | 7 | 9 | 10 | 11 | 12 =>
          simp [PencilSpec.Algorithm.Io.IoFormat.supported, List.lookup_cons]; omega
        | 0 | 1 | 2 | 3 | 4 | 6 | 8 | _ + 13 =>
          simp [PencilSpec.Algorithm.Io.IoFormat.supported, List.lookup_cons]
      · cases hret : PencilSpec.Algorithm.Io.IoFormat.retired.lookup f.typ with
        | none => rw [hret] at hkn; contradiction
        | some hist =>
          rw [hret] at hkn; dsimp only at hkn
          split_ifs at hkn with hne
          · contradiction
          · push Not at hne
            have hw : f.width = hist := hne rfl
            revert hret
            match f.typ with
            | 1 | 2 | 3 | 4 | 6 | 8 =>
              simp [PencilSpec.Algorithm.Io.IoFormat.retired, List.lookup_cons]; omega
            | 0 | 5 | 7 | 9 | 10 | 11 | 12 | _ + 13 =>
              simp [PencilSpec.Algorithm.Io.IoFormat.retired, List.lookup_cons]

/-- Whenever `NamedScan.recordLayout` is `false`, `NamedScan.checkRecord` returns `none`. -/
private theorem checkRecord_none_of_bad_layout {f : NamedScan.Fields} {ml : ℕ} {pl : Option ℕ}
    (h : NamedScan.recordLayout f.global.length f.extra.length ml = false) :
    NamedScan.checkRecord f ml pl = none := by
  unfold NamedScan.checkRecord
  simp [guard, Bind.bind, Pure.pure, Option.bind, failure, h]

/-! ## Parsing ranks from a record body (`parse_named_record_ranks`) -/

private theorem rangeFrom_index_ok {α : Type} (s : Slice α) (i : Std.Usize) (h : i.val ≤ s.length) :
    ∃ sub, core.slice.index.Slice.index
      (core.slice.index.SliceIndexRangeFromUsizeSlice α) s { start := i } = ok sub ∧
      sub.length = s.length - i.val ∧ sub.val = s.val.drop i.val := by
  simp only [core.slice.index.Slice.index, core.slice.index.SliceIndexRangeFromUsizeSlice.index]
  rw [ite_eq_left (by scalar_tac)]
  exact ⟨_, rfl, by simp [Slice.length], by simp⟩

private theorem rangeTo_index_ok {α : Type} (s : Slice α) (e : Std.Usize) (h : e.val ≤ s.length) :
    ∃ sub, core.slice.index.Slice.index
      (core.slice.index.SliceIndexRangeToUsizeSlice α) s { «end» := e } = ok sub ∧
      sub.length = e.val ∧ sub.val = s.val.take e.val := by
  simp only [core.slice.index.Slice.index, core.slice.index.SliceIndexRangeToUsizeSlice.index]
  rw [ite_eq_left (by scalar_tac)]
  exact ⟨_, rfl, by simp [Slice.length, Slice.from_val, List.slice]; omega,
    by simp [Slice.from_val, List.slice]⟩

private theorem range_index_ok {α : Type} (s : Slice α) (a b : Std.Usize)
    (hab : a.val ≤ b.val) (hb : b.val ≤ s.length) :
    ∃ sub, core.slice.index.Slice.index
      (core.slice.index.SliceIndexRangeUsizeSlice α) s { start := a, «end» := b } = ok sub ∧
      sub.length = b.val - a.val ∧ sub.val = (s.val.drop a.val).take (b.val - a.val) := by
  simp only [core.slice.index.Slice.index, core.slice.index.SliceIndexRangeUsizeSlice.index]
  rw [ite_eq_left (by scalar_tac)]
  refine ⟨_, rfl, ?_, by simp [Slice.from_val, List.slice]⟩
  simp only [Slice.length, Slice.from_val, List.slice, List.length_take, List.length_drop] at hb ⊢
  omega

private theorem rangeTo_index_mut_ok' {α : Type} (s : Slice α) (e : Std.Usize) (h : e.val ≤ s.length) :
    ∃ sub back, core.slice.index.Slice.index_mut
      (core.slice.index.SliceIndexRangeToUsizeSlice α) s { «end» := e } = ok (sub, back) ∧
      sub.length = e.val ∧ sub.val = s.val.take e.val ∧
      ∀ d : Slice α, d.length = e.val →
        (back d).length = s.length ∧ (back d).val.take e.val = d.val := by
  simp only [core.slice.index.Slice.index_mut, core.slice.index.SliceIndexRangeToUsizeSlice.index_mut]
  rw [ite_eq_left (by scalar_tac)]
  refine ⟨_, _, rfl, by simp [Slice.length, Slice.from_val, List.slice]; omega,
    by simp [Slice.from_val, List.slice], fun d hd => ?_⟩
  have hdl : d.val.length = e.val := hd
  refine ⟨by simp [Slice.length, Slice.from_val, List.setSlice!, hdl], ?_⟩
  simpa [Slice.from_val] using take_setSlice s.val d.val 0 e.val hdl (by simp only [Slice.length] at h; omega)

private theorem read_u64_le_spec' (s : Slice Std.U8) (o : Std.Usize) :
    ∃ r, read_u64_le s o = ok r ∧
      match r with
      | none => s.length < o.val + 8
      | some w => o.val + 8 ≤ s.length ∧ w.val = wordAt s.val o.val := by
  obtain ⟨r, hr, hv⟩ := read_u64_le_spec s o
  refine ⟨r, hr, ?_⟩
  cases r with
  | none =>
    by_contra h
    push Not at h
    simp [h] at hv
  | some w =>
    by_cases h : o.val + 8 ≤ s.length
    · simp only [h, ↓reduceIte, Option.map_some, Option.some.injEq] at hv
      exact ⟨h, hv⟩
    · simp [h] at hv

private theorem wordAt_drop (xs : List Std.U8) (a b : ℕ) :
    wordAt (xs.drop a) b = wordAt xs (a + b) := by
  simp [wordAt, List.getElem?_drop, Nat.add_assoc]

private theorem parse_named_record_ranks_spec (buf : Slice Std.U8) (nl ml : Std.Usize)
    (n e : ℕ) (hlen : buf.length = nl.val + ml.val)
    (hn : nl.val + 8 ≤ buf.length →
      wordAt buf.val nl.val = n ∨ (1024 < n ∧ 1024 < wordAt buf.val nl.val))
    (he : nl.val + 16 ≤ buf.length →
      wordAt buf.val (nl.val + 8) = e ∨ (1024 < e ∧ 1024 < wordAt buf.val (nl.val + 8))) :
    ∃ r, parse_named_record_ranks buf nl ml = ok r ∧
      match r with
      | none => NamedScan.recordLayout n e ml.val = false
      | some (nr, er, rank) =>
          NamedScan.recordLayout n e ml.val = true ∧
          nr.val = n ∧ er.val = e ∧ rank.val = n + e ∧ n + e ≤ 1024 := by
  have hU := usize_max_ge
  have hmaxR : MAX_PROTOCOL_RANK.val = 1024 := by unfold MAX_PROTOCOL_RANK; rfl
  unfold parse_named_record_ranks
  have hnl_le : ¬ nl > buf.len := by scalar_tac
  simp only [hnl_le, ↓reduceIte]
  obtain ⟨m, hm, hml, hmv⟩ := rangeFrom_index_ok buf nl (by omega)
  rw [hm, bind_ok]
  obtain ⟨r0, hr0, hr0v⟩ := read_u64_le_spec' m 0#usize
  rw [hr0, bind_ok]
  cases r0 with
  | none =>
    refine ⟨none, rfl, ?_⟩
    unfold NamedScan.recordLayout
    exact decide_eq_false (fun ⟨_, _, hEq⟩ => by simp only [UScalar.ofNatCore_val_eq] at hr0v; omega)
  | some x =>
    obtain ⟨hx_len, hx_val⟩ := hr0v
    have h8 : nl.val + 8 ≤ buf.length := by simp only [UScalar.ofNatCore_val_eq] at hx_len; omega
    have hx_w : x.val = wordAt buf.val nl.val := by
      rw [hx_val, hmv, wordAt_drop]; simp
    have hx_rel := hn h8
    by_cases hx_pos : x > 0#u64
    · simp only [hx_pos, ↓reduceIte, lift, bind_ok]
      by_cases hx_le : x ≤ UScalar.cast .U64 MAX_PROTOCOL_RANK
      · simp only [hx_le, ↓reduceIte]
        have hx_1024 : x.val ≤ 1024 := by
          have : x.val ≤ (UScalar.cast .U64 MAX_PROTOCOL_RANK).val := hx_le
          rw [cast_u64_val, hmaxR] at this; exact this
        have hx_n : x.val = n := by rcases hx_rel with h | ⟨_, hgt⟩ <;> omega
        have hnr_val : (UScalar.cast .Usize x).val = n := by
          rw [cast_to_usize_val x (by omega), hx_n]
        obtain ⟨r1, hr1, hr1v⟩ := read_u64_le_spec' m 8#usize
        rw [hr1, bind_ok]
        cases r1 with
        | none =>
          refine ⟨none, rfl, ?_⟩
          unfold NamedScan.recordLayout
          exact decide_eq_false (fun ⟨_, _, hEq⟩ => by simp only [UScalar.ofNatCore_val_eq] at hr1v; omega)
        | some x1 =>
          obtain ⟨hx1_len, hx1_val⟩ := hr1v
          have h16 : nl.val + 16 ≤ buf.length := by simp only [UScalar.ofNatCore_val_eq] at hx1_len; omega
          have hx1_w : x1.val = wordAt buf.val (nl.val + 8) := by
            rw [hx1_val, hmv, wordAt_drop]; rfl
          have hx1_rel := he h16
          by_cases hx1_le : x1 ≤ UScalar.cast .U64 MAX_PROTOCOL_RANK
          · simp only [hx1_le, ↓reduceIte]
            have hx1_1024 : x1.val ≤ 1024 := by
              have : x1.val ≤ (UScalar.cast .U64 MAX_PROTOCOL_RANK).val := hx1_le
              rw [cast_u64_val, hmaxR] at this; exact this
            have hx1_e : x1.val = e := by rcases hx1_rel with h | ⟨_, hgt⟩ <;> omega
            have her_val : (UScalar.cast .Usize x1).val = e := by
              rw [cast_to_usize_val x1 (by omega), hx1_e]
            obtain ⟨rl, hrl, hrlv⟩ := named_record_layout_spec
              (UScalar.cast .Usize x) (UScalar.cast .Usize x1) ml
            rw [hrl, bind_ok]
            rw [hnr_val, her_val] at hrlv
            cases hlay : NamedScan.recordLayout n e ml.val with
            | false =>
              rw [hlay] at hrlv; simp only [Bool.false_eq_true, ↓reduceIte] at hrlv
              cases rl with
              | some _ => simp at hrlv
              | none => exact ⟨none, rfl, rfl⟩
            | true =>
              rw [hlay] at hrlv; simp only [↓reduceIte] at hrlv
              cases rl with
              | none => simp at hrlv
              | some rank =>
                simp only [Option.map_some, Option.some.injEq] at hrlv
                obtain ⟨_, hsum, _⟩ := of_decide_eq_true hlay
                exact ⟨some (UScalar.cast .Usize x, UScalar.cast .Usize x1, rank), rfl,
                  rfl, hnr_val, her_val, hrlv, hsum⟩
          · simp only [hx1_le, ↓reduceIte]
            have hx1_gt : 1024 < x1.val := by
              have : ¬ x1.val ≤ (UScalar.cast .U64 MAX_PROTOCOL_RANK).val := hx1_le
              rw [cast_u64_val, hmaxR] at this; omega
            have he_gt : 1024 < e := by rcases hx1_rel with h | ⟨hgt, _⟩ <;> omega
            refine ⟨none, rfl, ?_⟩
            unfold NamedScan.recordLayout
            exact decide_eq_false (fun ⟨_, hsum, _⟩ => by omega)
      · simp only [hx_le, ↓reduceIte]
        have hx_gt : 1024 < x.val := by
          have : ¬ x.val ≤ (UScalar.cast .U64 MAX_PROTOCOL_RANK).val := hx_le
          rw [cast_u64_val, hmaxR] at this; omega
        have hn_gt : 1024 < n := by rcases hx_rel with h | ⟨hgt, _⟩ <;> omega
        refine ⟨none, rfl, ?_⟩
        unfold NamedScan.recordLayout
        exact decide_eq_false (fun ⟨_, hsum, _⟩ => by omega)
    · simp only [hx_pos, ↓reduceIte]
      have hx0 : x.val = 0 := by have : ¬ 0 < x.val := hx_pos; omega
      have hn0 : n = 0 := by rcases hx_rel with h | ⟨_, hgt⟩ <;> omega
      refine ⟨none, rfl, ?_⟩
      unfold NamedScan.recordLayout
      exact decide_eq_false (fun ⟨hpos, _, _⟩ => by omega)

/-! ## Host model (`RootScanHost`) -/

/-- Callback glue for `RootScanHost`: connects `NamedScanHost` callbacks to a `NamedScan.Container`
`c`, tracking the accepted record list, currently buffered body slice, current candidate offset,
and staged allocation outcomes (`bodyAllocOk`, `dimsAllocOk`, `indexAllocOk`). -/
structure ScanHostModel {H : Type} (inst : NamedScanHost H) (c : NamedScan.Container)
    (commit_marker : Std.U64) where
  accepted : H → List NamedScan.Record
  bodySlice : H → Slice Std.U8
  atPos : H → ℕ
  bodyAllocOk : H → Std.Usize → Bool
  dimsAllocOk : H → Std.Usize → Bool
  indexAllocOk : H → Bool
  record_body_eq : ∀ h, inst.record_body h = ok (bodySlice h)
  read_container_header_ok : ∀ h buf,
    ∃ h' hdr, inst.read_container_header h buf = ok (c.headerRead, h', hdr) ∧
      accepted h' = accepted h ∧
      (c.headerRead = true →
        c.headerValid = decide ((hdr.val.take 8).map (·.val) = namedMagic ∧
          wordAt hdr.val 8 = 4 ∧ wordAt hdr.val 16 = 32 ∧ wordAt hdr.val 24 = 0))
  read_record_header_ok : ∀ h (p : Std.Usize) buf,
    let a := c.atOffset p.val
    ∃ h' rh, inst.read_record_header h p buf = ok (a.headerRead, h', rh) ∧
      accepted h' = accepted h ∧ atPos h' = p.val ∧
      (a.headerRead = true →
        a.magicVersionOk = decide ((rh.val.take 8).map (·.val) = recordMagic ∧
          wordAt rh.val 8 = 4) ∧
        a.reserved = wordAt rh.val 64 ∧
        a.fields.name.length = wordAt rh.val 16 ∧
        a.metadataLen = wordAt rh.val 24 ∧
        a.payload = wordAt rh.val 32 ∧
        a.total = wordAt rh.val 40 ∧
        a.fields.typ = wordAt rh.val 48 ∧
        a.fields.width = wordAt rh.val 56)
  read_record_body_ok : ∀ h (off len : Std.Usize),
    let p := atPos h
    let a := c.atOffset p
    off.val = p + 72 → len.val = a.fields.name.length + a.metadataLen →
    let status : Std.U64 :=
      if !bodyAllocOk h len then STATUS_ALLOCATION
      else if !a.bodyRead then STATUS_METADATA_READ
      else 0#u64
    ∃ h', inst.read_record_body h off len = ok (status, h') ∧
      accepted h' = accepted h ∧ atPos h' = p ∧
      (status = 0#u64 →
        (bodySlice h').length = len.val ∧
        (toBytes (bodySlice h')).take a.fields.name.length = a.fields.name ∧
        (a.fields.name.length + 8 ≤ (bodySlice h').length →
          wordAt (bodySlice h').val a.fields.name.length = a.fields.global.length ∨
            (1024 < a.fields.global.length ∧
              1024 < wordAt (bodySlice h').val a.fields.name.length)) ∧
        (a.fields.name.length + 16 ≤ (bodySlice h').length →
          wordAt (bodySlice h').val (a.fields.name.length + 8) = a.fields.extra.length ∨
            (1024 < a.fields.extra.length ∧
              1024 < wordAt (bodySlice h').val (a.fields.name.length + 8))) ∧
        (NamedScan.recordLayout a.fields.global.length a.fields.extra.length a.metadataLen = true →
          NamedScan.readWords (a.fields.global.length + a.fields.extra.length)
            ((toBytes (bodySlice h')).drop (a.fields.name.length + 16)) =
              some (a.fields.global ++ a.fields.extra, [])))
  seen_name_ok : ∀ h (nl : Std.Usize),
    inst.seen_name h nl =
      ok (decide (((toBytes (bodySlice h)).take nl.val) ∈ (accepted h).map (·.fields.name)))
  prepare_dims_ok : ∀ h (rank : Std.Usize),
    ∃ h', inst.prepare_dims h rank = ok (dimsAllocOk h rank, h') ∧
      accepted h' = accepted h ∧ atPos h' = atPos h ∧ bodySlice h' = bodySlice h
  check_record_ok : ∀ h (nl : Std.Usize) (typ : Std.U64) (width ml pl : Std.Usize)
      (global extra : Slice Std.Usize),
    ∃ r, inst.check_record h nl typ width ml pl global extra = ok r ∧
      (r.map fun s => s == .Supported) =
        (NamedScan.checkRecord
          ⟨(toBytes (bodySlice h)).take nl.val, typ.val, width.val,
            global.val.map (·.val), extra.val.map (·.val)⟩
          ml.val (some pl.val)).map Prod.snd
  read_commit_marker_ok : ∀ h (off : Std.Usize) buf,
    let p := atPos h
    let a := c.atOffset p
    off.val + 8 = p + a.total →
    ∃ h' m, inst.read_commit_marker h off buf = ok (a.markerRead, h', m) ∧
      accepted h' = accepted h ∧ atPos h' = p ∧ bodySlice h' = bodySlice h ∧
      (a.markerRead = true → decide (core.num.U64.from_le_bytes m = commit_marker) = a.committed)
  push_record_ok : ∀ h (nl : Std.Usize) (typ : Std.U64) (width : Std.Usize)
      (global extra : Slice Std.Usize) (payload_offset : Std.Usize),
    ∃ h', inst.push_record h nl typ width global extra payload_offset =
        ok (indexAllocOk h, h') ∧
      (indexAllocOk h = true →
        accepted h' = accepted h ++
          [⟨⟨(toBytes (bodySlice h)).take nl.val, typ.val, width.val,
              global.val.map (·.val), extra.val.map (·.val)⟩, payload_offset.val⟩])

/-- Every dimension in every candidate of `c` fits `usize` (automatic on 64-bit for valid records,
since `u64` words satisfy `d ≤ wordMax = Usize.max`). -/
def ContainerFitsUsize (c : NamedScan.Container) : Prop :=
  ∀ p, ∀ d ∈ (c.atOffset p).fields.global ++ (c.atOffset p).fields.extra, d ≤ Usize.max

/-- All three host-side allocation gates succeed (`BodyAllocation`, `DimensionsAllocation`,
`IndexAllocation`). -/
def NoAllocFailure {H : Type} {inst : NamedScanHost H} {c : NamedScan.Container}
    {cm : Std.U64} (model : ScanHostModel inst c cm) : Prop :=
  (∀ h len, model.bodyAllocOk h len = true) ∧
  (∀ h rank, model.dimsAllocOk h rank = true) ∧
  (∀ h, model.indexAllocOk h = true)

/-! ## `NamedScan.inspect` -/

/-- **`NamedScan.inspect`**: `named_scan_inspect` refines `NamedScan.inspect` stage by stage.
When `bodyAllocOk` and `dimsAllocOk` hold and the candidate's dimensions fit `usize`, its outcome
matches `NamedScan.inspect` exactly (on `Stop`, `Fail`, and `Advance`, with the accepted record's
dimensions stored in `dims'`); when a host allocation fails at its stage, it returns the staged
`STATUS_ALLOCATION` or `STATUS_DIMENSIONS_ALLOCATION` failure before running later stages. -/
theorem inspect_final {H : Type} (inst : NamedScanHost H) {c : NamedScan.Container}
    {commit_marker : Std.U64} (model : ScanHostModel inst c commit_marker)
    (host : H) (size p : Std.Usize) (dims : Slice Std.Usize)
    (hsize : size.val = c.size) (hdims : 1024 ≤ dims.length)
    (hfit : ∀ d ∈ (c.atOffset p.val).fields.global ++ (c.atOffset p.val).fields.extra, d ≤ Usize.max) :
    ∃ out host' dims',
      named_scan_inspect inst host size p commit_marker dims = ok (out, host', dims') ∧
      model.accepted host' = model.accepted host ∧
      dims'.length = dims.length ∧
      let seen := ((model.accepted host).map (·.fields.name)).reverse
      match out with
      | .Stop =>
          NamedScan.inspect c seen p.val = .stop
      | .Fail st =>
          (∃ e, NamedScan.inspect c seen p.val = .fail e ∧ st.val = scanStatusWord e) ∨
          (st = STATUS_ALLOCATION ∧ ∃ h1 len, model.bodyAllocOk h1 len = false) ∨
          (st = STATUS_DIMENSIONS_ALLOCATION ∧ ∃ h2 rank, model.dimsAllocOk h2 rank = false)
      | .Advance nl typ width sp er po next =>
          sp.val + er.val ≤ dims'.length ∧
          let nm := (toBytes (model.bodySlice host')).take nl.val
          let g := (dims'.val.take sp.val).map (·.val)
          let e := ((dims'.val.drop sp.val).take er.val).map (·.val)
          NamedScan.inspect c seen p.val =
            .advance ⟨⟨nm, typ.val, width.val, g, e⟩, po.val⟩ next.val := by
  have hU := usize_max_ge
  have h72 : (UScalar.cast .Usize NAMED_RECORD_HEADER_BYTES).val = 72 := by
    have : NAMED_RECORD_HEADER_BYTES.val = 72 := by unfold NAMED_RECORD_HEADER_BYTES; rfl
    rw [cast_to_usize_val _ (by omega), this]
  set seen := ((model.accepted host).map (·.fields.name)).reverse
  set a := c.atOffset p.val
  unfold named_scan_inspect
  by_cases hpgt : p > size
  · simp only [hpgt, ↓reduceIte]
    refine ⟨.Stop, host, dims, rfl, rfl, rfl, ?_⟩
    unfold NamedScan.inspect
    have hlt : c.size - p.val < 72 := by have : size.val < p.val := hpgt; omega
    simp [hlt]
  · simp only [hpgt, ↓reduceIte]
    have hple : p.val ≤ size.val := by scalar_tac
    obtain ⟨rem, hrem, hremv⟩ := wp_spec_to_exists (Usize.sub_spec (x := size) (y := p) (by scalar_tac))
    have hremv' : rem.val = c.size - p.val := by omega
    rw [hrem, bind_ok]
    simp only [lift, bind_ok]
    by_cases hshort : rem < UScalar.cast .Usize NAMED_RECORD_HEADER_BYTES
    · simp only [hshort, ↓reduceIte]
      refine ⟨.Stop, host, dims, rfl, rfl, rfl, ?_⟩
      unfold NamedScan.inspect
      have hlt : c.size - p.val < 72 := by
        have : rem.val < (UScalar.cast .Usize NAMED_RECORD_HEADER_BYTES).val := hshort; omega
      simp [hlt]
    · simp only [hshort, ↓reduceIte]
      have hge72 : ¬ c.size - p.val < 72 := by
        have : ¬ rem.val < (UScalar.cast .Usize NAMED_RECORD_HEADER_BYTES).val := hshort; omega
      obtain ⟨h1, rh1, hrh, h1acc, h1pos, h1f⟩ :=
        model.read_record_header_ok host p (Array.repeat 72#usize 0#u8)
      rw [hrh, bind_ok, uncurry_apply_pair, uncurry_apply_pair]
      cases hHR : a.headerRead with
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        refine ⟨.Fail STATUS_METADATA_READ, h1, dims, rfl, h1acc, rfl, .inl ⟨.metadataRead, ?_, status_metadata_read_val⟩⟩
        unfold NamedScan.inspect
        simp [hge72, a, hHR]
      | true =>
        simp only [↓reduceIte]
        obtain ⟨hmv, hres, hnm, hml, hpl, htot, htyp, hwid⟩ := h1f hHR
        obtain ⟨ro, hro, hro_iff, hro_some⟩ := parse_named_record_header_refines_validHeader
          rh1 p size a hmv hres hnm hml hpl htot
        rw [hro, bind_ok]
        cases ro with
        | none =>
          have hnv : ¬ NamedScan.validHeader c.size p.val a := by
            rw [← hsize, ← hro_iff]; simp
          refine ⟨.Stop, h1, dims, rfl, h1acc, rfl, ?_⟩
          unfold NamedScan.inspect
          simp [hge72, a, hHR, hnv]
        | some hdr =>
          have hvh : NamedScan.validHeader c.size p.val a := by
            rw [← hsize, ← hro_iff]; simp
          have htup := hro_some hdr rfl
          simp only [headerTuple, Prod.mk.injEq] at htup
          obtain ⟨hnl_eq, hml_eq, hpl_eq, hend_eq, hbl_eq⟩ := htup
          have ⟨_, _, _, _, _, hfits, _, htot_eq⟩ := hvh
          have hp72_le : p.val + 72 ≤ Usize.max := by
            have := usize_val_le_max size; omega
          obtain ⟨off, hoff, hoffv⟩ := wp_spec_to_exists
            (Usize.add_spec (x := p) (y := UScalar.cast .Usize NAMED_RECORD_HEADER_BYTES) (by omega))
          have hoffv' : off.val = p.val + 72 := by omega
          simp only [hoff, bind_ok]
          obtain ⟨h2, hrb, h2acc, h2pos, h2body⟩ :=
            model.read_record_body_ok h1 off hdr.body_len (by rw [h1pos]; exact hoffv')
              (by rw [h1pos]; exact hbl_eq)
          rw [h1pos] at hrb h2pos h2body
          rw [hrb, bind_ok, uncurry_apply_pair]
          cases hba : model.bodyAllocOk h1 hdr.body_len with
          | false =>
            simp only [Bool.not_false, ↓reduceIte, bne_iff_ne, ne_eq,
              status_allocation_ne_zero, not_false_eq_true]
            exact ⟨.Fail STATUS_ALLOCATION, h2, dims, rfl, h2acc.trans h1acc, rfl,
              .inr (.inl ⟨rfl, h1, hdr.body_len, hba⟩)⟩
          | true =>
            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
            cases hBR : a.bodyRead with
            | false =>
              simp only [Bool.not_false, ↓reduceIte, bne_iff_ne, ne_eq,
                status_metadata_read_ne_zero, not_false_eq_true]
              refine ⟨.Fail STATUS_METADATA_READ, h2, dims, rfl, h2acc.trans h1acc, rfl,
                .inl ⟨.metadataRead, ?_, status_metadata_read_val⟩⟩
              unfold NamedScan.inspect
              simp [hge72, a, hHR, hvh, hBR]
            | true =>
              simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, bne_self_eq_false]
              obtain ⟨hbody_len, hbody_nm, hbody_gn, hbody_en, hbody_dims⟩ :=
                h2body (by simp [hba, a, hBR])
              rw [model.record_body_eq h2, bind_ok]
              have hlen_eq : (model.bodySlice h2).len = hdr.body_len := by
                apply UScalar.eq_of_val_eq; rw [Slice.len_val, hbody_len]
              simp only [hlen_eq, bne_self_eq_false]
              rw [model.seen_name_ok h2 hdr.name_len, bind_ok]
              have hnm_eq : (toBytes (model.bodySlice h2)).take hdr.name_len.val = a.fields.name := by
                rw [hnl_eq]; exact hbody_nm
              have hseen_iff : (a.fields.name ∈ (model.accepted h2).map (·.fields.name)) ↔
                  (a.fields.name ∈ seen) := by
                rw [h2acc, h1acc]; simp [seen]
              by_cases hdup : a.fields.name ∈ seen
              · have hmem : decide ((toBytes (model.bodySlice h2)).take hdr.name_len.val ∈
                    (model.accepted h2).map (·.fields.name)) = true := by
                  rw [hnm_eq]; exact decide_eq_true (hseen_iff.mpr hdup)
                simp only [hmem, ↓reduceIte]
                refine ⟨.Stop, h2, dims, rfl, h2acc.trans h1acc, rfl, ?_⟩
                unfold NamedScan.inspect
                simp [hge72, a, hHR, hvh, hBR, hdup]
              · have hmem : decide ((toBytes (model.bodySlice h2)).take hdr.name_len.val ∈
                    (model.accepted h2).map (·.fields.name)) = false := by
                  rw [hnm_eq]; exact decide_eq_false (fun h => hdup (hseen_iff.mp h))
                simp only [hmem, Bool.false_eq_true, ↓reduceIte]
                obtain ⟨rr, hrr, hrrv⟩ := parse_named_record_ranks_spec (model.bodySlice h2)
                  hdr.name_len hdr.metadata_len a.fields.global.length a.fields.extra.length
                  (by rw [hbody_len, hbl_eq, hnl_eq, hml_eq])
                  (by rw [hnl_eq]; exact hbody_gn)
                  (by rw [hnl_eq]; exact hbody_en)
                rw [hrr, bind_ok]
                cases rr with
                | none =>
                  rw [hml_eq] at hrrv
                  have hcr_none := checkRecord_none_of_bad_layout (pl := some a.payload) hrrv
                  refine ⟨.Stop, h2, dims, rfl, h2acc.trans h1acc, rfl, ?_⟩
                  unfold NamedScan.inspect
                  simp [hge72, a, hHR, hvh, hBR, hdup, hcr_none]
                | some ranks =>
                  obtain ⟨nr, er, rank⟩ := ranks
                  obtain ⟨hlay_t, hnr_eq, her_eq, hrank_eq, hrank_1024⟩ := hrrv
                  rw [hml_eq] at hlay_t
                  simp only [uncurry_apply_pair]
                  have hrank_le : ¬ rank > dims.len := by scalar_tac
                  simp only [hrank_le, ↓reduceIte]
                  obtain ⟨h3, hpd, h3acc, h3pos, h3body⟩ := model.prepare_dims_ok h2 rank
                  rw [hpd, bind_ok, uncurry_apply_pair]
                  cases hda : model.dimsAllocOk h2 rank with
                  | false =>
                    simp only [Bool.false_eq_true, ↓reduceIte]
                    exact ⟨.Fail STATUS_DIMENSIONS_ALLOCATION, h3, dims, rfl,
                      h3acc.trans (h2acc.trans h1acc), rfl,
                      .inr (.inr ⟨rfl, h2, rank, hda⟩)⟩
                  | true =>
                    simp only [↓reduceIte]
                    rw [model.record_body_eq h3, h3body, bind_ok]
                    obtain ⟨ms, hms, hmsl, hmsv⟩ := rangeFrom_index_ok (model.bodySlice h2)
                      hdr.name_len (by rw [hbody_len, hbl_eq, hnl_eq]; omega)
                    rw [hms, bind_ok]
                    obtain ⟨sub, back, hix, hsubl, _, hback⟩ :=
                      rangeTo_index_mut_ok' dims rank (by omega)
                    rw [hix, bind_ok, uncurry_apply_pair]
                    obtain ⟨ro2, s4, hro2, hs4l, hro2v⟩ := catalog_read_usizes_final ms 16#usize sub
                    rw [hro2, bind_ok, uncurry_apply_pair]
                    have hms_drop : (toBytes ms).drop (16#usize).val =
                        (toBytes (model.bodySlice h2)).drop (a.fields.name.length + 16) := by
                      simp only [toBytes, hmsv, List.map_drop, List.drop_drop, hnl_eq,
                        UScalar.ofNatCore_val_eq]
                    have hsub_eq : sub.length = a.fields.global.length + a.fields.extra.length := by
                      omega
                    have hdims_words := hbody_dims hlay_t
                    cases ro2 with
                    | none =>
                      rw [hsub_eq, hms_drop, hdims_words] at hro2v
                      obtain ⟨d, hd, hgt⟩ := hro2v
                      exact absurd (hfit d hd) (by omega)
                    | some next2 =>
                      obtain ⟨_, _, hread_s4⟩ := hro2v
                      rw [hsub_eq, hms_drop, hdims_words] at hread_s4
                      simp only [Option.some.injEq, Prod.mk.injEq] at hread_s4
                      obtain ⟨hs4_map, _⟩ := hread_s4
                      simp only [core.option.Option.is_none, Option.isNone, Bool.false_eq_true, ↓reduceIte]
                      obtain ⟨r_typ, hr_typ, hr_typv⟩ := read_u64_le_spec' rh1.to_slice 48#usize
                      rw [hr_typ, bind_ok]
                      cases r_typ with
                      | none =>
                        simp only [Array.to_slice, Slice.length, Slice.from_val,
                          UScalar.ofNatCore_val_eq] at hr_typv
                        have : rh1.val.length = 72 := by simp
                        omega
                      | some x_typ =>
                        have hx_typ_val : x_typ.val = a.fields.typ := by
                          rw [hr_typv.2, Array.val_to_slice, htyp]; rfl
                        obtain ⟨r_wid, hr_wid, hr_widv⟩ := read_u64_le_spec' rh1.to_slice 56#usize
                        simp only [hr_wid, bind_ok]
                        cases r_wid with
                        | none =>
                          simp only [Array.to_slice, Slice.length, Slice.from_val,
                            UScalar.ofNatCore_val_eq] at hr_widv
                          have : rh1.val.length = 72 := by simp
                          omega
                        | some x_wid =>
                          have hx_wid_val : x_wid.val = a.fields.width := by
                            rw [hr_widv.2, Array.val_to_slice, hwid]; rfl
                          obtain ⟨hbl', hbtake⟩ := hback s4 (by omega)
                          by_cases hwid_fit : x_wid ≤ UScalar.cast .U64 core.num.Usize.MAX
                          · simp only [hwid_fit, ↓reduceIte]
                            have hwid_u : x_wid.val ≤ Usize.max := by
                              have := cast_u64_usize_max
                              have : x_wid.val ≤ (UScalar.cast .U64 core.num.Usize.MAX).val := hwid_fit
                              omega
                            have hwid_cast : (UScalar.cast .Usize x_wid).val = a.fields.width := by
                              rw [cast_to_usize_val x_wid hwid_u, hx_wid_val]
                            obtain ⟨gs, hgs, _, hgsv⟩ :=
                              rangeTo_index_ok (back s4) nr (by omega)
                            obtain ⟨es, hes, _, hesv⟩ :=
                              range_index_ok (back s4) nr rank (by omega) (by omega)
                            rw [hgs, bind_ok, hes, bind_ok]
                            have hgs_eq : gs.val.map (·.val) = a.fields.global := by
                              rw [hgsv]
                              have ht : (back s4).val.take nr.val = s4.val.take nr.val := by
                                rw [← hbtake, List.take_take, Nat.min_eq_left (by omega)]
                              rw [ht, List.map_take, hs4_map.symm, hnr_eq, List.take_left]
                            have hes_eq : es.val.map (·.val) = a.fields.extra := by
                              rw [hesv]
                              have hsub_rank : rank.val - nr.val = er.val := by omega
                              rw [hsub_rank]
                              have ht : ((back s4).val.drop nr.val).take er.val =
                                  s4.val.drop nr.val := by
                                have h1 : ((back s4).val.take (nr.val + er.val)).drop nr.val =
                                    ((back s4).val.drop nr.val).take er.val := by
                                  rw [List.drop_take, Nat.add_sub_cancel_left]
                                rw [← h1, show nr.val + er.val = rank.val by omega, hbtake]
                              rw [ht, List.map_drop, hs4_map.symm, hnr_eq, List.drop_left]
                            obtain ⟨ocr, hocr, hocrv⟩ := model.check_record_ok h3 hdr.name_len
                              x_typ (UScalar.cast .Usize x_wid) hdr.metadata_len hdr.payload_len gs es
                            rw [hocr, bind_ok]
                            have hfields_eq :
                                (⟨(toBytes (model.bodySlice h3)).take hdr.name_len.val,
                                  x_typ.val, (UScalar.cast .Usize x_wid).val,
                                  gs.val.map (·.val), es.val.map (·.val)⟩ : NamedScan.Fields) =
                                a.fields := by
                              cases ha_f : a.fields
                              simp only [NamedScan.Fields.mk.injEq]
                              refine ⟨?_, ?_, ?_, ?_, ?_⟩
                              · rw [h3body, hnm_eq, ha_f]
                              · rw [hx_typ_val, ha_f]
                              · rw [hwid_cast, ha_f]
                              · rw [hgs_eq, ha_f]
                              · rw [hes_eq, ha_f]
                            rw [hfields_eq, hml_eq, hpl_eq] at hocrv
                            cases ocr with
                            | none =>
                              have hcr_none : NamedScan.checkRecord a.fields a.metadataLen
                                  (some a.payload) = none := by
                                cases h : NamedScan.checkRecord a.fields a.metadataLen (some a.payload) <;>
                                  simp [h] at hocrv ⊢
                              refine ⟨.Stop, h3, back s4, rfl, h3acc.trans (h2acc.trans h1acc), hbl', ?_⟩
                              unfold NamedScan.inspect
                              simp [hge72, a, hHR, hvh, hBR, hdup, hcr_none]
                            | some scalar =>
                              cases hcr_eq : NamedScan.checkRecord a.fields a.metadataLen (some a.payload) with
                              | none => rw [hcr_eq] at hocrv; cases hocrv
                              | some pair =>
                                obtain ⟨b0, sup⟩ := pair
                                rw [hcr_eq] at hocrv
                                simp only [Option.map_some, Option.some.injEq] at hocrv
                                obtain ⟨moff, hmoff, hmoffv⟩ := wp_spec_to_exists
                                  (Usize.sub_spec (x := hdr.end_offset) (y := 8#usize)
                                    (by simp only [UScalar.ofNatCore_val_eq]; omega))
                                have hmoffv' : moff.val + 8 = p.val + a.total := by
                                  simp only [UScalar.ofNatCore_val_eq] at hmoffv; omega
                                simp only [hmoff, bind_ok]
                                obtain ⟨h4, m1, hrm, h4acc, _, h4body, h4cm⟩ :=
                                  model.read_commit_marker_ok h3 moff (Array.repeat 8#usize 0#u8)
                                    (by rw [h3pos, h2pos]; exact hmoffv')
                                rw [h3pos, h2pos] at hrm h4cm
                                rw [hrm, bind_ok, uncurry_apply_pair, uncurry_apply_pair]
                                cases hMR : a.markerRead with
                                | false =>
                                  simp only [Bool.false_eq_true, ↓reduceIte]
                                  refine ⟨.Fail STATUS_METADATA_READ, h4, back s4, rfl,
                                    h4acc.trans (h3acc.trans (h2acc.trans h1acc)), hbl',
                                    .inl ⟨.metadataRead, ?_, status_metadata_read_val⟩⟩
                                  unfold NamedScan.inspect
                                  simp [hge72, a, hHR, hvh, hBR, hdup, hcr_eq, hMR]
                                | true =>
                                  simp only [↓reduceIte]
                                  have hcm := h4cm hMR
                                  cases hCM : a.committed with
                                  | false =>
                                    rw [hCM] at hcm
                                    have hne : (core.num.U64.from_le_bytes m1 != commit_marker) = true := by
                                      simp only [bne_iff_ne, ne_eq]
                                      intro heq; rw [heq] at hcm; simp at hcm
                                    simp only [hne, ↓reduceIte]
                                    refine ⟨.Stop, h4, back s4, rfl,
                                      h4acc.trans (h3acc.trans (h2acc.trans h1acc)), hbl', ?_⟩
                                    unfold NamedScan.inspect
                                    simp [hge72, a, hHR, hvh, hBR, hdup, hcr_eq, hMR, hCM]
                                  | true =>
                                    rw [hCM] at hcm
                                    have heq_m : (core.num.U64.from_le_bytes m1 != commit_marker) = false := by
                                      simp only [bne_eq_false_iff_eq]
                                      exact of_decide_eq_true hcm
                                    simp only [heq_m, Bool.false_eq_true, ↓reduceIte]
                                    cases scalar with
                                    | Retired =>
                                      have hsup_f : sup = false := hocrv.symm.trans (by decide)
                                      obtain ⟨st, hst, hstv⟩ := (encodeNamedStatus_final x_typ).1
                                      simp only [hst, bind_ok]
                                      refine ⟨.Fail st, h4, back s4, rfl,
                                        h4acc.trans (h3acc.trans (h2acc.trans h1acc)), hbl',
                                        .inl ⟨.unsupportedScalar a.fields.typ, ?_, ?_⟩⟩
                                      · unfold NamedScan.inspect
                                        simp [hge72, a, hHR, hvh, hBR, hdup, hcr_eq, hMR, hCM, hsup_f]
                                      · rw [hstv, hx_typ_val]; rfl
                                    | Supported =>
                                      have hsup_t : sup = true := hocrv.symm.trans (by decide)
                                      have hp_max : p.val + a.total ≤ Usize.max := by
                                        have := usize_val_le_max size; omega
                                      obtain ⟨j2, hj2, hj2v⟩ := wp_spec_to_exists
                                        (Usize.add_spec (x := off) (y := hdr.name_len) (by omega))
                                      obtain ⟨j3, hj3, hj3v⟩ := wp_spec_to_exists
                                        (Usize.add_spec (x := j2) (y := hdr.metadata_len) (by omega))
                                      simp only [hj2, bind_ok, hj3]
                                      refine ⟨.Advance hdr.name_len x_typ (UScalar.cast .Usize x_wid)
                                        nr er j3 hdr.end_offset, h4, back s4, rfl,
                                        h4acc.trans (h3acc.trans (h2acc.trans h1acc)), hbl',
                                        by omega, ?_⟩
                                      have hrec_eq :
                                          (⟨⟨(toBytes (model.bodySlice h4)).take hdr.name_len.val,
                                            x_typ.val, (UScalar.cast .Usize x_wid).val,
                                            ((back s4).val.take nr.val).map (·.val),
                                            (((back s4).val.drop nr.val).take er.val).map (·.val)⟩,
                                            j3.val⟩ : NamedScan.Record) = a.record p.val := by
                                        unfold NamedScan.Candidate.record
                                        rw [show ((back s4).val.take nr.val).map (·.val) = a.fields.global by
                                            rw [← hgsv]; exact hgs_eq,
                                          show (((back s4).val.drop nr.val).take er.val).map (·.val) = a.fields.extra by
                                            rw [show er.val = rank.val - nr.val by omega, ← hesv]; exact hes_eq,
                                          h4body, h3body, hnm_eq, hx_typ_val, hwid_cast,
                                          show j3.val = p.val + 72 + a.fields.name.length + a.metadataLen by omega]
                                      rw [hrec_eq, hend_eq]
                                      unfold NamedScan.inspect
                                      simp [hge72, a, hHR, hvh, hBR, hdup, hcr_eq, hMR, hCM, hsup_t]
                          · simp only [hwid_fit, ↓reduceIte]
                            have hwid_gt : Usize.max < a.fields.width := by
                              have := cast_u64_usize_max
                              have : ¬ x_wid.val ≤ (UScalar.cast .U64 core.num.Usize.MAX).val := hwid_fit
                              omega
                            have hcr_none : NamedScan.checkRecord a.fields a.metadataLen
                                (some a.payload) = none := by
                              cases h : NamedScan.checkRecord a.fields a.metadataLen (some a.payload) with
                              | none => rfl
                              | some pair =>
                                exact absurd (checkRecord_some_width_le_usize_max h) (by omega)
                            refine ⟨.Stop, h3, back s4, rfl, h3acc.trans (h2acc.trans h1acc), hbl', ?_⟩
                            unfold NamedScan.inspect
                            simp [hge72, a, hHR, hvh, hBR, hdup, hcr_none]

/-! ## `ScanContracts.scanStep` -/

/-- **`ScanContracts.scanStep`**: `named_scan_step` refines `ScanContracts.scanStep`.
When host allocations succeed (`NoAllocFailure`) and the candidate's dimensions fit `usize`, its
`Result (Option Usize) U64` and updated `accepted` records match `ScanContracts.scanStep`
exactly; when a host allocation fails, it returns the corresponding staged allocation status. -/
theorem scanStep_final {H : Type} (inst : NamedScanHost H) {c : NamedScan.Container}
    {commit_marker : Std.U64} (model : ScanHostModel inst c commit_marker)
    (host : H) (size p : Std.Usize) (dims : Slice Std.Usize)
    (hsize : size.val = c.size) (hdims : 1024 ≤ dims.length)
    (hfit : ∀ d ∈ (c.atOffset p.val).fields.global ++ (c.atOffset p.val).fields.extra, d ≤ Usize.max) :
    ∃ r host' dims',
      named_scan_step inst host size p commit_marker dims = ok (r, host', dims') ∧
      dims'.length = dims.length ∧
      match r with
      | .Ok none =>
          ScanContracts.scanStep c (model.accepted host) p.val = .ok (model.accepted host', none)
      | .Ok (some next) =>
          ScanContracts.scanStep c (model.accepted host) p.val = .ok (model.accepted host', some next.val)
      | .Err st =>
          (∃ e, ScanContracts.scanStep c (model.accepted host) p.val = .error e ∧
            st.val = scanStatusWord e) ∨
          (st = STATUS_ALLOCATION ∧ ∃ h1 len, model.bodyAllocOk h1 len = false) ∨
          (st = STATUS_DIMENSIONS_ALLOCATION ∧ ∃ h2 rank, model.dimsAllocOk h2 rank = false) ∨
          (st = STATUS_INDEX_ALLOCATION ∧ ∃ h3, model.indexAllocOk h3 = false) := by
  have hU := usize_max_ge
  unfold named_scan_step
  obtain ⟨out, h1, d1, hout, h1acc, hd1l, houtv⟩ :=
    inspect_final inst model host size p dims hsize hdims hfit
  rw [hout, bind_ok, uncurry_apply_pair, uncurry_apply_pair]
  cases out with
  | Stop =>
    refine ⟨.Ok none, h1, d1, rfl, hd1l, ?_⟩
    unfold ScanContracts.scanStep
    rw [houtv, h1acc]
  | Fail st =>
    refine ⟨.Err st, h1, d1, rfl, hd1l, ?_⟩
    rcases houtv with ⟨e, he, hstv⟩ | hba | hda
    · left; refine ⟨e, ?_, hstv⟩; unfold ScanContracts.scanStep; rw [he]
    · exact .inr (.inl hba)
    · exact .inr (.inr (.inl hda))
  | Advance nl typ width sp er po next =>
    obtain ⟨hrank_le, hinsp⟩ := houtv
    obtain ⟨gs, hgs, _, hgsv⟩ := rangeTo_index_ok d1 sp (by omega)
    obtain ⟨rk, hrk, hrkv⟩ := wp_spec_to_exists
      (Usize.add_spec (x := sp) (y := er) (by have := slice_len_le_max d1; omega))
    have hrkv' : rk.val = sp.val + er.val := by scalar_tac
    obtain ⟨es, hes, _, hesv⟩ := range_index_ok d1 sp rk (by omega) (by omega)
    simp only [hgs, bind_ok, hrk, hes]
    obtain ⟨h2, hpush, h2acc⟩ := model.push_record_ok h1 nl typ width gs es po
    rw [hpush, bind_ok, uncurry_apply_pair]
    cases hia : model.indexAllocOk h1 with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact ⟨.Err STATUS_INDEX_ALLOCATION, h2, d1, rfl, hd1l,
        .inr (.inr (.inr ⟨rfl, h1, hia⟩))⟩
    | true =>
      simp only [↓reduceIte]
      refine ⟨.Ok (some next), h2, d1, rfl, hd1l, ?_⟩
      unfold ScanContracts.scanStep
      rw [hinsp]
      dsimp only
      rw [h2acc hia, h1acc, hgsv, hesv, show rk.val - sp.val = er.val by omega]

/-! ## `ScanContracts.scanLoop`, `NamedScan.scan`, and `NamedScan.scanRoot` -/

/-- **`ScanContracts.scanLoop`**: `named_scan_loop` refines `ScanContracts.scanLoop`.
When `NoAllocFailure model` and `ContainerFitsUsize c` hold, its `Result Usize U64` and final
`accepted` records match `ScanContracts.scanLoop` exactly; without `NoAllocFailure`, any `Ok` is
still exact and any `Err` is either the model's `ScanStatus` or a triggered allocation failure. -/
theorem scanLoop_final {H : Type} (inst : NamedScanHost H) {c : NamedScan.Container}
    {commit_marker : Std.U64} (model : ScanHostModel inst c commit_marker)
    (host : H) (size max_records start_p : Std.Usize)
    (hsize : size.val = c.size) (hfit : ContainerFitsUsize c) :
    ∃ r host',
      named_scan_loop inst host size max_records start_p commit_marker = ok (r, host') ∧
      match r with
      | .Ok tail =>
          ScanContracts.scanLoop c max_records.val (model.accepted host) start_p.val =
            .ok (model.accepted host', tail.val)
      | .Err st =>
          (∃ e, ScanContracts.scanLoop c max_records.val (model.accepted host) start_p.val =
              .error e ∧ st.val = scanStatusWord e) ∨
          (st = STATUS_ALLOCATION ∧ ∃ h1 len, model.bodyAllocOk h1 len = false) ∨
          (st = STATUS_DIMENSIONS_ALLOCATION ∧ ∃ h2 rank, model.dimsAllocOk h2 rank = false) ∨
          (st = STATUS_INDEX_ALLOCATION ∧ ∃ h3, model.indexAllocOk h3 = false) := by
  have hspec : named_scan_loop inst host size max_records start_p commit_marker ⦃ res =>
      match res.1 with
      | .Ok tail =>
          ScanContracts.scanLoop c max_records.val (model.accepted host) start_p.val =
            .ok (model.accepted res.2, tail.val)
      | .Err st =>
          (∃ e, ScanContracts.scanLoop c max_records.val (model.accepted host) start_p.val =
              .error e ∧ st.val = scanStatusWord e) ∨
          (st = STATUS_ALLOCATION ∧ ∃ h1 len, model.bodyAllocOk h1 len = false) ∨
          (st = STATUS_DIMENSIONS_ALLOCATION ∧ ∃ h2 rank, model.dimsAllocOk h2 rank = false) ∨
          (st = STATUS_INDEX_ALLOCATION ∧ ∃ h3, model.indexAllocOk h3 = false) ⦄ := by
    unfold named_scan_loop named_scan_loop_loop
    apply loop.spec_decr_nat
      (fun st : H × Std.Usize × Std.Usize × Array Std.Usize 1024#usize => st.2.2.1.val)
      (fun st =>
        ScanContracts.scanLoop c st.2.2.1.val (model.accepted st.1) st.2.1.val =
          ScanContracts.scanLoop c max_records.val (model.accepted host) start_p.val)
    · rintro ⟨hk, pk, rem, dims⟩ hinv
      dsimp only at hinv
      unfold named_scan_loop_loop.body
      by_cases hlt : pk < size
      · simp only [hlt, ↓reduceIte]
        have hlt_n : pk.val < c.size := by have : pk.val < size.val := hlt; omega
        by_cases hrem0 : rem = 0#usize
        · simp only [hrem0, ↓reduceIte, WP.spec_ok]
          left
          refine ⟨.recordLimit, ?_, status_record_limit_val⟩
          rw [← hinv, hrem0]
          simp [ScanContracts.scanLoop, hlt_n]
        · simp only [hrem0, ↓reduceIte, lift, bind_ok]
          have hrem_pos : 0 < rem.val := by
            have : rem.val ≠ 0 := fun e => hrem0 (UScalar.eq_of_val_eq e); omega
          obtain ⟨k, hk_eq⟩ : ∃ k, rem.val = k + 1 := ⟨rem.val - 1, by omega⟩
          have hdims_len : (Array.to_slice_mut dims).1.length = 1024 := by
            simp [Array.to_slice_mut, Slice.length]
          obtain ⟨sr, h1, s1, hsr, hs1l, hsrv⟩ :=
            scanStep_final inst model hk size pk (Array.to_slice_mut dims).1 hsize
              (by omega) (hfit pk.val)
          change (do
            let (r, host1, s1) ← named_scan_step inst hk size pk commit_marker (Array.to_slice_mut dims).1
            match r with
            | core.result.Result.Ok o =>
              match o with
              | none => ok (done (core.result.Result.Ok pk, host1))
              | some next => do
                let remaining1 ← rem - 1#usize
                let dims1 := (Array.to_slice_mut dims).2 s1
                ok (cont (host1, next, remaining1, dims1))
            | core.result.Result.Err status => ok (done (core.result.Result.Err status, host1))) ⦃ _ ⦄
          rw [hsr, bind_ok]
          cases sr with
          | Err st =>
            change ok (done (core.result.Result.Err st, h1)) ⦃ _ ⦄
            rw [WP.spec_ok]
            rcases hsrv with ⟨e, he, hstv⟩ | hba | hda | hia
            · left; refine ⟨e, ?_, hstv⟩
              rw [← hinv, hk_eq, ScanContracts.scanLoop, ite_eq_left hlt_n, he]
            · exact .inr (.inl hba)
            · exact .inr (.inr (.inl hda))
            · exact .inr (.inr (.inr hia))
          | Ok o =>
            cases o with
            | none =>
              change ok (done (core.result.Result.Ok pk, h1)) ⦃ _ ⦄
              rw [WP.spec_ok]
              rw [← hinv, hk_eq, ScanContracts.scanLoop, ite_eq_left hlt_n, hsrv]
            | some next =>
              change (do
                let remaining1 ← rem - 1#usize
                let dims1 := (Array.to_slice_mut dims).2 s1
                ok (cont (h1, next, remaining1, dims1))) ⦃ _ ⦄
              obtain ⟨rem1, hrem1, hrem1v⟩ := wp_spec_to_exists
                (Usize.sub_spec (x := rem) (y := 1#usize) (by scalar_tac))
              have hrem1v' : rem1.val = k := by simp only [UScalar.ofNatCore_val_eq] at hrem1v; omega
              rw [hrem1, bind_ok, WP.spec_ok]
              dsimp only
              refine ⟨?_, by omega⟩
              rw [← hinv, hk_eq, ScanContracts.scanLoop, ite_eq_left hlt_n, hsrv, hrem1v']
      · simp only [hlt, ↓reduceIte, WP.spec_ok]
        have hge : ¬ pk.val < c.size := by have : ¬ pk.val < size.val := hlt; omega
        rw [← hinv]
        cases hr : rem.val with
        | zero => simp [ScanContracts.scanLoop, hge]
        | succ m => simp [ScanContracts.scanLoop, hge]
    · rfl
  obtain ⟨⟨r, host'⟩, hr, hv⟩ := wp_spec_to_exists hspec
  exact ⟨r, host', hr, hv⟩

/-- **`NamedScan.scan`**: `named_scan_loop` refines `NamedScan.scan` directly via
`ScanContracts.scanLoop_eq_scan`. -/
theorem scan_final {H : Type} (inst : NamedScanHost H) {c : NamedScan.Container}
    {commit_marker : Std.U64} (model : ScanHostModel inst c commit_marker)
    (host : H) (size max_records start_p : Std.Usize)
    (hsize : size.val = c.size) (hfit : ContainerFitsUsize c) :
    ∃ r host',
      named_scan_loop inst host size max_records start_p commit_marker = ok (r, host') ∧
      let seen := ((model.accepted host).map (·.fields.name)).reverse
      match r with
      | .Ok tail =>
          ∃ rs, NamedScan.scan c max_records.val start_p.val seen = .ok (rs, tail.val) ∧
            model.accepted host' = model.accepted host ++ rs
      | .Err st =>
          (∃ e, NamedScan.scan c max_records.val start_p.val seen = .error e ∧
            st.val = scanStatusWord e) ∨
          (st = STATUS_ALLOCATION ∧ ∃ h1 len, model.bodyAllocOk h1 len = false) ∨
          (st = STATUS_DIMENSIONS_ALLOCATION ∧ ∃ h2 rank, model.dimsAllocOk h2 rank = false) ∨
          (st = STATUS_INDEX_ALLOCATION ∧ ∃ h3, model.indexAllocOk h3 = false) := by
  obtain ⟨r, host', hr, hv⟩ := scanLoop_final inst model host size max_records start_p hsize hfit
  refine ⟨r, host', hr, ?_⟩
  have hlink := ScanContracts.scanLoop_eq_scan c max_records.val (model.accepted host) start_p.val
  cases r with
  | Ok tail =>
    rw [hlink] at hv
    cases hs : NamedScan.scan c max_records.val start_p.val
        ((model.accepted host).map (·.fields.name)).reverse with
    | error e => rw [hs] at hv; cases hv
    | ok t =>
      rw [hs] at hv
      simp only [Except.map, Except.ok.injEq, Prod.mk.injEq] at hv
      exact ⟨t.1, by rw [← hv.2]; exact hs, hv.1.symm⟩
  | Err st =>
    rcases hv with ⟨e, he, hstv⟩ | hba | hda | hia
    · left
      rw [hlink] at he
      cases hs : NamedScan.scan c max_records.val start_p.val
          ((model.accepted host).map (·.fields.name)).reverse with
      | ok t => rw [hs] at he; cases he
      | error e' =>
        rw [hs] at he; simp only [Except.map, Except.error.injEq] at he
        subst he; exact ⟨e', rfl, hstv⟩
    · exact .inr (.inl hba)
    · exact .inr (.inr (.inl hda))
    · exact .inr (.inr (.inr hia))

/-- **`NamedScan.scanRoot`**: `named_scan_root` refines `NamedScan.scanRoot` from an initially
empty `host`. When `NoAllocFailure model` and `ContainerFitsUsize c` hold, its `Result Usize U64`
and accepted record list match `NamedScan.scanRoot` exactly; without `NoAllocFailure`, any `Ok` is
exact and any `Err` is either `NamedScan.scanRoot`'s error or a triggered allocation failure. -/
theorem scanRoot_final {H : Type} (inst : NamedScanHost H) {c : NamedScan.Container}
    {commit_marker : Std.U64} (model : ScanHostModel inst c commit_marker)
    (host : H) (size max_records : Std.Usize)
    (hsize : size.val = c.size) (hempty : model.accepted host = []) (hfit : ContainerFitsUsize c) :
    ∃ r host',
      named_scan_root inst host size max_records commit_marker = ok (r, host') ∧
      match r with
      | .Ok tail =>
          NamedScan.scanRoot c max_records.val = .ok (model.accepted host', tail.val)
      | .Err st =>
          (∃ e, NamedScan.scanRoot c max_records.val = .error e ∧ st.val = scanStatusWord e) ∨
          (st = STATUS_ALLOCATION ∧ ∃ h1 len, model.bodyAllocOk h1 len = false) ∨
          (st = STATUS_DIMENSIONS_ALLOCATION ∧ ∃ h2 rank, model.dimsAllocOk h2 rank = false) ∨
          (st = STATUS_INDEX_ALLOCATION ∧ ∃ h3, model.indexAllocOk h3 = false) := by
  have hU := usize_max_ge
  have h32 : (UScalar.cast .Usize NAMED_CONTAINER_BYTES).val = 32 := by
    have : NAMED_CONTAINER_BYTES.val = 32 := by unfold NAMED_CONTAINER_BYTES; rfl
    rw [cast_to_usize_val _ (by omega), this]
  unfold named_scan_root
  simp only [lift, bind_ok]
  by_cases hlt : size < UScalar.cast .Usize NAMED_CONTAINER_BYTES
  · simp only [hlt, ↓reduceIte]
    have hlt32 : c.size < 32 := by
      have : size.val < (UScalar.cast .Usize NAMED_CONTAINER_BYTES).val := hlt; omega
    refine ⟨.Err STATUS_CONTAINER_HEADER, host, rfl, .inl ⟨.containerHeader, ?_, status_container_header_val⟩⟩
    unfold NamedScan.scanRoot; simp [hlt32]
  · simp only [hlt, ↓reduceIte]
    have hge32 : ¬ c.size < 32 := by
      have : ¬ size.val < (UScalar.cast .Usize NAMED_CONTAINER_BYTES).val := hlt; omega
    obtain ⟨h1, hdr, hch, h1acc, h1val⟩ :=
      model.read_container_header_ok host (Array.repeat 32#usize 0#u8)
    rw [hch, bind_ok, uncurry_apply_pair, uncurry_apply_pair]
    cases hHR : c.headerRead with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      refine ⟨.Err STATUS_METADATA_READ, h1, rfl, .inl ⟨.metadataRead, ?_, status_metadata_read_val⟩⟩
      unfold NamedScan.scanRoot; simp [hge32, hHR]
    | true =>
      simp only [↓reduceIte]
      rw [valid_named_container_header_spec, bind_ok, ← h1val hHR]
      cases hHV : c.headerValid with
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        refine ⟨.Err STATUS_CONTAINER_HEADER, h1, rfl, .inl ⟨.containerHeader, ?_, status_container_header_val⟩⟩
        unfold NamedScan.scanRoot; simp [hge32, hHR, hHV]
      | true =>
        simp only [↓reduceIte]
        obtain ⟨r, host', hr, hv⟩ := scan_final inst model h1 size max_records
          (UScalar.cast .Usize NAMED_CONTAINER_BYTES) hsize hfit
        refine ⟨r, host', hr, ?_⟩
        have h1emp : model.accepted h1 = [] := h1acc.trans hempty
        rw [h1emp, h32] at hv
        unfold NamedScan.scanRoot
        simp only [hge32, hHR, hHV, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
        cases r with
        | Ok tail =>
          obtain ⟨rs, hs, hacc⟩ := hv
          simpa using hacc ▸ hs
        | Err st =>
          rcases hv with ⟨e, he, hstv⟩ | hba | hda | hia
          · exact .inl ⟨e, by simpa using he, hstv⟩
          · exact .inr (.inl hba)
          · exact .inr (.inr (.inl hda))
          · exact .inr (.inr (.inr hia))

end PencilSpec.Impl.Io.NamedScanRootRefinement
