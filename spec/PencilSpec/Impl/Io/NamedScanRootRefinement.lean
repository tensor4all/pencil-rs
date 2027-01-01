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

private theorem catalog_get_u64_spec' (s : Slice Std.U8) (o : Std.Usize) :
    ∃ r, catalog_get_u64 s o = ok r ∧
      match r with
      | none => s.length < o.val + 8
      | some (w, _) => o.val + 8 ≤ s.length ∧ w.val = wordAt s.val o.val := by
  obtain ⟨r, hr, hv⟩ := catalog_get_u64_final s o
  refine ⟨r, hr, ?_⟩
  cases r with
  | none =>
    by_contra h
    push Not at h
    have hdrop_len : 8 ≤ ((toBytes s).drop o.val).length := by
      rw [List.length_drop, toBytes_length]; omega
    rcases hbs : (toBytes s).drop o.val with _|⟨b0,_|⟨b1,_|⟨b2,_|⟨b3,_|⟨b4,_|⟨b5,_|⟨b6,_|⟨b7,rest⟩⟩⟩⟩⟩⟩⟩⟩
    all_goals simp [hbs, NamedScan.get] at hdrop_len hv
  | some pair =>
    obtain ⟨w, next⟩ := pair
    obtain ⟨hn, hle, hget⟩ := hv
    have hfit : o.val + 8 ≤ s.length := by omega
    have hdrop_len : 8 ≤ ((toBytes s).drop o.val).length := by
      rw [List.length_drop, toBytes_length]; omega
    have h8 : NamedScan.get 8 ((toBytes s).drop o.val) =
        some (wordAt s.val o.val, (toBytes s).drop (o.val + 8)) := by
      have hget_eq : ∀ bs : Bytes, NamedScan.get 8 bs =
          if 8 ≤ bs.length then some (leValue ((bs.take 8).map UInt8.toNat), bs.drop 8) else none := by
        intro bs
        rcases bs with _|⟨b0,_|⟨b1,_|⟨b2,_|⟨b3,_|⟨b4,_|⟨b5,_|⟨b6,_|⟨b7,rest⟩⟩⟩⟩⟩⟩⟩⟩
        all_goals simp [NamedScan.get, leValue]
      rw [hget_eq, ite_eq_left hdrop_len, List.drop_drop]
      congr 1; simp only [Prod.mk.injEq, and_true]
      have htake : (((toBytes s).drop o.val).take 8).map UInt8.toNat =
          (List.range 8).map (fun i => (s.val[o.val + i]!).val) := by
        apply List.ext_getElem
        · simp [toBytes_length]; simp only [Slice.length] at hfit; omega
        · intro j h1 h2
          have hj : j < 8 := by simpa using h2
          have hidx : o.val + j < s.val.length := by simp only [Slice.length] at hfit; omega
          simp only [List.getElem_map, List.getElem_take, List.getElem_drop, toBytes,
            List.getElem_range, List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hidx,
            Option.getD_some, UInt8.toNat_ofNat']
          have hb : (s.val[o.val + j]'hidx).val < 256 := by scalar_tac
          exact Nat.mod_eq_of_lt hb
      rw [htake]; rfl
    rw [h8] at hget
    simp only [Option.some.injEq, Prod.mk.injEq] at hget
    exact ⟨hfit, hget.1.symm⟩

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
  obtain ⟨r0, hr0, hr0v⟩ := catalog_get_u64_spec' m 0#usize
  rw [hr0, bind_ok]
  cases r0 with
  | none =>
    refine ⟨none, rfl, ?_⟩
    unfold NamedScan.recordLayout
    exact decide_eq_false (fun ⟨_, _, hEq⟩ => by simp only [UScalar.ofNatCore_val_eq] at hr0v; omega)
  | some p0 =>
    obtain ⟨x, _⟩ := p0
    obtain ⟨hx_len, hx_val⟩ := hr0v
    simp only [uncurry_apply_pair]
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
        obtain ⟨r1, hr1, hr1v⟩ := catalog_get_u64_spec' m 8#usize
        rw [hr1, bind_ok]
        cases r1 with
        | none =>
          refine ⟨none, rfl, ?_⟩
          unfold NamedScan.recordLayout
          exact decide_eq_false (fun ⟨_, _, hEq⟩ => by simp only [UScalar.ofNatCore_val_eq] at hr1v; omega)
        | some p1 =>
          obtain ⟨x1, _⟩ := p1
          obtain ⟨hx1_len, hx1_val⟩ := hr1v
          simp only [uncurry_apply_pair]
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

/-! ## Host model (`RootScanHost`) and 32-bit dimension-conversion stop -/

/-- Callback glue for `RootScanHost`: connects `NamedScanHost` callbacks to a `NamedScan.Container`
`c`, tracking the accepted record list, currently buffered body slice, host-owned dimensions buffer
(`dimsSlice`, `dimsCap`), and staged allocation outcomes (`bodyAllocOk`, `dimsAllocOk`,
`indexAllocOk`). Read callbacks are stateless with respect to file position (matching
`RootScanHost`, which returns `self` unchanged on header/marker reads); slice-indexing callbacks
(`seen_name`, `check_record`, `push_record`) are specified only for in-bounds `name_len` and
prepared dimensions (`nr + er ≤ dimsSlice.length ≤ dimsCap`); and `indexAllocOk` is parameterized
by the actual `name_len` and `extra_rank` reserved by `RootScanHost::push_record`. -/
structure ScanHostModel {H : Type} (inst : NamedScanHost H) (c : NamedScan.Container)
    (commit_marker : Std.U64) where
  accepted : H → List NamedScan.Record
  bodySlice : H → Slice Std.U8
  dimsSlice : H → List ℕ
  dimsCap : H → ℕ
  bodyAllocOk : H → Std.Usize → Bool
  dimsAllocOk : H → Std.Usize → Bool
  indexAllocOk : H → Std.Usize → Std.Usize → Bool
  record_body_eq : ∀ h, inst.record_body h = ok (bodySlice h)
  read_container_header_ok : ∀ h buf,
    32 ≤ c.size →
    ∃ h' hdr, inst.read_container_header h buf = ok (c.headerRead, h', hdr) ∧
      accepted h' = accepted h ∧
      (c.headerRead = true →
        c.headerValid = decide ((hdr.val.take 8).map (·.val) = namedMagic ∧
          wordAt hdr.val 8 = 4 ∧ wordAt hdr.val 16 = 32 ∧ wordAt hdr.val 24 = 0))
  read_record_header_ok : ∀ h (p : Std.Usize) buf,
    p.val + 72 ≤ c.size →
    let a := c.atOffset p.val
    ∃ h' rh, inst.read_record_header h p buf = ok (a.headerRead, h', rh) ∧
      accepted h' = accepted h ∧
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
  read_record_body_ok : ∀ h (p : ℕ) (off len : Std.Usize),
    let a := c.atOffset p
    NamedScan.validHeader c.size p a →
    off.val = p + 72 → len.val = a.fields.name.length + a.metadataLen →
    let status : Std.U64 :=
      if !bodyAllocOk h len then STATUS_ALLOCATION
      else if !a.bodyRead then STATUS_METADATA_READ
      else 0#u64
    ∃ h', inst.read_record_body h off len = ok (status, h') ∧
      accepted h' = accepted h ∧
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
    nl.val ≤ (bodySlice h).length →
    inst.seen_name h nl =
      ok (decide (((toBytes (bodySlice h)).take nl.val) ∈ (accepted h).map (·.fields.name)))
  prepare_dims_ok : ∀ h (rank : Std.Usize),
    ∃ h', inst.prepare_dims h rank = ok (dimsAllocOk h rank, h') ∧
      accepted h' = accepted h ∧ bodySlice h' = bodySlice h ∧
      (dimsAllocOk h rank = true → dimsSlice h' = [] ∧ rank.val ≤ dimsCap h')
  push_dim_ok : ∀ h (value : Std.Usize),
    (dimsSlice h).length < dimsCap h →
    ∃ h', inst.push_dim h value = ok h' ∧
      accepted h' = accepted h ∧ bodySlice h' = bodySlice h ∧
      dimsCap h' = dimsCap h ∧ dimsSlice h' = dimsSlice h ++ [value.val]
  check_record_ok : ∀ h (nl : Std.Usize) (typ : Std.U64) (width ml pl nr er : Std.Usize),
    nl.val ≤ (bodySlice h).length →
    nr.val + er.val ≤ (dimsSlice h).length →
    ∃ r, inst.check_record h nl typ width ml pl nr er = ok r ∧
      (r.map fun s => s == .Supported) =
        (NamedScan.checkRecord
          ⟨(toBytes (bodySlice h)).take nl.val, typ.val, width.val,
            (dimsSlice h).take nr.val, ((dimsSlice h).drop nr.val).take er.val⟩
          ml.val (some pl.val)).map Prod.snd
  read_commit_marker_ok : ∀ h (p : ℕ) (off : Std.Usize) buf,
    let a := c.atOffset p
    NamedScan.validHeader c.size p a →
    off.val + 8 = p + a.total →
    ∃ h' m, inst.read_commit_marker h off buf = ok (a.markerRead, h', m) ∧
      accepted h' = accepted h ∧ bodySlice h' = bodySlice h ∧
      dimsSlice h' = dimsSlice h ∧ dimsCap h' = dimsCap h ∧
      (a.markerRead = true → decide (core.num.U64.from_le_bytes m = commit_marker) = a.committed)
  push_record_ok : ∀ h (nl : Std.Usize) (typ : Std.U64) (width nr er payload_offset : Std.Usize),
    nl.val ≤ (bodySlice h).length →
    nr.val + er.val ≤ (dimsSlice h).length →
    (dimsSlice h).length ≤ dimsCap h →
    ∃ h', inst.push_record h nl typ width nr er payload_offset =
        ok (indexAllocOk h nl er, h') ∧
      (indexAllocOk h nl er = false →
        accepted h' = accepted h ∧ bodySlice h' = bodySlice h ∧ dimsSlice h' = dimsSlice h) ∧
      (indexAllocOk h nl er = true →
        accepted h' = accepted h ++
          [⟨⟨(toBytes (bodySlice h)).take nl.val, typ.val, width.val,
              (dimsSlice h).take nr.val, ((dimsSlice h).drop nr.val).take er.val⟩,
            payload_offset.val⟩])

/-- Whether every dimension in candidate `a` fits `usize` (automatic on 64-bit targets, where
every stored `u64` word satisfies `d ≤ wordMax = Usize.max`). -/
def CandidateDimsFitUsize (a : NamedScan.Candidate) : Prop :=
  ∀ d ∈ a.fields.global ++ a.fields.extra, d ≤ Usize.max

/-- The target-`usize` view of container `c`. Whenever a candidate's dimensions fit `usize`
(always true on 64-bit for valid `u64` words), `containerForUsize c` leaves the candidate
unchanged. When a dimension exceeds `Usize.max` (32-bit targets), `catalog_read_usizes` rejects
the word conversion after `prepare_dims` and stops the scan before `check_record`; replacing
`fields.typ` with the unknown scalar code `0` preserves every pre-`checkRecord` stage
(`headerRead`, `validHeader`, `bodyRead`, duplicate name, `recordLayout`) and produces the exact
same `.stop` decision at that stage. -/
noncomputable def containerForUsize (c : NamedScan.Container) : NamedScan.Container :=
  { size := c.size
    fits := c.fits
    headerRead := c.headerRead
    headerValid := c.headerValid
    atOffset := fun p =>
      let a := c.atOffset p
      if _ : @Decidable.decide (CandidateDimsFitUsize a) (Classical.propDecidable _) then a
      else { a with fields := { a.fields with typ := 0 } } }

theorem containerForUsize_eq_of_fits {c : NamedScan.Container}
    (hfit : ∀ p, CandidateDimsFitUsize (c.atOffset p)) :
    containerForUsize c = c := by
  cases c with
  | mk sz fits hr hv atOff =>
    unfold containerForUsize
    simp only [NamedScan.Container.mk.injEq, true_and]
    funext p
    simp [hfit p]

private theorem checkRecord_typ_zero_none (f : NamedScan.Fields) (ml : ℕ) (pl : Option ℕ) :
    NamedScan.checkRecord { f with typ := 0 } ml pl = none := by
  unfold NamedScan.checkRecord NamedScan.checkedScalar
  cases hcp : PencilSpec.Spec.Io.IoPersistence.checkedPrefixProduct NamedScan.wordMax 1
      (f.global ++ f.extra) with
  | none =>
    simp only [guard, Bind.bind, Pure.pure, Option.bind, failure]
    split_ifs <;> rfl
  | some elems =>
    have h0 : scalarStatusImpl .namedMpi 0 f.width = .unknown := by
      unfold scalarStatusImpl
      simp only [PencilSpec.Algorithm.Io.IoFormat.supported,
        PencilSpec.Algorithm.Io.IoFormat.retired, List.lookup_cons, List.lookup_nil,
        show (0 == 5) = false from rfl, show (0 == 7) = false from rfl,
        show (0 == 9) = false from rfl, show (0 == 10) = false from rfl,
        show (0 == 11) = false from rfl, show (0 == 12) = false from rfl,
        show (0 == 1) = false from rfl, show (0 == 2) = false from rfl,
        show (0 == 3) = false from rfl, show (0 == 4) = false from rfl,
        show (0 == 6) = false from rfl, show (0 == 8) = false from rfl]
      simp
    simp only [guard, Bind.bind, Pure.pure, Option.bind, failure, h0, ne_eq, not_true_eq_false,
      ↓reduceIte]
    split_ifs <;> rfl

private theorem containerForUsize_atOffset_fit {c : NamedScan.Container} {p : ℕ}
    (hfit : CandidateDimsFitUsize (c.atOffset p)) :
    (containerForUsize c).atOffset p = c.atOffset p := by
  unfold containerForUsize; simp [hfit]

private theorem containerForUsize_atOffset_not_fit {c : NamedScan.Container} {p : ℕ}
    (hnot : ¬ CandidateDimsFitUsize (c.atOffset p)) :
    (containerForUsize c).atOffset p =
      { c.atOffset p with fields := { (c.atOffset p).fields with typ := 0 } } := by
  unfold containerForUsize; simp [hnot]

private theorem validHeader_containerForUsize {c : NamedScan.Container} {p : ℕ} :
    NamedScan.validHeader (containerForUsize c).size p ((containerForUsize c).atOffset p) ↔
      NamedScan.validHeader c.size p (c.atOffset p) := by
  by_cases hfit : CandidateDimsFitUsize (c.atOffset p)
  · rw [containerForUsize_atOffset_fit hfit]; rfl
  · rw [containerForUsize_atOffset_not_fit hfit]
    rfl

private theorem inspect_containerForUsize_of_fit {c : NamedScan.Container} {seen : List Bytes} {p : ℕ}
    (hfit : CandidateDimsFitUsize (c.atOffset p)) :
    NamedScan.inspect (containerForUsize c) seen p = NamedScan.inspect c seen p := by
  unfold NamedScan.inspect
  rw [containerForUsize_atOffset_fit hfit]
  rfl

private theorem inspect_containerForUsize_of_pre_check_stop {c : NamedScan.Container}
    {seen : List Bytes} {p : ℕ} (hshort : c.size - p < 72) :
    NamedScan.inspect (containerForUsize c) seen p = .stop := by
  unfold NamedScan.inspect; simp [containerForUsize, hshort]

private theorem inspect_containerForUsize_of_headerRead_false {c : NamedScan.Container}
    {seen : List Bytes} {p : ℕ} (hge : ¬ c.size - p < 72) (hHR : (c.atOffset p).headerRead = false) :
    NamedScan.inspect (containerForUsize c) seen p = .fail .metadataRead := by
  by_cases hfit : CandidateDimsFitUsize (c.atOffset p)
  · rw [inspect_containerForUsize_of_fit hfit]; unfold NamedScan.inspect; simp [hge, hHR]
  · unfold NamedScan.inspect
    rw [containerForUsize_atOffset_not_fit hfit]
    simp [containerForUsize, hge, hHR]

private theorem validHeader_with_typ_zero (sz p : ℕ) (a : NamedScan.Candidate) :
    NamedScan.validHeader sz p { a with fields := { a.fields with typ := 0 } } ↔
      NamedScan.validHeader sz p a := Iff.rfl

private theorem inspect_containerForUsize_of_invalidHeader {c : NamedScan.Container}
    {seen : List Bytes} {p : ℕ} (hge : ¬ c.size - p < 72) (hHR : (c.atOffset p).headerRead = true)
    (hnv : ¬ NamedScan.validHeader c.size p (c.atOffset p)) :
    NamedScan.inspect (containerForUsize c) seen p = .stop := by
  by_cases hfit : CandidateDimsFitUsize (c.atOffset p)
  · rw [inspect_containerForUsize_of_fit hfit]; unfold NamedScan.inspect; simp [hge, hHR, hnv]
  · unfold NamedScan.inspect
    rw [containerForUsize_atOffset_not_fit hfit]
    have hsz : (containerForUsize c).size = c.size := rfl
    simp only [hsz, hge, ↓reduceIte, hHR, Bool.not_true, Bool.false_eq_true]
    exact ite_eq_left (show ¬ NamedScan.validHeader c.size p _ from hnv)

private theorem inspect_containerForUsize_of_bodyRead_false {c : NamedScan.Container}
    {seen : List Bytes} {p : ℕ} (hge : ¬ c.size - p < 72) (hHR : (c.atOffset p).headerRead = true)
    (hvh : NamedScan.validHeader c.size p (c.atOffset p)) (hBR : (c.atOffset p).bodyRead = false) :
    NamedScan.inspect (containerForUsize c) seen p = .fail .metadataRead := by
  by_cases hfit : CandidateDimsFitUsize (c.atOffset p)
  · rw [inspect_containerForUsize_of_fit hfit]; unfold NamedScan.inspect; simp [hge, hHR, hvh, hBR]
  · unfold NamedScan.inspect
    rw [containerForUsize_atOffset_not_fit hfit]
    have hsz : (containerForUsize c).size = c.size := rfl
    simp only [hsz, hge, ↓reduceIte, hHR, Bool.not_true, Bool.false_eq_true, hBR, Bool.not_false]
    exact ite_eq_right (not_not.mpr (show NamedScan.validHeader c.size p _ from hvh))

private theorem inspect_containerForUsize_of_dup {c : NamedScan.Container}
    {seen : List Bytes} {p : ℕ} (hge : ¬ c.size - p < 72) (hHR : (c.atOffset p).headerRead = true)
    (hvh : NamedScan.validHeader c.size p (c.atOffset p)) (hBR : (c.atOffset p).bodyRead = true)
    (hdup : (c.atOffset p).fields.name ∈ seen) :
    NamedScan.inspect (containerForUsize c) seen p = .stop := by
  by_cases hfit : CandidateDimsFitUsize (c.atOffset p)
  · rw [inspect_containerForUsize_of_fit hfit]; unfold NamedScan.inspect; simp [hge, hHR, hvh, hBR, hdup]
  · unfold NamedScan.inspect
    rw [containerForUsize_atOffset_not_fit hfit]
    have hsz : (containerForUsize c).size = c.size := rfl
    simp only [hsz, hge, ↓reduceIte, hHR, Bool.not_true, Bool.false_eq_true, hBR, hdup]
    split_ifs <;> rfl

private theorem inspect_containerForUsize_of_bad_layout {c : NamedScan.Container}
    {seen : List Bytes} {p : ℕ} (hge : ¬ c.size - p < 72) (hHR : (c.atOffset p).headerRead = true)
    (hvh : NamedScan.validHeader c.size p (c.atOffset p)) (hBR : (c.atOffset p).bodyRead = true)
    (hdup : (c.atOffset p).fields.name ∉ seen)
    (hbad : NamedScan.recordLayout (c.atOffset p).fields.global.length
      (c.atOffset p).fields.extra.length (c.atOffset p).metadataLen = false) :
    NamedScan.inspect (containerForUsize c) seen p = .stop := by
  by_cases hfit : CandidateDimsFitUsize (c.atOffset p)
  · rw [inspect_containerForUsize_of_fit hfit]
    have hcr := checkRecord_none_of_bad_layout (pl := some (c.atOffset p).payload) hbad
    unfold NamedScan.inspect; simp [hge, hHR, hvh, hBR, hdup, hcr]
  · unfold NamedScan.inspect
    rw [containerForUsize_atOffset_not_fit hfit]
    have hsz : (containerForUsize c).size = c.size := rfl
    simp only [hsz, hge, ↓reduceIte, hHR, Bool.not_true, Bool.false_eq_true, hBR, hdup,
      checkRecord_typ_zero_none]
    split_ifs <;> rfl

private theorem inspect_containerForUsize_of_not_fit {c : NamedScan.Container}
    {seen : List Bytes} {p : ℕ} (hge : ¬ c.size - p < 72) (hHR : (c.atOffset p).headerRead = true)
    (_hvh : NamedScan.validHeader c.size p (c.atOffset p)) (hBR : (c.atOffset p).bodyRead = true)
    (hdup : (c.atOffset p).fields.name ∉ seen) (hnot : ¬ CandidateDimsFitUsize (c.atOffset p)) :
    NamedScan.inspect (containerForUsize c) seen p = .stop := by
  unfold NamedScan.inspect
  rw [containerForUsize_atOffset_not_fit hnot]
  have hsz : (containerForUsize c).size = c.size := rfl
  simp only [hsz, hge, ↓reduceIte, hHR, Bool.not_true, Bool.false_eq_true, hBR, hdup,
    checkRecord_typ_zero_none]
  split_ifs <;> rfl

/-- All three host-side allocation gates succeed (`BodyAllocation`, `DimensionsAllocation`,
`IndexAllocation`). -/
def NoAllocFailure {H : Type} {inst : NamedScanHost H} {c : NamedScan.Container}
    {cm : Std.U64} (model : ScanHostModel inst c cm) : Prop :=
  (∀ h len, model.bodyAllocOk h len = true) ∧
  (∀ h rank, model.dimsAllocOk h rank = true) ∧
  (∀ h nl er, model.indexAllocOk h nl er = true)

private theorem get_eight_rest {bs : Bytes} {w : ℕ} {rest : Bytes}
    (h : NamedScan.get 8 bs = some (w, rest)) : rest = bs.drop 8 := by
  rcases bs with _|⟨b0,_|⟨b1,_|⟨b2,_|⟨b3,_|⟨b4,_|⟨b5,_|⟨b6,_|⟨b7,tl⟩⟩⟩⟩⟩⟩⟩⟩
  all_goals simp [NamedScan.get] at h
  exact h.2.symm

private theorem readWords_drop_step {k : ℕ} {bs : Bytes} {ws : List ℕ} {rem : Bytes}
    (h : NamedScan.readWords k bs = some (ws, rem)) :
    ∃ (hlen : ws.length = k),
      ∀ i (hi : i < k),
        NamedScan.get 8 (bs.drop (8 * i)) = some (ws[i]'(by omega), bs.drop (8 * (i + 1))) := by
  induction k generalizing bs ws with
  | zero =>
    simp [NamedScan.readWords] at h
    rcases h with ⟨rfl, _⟩
    exact ⟨rfl, fun i hi => by omega⟩
  | succ k ih =>
    unfold NamedScan.readWords at h
    cases hg : NamedScan.get 8 bs with
    | none => simp [hg] at h
    | some p =>
      obtain ⟨w, rest⟩ := p
      simp only [hg, Bind.bind, Option.bind] at h
      cases hr : NamedScan.readWords k rest with
      | none => simp [hr] at h
      | some q =>
        obtain ⟨tl, rem'⟩ := q
        simp only [hr, Pure.pure, Option.some.injEq, Prod.mk.injEq] at h
        rcases h with ⟨rfl, rfl⟩
        have hrest : rest = bs.drop 8 := get_eight_rest hg
        obtain ⟨hlen, hstep⟩ := ih hr
        refine ⟨by simp [hlen], fun i hi => ?_⟩
        cases i with
        | zero =>
          simpa [hrest] using hg
        | succ j =>
          have h1 := hstep j (by omega)
          rw [hrest, List.drop_drop, List.drop_drop] at h1
          have ha : 8 + 8 * j = 8 * (j + 1) := by omega
          have hb : 8 + 8 * (j + 1) = 8 * (j + 1 + 1) := by omega
          rw [ha, hb] at h1
          simpa using h1

private theorem read_named_record_dims_spec {H : Type} (inst : NamedScanHost H)
    {c : NamedScan.Container} {commit_marker : Std.U64}
    (model : ScanHostModel inst c commit_marker)
    (h : H) (nl rank : Std.Usize) (ws : List ℕ)
    (hnl : nl.val ≤ (model.bodySlice h).length)
    (hdims_empty : model.dimsSlice h = [])
    (hcap : rank.val ≤ model.dimsCap h)
    (hwords : NamedScan.readWords rank.val ((toBytes (model.bodySlice h)).drop (nl.val + 16)) =
      some (ws, [])) :
    ∃ ok_res h',
      read_named_record_dims inst h nl rank = ok (ok_res, h') ∧
      model.accepted h' = model.accepted h ∧
      model.bodySlice h' = model.bodySlice h ∧
      model.dimsCap h' = model.dimsCap h ∧
      (ok_res = true ↔ ∀ w ∈ ws, w ≤ Usize.max) ∧
      (ok_res = true → model.dimsSlice h' = ws) := by
  have hU := usize_max_ge
  obtain ⟨hws_len, hws_step⟩ := readWords_drop_step hwords
  have hspec : read_named_record_dims inst h nl rank ⦃ res =>
      model.accepted res.2 = model.accepted h ∧
      model.bodySlice res.2 = model.bodySlice h ∧
      model.dimsCap res.2 = model.dimsCap h ∧
      (res.1 = true ↔ ∀ w ∈ ws, w ≤ Usize.max) ∧
      (res.1 = true → model.dimsSlice res.2 = ws) ⦄ := by
    unfold read_named_record_dims read_named_record_dims_loop
    apply loop.spec_decr_nat
      (fun st : H × Std.Usize × Std.Usize × Bool =>
        if st.2.2.2 then (rank.val - st.2.1.val) + 1 else 0)
      (fun st =>
        model.accepted st.1 = model.accepted h ∧
        model.bodySlice st.1 = model.bodySlice h ∧
        model.dimsCap st.1 = model.dimsCap h ∧
        st.2.1.val ≤ rank.val ∧
        st.2.2.1.val = 16 + 8 * st.2.1.val ∧
        (st.2.2.2 = true →
          model.dimsSlice st.1 = ws.take st.2.1.val ∧
          ∀ w ∈ ws.take st.2.1.val, w ≤ Usize.max) ∧
        (st.2.2.2 = false → ∃ w ∈ ws, Usize.max < w))
    · rintro ⟨hk, idx, off, ok1⟩ ⟨hacc, hbody, hcap_k, hidx_le, hoff_eq, hok_t, hok_f⟩
      dsimp only at *
      unfold read_named_record_dims_loop.body
      cases ok1 with
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        obtain ⟨w, hw, hwgt⟩ := hok_f rfl
        exact ⟨hacc, hbody, hcap_k,
          ⟨(fun hc => by cases hc), fun hall => absurd (hall w hw) (by omega)⟩,
          (fun hc => by cases hc)⟩
      | true =>
        simp only [↓reduceIte]
        obtain ⟨hdims_k, hfit_k⟩ := hok_t rfl
        by_cases hlt : idx < rank
        · simp only [hlt, ↓reduceIte]
          have hidx_lt : idx.val < rank.val := hlt
          rw [model.record_body_eq hk, bind_ok]
          have hnl_k : nl.val ≤ (model.bodySlice hk).length := by rw [hbody]; exact hnl
          have hnl_not_gt : ¬ nl > (model.bodySlice hk).len := by scalar_tac
          simp only [hnl_not_gt, ↓reduceIte]
          obtain ⟨m, hm, hml, hmv⟩ := rangeFrom_index_ok (model.bodySlice hk) nl hnl_k
          rw [hm, bind_ok]
          obtain ⟨r, hr, hrv⟩ := catalog_get_u64_final m off
          rw [hr, bind_ok]
          have hdrop_eq : (toBytes m).drop off.val =
              ((toBytes (model.bodySlice h)).drop (nl.val + 16)).drop (8 * idx.val) := by
            simp only [toBytes, hmv, hbody, List.map_drop, List.drop_drop, hoff_eq]
            congr 1; omega
          have hget := hws_step idx.val hidx_lt
          rw [← hdrop_eq] at hget
          cases r with
          | none =>
            rw [hget] at hrv; cases hrv
          | some p =>
            obtain ⟨word, next⟩ := p
            obtain ⟨hnext_v, _, hget_r⟩ := hrv
            rw [hget] at hget_r
            simp only [Option.some.injEq, Prod.mk.injEq] at hget_r
            have hword_val : word.val = ws[idx.val]'(by omega) := hget_r.1.symm
            simp only [uncurry_apply_pair, lift, bind_ok]
            by_cases hfit : word ≤ UScalar.cast .U64 core.num.Usize.MAX
            · simp only [hfit, ↓reduceIte]
              have hw_le : word.val ≤ Usize.max := by
                have := cast_u64_usize_max
                have : word.val ≤ (UScalar.cast .U64 core.num.Usize.MAX).val := hfit
                omega
              have hw_cast : (UScalar.cast .Usize word).val = ws[idx.val]'(by omega) := by
                rw [cast_to_usize_val word hw_le, hword_val]
              have hlen_lt : (model.dimsSlice hk).length < model.dimsCap hk := by
                rw [hdims_k, List.length_take, hws_len, hcap_k]; omega
              obtain ⟨hk1, hpush, h1acc, h1body, h1cap, h1dims⟩ :=
                model.push_dim_ok hk (UScalar.cast .Usize word) hlen_lt
              rw [hpush, bind_ok]
              obtain ⟨idx1, hidx1, hidx1v⟩ := wp_spec_to_exists
                (Usize.add_spec (x := idx) (y := 1#usize) (by
                  have := usize_val_le_max rank; simp only [UScalar.ofNatCore_val_eq]; omega))
              have hidx1v' : idx1.val = idx.val + 1 := by
                simp only [UScalar.ofNatCore_val_eq] at hidx1v; omega
              rw [hidx1, bind_ok, WP.spec_ok]
              dsimp only
              have htake_succ : ws.take (idx.val + 1) =
                  ws.take idx.val ++ [ws[idx.val]'(by omega)] :=
                List.take_add_one (l := ws) (i := idx.val) |>.trans
                  (by simp [List.getElem?_eq_getElem (show idx.val < ws.length by omega)])
              refine ⟨⟨h1acc.trans hacc, h1body.trans hbody, h1cap.trans hcap_k,
                by omega, by omega, fun _ => ⟨?_, ?_⟩, (fun hc => by cases hc)⟩, by simp; omega⟩
              · rw [h1dims, hdims_k, hw_cast, hidx1v', htake_succ]
              · intro w hw
                rw [hidx1v', htake_succ, List.mem_append, List.mem_singleton] at hw
                rcases hw with hw | rfl
                · exact hfit_k w hw
                · omega
            · simp only [hfit, ↓reduceIte, WP.spec_ok]
              have hw_gt : Usize.max < ws[idx.val]'(by omega) := by
                have := cast_u64_usize_max
                have : ¬ word.val ≤ (UScalar.cast .U64 core.num.Usize.MAX).val := hfit
                omega
              refine ⟨⟨hacc, hbody, hcap_k, hidx_le, hoff_eq, (fun hc => by cases hc),
                fun _ => ⟨ws[idx.val]'(by omega), List.getElem_mem _, hw_gt⟩⟩, by simp⟩
        · simp only [hlt, ↓reduceIte, WP.spec_ok]
          have hidx_eq : idx.val = rank.val := by
            have : ¬ idx.val < rank.val := hlt; omega
          have htake_all : ws.take idx.val = ws := by
            rw [hidx_eq, ← hws_len, List.take_length]
          rw [htake_all] at hdims_k hfit_k
          exact ⟨hacc, hbody, hcap_k, ⟨fun _ => hfit_k, fun _ => trivial⟩, fun _ => hdims_k⟩
    · refine ⟨rfl, rfl, rfl, by simp, by simp, fun _ => ⟨by simp [hdims_empty], by simp⟩,
        fun hc => by cases hc⟩
  obtain ⟨⟨ok_res, h'⟩, hres, hv⟩ := wp_spec_to_exists hspec
  exact ⟨ok_res, h', hres, hv⟩

/-! ## `NamedScan.inspect` -/

/-- **`NamedScan.inspect`**: `named_scan_inspect` refines `NamedScan.inspect` on every container
and offset for both 32-bit and 64-bit `usize`. On `.Advance`, the candidate's dimensions fit
`usize`, `host'` holds the prepared/populated dimensions (`sp + er ≤ dimsSlice.length ≤ dimsCap`),
and `NamedScan.inspect c seen p` advances identically. On `.Fail`, either `NamedScan.inspect`
fails with the matching status word or a host allocation gate (`bodyAllocOk`/`dimsAllocOk`) failed.
On `.Stop`, `NamedScan.inspect (containerForUsize c) seen p = .stop`, which is either
`NamedScan.inspect c seen p = .stop` or (on 32-bit only) the dimension-conversion stop after
`prepare_dims` when `¬ CandidateDimsFitUsize (c.atOffset p)`. -/
theorem inspect_final {H : Type} (inst : NamedScanHost H) {c : NamedScan.Container}
    {commit_marker : Std.U64} (model : ScanHostModel inst c commit_marker)
    (host : H) (size p : Std.Usize) (hsize : size.val = c.size) :
    ∃ out host',
      named_scan_inspect inst host size p commit_marker = ok (out, host') ∧
      model.accepted host' = model.accepted host ∧
      let seen := ((model.accepted host).map (·.fields.name)).reverse
      match out with
      | .Stop =>
          NamedScan.inspect (containerForUsize c) seen p.val = .stop ∧
          (NamedScan.inspect c seen p.val = .stop ∨ ¬ CandidateDimsFitUsize (c.atOffset p.val))
      | .Fail st =>
          (∃ e, NamedScan.inspect c seen p.val = .fail e ∧
            NamedScan.inspect (containerForUsize c) seen p.val = .fail e ∧
            st.val = scanStatusWord e) ∨
          (st = STATUS_ALLOCATION ∧ ∃ h1 len, model.bodyAllocOk h1 len = false) ∨
          (st = STATUS_DIMENSIONS_ALLOCATION ∧ ∃ h2 rank, model.dimsAllocOk h2 rank = false)
      | .Advance nl typ width sp er po next =>
          nl.val ≤ (model.bodySlice host').length ∧
          sp.val + er.val ≤ (model.dimsSlice host').length ∧
          (model.dimsSlice host').length ≤ model.dimsCap host' ∧
          CandidateDimsFitUsize (c.atOffset p.val) ∧
          let nm := (toBytes (model.bodySlice host')).take nl.val
          let g := (model.dimsSlice host').take sp.val
          let e := ((model.dimsSlice host').drop sp.val).take er.val
          NamedScan.inspect c seen p.val =
            .advance ⟨⟨nm, typ.val, width.val, g, e⟩, po.val⟩ next.val ∧
          NamedScan.inspect (containerForUsize c) seen p.val =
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
    have hlt : c.size - p.val < 72 := by have : size.val < p.val := hpgt; omega
    refine ⟨.Stop, host, rfl, rfl,
      inspect_containerForUsize_of_pre_check_stop hlt, .inl ?_⟩
    unfold NamedScan.inspect; simp [hlt]
  · simp only [hpgt, ↓reduceIte]
    have hple : p.val ≤ size.val := by scalar_tac
    obtain ⟨rem, hrem, hremv⟩ := wp_spec_to_exists (Usize.sub_spec (x := size) (y := p) (by scalar_tac))
    have hremv' : rem.val = c.size - p.val := by omega
    rw [hrem, bind_ok]
    simp only [lift, bind_ok]
    by_cases hshort : rem < UScalar.cast .Usize NAMED_RECORD_HEADER_BYTES
    · simp only [hshort, ↓reduceIte]
      have hlt : c.size - p.val < 72 := by
        have : rem.val < (UScalar.cast .Usize NAMED_RECORD_HEADER_BYTES).val := hshort; omega
      refine ⟨.Stop, host, rfl, rfl,
        inspect_containerForUsize_of_pre_check_stop hlt, .inl ?_⟩
      unfold NamedScan.inspect; simp [hlt]
    · simp only [hshort, ↓reduceIte]
      have hge72 : ¬ c.size - p.val < 72 := by
        have : ¬ rem.val < (UScalar.cast .Usize NAMED_RECORD_HEADER_BYTES).val := hshort; omega
      obtain ⟨h1, rh1, hrh, h1acc, h1f⟩ :=
        model.read_record_header_ok host p (Array.repeat 72#usize 0#u8) (by omega)
      rw [hrh, bind_ok, uncurry_apply_pair, uncurry_apply_pair]
      cases hHR : a.headerRead with
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        refine ⟨.Fail STATUS_METADATA_READ, h1, rfl, h1acc,
          .inl ⟨.metadataRead, ?_, inspect_containerForUsize_of_headerRead_false hge72 hHR,
            status_metadata_read_val⟩⟩
        unfold NamedScan.inspect; simp [hge72, a, hHR]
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
          refine ⟨.Stop, h1, rfl, h1acc,
            inspect_containerForUsize_of_invalidHeader hge72 hHR hnv, .inl ?_⟩
          unfold NamedScan.inspect; simp [hge72, a, hHR, hnv]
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
          obtain ⟨h2, hrb, h2acc, h2body⟩ :=
            model.read_record_body_ok h1 p.val off hdr.body_len hvh hoffv' hbl_eq
          rw [hrb, bind_ok, uncurry_apply_pair]
          cases hba : model.bodyAllocOk h1 hdr.body_len with
          | false =>
            simp only [Bool.not_false, ↓reduceIte, bne_iff_ne, ne_eq,
              status_allocation_ne_zero, not_false_eq_true]
            exact ⟨.Fail STATUS_ALLOCATION, h2, rfl, h2acc.trans h1acc,
              .inr (.inl ⟨rfl, h1, hdr.body_len, hba⟩)⟩
          | true =>
            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
            cases hBR : a.bodyRead with
            | false =>
              simp only [Bool.not_false, ↓reduceIte, bne_iff_ne, ne_eq,
                status_metadata_read_ne_zero, not_false_eq_true]
              refine ⟨.Fail STATUS_METADATA_READ, h2, rfl, h2acc.trans h1acc,
                .inl ⟨.metadataRead, ?_,
                  inspect_containerForUsize_of_bodyRead_false hge72 hHR hvh hBR,
                  status_metadata_read_val⟩⟩
              unfold NamedScan.inspect; simp [hge72, a, hHR, hvh, hBR]
            | true =>
              simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, bne_self_eq_false]
              obtain ⟨hbody_len, hbody_nm, hbody_gn, hbody_en, hbody_dims⟩ :=
                h2body (by simp [hba, a, hBR])
              have hnl_body : hdr.name_len.val ≤ (model.bodySlice h2).length := by
                rw [hbody_len, hbl_eq, hnl_eq]; omega
              rw [model.record_body_eq h2, bind_ok]
              have hlen_eq : (model.bodySlice h2).len = hdr.body_len := by
                apply UScalar.eq_of_val_eq; rw [Slice.len_val, hbody_len]
              simp only [hlen_eq, bne_self_eq_false]
              rw [model.seen_name_ok h2 hdr.name_len hnl_body, bind_ok]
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
                refine ⟨.Stop, h2, rfl, h2acc.trans h1acc,
                  inspect_containerForUsize_of_dup hge72 hHR hvh hBR hdup, .inl ?_⟩
                unfold NamedScan.inspect; simp [hge72, a, hHR, hvh, hBR, hdup]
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
                  refine ⟨.Stop, h2, rfl, h2acc.trans h1acc,
                    inspect_containerForUsize_of_bad_layout hge72 hHR hvh hBR hdup hrrv, .inl ?_⟩
                  unfold NamedScan.inspect; simp [hge72, a, hHR, hvh, hBR, hdup, hcr_none]
                | some ranks =>
                  obtain ⟨nr, er, rank⟩ := ranks
                  obtain ⟨hlay_t, hnr_eq, her_eq, hrank_eq, hrank_1024⟩ := hrrv
                  rw [hml_eq] at hlay_t
                  simp only [uncurry_apply_pair]
                  obtain ⟨h3, hpd, h3acc, h3body, h3dims_prep⟩ := model.prepare_dims_ok h2 rank
                  rw [hpd, bind_ok, uncurry_apply_pair]
                  cases hda : model.dimsAllocOk h2 rank with
                  | false =>
                    simp only [Bool.false_eq_true, ↓reduceIte]
                    exact ⟨.Fail STATUS_DIMENSIONS_ALLOCATION, h3, rfl,
                      h3acc.trans (h2acc.trans h1acc),
                      .inr (.inr ⟨rfl, h2, rank, hda⟩)⟩
                  | true =>
                    simp only [↓reduceIte]
                    obtain ⟨h3dims_empty, h3cap⟩ := h3dims_prep hda
                    have hdims_words : NamedScan.readWords rank.val
                        ((toBytes (model.bodySlice h3)).drop (hdr.name_len.val + 16)) =
                        some (a.fields.global ++ a.fields.extra, []) := by
                      rw [h3body, hrank_eq, hnl_eq]
                      exact hbody_dims hlay_t
                    obtain ⟨ok_d, h3d, hrd, h3dacc, h3dbody, h3dcap, hok_iff, h3ddims⟩ :=
                      read_named_record_dims_spec inst model h3 hdr.name_len rank
                        (a.fields.global ++ a.fields.extra)
                        (by rw [h3body]; exact hnl_body) h3dims_empty h3cap hdims_words
                    rw [hrd, bind_ok, uncurry_apply_pair]
                    cases ok_d with
                    | false =>
                      -- 32-bit dimension-conversion stop branch: `read_named_record_dims` rejected
                      -- a dimension word exceeding `Usize.max` after `prepare_dims` succeeded.
                      have hnot_fit : ¬ CandidateDimsFitUsize a := by
                        intro hfit
                        have : false = true := hok_iff.mpr hfit
                        cases this
                      simp only [Bool.false_eq_true, ↓reduceIte]
                      exact ⟨.Stop, h3d, rfl, h3dacc.trans (h3acc.trans (h2acc.trans h1acc)),
                        inspect_containerForUsize_of_not_fit hge72 hHR hvh hBR hdup hnot_fit,
                        .inr hnot_fit⟩
                    | true =>
                      have hcand_fit : CandidateDimsFitUsize a := hok_iff.mp rfl
                      have h3d_eq : model.dimsSlice h3d = a.fields.global ++ a.fields.extra :=
                        h3ddims rfl
                      have h3d_len : (model.dimsSlice h3d).length = rank.val := by
                        rw [h3d_eq, List.length_append, hrank_eq]
                      have h3d_cap_le : (model.dimsSlice h3d).length ≤ model.dimsCap h3d := by
                        rw [h3d_len, h3dcap]; exact h3cap
                      have h3d_glob : (model.dimsSlice h3d).take nr.val = a.fields.global := by
                        rw [h3d_eq, hnr_eq, List.take_left]
                      have h3d_ext : ((model.dimsSlice h3d).drop nr.val).take er.val = a.fields.extra := by
                        rw [h3d_eq, hnr_eq, List.drop_left, her_eq, List.take_length]
                      simp only [↓reduceIte]
                      obtain ⟨r_typ, hr_typ, hr_typv⟩ := catalog_get_u64_spec' rh1.to_slice 48#usize
                      rw [hr_typ, bind_ok]
                      cases r_typ with
                      | none =>
                        simp only [Array.to_slice, Slice.length, Slice.from_val,
                          UScalar.ofNatCore_val_eq] at hr_typv
                        have : rh1.val.length = 72 := by simp
                        omega
                      | some p_typ =>
                        obtain ⟨x_typ, _⟩ := p_typ
                        simp only [uncurry_apply_pair]
                        have hx_typ_val : x_typ.val = a.fields.typ := by
                          rw [hr_typv.2, Array.val_to_slice, htyp]; rfl
                        obtain ⟨r_wid, hr_wid, hr_widv⟩ := catalog_get_u64_spec' rh1.to_slice 56#usize
                        simp only [hr_wid, bind_ok]
                        cases r_wid with
                        | none =>
                          simp only [Array.to_slice, Slice.length, Slice.from_val,
                            UScalar.ofNatCore_val_eq] at hr_widv
                          have : rh1.val.length = 72 := by simp
                          omega
                        | some p_wid =>
                          obtain ⟨x_wid, _⟩ := p_wid
                          simp only [uncurry_apply_pair]
                          have hx_wid_val : x_wid.val = a.fields.width := by
                            rw [hr_widv.2, Array.val_to_slice, hwid]; rfl
                          by_cases hwid_fit : x_wid ≤ UScalar.cast .U64 core.num.Usize.MAX
                          · simp only [hwid_fit, ↓reduceIte]
                            have hwid_u : x_wid.val ≤ Usize.max := by
                              have := cast_u64_usize_max
                              have : x_wid.val ≤ (UScalar.cast .U64 core.num.Usize.MAX).val := hwid_fit
                              omega
                            have hwid_cast : (UScalar.cast .Usize x_wid).val = a.fields.width := by
                              rw [cast_to_usize_val x_wid hwid_u, hx_wid_val]
                            obtain ⟨ocr, hocr, hocrv⟩ := model.check_record_ok h3d hdr.name_len
                              x_typ (UScalar.cast .Usize x_wid) hdr.metadata_len hdr.payload_len nr er
                              (by rw [h3dbody, h3body]; exact hnl_body) (by omega)
                            rw [hocr, bind_ok]
                            have hfields_eq :
                                (⟨(toBytes (model.bodySlice h3d)).take hdr.name_len.val,
                                  x_typ.val, (UScalar.cast .Usize x_wid).val,
                                  (model.dimsSlice h3d).take nr.val,
                                  ((model.dimsSlice h3d).drop nr.val).take er.val⟩ : NamedScan.Fields) =
                                a.fields := by
                              cases ha_f : a.fields
                              simp only [NamedScan.Fields.mk.injEq]
                              refine ⟨?_, ?_, ?_, ?_, ?_⟩
                              · rw [h3dbody, h3body, hnm_eq, ha_f]
                              · rw [hx_typ_val, ha_f]
                              · rw [hwid_cast, ha_f]
                              · rw [h3d_glob, ha_f]
                              · rw [h3d_ext, ha_f]
                            rw [hfields_eq, hml_eq, hpl_eq] at hocrv
                            cases ocr with
                            | none =>
                              have hcr_none : NamedScan.checkRecord a.fields a.metadataLen
                                  (some a.payload) = none := by
                                cases h : NamedScan.checkRecord a.fields a.metadataLen (some a.payload) <;>
                                  simp [h] at hocrv ⊢
                              have hinsp_stop : NamedScan.inspect c seen p.val = .stop := by
                                unfold NamedScan.inspect
                                simp [hge72, a, hHR, hvh, hBR, hdup, hcr_none]
                              refine ⟨.Stop, h3d, rfl,
                                h3dacc.trans (h3acc.trans (h2acc.trans h1acc)),
                                (inspect_containerForUsize_of_fit hcand_fit).trans hinsp_stop, .inl hinsp_stop⟩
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
                                obtain ⟨h4, m1, hrm, h4acc, h4body, h4dims, h4cap, h4cm⟩ :=
                                  model.read_commit_marker_ok h3d p.val moff (Array.repeat 8#usize 0#u8)
                                    hvh hmoffv'
                                rw [hrm, bind_ok, uncurry_apply_pair, uncurry_apply_pair]
                                cases hMR : a.markerRead with
                                | false =>
                                  simp only [Bool.false_eq_true, ↓reduceIte]
                                  have hinsp_mr : NamedScan.inspect c seen p.val = .fail .metadataRead := by
                                    unfold NamedScan.inspect
                                    simp [hge72, a, hHR, hvh, hBR, hdup, hcr_eq, hMR]
                                  exact ⟨.Fail STATUS_METADATA_READ, h4, rfl,
                                    h4acc.trans (h3dacc.trans (h3acc.trans (h2acc.trans h1acc))),
                                    .inl ⟨.metadataRead, hinsp_mr,
                                      (inspect_containerForUsize_of_fit hcand_fit).trans hinsp_mr,
                                      status_metadata_read_val⟩⟩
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
                                    have hinsp_stop : NamedScan.inspect c seen p.val = .stop := by
                                      unfold NamedScan.inspect
                                      simp [hge72, a, hHR, hvh, hBR, hdup, hcr_eq, hMR, hCM]
                                    exact ⟨.Stop, h4, rfl,
                                      h4acc.trans (h3dacc.trans (h3acc.trans (h2acc.trans h1acc))),
                                      (inspect_containerForUsize_of_fit hcand_fit).trans hinsp_stop,
                                      .inl hinsp_stop⟩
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
                                      have hinsp_ret :
                                          NamedScan.inspect c seen p.val = .fail (.unsupportedScalar a.fields.typ) := by
                                        unfold NamedScan.inspect
                                        simp [hge72, a, hHR, hvh, hBR, hdup, hcr_eq, hMR, hCM, hsup_f]
                                      refine ⟨.Fail st, h4, rfl,
                                        h4acc.trans (h3dacc.trans (h3acc.trans (h2acc.trans h1acc))),
                                        .inl ⟨.unsupportedScalar a.fields.typ, hinsp_ret,
                                          (inspect_containerForUsize_of_fit hcand_fit).trans hinsp_ret, ?_⟩⟩
                                      rw [hstv, hx_typ_val]; rfl
                                    | Supported =>
                                      have hsup_t : sup = true := hocrv.symm.trans (by decide)
                                      have hp_max : p.val + a.total ≤ Usize.max := by
                                        have := usize_val_le_max size; omega
                                      obtain ⟨j2, hj2, hj2v⟩ := wp_spec_to_exists
                                        (Usize.add_spec (x := off) (y := hdr.name_len) (by omega))
                                      obtain ⟨j3, hj3, hj3v⟩ := wp_spec_to_exists
                                        (Usize.add_spec (x := j2) (y := hdr.metadata_len) (by omega))
                                      simp only [hj2, bind_ok, hj3]
                                      have hrec_eq :
                                          (⟨⟨(toBytes (model.bodySlice h4)).take hdr.name_len.val,
                                            x_typ.val, (UScalar.cast .Usize x_wid).val,
                                            (model.dimsSlice h4).take nr.val,
                                            ((model.dimsSlice h4).drop nr.val).take er.val⟩,
                                            j3.val⟩ : NamedScan.Record) = a.record p.val := by
                                        unfold NamedScan.Candidate.record
                                        rw [h4dims, h3d_glob, h3d_ext,
                                          h4body, h3dbody, h3body, hnm_eq, hx_typ_val, hwid_cast,
                                          show j3.val = p.val + 72 + a.fields.name.length + a.metadataLen by omega]
                                      have hinsp_adv : NamedScan.inspect c seen p.val =
                                          .advance (a.record p.val) (p.val + a.total) := by
                                        unfold NamedScan.inspect
                                        simp [hge72, a, hHR, hvh, hBR, hdup, hcr_eq, hMR, hCM, hsup_t]
                                      refine ⟨.Advance hdr.name_len x_typ (UScalar.cast .Usize x_wid)
                                        nr er j3 hdr.end_offset, h4, rfl,
                                        h4acc.trans (h3dacc.trans (h3acc.trans (h2acc.trans h1acc))),
                                        by rw [h4body, h3dbody, h3body]; exact hnl_body,
                                        by rw [h4dims, h3d_len]; omega,
                                        by rw [h4dims, h4cap]; exact h3d_cap_le,
                                        hcand_fit, ?_, ?_⟩
                                      · rw [hrec_eq, hend_eq]; exact hinsp_adv
                                      · rw [hrec_eq, hend_eq]
                                        exact (inspect_containerForUsize_of_fit hcand_fit).trans hinsp_adv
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
                            have hinsp_stop : NamedScan.inspect c seen p.val = .stop := by
                              unfold NamedScan.inspect
                              simp [hge72, a, hHR, hvh, hBR, hdup, hcr_none]
                            exact ⟨.Stop, h3d, rfl,
                              h3dacc.trans (h3acc.trans (h2acc.trans h1acc)),
                              (inspect_containerForUsize_of_fit hcand_fit).trans hinsp_stop,
                              .inl hinsp_stop⟩

/-! ## `ScanContracts.scanStep` -/

/-- **`ScanContracts.scanStep`**: `named_scan_step` refines `ScanContracts.scanStep` on every
container and offset for both 32-bit and 64-bit `usize`, propagating both host allocation gates
(with `indexAllocOk` bound to the actual `name_len` and `extra_rank` after `prepare_dims`) and
the 32-bit dimension-conversion stop. -/
theorem scanStep_final {H : Type} (inst : NamedScanHost H) {c : NamedScan.Container}
    {commit_marker : Std.U64} (model : ScanHostModel inst c commit_marker)
    (host : H) (size p : Std.Usize) (hsize : size.val = c.size) :
    ∃ r host',
      named_scan_step inst host size p commit_marker = ok (r, host') ∧
      match r with
      | .Ok none =>
          ScanContracts.scanStep (containerForUsize c) (model.accepted host) p.val =
            .ok (model.accepted host', none) ∧
          (ScanContracts.scanStep c (model.accepted host) p.val = .ok (model.accepted host', none) ∨
            (model.accepted host' = model.accepted host ∧ ¬ CandidateDimsFitUsize (c.atOffset p.val)))
      | .Ok (some next) =>
          ScanContracts.scanStep c (model.accepted host) p.val =
            .ok (model.accepted host', some next.val) ∧
          ScanContracts.scanStep (containerForUsize c) (model.accepted host) p.val =
            .ok (model.accepted host', some next.val)
      | .Err st =>
          (∃ e, ScanContracts.scanStep c (model.accepted host) p.val = .error e ∧
            ScanContracts.scanStep (containerForUsize c) (model.accepted host) p.val = .error e ∧
            st.val = scanStatusWord e) ∨
          (st = STATUS_ALLOCATION ∧ ∃ h1 len, model.bodyAllocOk h1 len = false) ∨
          (st = STATUS_DIMENSIONS_ALLOCATION ∧ ∃ h2 rank, model.dimsAllocOk h2 rank = false) ∨
          (st = STATUS_INDEX_ALLOCATION ∧ ∃ h3 nl er, model.indexAllocOk h3 nl er = false) := by
  unfold named_scan_step
  obtain ⟨out, h1, hout, h1acc, houtv⟩ := inspect_final inst model host size p hsize
  rw [hout, bind_ok, uncurry_apply_pair]
  cases out with
  | Stop =>
    obtain ⟨hstop_u, hstop_c⟩ := houtv
    refine ⟨.Ok none, h1, rfl, ?_, ?_⟩
    · unfold ScanContracts.scanStep; rw [hstop_u, h1acc]
    · rcases hstop_c with hc | hnot
      · left; unfold ScanContracts.scanStep; rw [hc, h1acc]
      · exact .inr ⟨h1acc, hnot⟩
  | Fail st =>
    refine ⟨.Err st, h1, rfl, ?_⟩
    rcases houtv with ⟨e, he, heu, hstv⟩ | hba | hda
    · left; refine ⟨e, ?_, ?_, hstv⟩ <;> (unfold ScanContracts.scanStep; simp [he, heu])
    · exact .inr (.inl hba)
    · exact .inr (.inr (.inl hda))
  | Advance nl typ width sp er po next =>
    dsimp only
    obtain ⟨hnl_body, hrank_le, hcap_le, _, hinsp_c, hinsp_u⟩ := houtv
    obtain ⟨h2, hpush, _, h2acc⟩ :=
      model.push_record_ok h1 nl typ width sp er po hnl_body hrank_le hcap_le
    rw [hpush, bind_ok, uncurry_apply_pair]
    cases hia : model.indexAllocOk h1 nl er with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact ⟨.Err STATUS_INDEX_ALLOCATION, h2, rfl,
        .inr (.inr (.inr ⟨rfl, h1, nl, er, hia⟩))⟩
    | true =>
      simp only [↓reduceIte]
      have hacc2 := h2acc hia
      refine ⟨.Ok (some next), h2, rfl, ?_, ?_⟩
      · unfold ScanContracts.scanStep
        rw [hinsp_c, hacc2, h1acc]
      · unfold ScanContracts.scanStep
        rw [hinsp_u, hacc2, h1acc]

/-! ## `ScanContracts.scanLoop`, `NamedScan.scan`, and `NamedScan.scanRoot` -/

/-- **`ScanContracts.scanLoop`**: `named_scan_loop` refines `ScanContracts.scanLoop` on every
container for both 32-bit and 64-bit `usize`, returning either `ScanContracts.scanLoop c`'s exact
result, the 32-bit dimension-conversion stop matching `ScanContracts.scanLoop (containerForUsize c)`,
or a triggered host allocation error. -/
theorem scanLoop_final {H : Type} (inst : NamedScanHost H) {c : NamedScan.Container}
    {commit_marker : Std.U64} (model : ScanHostModel inst c commit_marker)
    (host : H) (size max_records start_p : Std.Usize)
    (hsize : size.val = c.size) :
    ∃ r host',
      named_scan_loop inst host size max_records start_p commit_marker = ok (r, host') ∧
      match r with
      | .Ok tail =>
          ScanContracts.scanLoop (containerForUsize c) max_records.val (model.accepted host) start_p.val =
            .ok (model.accepted host', tail.val) ∧
          (ScanContracts.scanLoop c max_records.val (model.accepted host) start_p.val =
            .ok (model.accepted host', tail.val) ∨
            (tail.val < c.size ∧ ¬ CandidateDimsFitUsize (c.atOffset tail.val)))
      | .Err st =>
          (∃ e, ScanContracts.scanLoop c max_records.val (model.accepted host) start_p.val = .error e ∧
            st.val = scanStatusWord e) ∨
          (st = STATUS_ALLOCATION ∧ ∃ h1 len, model.bodyAllocOk h1 len = false) ∨
          (st = STATUS_DIMENSIONS_ALLOCATION ∧ ∃ h2 rank, model.dimsAllocOk h2 rank = false) ∨
          (st = STATUS_INDEX_ALLOCATION ∧ ∃ h3 nl er, model.indexAllocOk h3 nl er = false) := by
  have hspec : named_scan_loop inst host size max_records start_p commit_marker ⦃ res =>
      match res.1 with
      | .Ok tail =>
          ScanContracts.scanLoop (containerForUsize c) max_records.val (model.accepted host) start_p.val =
            .ok (model.accepted res.2, tail.val) ∧
          (ScanContracts.scanLoop c max_records.val (model.accepted host) start_p.val =
            .ok (model.accepted res.2, tail.val) ∨
            (tail.val < c.size ∧ ¬ CandidateDimsFitUsize (c.atOffset tail.val)))
      | .Err st =>
          (∃ e, ScanContracts.scanLoop c max_records.val (model.accepted host) start_p.val = .error e ∧
            st.val = scanStatusWord e) ∨
          (st = STATUS_ALLOCATION ∧ ∃ h1 len, model.bodyAllocOk h1 len = false) ∨
          (st = STATUS_DIMENSIONS_ALLOCATION ∧ ∃ h2 rank, model.dimsAllocOk h2 rank = false) ∨
          (st = STATUS_INDEX_ALLOCATION ∧ ∃ h3 nl er, model.indexAllocOk h3 nl er = false) ⦄ := by
    unfold named_scan_loop named_scan_loop_loop
    apply loop.spec_decr_nat
      (fun st : H × Std.Usize × Std.Usize => st.2.2.val)
      (fun st =>
        ScanContracts.scanLoop c st.2.2.val (model.accepted st.1) st.2.1.val =
          ScanContracts.scanLoop c max_records.val (model.accepted host) start_p.val ∧
        ScanContracts.scanLoop (containerForUsize c) st.2.2.val (model.accepted st.1) st.2.1.val =
          ScanContracts.scanLoop (containerForUsize c) max_records.val (model.accepted host) start_p.val)
    · rintro ⟨hk, pk, rem⟩ ⟨hinv_c, hinv_u⟩
      dsimp only at *
      unfold named_scan_loop_loop.body
      by_cases hlt : pk < size
      · simp only [hlt, ↓reduceIte]
        have hlt_n : pk.val < c.size := by have : pk.val < size.val := hlt; omega
        by_cases hrem0 : rem = 0#usize
        · simp only [hrem0, ↓reduceIte, WP.spec_ok]
          left
          refine ⟨.recordLimit, ?_, status_record_limit_val⟩
          rw [← hinv_c, hrem0]
          simp [ScanContracts.scanLoop, hlt_n]
        · simp only [hrem0, ↓reduceIte]
          have hrem_pos : 0 < rem.val := by
            have : rem.val ≠ 0 := fun e => hrem0 (UScalar.eq_of_val_eq e); omega
          obtain ⟨k, hk_eq⟩ : ∃ k, rem.val = k + 1 := ⟨rem.val - 1, by omega⟩
          obtain ⟨sr, h1, hsr, hsrv⟩ := scanStep_final inst model hk size pk hsize
          change (do
            let (r, host1) ← named_scan_step inst hk size pk commit_marker
            match r with
            | core.result.Result.Ok o =>
              match o with
              | none => ok (done (core.result.Result.Ok pk, host1))
              | some next => do
                let remaining1 ← rem - 1#usize
                ok (cont (host1, next, remaining1))
            | core.result.Result.Err status => ok (done (core.result.Result.Err status, host1))) ⦃ _ ⦄
          rw [hsr, bind_ok]
          cases sr with
          | Err st =>
            change ok (done (core.result.Result.Err st, h1)) ⦃ _ ⦄
            rw [WP.spec_ok]
            rcases hsrv with ⟨e, he, _, hstv⟩ | hba | hda | hia
            · left; refine ⟨e, ?_, hstv⟩
              rw [← hinv_c, hk_eq, ScanContracts.scanLoop, ite_eq_left hlt_n, he]
            · exact .inr (.inl hba)
            · exact .inr (.inr (.inl hda))
            · exact .inr (.inr (.inr hia))
          | Ok o =>
            cases o with
            | none =>
              obtain ⟨hstep_u, hstep_c⟩ := hsrv
              change ok (done (core.result.Result.Ok pk, h1)) ⦃ _ ⦄
              rw [WP.spec_ok]
              refine ⟨?_, ?_⟩
              · rw [← hinv_u, hk_eq, ScanContracts.scanLoop,
                  ite_eq_left (show pk.val < (containerForUsize c).size from hlt_n), hstep_u]
              · rcases hstep_c with hc | ⟨_, hnot⟩
                · left; rw [← hinv_c, hk_eq, ScanContracts.scanLoop, ite_eq_left hlt_n, hc]
                · exact .inr ⟨hlt_n, hnot⟩
            | some next =>
              obtain ⟨hstep_c, hstep_u⟩ := hsrv
              change (do
                let remaining1 ← rem - 1#usize
                ok (cont (h1, next, remaining1))) ⦃ _ ⦄
              obtain ⟨rem1, hrem1, hrem1v⟩ := wp_spec_to_exists
                (Usize.sub_spec (x := rem) (y := 1#usize) (by scalar_tac))
              have hrem1v' : rem1.val = k := by simp only [UScalar.ofNatCore_val_eq] at hrem1v; omega
              rw [hrem1, bind_ok, WP.spec_ok]
              dsimp only
              refine ⟨⟨?_, ?_⟩, by omega⟩
              · rw [← hinv_c, hk_eq, ScanContracts.scanLoop, ite_eq_left hlt_n, hstep_c, hrem1v']
              · rw [← hinv_u, hk_eq, ScanContracts.scanLoop,
                  ite_eq_left (show pk.val < (containerForUsize c).size from hlt_n), hstep_u, hrem1v']
      · simp only [hlt, ↓reduceIte, WP.spec_ok]
        have hge : ¬ pk.val < c.size := by have : ¬ pk.val < size.val := hlt; omega
        refine ⟨?_, .inl ?_⟩
        · rw [← hinv_u]
          cases hr : rem.val with
          | zero => simp [ScanContracts.scanLoop, containerForUsize, hge]
          | succ m => simp [ScanContracts.scanLoop, containerForUsize, hge]
        · rw [← hinv_c]
          cases hr : rem.val with
          | zero => simp [ScanContracts.scanLoop, hge]
          | succ m => simp [ScanContracts.scanLoop, hge]
    · exact ⟨rfl, rfl⟩
  obtain ⟨⟨r, host'⟩, hr, hv⟩ := wp_spec_to_exists hspec
  exact ⟨r, host', hr, hv⟩

/-- **`NamedScan.scan`**: `named_scan_loop` refines `NamedScan.scan` directly via
`ScanContracts.scanLoop_eq_scan` on every container for both 32-bit and 64-bit `usize`. -/
theorem scan_final {H : Type} (inst : NamedScanHost H) {c : NamedScan.Container}
    {commit_marker : Std.U64} (model : ScanHostModel inst c commit_marker)
    (host : H) (size max_records start_p : Std.Usize)
    (hsize : size.val = c.size) :
    ∃ r host',
      named_scan_loop inst host size max_records start_p commit_marker = ok (r, host') ∧
      let seen := ((model.accepted host).map (·.fields.name)).reverse
      match r with
      | .Ok tail =>
          (∃ rs, NamedScan.scan (containerForUsize c) max_records.val start_p.val seen =
              .ok (rs, tail.val) ∧
            model.accepted host' = model.accepted host ++ rs) ∧
          ((∃ rs, NamedScan.scan c max_records.val start_p.val seen = .ok (rs, tail.val) ∧
              model.accepted host' = model.accepted host ++ rs) ∨
            (tail.val < c.size ∧ ¬ CandidateDimsFitUsize (c.atOffset tail.val)))
      | .Err st =>
          (∃ e, NamedScan.scan c max_records.val start_p.val seen = .error e ∧
            st.val = scanStatusWord e) ∨
          (st = STATUS_ALLOCATION ∧ ∃ h1 len, model.bodyAllocOk h1 len = false) ∨
          (st = STATUS_DIMENSIONS_ALLOCATION ∧ ∃ h2 rank, model.dimsAllocOk h2 rank = false) ∨
          (st = STATUS_INDEX_ALLOCATION ∧ ∃ h3 nl er, model.indexAllocOk h3 nl er = false) := by
  obtain ⟨r, host', hr, hv⟩ := scanLoop_final inst model host size max_records start_p hsize
  refine ⟨r, host', hr, ?_⟩
  have hlink_c := ScanContracts.scanLoop_eq_scan c max_records.val (model.accepted host) start_p.val
  have hlink_u := ScanContracts.scanLoop_eq_scan (containerForUsize c) max_records.val
    (model.accepted host) start_p.val
  cases r with
  | Ok tail =>
    obtain ⟨hvu, hvc⟩ := hv
    rw [hlink_u] at hvu
    refine ⟨?_, ?_⟩
    · cases hs : NamedScan.scan (containerForUsize c) max_records.val start_p.val
          ((model.accepted host).map (·.fields.name)).reverse with
      | error e => rw [hs] at hvu; cases hvu
      | ok t =>
        rw [hs] at hvu
        simp only [Except.map, Except.ok.injEq, Prod.mk.injEq] at hvu
        exact ⟨t.1, by simp [← hvu.2], hvu.1.symm⟩
    · rcases hvc with hvc | hnot
      · left
        rw [hlink_c] at hvc
        cases hs : NamedScan.scan c max_records.val start_p.val
            ((model.accepted host).map (·.fields.name)).reverse with
        | error e => rw [hs] at hvc; cases hvc
        | ok t =>
          rw [hs] at hvc
          simp only [Except.map, Except.ok.injEq, Prod.mk.injEq] at hvc
          exact ⟨t.1, by simp [← hvc.2], hvc.1.symm⟩
      · exact .inr hnot
  | Err st =>
    rcases hv with ⟨e, he, hstv⟩ | hba | hda | hia
    · left
      rw [hlink_c] at he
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
empty `host` on every container for both 32-bit and 64-bit `usize`. On `Ok tail`, the accepted
records and tail match `NamedScan.scanRoot (containerForUsize c) max_records.val` (which equals
`NamedScan.scanRoot c max_records.val` unless a 32-bit dimension conversion stopped the scan at
`tail < c.size`); on `Err st`, either `NamedScan.scanRoot c max_records.val` fails with the
matching status word or a host allocation gate failed. -/
theorem scanRoot_final {H : Type} (inst : NamedScanHost H) {c : NamedScan.Container}
    {commit_marker : Std.U64} (model : ScanHostModel inst c commit_marker)
    (host : H) (size max_records : Std.Usize)
    (hsize : size.val = c.size) (hempty : model.accepted host = []) :
    ∃ r host',
      named_scan_root inst host size max_records commit_marker = ok (r, host') ∧
      match r with
      | .Ok tail =>
          NamedScan.scanRoot (containerForUsize c) max_records.val =
            .ok (model.accepted host', tail.val) ∧
          (NamedScan.scanRoot c max_records.val = .ok (model.accepted host', tail.val) ∨
            (tail.val < c.size ∧ ¬ CandidateDimsFitUsize (c.atOffset tail.val)))
      | .Err st =>
          (∃ e, NamedScan.scanRoot c max_records.val = .error e ∧ st.val = scanStatusWord e) ∨
          (st = STATUS_ALLOCATION ∧ ∃ h1 len, model.bodyAllocOk h1 len = false) ∨
          (st = STATUS_DIMENSIONS_ALLOCATION ∧ ∃ h2 rank, model.dimsAllocOk h2 rank = false) ∨
          (st = STATUS_INDEX_ALLOCATION ∧ ∃ h3 nl er, model.indexAllocOk h3 nl er = false) := by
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
      model.read_container_header_ok host (Array.repeat 32#usize 0#u8) (by omega)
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
          (UScalar.cast .Usize NAMED_CONTAINER_BYTES) hsize
        refine ⟨r, host', hr, ?_⟩
        have h1emp : model.accepted h1 = [] := h1acc.trans hempty
        rw [h1emp, h32] at hv
        have hu_sz : (containerForUsize c).size = c.size := rfl
        have hu_hr : (containerForUsize c).headerRead = c.headerRead := rfl
        have hu_hv : (containerForUsize c).headerValid = c.headerValid := rfl
        unfold NamedScan.scanRoot
        simp only [hu_sz, hu_hr, hu_hv, hge32, hHR, hHV, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
        cases r with
        | Ok tail =>
          obtain ⟨⟨rsu, hsu, haccu⟩, hvc⟩ := hv
          refine ⟨by simpa using haccu ▸ hsu, ?_⟩
          rcases hvc with ⟨rsc, hsc, haccc⟩ | hnot
          · left; simpa using haccc ▸ hsc
          · exact .inr hnot
        | Err st =>
          rcases hv with ⟨e, he, hstv⟩ | hba | hda | hia
          · exact .inl ⟨e, by simpa using he, hstv⟩
          · exact .inr (.inl hba)
          · exact .inr (.inr (.inl hda))
          · exact .inr (.inr (.inr hia))

/-! ## Non-vacuous satisfiability witness matching production `RootScanHost` -/

/-- A concrete stateless-read host mirroring production `named_mpi::RootScanHost`:
- stores `bodyBuf`, host-owned `dimsBuf` / `dimsCap`, and `out` (no ghost position `atPos` field),
- returns the exact same host `h` on `read_container_header`, `read_record_header`, and
  `read_commit_marker`,
- panics (`fail .panic`) on `seen_name`, `push_dim`, `check_record`, and `push_record` whenever
  slice bounds or prepared-dimension invariants fail (mirroring `&self.body[..name_len]` and
  `&self.dims[..spatial]` / `&self.dims[spatial..spatial + extra_rank]` in `named_mpi.rs`),
- parameterizes `indexAlloc` on `(h, name_len, extra_rank)` to cover size-dependent allocators. -/
structure ConcreteRootScanHost where
  bodyBuf : Slice Std.U8
  dimsBuf : List ℕ
  dimsCap : ℕ
  out : List NamedScan.Record

private def u8OfByte (b : UInt8) : Std.U8 :=
  UScalar.ofNatCore b.toNat (by have := b.toNat_lt; simp [UScalarTy.numBits]; omega)

private theorem u8OfByte_val (b : UInt8) : (u8OfByte b).val = b.toNat :=
  UScalar.ofNatCore_val_eq _

private def byteSliceAt (bs : Bytes) (off len : ℕ) : List Std.U8 :=
  (List.range len).map fun i => u8OfByte (bs.getD (off + i) 0)

private theorem byteSliceAt_length (bs : Bytes) (off len : ℕ) :
    (byteSliceAt bs off len).length = len := by
  simp [byteSliceAt]

private theorem byteSliceAt_toBytes (bs : Bytes) (off len : ℕ) (h : off + len ≤ bs.length) :
    (byteSliceAt bs off len).map (fun b => UInt8.ofNat b.val) = (bs.drop off).take len := by
  apply List.ext_getElem
  · simp [byteSliceAt_length]; omega
  · intro j h1 h2
    have hj : j < len := by simpa [byteSliceAt_length] using h1
    have hidx : off + j < bs.length := by omega
    simp only [byteSliceAt, List.getElem_map, List.getElem_range, u8OfByte_val,
      List.getElem_take, List.getElem_drop, List.getD_eq_getElem?_getD,
      List.getElem?_eq_getElem hidx, Option.getD_some, UInt8.ofNat_toNat]

private def arrayAt (bs : Bytes) (off : ℕ) (n : Std.Usize) : Array Std.U8 n :=
  Array.make n (byteSliceAt bs off n.val) (byteSliceAt_length bs off n.val)

private theorem arrayAt_val (bs : Bytes) (off : ℕ) (n : Std.Usize) :
    (arrayAt bs off n).val = byteSliceAt bs off n.val :=
  Array.make_val n (byteSliceAt bs off n.val) (byteSliceAt_length bs off n.val)

private def sliceAt (bs : Bytes) (off : ℕ) (n : Std.Usize) : Slice Std.U8 :=
  (arrayAt bs off n).to_slice

private theorem sliceAt_val (bs : Bytes) (off : ℕ) (n : Std.Usize) :
    (sliceAt bs off n).val = byteSliceAt bs off n.val := by
  simp [sliceAt, arrayAt_val]

private def emptyByteSlice : Slice Std.U8 :=
  (Array.make 0#usize [] rfl).to_slice

private def wordInBytes (bs : Bytes) (off : ℕ) : ℕ :=
  leValue ((List.range 8).map fun i => (bs.getD (off + i) 0).toNat)

private theorem wordAt_byteSliceAt (bs : Bytes) (off len k : ℕ) (hk : k + 8 ≤ len) :
    wordAt (byteSliceAt bs off len) k = wordInBytes bs (off + k) := by
  unfold wordAt wordInBytes
  congr 1
  apply List.ext_getElem
  · simp
  · intro j h1 h2
    have hj : j < 8 := by simpa using h1
    have hkj : k + j < len := by omega
    simp only [List.getElem_map, List.getElem_range, List.getElem!_eq_getElem?_getD,
      byteSliceAt, List.getElem?_map, List.getElem?_range hkj, Option.map_some,
      Option.getD_some, u8OfByte_val, Nat.add_assoc]

private def byteSliceToBytes (bs : Bytes) (off len : ℕ) : Bytes :=
  (List.range len).map fun i => bs.getD (off + i) 0

private theorem byteSliceToBytes_length (bs : Bytes) (off len : ℕ) :
    (byteSliceToBytes bs off len).length = len := by
  simp [byteSliceToBytes]

private theorem byteSliceToBytes_eq_take (bs : Bytes) (off len : ℕ) (h : off + len ≤ bs.length) :
    byteSliceToBytes bs off len = (bs.drop off).take len := by
  apply List.ext_getElem
  · simp [byteSliceToBytes_length]; omega
  · intro j h1 h2
    have hj : j < len := by simpa [byteSliceToBytes_length] using h1
    have hidx : off + j < bs.length := by omega
    simp only [byteSliceToBytes, List.getElem_map, List.getElem_range,
      List.getElem_take, List.getElem_drop, List.getD_eq_getElem?_getD,
      List.getElem?_eq_getElem hidx, Option.getD_some]

private def fileHeaderValid (bs : Bytes) : Bool :=
  decide (
    ((byteSliceAt bs 0 32).take 8).map (·.val) = namedMagic ∧
    wordAt (byteSliceAt bs 0 32) 8 = 4 ∧
    wordAt (byteSliceAt bs 0 32) 16 = 32 ∧
    wordAt (byteSliceAt bs 0 32) 24 = 0)

private def fileRecordMagicOk (bs : Bytes) (p : ℕ) : Bool :=
  decide (((byteSliceAt bs p 72).take 8).map (·.val) = recordMagic ∧
    wordAt (byteSliceAt bs p 72) 8 = 4)

private def fileCommitOk (bs : Bytes) (off : ℕ) (cm : Std.U64) : Bool :=
  decide (core.num.U64.from_le_bytes (arrayAt bs off 8#usize) = cm)

private def fileGlobal (bs : Bytes) (p : ℕ) : List ℕ :=
  let nl := wordInBytes bs (p + 16)
  (List.range (wordInBytes bs (p + 72 + nl))).map fun i =>
    wordInBytes bs (p + 72 + nl + 16 + 8 * i)

private def fileExtra (bs : Bytes) (p : ℕ) : List ℕ :=
  let nl := wordInBytes bs (p + 16)
  let nr := wordInBytes bs (p + 72 + nl)
  (List.range (wordInBytes bs (p + 72 + nl + 8))).map fun i =>
    wordInBytes bs (p + 72 + nl + 16 + 8 * (nr + i))

/-- The `NamedScan.Container` backed by a concrete file byte image `fileBytes` and read-success
oracle `canRead : ℕ → ℕ → Bool`. -/
def fileContainer (fileBytes : Bytes) (canRead : ℕ → ℕ → Bool) (commitMarker : Std.U64)
    (hfits : fileBytes.length < 2 ^ 63) : NamedScan.Container where
  size := fileBytes.length
  fits := hfits
  headerRead := canRead 0 32
  headerValid := fileHeaderValid fileBytes
  atOffset := fun p =>
    { fields := {
        «name» := byteSliceToBytes fileBytes (p + 72) (wordInBytes fileBytes (p + 16))
        typ := wordInBytes fileBytes (p + 48)
        width := wordInBytes fileBytes (p + 56)
        global := fileGlobal fileBytes p
        extra := fileExtra fileBytes p }
      magicVersionOk := fileRecordMagicOk fileBytes p
      reserved := wordInBytes fileBytes (p + 64)
      metadataLen := wordInBytes fileBytes (p + 24)
      payload := wordInBytes fileBytes (p + 32)
      total := wordInBytes fileBytes (p + 40)
      headerRead := canRead p 72
      bodyRead := canRead (p + 72) (wordInBytes fileBytes (p + 16) + wordInBytes fileBytes (p + 24))
      markerRead := canRead (p + wordInBytes fileBytes (p + 40) - 8) 8
      committed := fileCommitOk fileBytes (p + wordInBytes fileBytes (p + 40) - 8) commitMarker }

/-- Concrete `NamedScanHost` instance for `ConcreteRootScanHost`, matching `named_mpi::RootScanHost`:
every read callback returns `h` unchanged, `prepare_dims` resets `dimsBuf` and sets `dimsCap`,
`push_dim` appends within `dimsCap`, `seen_name`/`check_record`/`push_record` panic (`fail .panic`)
on out-of-bounds `name_len` or unprepared `dimsBuf`, and `indexAlloc` depends on
`(h, name_len, extra_rank)`. -/
def concreteRootScanHostInst (fileBytes : Bytes) (canRead : ℕ → ℕ → Bool)
    (bodyAlloc dimsAlloc : ConcreteRootScanHost → Std.Usize → Bool)
    (indexAlloc : ConcreteRootScanHost → Std.Usize → Std.Usize → Bool) :
    NamedScanHost ConcreteRootScanHost where
  read_container_header h buf :=
    let okRead := canRead 0 32
    ok (okRead, h, if okRead then arrayAt fileBytes 0 32#usize else buf)
  read_record_header h p buf :=
    let okRead := canRead p.val 72
    ok (okRead, h, if okRead then arrayAt fileBytes p.val 72#usize else buf)
  read_record_body h off len :=
    if !bodyAlloc h len then ok (STATUS_ALLOCATION, { h with bodyBuf := emptyByteSlice })
    else if !canRead off.val len.val then ok (STATUS_METADATA_READ, { h with bodyBuf := emptyByteSlice })
    else ok (0#u64, { h with bodyBuf := sliceAt fileBytes off.val len })
  record_body h := ok h.bodyBuf
  seen_name h nl :=
    if nl.val ≤ h.bodyBuf.length then
      ok (decide (((toBytes h.bodyBuf).take nl.val) ∈ h.out.map (·.fields.name)))
    else fail .panic
  prepare_dims h rank :=
    if dimsAlloc h rank then
      ok (true, { h with dimsBuf := [], dimsCap := rank.val })
    else
      ok (false, { h with dimsBuf := [], dimsCap := 0 })
  push_dim h v :=
    if h.dimsBuf.length < h.dimsCap then
      ok { h with dimsBuf := h.dimsBuf ++ [v.val] }
    else fail .panic
  check_record h nl typ width ml pl nr er :=
    if nl.val ≤ h.bodyBuf.length ∧ nr.val + er.val ≤ h.dimsBuf.length then
      let f : NamedScan.Fields :=
        ⟨(toBytes h.bodyBuf).take nl.val, typ.val, width.val,
         h.dimsBuf.take nr.val, (h.dimsBuf.drop nr.val).take er.val⟩
      ok ((NamedScan.checkRecord f ml.val (some pl.val)).map fun p =>
        if p.2 then .Supported else .Retired)
    else fail .panic
  read_commit_marker h off buf :=
    let okRead := canRead off.val 8
    ok (okRead, h, if okRead then arrayAt fileBytes off.val 8#usize else buf)
  push_record h nl typ width nr er po :=
    if nl.val ≤ h.bodyBuf.length ∧ nr.val + er.val ≤ h.dimsBuf.length ∧
        h.dimsBuf.length ≤ h.dimsCap then
      if indexAlloc h nl er then
        let r : NamedScan.Record :=
          ⟨⟨(toBytes h.bodyBuf).take nl.val, typ.val, width.val,
            h.dimsBuf.take nr.val, (h.dimsBuf.drop nr.val).take er.val⟩, po.val⟩
        ok (true, { h with dimsBuf := [], dimsCap := 0, out := h.out ++ [r] })
      else ok (false, h)
    else fail .panic

/-- Stateless read check: calling `read_record_header` at offsets `0` and `1` on the same
`ConcreteRootScanHost` returns the exact same host `h` (refuting the impossible `atPos` contract). -/
theorem concreteRootScanHost_read_header_same (fileBytes : Bytes) (canRead : ℕ → ℕ → Bool)
    (bodyAlloc dimsAlloc : ConcreteRootScanHost → Std.Usize → Bool)
    (indexAlloc : ConcreteRootScanHost → Std.Usize → Std.Usize → Bool) (h : ConcreteRootScanHost)
    (buf : Array Std.U8 72#usize) :
    let inst := concreteRootScanHostInst fileBytes canRead bodyAlloc dimsAlloc indexAlloc
    (∃ b0 rh0, inst.read_record_header h 0#usize buf = ok (b0, h, rh0)) ∧
    (∃ b1 rh1, inst.read_record_header h 1#usize buf = ok (b1, h, rh1)) :=
  ⟨⟨_, _, rfl⟩, ⟨_, _, rfl⟩⟩

/-- Out-of-bounds panic check: on an initially empty `ConcreteRootScanHost`, `seen_name h0 1`
panics (`fail .panic`), proving `ScanHostModel` does not assume total callbacks on unreachable
inputs. -/
theorem concreteRootScanHost_seen_name_panics_empty (fileBytes : Bytes) (canRead : ℕ → ℕ → Bool)
    (bodyAlloc dimsAlloc : ConcreteRootScanHost → Std.Usize → Bool)
    (indexAlloc : ConcreteRootScanHost → Std.Usize → Std.Usize → Bool) :
    (concreteRootScanHostInst fileBytes canRead bodyAlloc dimsAlloc indexAlloc).seen_name
      ⟨emptyByteSlice, [], 0, []⟩ 1#usize = fail .panic := by
  have hlen : emptyByteSlice.length = 0 := by simp [emptyByteSlice, Slice.length]
  simp [concreteRootScanHostInst, hlen]

/-- Unprepared-stage panic check: calling `push_record` before `prepare_dims` / `push_dim`
populated `dimsBuf` panics (`fail .panic`), proving `push_record_ok` is scoped to the
post-`prepare_dims` stage. -/
theorem concreteRootScanHost_push_record_panics_unprepared (fileBytes : Bytes)
    (canRead : ℕ → ℕ → Bool)
    (bodyAlloc dimsAlloc : ConcreteRootScanHost → Std.Usize → Bool)
    (indexAlloc : ConcreteRootScanHost → Std.Usize → Std.Usize → Bool) :
    (concreteRootScanHostInst fileBytes canRead bodyAlloc dimsAlloc indexAlloc).push_record
      ⟨emptyByteSlice, [], 0, []⟩ 0#usize 10#u64 8#usize 1#usize 0#usize 128#usize =
      fail .panic := by
  simp [concreteRootScanHostInst]

/-- Concrete index-allocation witness matching a size-capped allocator that rejects 2,048-byte
requests (256 extra `usize` dimensions on 64-bit) while accepting `0` extra dimensions on the exact
same host and name length (`nl = 4`). -/
theorem concreteRootScanHost_indexAlloc_depends_on_extra_rank (fileBytes : Bytes)
    (canRead : ℕ → ℕ → Bool)
    (bodyAlloc dimsAlloc : ConcreteRootScanHost → Std.Usize → Bool)
    (h : ConcreteRootScanHost)
    (hbody : 4 ≤ h.bodyBuf.length) (hdims : 257 ≤ h.dimsBuf.length)
    (hcap : h.dimsBuf.length ≤ h.dimsCap) :
    let indexAlloc : ConcreteRootScanHost → Std.Usize → Std.Usize → Bool :=
      fun _ _ er => decide (er.val < 256)
    let inst := concreteRootScanHostInst fileBytes canRead bodyAlloc dimsAlloc indexAlloc
    (∃ h1, inst.push_record h 4#usize 10#u64 8#usize 1#usize 0#usize 128#usize = ok (true, h1)) ∧
    inst.push_record h 4#usize 10#u64 8#usize 1#usize 256#usize 128#usize = ok (false, h) := by
  dsimp only [concreteRootScanHostInst]
  refine ⟨?_, ?_⟩
  · rw [ite_eq_left (by simp only [UScalar.ofNatCore_val_eq]; omega)]
    exact ⟨_, rfl⟩
  · rw [ite_eq_left (by simp only [UScalar.ofNatCore_val_eq]; omega)]
    rfl

/-- Concrete index-allocation witness matching a name-length-capped allocator that accepts `nl = 4`
while rejecting `nl = 2048` on the exact same host and `extra_rank = 0`. -/
theorem concreteRootScanHost_indexAlloc_depends_on_name_len (fileBytes : Bytes)
    (canRead : ℕ → ℕ → Bool)
    (bodyAlloc dimsAlloc : ConcreteRootScanHost → Std.Usize → Bool)
    (h : ConcreteRootScanHost)
    (hbody : 2048 ≤ h.bodyBuf.length) (hdims : 1 ≤ h.dimsBuf.length)
    (hcap : h.dimsBuf.length ≤ h.dimsCap) :
    let indexAlloc : ConcreteRootScanHost → Std.Usize → Std.Usize → Bool :=
      fun _ nl _ => decide (nl.val < 2048)
    let inst := concreteRootScanHostInst fileBytes canRead bodyAlloc dimsAlloc indexAlloc
    (∃ h1, inst.push_record h 4#usize 10#u64 8#usize 1#usize 0#usize 128#usize = ok (true, h1)) ∧
    inst.push_record h 2048#usize 10#u64 8#usize 1#usize 0#usize 128#usize = ok (false, h) := by
  dsimp only [concreteRootScanHostInst]
  refine ⟨?_, ?_⟩
  · rw [ite_eq_left (by simp only [UScalar.ofNatCore_val_eq]; omega)]
    exact ⟨_, rfl⟩
  · rw [ite_eq_left (by simp only [UScalar.ofNatCore_val_eq]; omega)]
    rfl

private theorem readWords_byteSliceAt (bs : Bytes) (off len : ℕ) (k : ℕ)
    (hfit : off + len ≤ bs.length) (hlen : len = 8 * k) :
    NamedScan.readWords k ((byteSliceAt bs off len).map fun b => UInt8.ofNat b.val) =
      some ((List.range k).map (fun i => wordInBytes bs (off + 8 * i)), []) := by
  induction k generalizing off len with
  | zero =>
    have : len = 0 := by omega
    subst this; simp [NamedScan.readWords, byteSliceAt]
  | succ k ih =>
    have h8 : 8 ≤ len := by omega
    have h1 : (byteSliceAt bs off len).map (fun b => UInt8.ofNat b.val) =
        (bs.drop off).take len := byteSliceAt_toBytes bs off len hfit
    have hget_eq : ∀ ys : Bytes, NamedScan.get 8 ys =
        if 8 ≤ ys.length then some (leValue ((ys.take 8).map UInt8.toNat), ys.drop 8) else none := by
      intro ys
      rcases ys with _|⟨b0,_|⟨b1,_|⟨b2,_|⟨b3,_|⟨b4,_|⟨b5,_|⟨b6,_|⟨b7,rest⟩⟩⟩⟩⟩⟩⟩⟩
      all_goals simp [NamedScan.get, leValue]
    have htake_len : 8 ≤ ((bs.drop off).take len).length := by
      rw [List.length_take, List.length_drop]; omega
    have hhead : leValue ((((bs.drop off).take len).take 8).map UInt8.toNat) = wordInBytes bs off := by
      unfold wordInBytes
      congr 1
      apply List.ext_getElem
      · simp; omega
      · intro j h1' h2'
        have hj : j < 8 := by simpa using h2'
        have hidx : off + j < bs.length := by omega
        simp only [List.getElem_map, List.getElem_take, List.getElem_drop, List.getElem_range,
          List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hidx, Option.getD_some]
    have htail_eq : ((bs.drop off).take len).drop 8 =
        (byteSliceAt bs (off + 8) (len - 8)).map (fun b => UInt8.ofNat b.val) := by
      rw [byteSliceAt_toBytes bs (off + 8) (len - 8) (by omega), List.drop_take, List.drop_drop]
    have hstep : NamedScan.readWords (k + 1) ((bs.drop off).take len) =
        (NamedScan.get 8 ((bs.drop off).take len)).bind fun p =>
          (NamedScan.readWords k p.2).bind fun q => some (p.1 :: q.1, q.2) := rfl
    rw [h1, hstep, hget_eq, ite_eq_left htake_len, hhead, htail_eq, Option.bind_some]
    rw [ih (off + 8) (len - 8) (by omega) (by omega), Option.bind_some]
    simp only [Option.some.injEq, Prod.mk.injEq, and_true]
    apply List.ext_getElem
    · simp
    · intro j hj1 hj2
      cases j with
      | zero => simp
      | succ j' =>
        simp only [List.getElem_cons_succ, List.getElem_map, List.getElem_range]
        congr 1; omega

private theorem concreteRootScanHost_read_container_header_ok (fileBytes : Bytes)
    (canRead : ℕ → ℕ → Bool) (commitMarker : Std.U64) (hfits : fileBytes.length < 2 ^ 63)
    (bodyAlloc dimsAlloc : ConcreteRootScanHost → Std.Usize → Bool)
    (indexAlloc : ConcreteRootScanHost → Std.Usize → Std.Usize → Bool)
    (h : ConcreteRootScanHost) (buf : Array Std.U8 32#usize)
    (_ : 32 ≤ (fileContainer fileBytes canRead commitMarker hfits).size) :
    let c := fileContainer fileBytes canRead commitMarker hfits
    let inst := concreteRootScanHostInst fileBytes canRead bodyAlloc dimsAlloc indexAlloc
    ∃ h' hdr, inst.read_container_header h buf = ok (c.headerRead, h', hdr) ∧
      h'.out = h.out ∧
      (c.headerRead = true →
        c.headerValid = decide ((hdr.val.take 8).map (·.val) = namedMagic ∧
          wordAt hdr.val 8 = 4 ∧ wordAt hdr.val 16 = 32 ∧ wordAt hdr.val 24 = 0)) := by
  refine ⟨h, if canRead 0 32 then arrayAt fileBytes 0 32#usize else buf, rfl, rfl, fun hcr => ?_⟩
  have hcr' : canRead 0 32 = true := hcr
  have h32 : (32#usize).val = 32 := rfl
  rw [ite_eq_left hcr', arrayAt_val, h32]
  rfl

private theorem concreteRootScanHost_read_record_header_ok (fileBytes : Bytes)
    (canRead : ℕ → ℕ → Bool) (commitMarker : Std.U64) (hfits : fileBytes.length < 2 ^ 63)
    (bodyAlloc dimsAlloc : ConcreteRootScanHost → Std.Usize → Bool)
    (indexAlloc : ConcreteRootScanHost → Std.Usize → Std.Usize → Bool)
    (h : ConcreteRootScanHost) (p : Std.Usize) (buf : Array Std.U8 72#usize)
    (_ : p.val + 72 ≤ (fileContainer fileBytes canRead commitMarker hfits).size) :
    let c := fileContainer fileBytes canRead commitMarker hfits
    let inst := concreteRootScanHostInst fileBytes canRead bodyAlloc dimsAlloc indexAlloc
    let a := c.atOffset p.val
    ∃ h' rh, inst.read_record_header h p buf = ok (a.headerRead, h', rh) ∧
      h'.out = h.out ∧
      (a.headerRead = true →
        a.magicVersionOk = decide ((rh.val.take 8).map (·.val) = recordMagic ∧
          wordAt rh.val 8 = 4) ∧
        a.reserved = wordAt rh.val 64 ∧
        a.fields.name.length = wordAt rh.val 16 ∧
        a.metadataLen = wordAt rh.val 24 ∧
        a.payload = wordAt rh.val 32 ∧
        a.total = wordAt rh.val 40 ∧
        a.fields.typ = wordAt rh.val 48 ∧
        a.fields.width = wordAt rh.val 56) := by
  refine ⟨h, if canRead p.val 72 then arrayAt fileBytes p.val 72#usize else buf, rfl, rfl, fun hcr => ?_⟩
  have hcr' : canRead p.val 72 = true := hcr
  have h72 : (72#usize).val = 72 := rfl
  rw [ite_eq_left hcr', arrayAt_val, h72]
  refine ⟨rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact (wordAt_byteSliceAt fileBytes p.val 72 64 (by omega)).symm
  · rw [wordAt_byteSliceAt fileBytes p.val 72 16 (by omega)]
    dsimp only [fileContainer]
    exact byteSliceToBytes_length fileBytes (p.val + 72) (wordInBytes fileBytes (p.val + 16))
  · exact (wordAt_byteSliceAt fileBytes p.val 72 24 (by omega)).symm
  · exact (wordAt_byteSliceAt fileBytes p.val 72 32 (by omega)).symm
  · exact (wordAt_byteSliceAt fileBytes p.val 72 40 (by omega)).symm
  · exact (wordAt_byteSliceAt fileBytes p.val 72 48 (by omega)).symm
  · exact (wordAt_byteSliceAt fileBytes p.val 72 56 (by omega)).symm

private theorem concreteRootScanHost_read_record_body_ok (fileBytes : Bytes)
    (canRead : ℕ → ℕ → Bool) (commitMarker : Std.U64) (hfits : fileBytes.length < 2 ^ 63)
    (bodyAlloc dimsAlloc : ConcreteRootScanHost → Std.Usize → Bool)
    (indexAlloc : ConcreteRootScanHost → Std.Usize → Std.Usize → Bool) :
    let c := fileContainer fileBytes canRead commitMarker hfits
    let inst := concreteRootScanHostInst fileBytes canRead bodyAlloc dimsAlloc indexAlloc
    ∀ h (p : ℕ) (off len : Std.Usize),
      let a := c.atOffset p
      NamedScan.validHeader c.size p a →
      off.val = p + 72 → len.val = a.fields.name.length + a.metadataLen →
      let status : Std.U64 :=
        if !bodyAlloc h len then STATUS_ALLOCATION
        else if !a.bodyRead then STATUS_METADATA_READ
        else 0#u64
      ∃ h', inst.read_record_body h off len = ok (status, h') ∧
        h'.out = h.out ∧
        (status = 0#u64 →
          h'.bodyBuf.length = len.val ∧
          (toBytes h'.bodyBuf).take a.fields.name.length = a.fields.name ∧
          (a.fields.name.length + 8 ≤ h'.bodyBuf.length →
            wordAt h'.bodyBuf.val a.fields.name.length = a.fields.global.length ∨
              (1024 < a.fields.global.length ∧
                1024 < wordAt h'.bodyBuf.val a.fields.name.length)) ∧
          (a.fields.name.length + 16 ≤ h'.bodyBuf.length →
            wordAt h'.bodyBuf.val (a.fields.name.length + 8) = a.fields.extra.length ∨
              (1024 < a.fields.extra.length ∧
                1024 < wordAt h'.bodyBuf.val (a.fields.name.length + 8))) ∧
          (NamedScan.recordLayout a.fields.global.length a.fields.extra.length a.metadataLen = true →
            NamedScan.readWords (a.fields.global.length + a.fields.extra.length)
              ((toBytes h'.bodyBuf).drop (a.fields.name.length + 16)) =
              some (a.fields.global ++ a.fields.extra, []))) := by
  intro c inst h p off len a hvh hoff hlen status
  dsimp only [inst, concreteRootScanHostInst, status]
  by_cases hba : bodyAlloc h len = false
  · simp only [hba, Bool.not_false, ↓reduceIte]
    exact ⟨{ h with bodyBuf := emptyByteSlice }, rfl, rfl, fun h0 => absurd h0 status_allocation_ne_zero⟩
  · have hba_t : bodyAlloc h len = true := by cases h' : bodyAlloc h len <;> simp_all
    simp only [hba_t, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    set nl0 := wordInBytes fileBytes (p + 16)
    have hname_eq : a.fields.name = byteSliceToBytes fileBytes (p + 72) nl0 := by
      dsimp only [a, c, fileContainer]
    have hnl_eq : a.fields.name.length = nl0 := by
      rw [hname_eq]; exact byteSliceToBytes_length fileBytes (p + 72) nl0
    have hml_eq : a.metadataLen = wordInBytes fileBytes (p + 24) := by
      dsimp only [a, c, fileContainer]
    have hbr_def : a.bodyRead = canRead (p + 72) (nl0 + wordInBytes fileBytes (p + 24)) := by
      dsimp only [a, c, fileContainer]
    have hbr_eq : canRead off.val len.val = a.bodyRead := by
      rw [hbr_def, hoff, hlen, hnl_eq, hml_eq]
    rw [hbr_eq]
    cases hbr : a.bodyRead with
    | false =>
      simp only [Bool.not_false, ↓reduceIte]
      exact ⟨{ h with bodyBuf := emptyByteSlice }, rfl, rfl, fun h0 => absurd h0 status_metadata_read_ne_zero⟩
    | true =>
      simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      refine ⟨{ h with bodyBuf := sliceAt fileBytes off.val len }, rfl, rfl, fun _ => ?_⟩
      obtain ⟨_, _, _, _, _, htot_fit, _, htot_eq⟩ := hvh
      have hfile_len : c.size = fileBytes.length := rfl
      have hbody_fit : off.val + len.val ≤ fileBytes.length := by
        simp only [hfile_len] at htot_fit; omega
      have hsl_len : (sliceAt fileBytes off.val len).length = len.val := by
        simp [Slice.length, sliceAt_val, byteSliceAt_length]
      have hsl_bytes : toBytes (sliceAt fileBytes off.val len) = (fileBytes.drop off.val).take len.val := by
        simpa [toBytes, sliceAt_val] using byteSliceAt_toBytes fileBytes off.val len.val hbody_fit
      have hglob_eq : a.fields.global =
          (List.range (wordInBytes fileBytes (p + 72 + nl0))).map
            fun i => wordInBytes fileBytes (p + 72 + nl0 + 16 + 8 * i) := by
        dsimp only [a, c, fileContainer, fileGlobal]
      have hextra_eq : a.fields.extra =
          (List.range (wordInBytes fileBytes (p + 72 + nl0 + 8))).map
            fun i => wordInBytes fileBytes
              (p + 72 + nl0 + 16 + 8 * (wordInBytes fileBytes (p + 72 + nl0) + i)) := by
        dsimp only [a, c, fileContainer, fileExtra]
      have hname_fit : p + 72 + nl0 ≤ fileBytes.length := by omega
      refine ⟨hsl_len, ?_, ?_, ?_, ?_⟩
      · rw [hsl_bytes, List.take_take, Nat.min_eq_left (by omega), hoff, hnl_eq, hname_eq]
        exact (byteSliceToBytes_eq_take fileBytes (p + 72) nl0 hname_fit).symm
      · intro h8
        left
        rw [hsl_len] at h8
        have h8' : nl0 + 8 ≤ len.val := by omega
        have hglen : a.fields.global.length = wordInBytes fileBytes (p + 72 + nl0) := by
          rw [hglob_eq, List.length_map, List.length_range]
        rw [sliceAt_val, hnl_eq, hglen, wordAt_byteSliceAt fileBytes off.val len.val nl0 h8', hoff]
      · intro h16
        left
        rw [hsl_len] at h16
        have h16' : nl0 + 8 + 8 ≤ len.val := by omega
        have helen : a.fields.extra.length = wordInBytes fileBytes (p + 72 + nl0 + 8) := by
          rw [hextra_eq, List.length_map, List.length_range]
        rw [sliceAt_val, hnl_eq, helen, wordAt_byteSliceAt fileBytes off.val len.val (nl0 + 8) h16',
          hoff, ← Nat.add_assoc]
      · intro hlay
        obtain ⟨_, _, hml_val⟩ := of_decide_eq_true hlay
        have hglen : a.fields.global.length = wordInBytes fileBytes (p + 72 + nl0) := by
          rw [hglob_eq, List.length_map, List.length_range]
        have helen : a.fields.extra.length = wordInBytes fileBytes (p + 72 + nl0 + 8) := by
          rw [hextra_eq, List.length_map, List.length_range]
        set nr0 := wordInBytes fileBytes (p + 72 + nl0)
        set er0 := wordInBytes fileBytes (p + 72 + nl0 + 8)
        have hdims_fit : p + 72 + nl0 + 16 + 8 * (nr0 + er0) ≤ fileBytes.length := by omega
        have hdrop_eq :
            (toBytes (sliceAt fileBytes off.val len)).drop (nl0 + 16) =
            (byteSliceAt fileBytes (p + 72 + nl0 + 16) (8 * (nr0 + er0))).map
              fun b => UInt8.ofNat b.val := by
          rw [hsl_bytes, byteSliceAt_toBytes fileBytes (p + 72 + nl0 + 16) (8 * (nr0 + er0))
            hdims_fit, List.drop_take, List.drop_drop, hoff]
          rw [show len.val - (nl0 + 16) = 8 * (nr0 + er0) by omega,
            show p + 72 + (nl0 + 16) = p + 72 + nl0 + 16 by omega]
        rw [hnl_eq, hglen, helen, hdrop_eq]
        rw [readWords_byteSliceAt fileBytes (p + 72 + nl0 + 16) (8 * (nr0 + er0)) (nr0 + er0)
          hdims_fit rfl, hglob_eq, hextra_eq]
        simp only [Option.some.injEq, Prod.mk.injEq, and_true]
        rw [List.range_add, List.map_append, List.map_map]
        refine congrArg (List.map (fun i => wordInBytes fileBytes (p + 72 + nl0 + 16 + 8 * i)) (List.range nr0) ++ ·) ?_
        apply List.ext_getElem
        · simp
        · intro j hj1 hj2
          simp only [List.getElem_map, Function.comp_apply, List.getElem_range]

private theorem concreteRootScanHost_read_commit_marker_ok (fileBytes : Bytes)
    (canRead : ℕ → ℕ → Bool) (commitMarker : Std.U64) (hfits : fileBytes.length < 2 ^ 63)
    (bodyAlloc dimsAlloc : ConcreteRootScanHost → Std.Usize → Bool)
    (indexAlloc : ConcreteRootScanHost → Std.Usize → Std.Usize → Bool)
    (h : ConcreteRootScanHost) (p : ℕ) (off : Std.Usize) (buf : Array Std.U8 8#usize)
    (_ : NamedScan.validHeader (fileContainer fileBytes canRead commitMarker hfits).size p
      ((fileContainer fileBytes canRead commitMarker hfits).atOffset p))
    (hoff : off.val + 8 = p + ((fileContainer fileBytes canRead commitMarker hfits).atOffset p).total) :
    let c := fileContainer fileBytes canRead commitMarker hfits
    let inst := concreteRootScanHostInst fileBytes canRead bodyAlloc dimsAlloc indexAlloc
    let a := c.atOffset p
    ∃ h' mb, inst.read_commit_marker h off buf = ok (a.markerRead, h', mb) ∧
      h'.out = h.out ∧ h'.bodyBuf = h.bodyBuf ∧
      h'.dimsBuf = h.dimsBuf ∧ h'.dimsCap = h.dimsCap ∧
      (a.markerRead = true →
        decide (core.num.U64.from_le_bytes mb = commitMarker) = a.committed) := by
  have hoff_eq : off.val = p + (fileContainer fileBytes canRead commitMarker hfits |>.atOffset p).total - 8 := by
    omega
  have hmr_eq : (fileContainer fileBytes canRead commitMarker hfits |>.atOffset p).markerRead =
      canRead (p + (fileContainer fileBytes canRead commitMarker hfits |>.atOffset p).total - 8) 8 := rfl
  have hcm_eq : (fileContainer fileBytes canRead commitMarker hfits |>.atOffset p).committed =
      fileCommitOk fileBytes (p + (fileContainer fileBytes canRead commitMarker hfits |>.atOffset p).total - 8)
        commitMarker := rfl
  refine ⟨h, if canRead off.val 8 then arrayAt fileBytes off.val 8#usize else buf, ?_,
    rfl, rfl, rfl, rfl, ?_⟩
  · dsimp only [concreteRootScanHostInst]
    rw [hmr_eq, hoff_eq]
  · intro hmr
    have hcr : canRead off.val 8 = true := by rw [hoff_eq]; rw [← hmr_eq]; exact hmr
    rw [ite_eq_left hcr, hcm_eq, hoff_eq]
    rfl

/-- Non-vacuous satisfiability proof: `ConcreteRootScanHost` satisfies `ScanHostModel` for every
file byte image `fileBytes`, read oracle `canRead`, commit marker, and allocation oracles
(including `(name_len, extra_rank)`-dependent index allocation). -/
def concreteRootScanHost_model (fileBytes : Bytes) (canRead : ℕ → ℕ → Bool)
    (commitMarker : Std.U64) (hfits : fileBytes.length < 2 ^ 63)
    (bodyAlloc dimsAlloc : ConcreteRootScanHost → Std.Usize → Bool)
    (indexAlloc : ConcreteRootScanHost → Std.Usize → Std.Usize → Bool) :
    ScanHostModel (concreteRootScanHostInst fileBytes canRead bodyAlloc dimsAlloc indexAlloc)
      (fileContainer fileBytes canRead commitMarker hfits) commitMarker where
  accepted := ConcreteRootScanHost.out
  bodySlice := ConcreteRootScanHost.bodyBuf
  dimsSlice := ConcreteRootScanHost.dimsBuf
  dimsCap := ConcreteRootScanHost.dimsCap
  bodyAllocOk := bodyAlloc
  dimsAllocOk := dimsAlloc
  indexAllocOk := indexAlloc
  record_body_eq _ := rfl
  read_container_header_ok :=
    concreteRootScanHost_read_container_header_ok fileBytes canRead commitMarker hfits
      bodyAlloc dimsAlloc indexAlloc
  read_record_header_ok :=
    concreteRootScanHost_read_record_header_ok fileBytes canRead commitMarker hfits
      bodyAlloc dimsAlloc indexAlloc
  read_record_body_ok :=
    concreteRootScanHost_read_record_body_ok fileBytes canRead commitMarker hfits
      bodyAlloc dimsAlloc indexAlloc
  seen_name_ok h nl hnl := by
    simp [concreteRootScanHostInst, hnl]
  prepare_dims_ok h rank := by
    dsimp only [concreteRootScanHostInst]
    cases hd : dimsAlloc h rank with
    | false => exact ⟨{ h with dimsBuf := [], dimsCap := 0 }, rfl, rfl, rfl, fun hc => by cases hc⟩
    | true => exact ⟨{ h with dimsBuf := [], dimsCap := rank.val }, rfl, rfl, rfl, fun _ => ⟨rfl, Nat.le_refl _⟩⟩
  push_dim_ok h v hlt := by
    dsimp only [concreteRootScanHostInst]
    rw [ite_eq_left hlt]
    exact ⟨_, rfl, rfl, rfl, rfl, rfl⟩
  check_record_ok h nl typ width ml pl nr er hnl hdims := by
    refine ⟨(NamedScan.checkRecord
        ⟨(toBytes h.bodyBuf).take nl.val, typ.val, width.val,
         h.dimsBuf.take nr.val, (h.dimsBuf.drop nr.val).take er.val⟩ ml.val (some pl.val)).map fun p =>
          if p.2 then .Supported else .Retired,
      by simp [concreteRootScanHostInst, hnl, hdims], ?_⟩
    cases NamedScan.checkRecord
        ⟨(toBytes h.bodyBuf).take nl.val, typ.val, width.val,
         h.dimsBuf.take nr.val, (h.dimsBuf.drop nr.val).take er.val⟩ ml.val (some pl.val) with
    | none => rfl
    | some p => cases p with | mk _ b => cases b <;> rfl
  read_commit_marker_ok :=
    concreteRootScanHost_read_commit_marker_ok fileBytes canRead commitMarker hfits
      bodyAlloc dimsAlloc indexAlloc
  push_record_ok h nl typ width nr er po hnl hdims hcap := by
    dsimp only [concreteRootScanHostInst]
    rw [ite_eq_left ⟨hnl, hdims, hcap⟩]
    cases hi : indexAlloc h nl er with
    | false => exact ⟨h, rfl, (fun _ => ⟨rfl, rfl, rfl⟩), (fun hc => by cases hc)⟩
    | true => exact ⟨_, rfl, (fun hc => by cases hc), (fun _ => rfl)⟩

/-- Direct instantiation of `scanRoot_final` with the concrete stateless-read `ConcreteRootScanHost`
starting from the empty host `⟨emptyByteSlice, [], 0, []⟩`. -/
theorem concreteRootScanHost_scanRoot_instantiation (fileBytes : Bytes)
    (canRead : ℕ → ℕ → Bool) (commitMarker : Std.U64)
    (hfits : fileBytes.length < 2 ^ 63) (size max_records : Std.Usize)
    (hsize : size.val = fileBytes.length)
    (bodyAlloc dimsAlloc : ConcreteRootScanHost → Std.Usize → Bool)
    (indexAlloc : ConcreteRootScanHost → Std.Usize → Std.Usize → Bool) :
    let inst := concreteRootScanHostInst fileBytes canRead bodyAlloc dimsAlloc indexAlloc
    let c := fileContainer fileBytes canRead commitMarker hfits
    ∃ r host',
      named_scan_root inst ⟨emptyByteSlice, [], 0, []⟩ size max_records commitMarker = ok (r, host') ∧
      match r with
      | .Ok tail =>
          NamedScan.scanRoot (containerForUsize c) max_records.val = .ok (host'.out, tail.val) ∧
          (NamedScan.scanRoot c max_records.val = .ok (host'.out, tail.val) ∨
            (tail.val < c.size ∧ ¬ CandidateDimsFitUsize (c.atOffset tail.val)))
      | .Err st =>
          (∃ e, NamedScan.scanRoot c max_records.val = .error e ∧ st.val = scanStatusWord e) ∨
          (st = STATUS_ALLOCATION ∧ ∃ h1 len, bodyAlloc h1 len = false) ∨
          (st = STATUS_DIMENSIONS_ALLOCATION ∧ ∃ h2 rank, dimsAlloc h2 rank = false) ∨
          (st = STATUS_INDEX_ALLOCATION ∧ ∃ h3 nl er, indexAlloc h3 nl er = false) :=
  scanRoot_final
    (concreteRootScanHostInst fileBytes canRead bodyAlloc dimsAlloc indexAlloc)
    (concreteRootScanHost_model fileBytes canRead commitMarker hfits bodyAlloc dimsAlloc indexAlloc)
    ⟨emptyByteSlice, [], 0, []⟩ size max_records hsize rfl

end PencilSpec.Impl.Io.NamedScanRootRefinement
