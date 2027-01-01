import Aeneas
import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Io.IoSession.NamedScan
import PencilSpec.Algorithm.Io.IoSession.ScanContracts
import PencilSpec.Impl.MpiProtocolKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Io.IoCommon
import PencilSpec.Impl.Io.MpiProtocolKernelRefinement
import PencilSpec.Impl.Io.MpiOptionsAndCatalogRefinement
import PencilSpec.Impl.Io.IoDecisionsRefinement
import PencilSpec.Impl.Io.NamedRecordRefinement
import PencilSpec.Impl.Io.NamedCatalogCodecRefinement
import PencilSpec.Impl.Io.NamedScanRootRefinement
import PencilSpec.Impl.Io.AgreementProtocolRefinement
import PencilSpec.Impl.Io.SerialHdf5Refinement

/-!
# Named MPI scan protocol and ScanContracts error-mapping refinement (#445, PR 11b1)

Finals for the three named-scan and ScanContracts declarations:
- `scanLimitError_final` (`named_mpi.rs::failure_status`: `ScanContracts.scanLimitError`)
- `reported_final` (`named_mpi.rs::failure_status`: `ScanContracts.reported`)
- `scanFileBounded_final` (`named_mpi.rs::scan_file_bounded`: `NamedScan.scanFileBounded`)
-/

namespace PencilSpec.Impl.Io.NamedScanProtocolRefinement

open Aeneas Aeneas.Std Result
open Finset
open PencilSpec.Spec.Io.IoSession
open PencilSpec.Algorithm
open PencilSpec.Algorithm.Io
open PencilSpec.Algorithm.Io.IoControls
open PencilSpec.Algorithm.Io.IoSession
open PencilSpec.Impl
open PencilSpec.Impl.MpiProtocolKernel
open PencilSpec.Impl.RefinementCommon PencilSpec.Impl.Io.IoCommon
open PencilSpec.Impl.Io.MpiProtocolKernelRefinement
open PencilSpec.Impl.Io.MpiOptionsAndCatalogRefinement
open PencilSpec.Impl.Io.IoDecisionsRefinement
open PencilSpec.Impl.Io.NamedCatalogCodecRefinement
open PencilSpec.Impl.Io.NamedScanRootRefinement
open PencilSpec.Impl.Io.AgreementProtocolRefinement
open PencilSpec.Impl.Io.SerialHdf5Refinement (one one_val)

variable {k : ℕ} [NeZero k]

private lemma ok_inj {α : Type} {a b : α} (h : (ok a : Result α) = ok b) : a = b := by
  have hs : (ok a : Result α) ⦃ z => z = a ⦄ := by simp [WP.spec_ok]
  rw [h] at hs
  exact (by simpa [WP.spec_ok] using hs : b = a).symm

private lemma decode_status_const (st : Std.U64) (tag : NamedStatusTag) (fk : NamedFailureKind)
    (hdec : decodeNamedStatus st.val = some tag)
    (huniq : ∀ x, failureTag x = tag → x = fk) :
    decode_named_failure_status st = ok (some fk) := by
  obtain ⟨r, hr, hmap, _⟩ := decode_named_failure_status_refines_spec st
  rw [hdec] at hmap
  cases r with
  | none => cases hmap
  | some x =>
    simp only [Option.map_some, Option.some.injEq] at hmap
    rw [huniq x hmap] at hr
    exact hr

private lemma decode_record_limit :
    decode_named_failure_status STATUS_RECORD_LIMIT = ok (some .RecordLimit) := by
  apply decode_status_const STATUS_RECORD_LIMIT .recordLimit .RecordLimit
  · unfold STATUS_RECORD_LIMIT decodeNamedStatus; decide
  · intro x hx; cases x <;> simp [failureTag] at hx; rfl

private lemma decode_container_size :
    decode_named_failure_status STATUS_CONTAINER_SIZE = ok (some .ContainerSize) := by
  apply decode_status_const STATUS_CONTAINER_SIZE .containerSize .ContainerSize
  · unfold STATUS_CONTAINER_SIZE decodeNamedStatus; decide
  · intro x hx; cases x <;> simp [failureTag] at hx; rfl

private lemma decode_catalog_encoding :
    decode_named_failure_status STATUS_CATALOG_ENCODING = ok (some .CatalogEncoding) := by
  apply decode_status_const STATUS_CATALOG_ENCODING .catalogEncoding .CatalogEncoding
  · unfold STATUS_CATALOG_ENCODING decodeNamedStatus; decide
  · intro x hx; cases x <;> simp [failureTag] at hx; rfl

private lemma wire_min_len (rs : List NamedScan.Record) :
    rs.length * 48 ≤ (rs.flatMap NamedScan.wire).length := by
  have h1 : ∀ rec : NamedScan.Record, 48 ≤ (NamedScan.wire rec).length := by
    intro rec
    unfold NamedScan.wire NamedScan.headerWords NamedScan.words
    simp only [List.length_append, List.length_flatMap, List.map_cons, List.map_nil,
      List.sum_cons, List.sum_nil]
    have hle : ∀ x : ℕ, (NamedScan.put 8 x).length = 8 := fun _ => rfl
    simp [hle]
  induction rs with
  | nil => simp
  | cons rec rest ih =>
    simp only [List.flatMap_cons, List.length_append, List.length_cons]
    have hr := h1 rec
    omega

private lemma report_roundtrip_exists (fields : Array Std.U64 5#usize) :
    ∃ rep, encode_named_report fields = ok rep ∧ decode_named_report rep = ok fields := by
  obtain ⟨rep, hrep, _⟩ := wp_spec_to_exists (encode_named_report_spec fields)
  have hrt := decode_encode_named_report_roundTrip fields
  rw [hrep, bind_ok] at hrt
  exact ⟨rep, hrep, hrt⟩

/-! ## 1. `ScanContracts.scanLimitError` & `ScanContracts.reported` (`named_mpi.rs::failure_status`) -/

/-- The `AppendError` that `named_mpi.rs::failure_status` produces when `decode_named_failure_status`
returns `some .RecordLimit`, and `none` for the other `NamedFailureKind` variants (which map to
other `IoError` variants outside `ScanContracts.AppendError`). -/
def failureKindAppendError : NamedFailureKind → Option ScanContracts.AppendError
  | .RecordLimit => some (.sizeLimit "catalog dataset count")
  | _ => none

/-- **`ScanContracts.scanLimitError`** (`named_mpi.rs::failure_status`):
`decode_named_failure_status` returns `some .RecordLimit` iff `status = STATUS_RECORD_LIMIT` (`3`),
and `failure_status` maps `.RecordLimit` to `IoError::SizeLimit { what: "catalog dataset count" }`,
which is `ScanContracts.scanLimitError`. -/
theorem scanLimitError_final (status : Std.U64) :
    ∃ r, decode_named_failure_status status = ok r ∧
      (r = some .RecordLimit ↔ status = STATUS_RECORD_LIMIT) ∧
      (r = some .RecordLimit → failureKindAppendError .RecordLimit = some ScanContracts.scanLimitError) := by
  obtain ⟨r, hr, hmap, _⟩ := decode_named_failure_status_refines_spec status
  refine ⟨r, hr, ?_, fun _ => rfl⟩
  constructor
  · intro hrec
    subst hrec
    have hd : decodeNamedStatus status.val = some .recordLimit := by
      simpa [failureTag] using hmap.symm
    have hs : status.val = 3 := by
      unfold decodeNamedStatus at hd
      split at hd
      · cases hd
      · split at hd <;> cases hd
        assumption
    have hstVal : STATUS_RECORD_LIMIT.val = 3 := by unfold STATUS_RECORD_LIMIT; rfl
    exact (UScalar.eq_equiv status STATUS_RECORD_LIMIT).2 (hs.trans hstVal.symm)
  · intro heq
    subst heq
    exact ok_inj (hr.symm.trans decode_record_limit)

/-- **`ScanContracts.reported`** (`named_mpi.rs::failure_status`):
`ScanContracts.reported` maps `.catalogDatasetCount` to `failure_status(STATUS_RECORD_LIMIT)` via
`decode_named_failure_status STATUS_RECORD_LIMIT = ok (some .RecordLimit)` (`IoError::SizeLimit {
what: "catalog dataset count" }`), and maps `.sessionRecords`, `.invalidTail`, and `.duplicateName`
to the three `AppendTargetError` outcomes of `check_append_target` (refined by
`IoDecisionsRefinement.checkAppendTarget_final`). -/
theorem reported_final (e : ScanError) :
    decode_named_failure_status STATUS_RECORD_LIMIT = ok (some .RecordLimit) ∧
    ScanContracts.reported e =
      match e with
      | .catalogDatasetCount =>
          (failureKindAppendError .RecordLimit).getD .duplicateName
      | .sessionRecords => .sizeLimit "session records"
      | .invalidTail => .invalidTail
      | .duplicateName => .duplicateName := by
  refine ⟨decode_record_limit, ?_⟩
  cases e <;> rfl

/-! ## 2. `NamedScan.scanFileBounded` (`named_mpi.rs::scan_file_bounded`) -/

/-- The status tag `scan_file_bounded` encodes for each `ScanStatus` returned by `scan_root` /
`encode_catalog`. -/
def scanStatusWord : NamedScan.ScanStatus → Option NamedStatusTag
  | .containerHeader => some .containerHeader
  | .recordLimit => some .recordLimit
  | .metadataRead => some .metadataRead
  | .catalogBytes => some .catalogBytes
  | .unsupportedScalar code => some (.unsupportedScalar code)
  | .agreement | .decode => none

/-- **`NamedScan.scanFileBounded`** (`named_mpi.rs::scan_file_bounded`):
stages the entire collective bounded named-catalog scan in Rust's exact execution order under
`MpiSemantics` (for `MPI_Allreduce(MIN/MAX)`) and broadcast delivery from rank 0:
1. `MPI_File_get_size` agreement via `scan_agree` (`phase_word`, `MPI_Allreduce(MIN)`, `phase_passed`);
2. `agree_file_size_value` via `agree_values` (`MPI_Allreduce(MIN/MAX, u64, 1)` + `values_equal_u64`):
   if sizes differ across ranks, exits with `.agreement` before `scan_root`;
3. on rank 0: if `c.size > Usize.max` (32-bit target), reports `STATUS_CONTAINER_SIZE`; otherwise runs
   `scan_root` (`named_scan_root`) and `encode_catalog` (`named_catalog_len` + `write_named_catalog`),
   packing the 5-word report with `encode_named_report`;
4. `scan_bcast` delivers the 40-byte report from rank 0 to every rank and agrees via `scan_agree`;
5. every rank unpacks the report with `decode_named_report`:
   - if `fields[0] ≠ 0`, `failure_status` decodes the failure via `decode_named_failure_status`
     (matching `scanRoot` / `encodeCatalog` errors);
   - if `fields[0] = 0`, every rank validates `valid_named_catalog_report(&fields, size, max_records)`
     and non-root ranks reserve `receive` (`receiveAllocOk`), agreed via `scan_agree`;
6. chunked broadcast loop of `catalog_chunk_count(catalog_len, chunk)` chunks (`scan_bcast` +
   `scan_agree` per chunk, producing `trace bytes.length chunk`);
7. non-root ranks decode the received catalog via `decode_named_catalog` (staged behind
   `out.try_reserve_exact(count)`), agreed via `scan_agree`, returning `NamedScan.scanFileBounded`. -/
theorem scanFileBounded_final (sem : MpiSemantics k)
    (c : NamedScan.Container) (limitU chunkU : Std.Usize) (hchunk : 0 < chunkU.val)
    (sizesU : Fin k → Std.U64) (hsize0 : (sizesU 0).val = c.size)
    (sizeQueryOk : Fin k → Bool)
    (r : Fin k) :
    -- Stage 1: `MPI_File_get_size` agreement (`scan_agree`)
    ∃ wSz : Fin k → Std.I32,
      (∀ s, phase_word (sizeQueryOk s) = ok (wSz s)) ∧
      ∀ redSz : Std.I32,
        [redSz.val] = sem.allreduceMin (fun s => [(wSz s).val]) r →
        ∃ szQueryPassed, phase_passed redSz = ok szQueryPassed ∧
          (szQueryPassed = true →
            -- Stage 2: `agree_file_size_value` (`agree_values` + `values_equal_u64`)
            ∀ minSz maxSz : Slice Std.U64,
              wireU64 minSz = sem.allreduceMin (fun s => wireU64 (one (sizesU s))) r →
              wireU64 maxSz = sem.allreduceMax (fun s => wireU64 (one (sizesU s))) r →
              ∃ sizesEq, values_equal_u64 minSz maxSz = ok sizesEq ∧
                (sizesEq = false →
                  NamedScan.scanFileBounded c limitU.val chunkU.val (fun s => (sizesU s).val) =
                    .error .agreement) ∧
                (sizesEq = true →
                  -- Stage 3a: 32-bit `usize::try_from(local_size)` failure encodes `STATUS_CONTAINER_SIZE`
                  (Usize.max < c.size →
                    let errFields : Array Std.U64 5#usize :=
                      Array.make 5#usize [STATUS_CONTAINER_SIZE, 0#u64, 0#u64, 0#u64, 0#u64] (by rfl)
                    ∃ rep, encode_named_report errFields = ok rep ∧
                      decode_named_report rep = ok errFields ∧
                      decode_named_failure_status STATUS_CONTAINER_SIZE = ok (some .ContainerSize)) ∧
                  -- Stage 3b: `c.size ≤ Usize.max` -> rank 0 runs `named_scan_root` + `encode_catalog`
                  ∀ (sizeU : Std.Usize), sizeU.val = c.size →
                    ∀ {H : Type} (hInst : NamedScanHost H) (host : H),
                      (∀ e tag, NamedScan.scanRoot c limitU.val = .error e →
                        scanStatusWord e = some tag →
                        ∃ w : Std.U64, w.val = encodeNamedStatus tag ∧
                          ∃ host', named_scan_root hInst host sizeU limitU 1#u64 = ok (.Err w, host')) →
                      -- Error branch of `scanRoot`
                      (∀ e tag, NamedScan.scanRoot c limitU.val = .error e →
                        scanStatusWord e = some tag →
                        tag.CodeFits →
                        ∃ w : Std.U64, w.val = encodeNamedStatus tag ∧
                          (∃ host', named_scan_root hInst host sizeU limitU 1#u64 = ok (.Err w, host')) ∧
                          let errFields : Array Std.U64 5#usize :=
                            Array.make 5#usize [w, 0#u64, 0#u64, 0#u64, 0#u64] (by rfl)
                          ∃ rep, encode_named_report errFields = ok rep ∧
                            decode_named_report rep = ok errFields ∧
                            ∃ fk, decode_named_failure_status w = ok (some fk) ∧
                              failureTag fk = tag ∧
                              NamedScan.scanFileBounded c limitU.val chunkU.val (fun s => (sizesU s).val) =
                                .error e) ∧
                      -- Success branch of `scanRoot`: encode catalog, validate report, broadcast chunks, decode
                      (∀ rs tail, NamedScan.scanRoot c limitU.val = .ok (rs, tail) →
                        ∀ (tailU : Std.Usize), tailU.val = tail →
                        ∀ {R : Type} (rInst : CatalogRecords R) (recs : R)
                          (nRecsU : Std.Usize),
                          nRecsU.val = rs.length →
                          CatalogRecordsView rInst recs rs →
                          (∀ rec ∈ rs, rec.fields.global.length + rec.fields.extra.length ≤ Usize.max) →
                          ∃ lenRes, named_catalog_len rInst recs nRecsU = ok lenRes ∧
                            match lenRes with
                            | .Err e =>
                                e = .CatalogBytesLimit ∧
                                Usize.max < (rs.flatMap NamedScan.wire).length ∧
                                (NamedScan.wordMax < (rs.flatMap NamedScan.wire).length →
                                  NamedScan.scanFileBounded c limitU.val chunkU.val (fun s => (sizesU s).val) =
                                    .error .catalogBytes)
                            | .Ok catLenU =>
                                catLenU.val = (rs.flatMap NamedScan.wire).length ∧
                                NamedScan.encodeCatalog rs = .ok (rs.flatMap NamedScan.wire) ∧
                                (∀ (reservedW : Option (Σ W : Type, Σ wInst : CatalogByteSink W,
                                    Σ wModel : CatalogByteSinkModel wInst, { out : W // wModel.bytesOf out = [] })),
                                  match reservedW with
                                  | none =>
                                      decode_named_failure_status STATUS_CATALOG_ENCODING = ok (some .CatalogEncoding)
                                  | some ⟨_, wInst, wModel, ⟨out, _⟩⟩ =>
                                      ∃ out', write_named_catalog wInst rInst out recs nRecsU = ok out' ∧
                                        wModel.bytesOf out' = rs.flatMap NamedScan.wire) ∧
                                let okFields : Array Std.U64 5#usize :=
                                  Array.make 5#usize [0#u64, UScalar.cast .U64 catLenU,
                                    UScalar.cast .U64 nRecsU, UScalar.cast .U64 tailU,
                                    UScalar.cast .U64 sizeU] (by rfl)
                                ∃ rep, encode_named_report okFields = ok rep ∧
                                  decode_named_report rep = ok okFields ∧
                                  ∃ repValid, valid_named_catalog_report okFields sizeU limitU = ok repValid ∧
                                    repValid = true ∧
                                    ∀ (receiveAllocOk : Fin k → Bool),
                                      ∃ wPrep : Fin k → Std.I32,
                                        (∀ s, phase_word (repValid && (decide (s.val = 0) || receiveAllocOk s)) = ok (wPrep s)) ∧
                                        ∀ redPrep : Std.I32,
                                          [redPrep.val] = sem.allreduceMin (fun s => [(wPrep s).val]) r →
                                          ∃ prepOk, phase_passed redPrep = ok prepOk ∧
                                            (prepOk = true →
                                              ∃ nChunks, catalog_chunk_count catLenU chunkU = ok nChunks ∧
                                                nChunks.val = NamedScan.chunks (rs.flatMap NamedScan.wire).length chunkU.val ∧
                                                ∀ (catSlice : Slice Std.U8), toBytes catSlice = rs.flatMap NamedScan.wire →
                                                  ∀ {S : Type} (sInst : CatalogDecodeSink S)
                                                    (dModel : DecodeSinkModel sInst) (dSink : S),
                                                    dModel.records dSink = [] →
                                                    RecordsFitUsize rs →
                                                    (∀ st n t w g e o b st', sInst.push_record st n t w g e o = ok (b, st') → b = true) →
                                                    ∃ decOk dSink',
                                                      decode_named_catalog sInst catSlice nRecsU tailU sizeU dSink = ok (decOk, dSink') ∧
                                                      decOk = true ∧ dModel.records dSink' = rs ∧
                                                      ∃ wDec : Fin k → Std.I32,
                                                        (∀ s, phase_word decOk = ok (wDec s)) ∧
                                                        ∀ redDec : Std.I32,
                                                          [redDec.val] = sem.allreduceMin (fun s => [(wDec s).val]) r →
                                                          phase_passed redDec = ok true ∧
                                                          NamedScan.scanFileBounded c limitU.val chunkU.val (fun s => (sizesU s).val) =
                                                            .ok (fun q => ⟨if q = 0 then rs else rs, tail, c.size,
                                                              NamedScan.trace (rs.flatMap NamedScan.wire).length chunkU.val⟩))))) := by
  obtain ⟨wSz, hwSz, hstSz⟩ := phase_final sem sizeQueryOk r
  refine ⟨wSz, hwSz, fun redSz hredSz => ?_⟩
  refine ⟨Agreement.phase sizeQueryOk, hstSz redSz hredSz, fun _ => ?_⟩
  intro minSz maxSz hminSz hmaxSz
  have hlen : ∀ s, (one (sizesU s)).length = 1 := fun s => by simp [Slice.length, one_val]
  have hszEq := valuesEqual_final sem (fun s => one (sizesU s)) hlen r minSz maxSz hminSz hmaxSz
  let sizesEq := decide (Agreement.valuesEqual fun s (i : Fin 1) => ((one (sizesU s)).val[i.val]!).val)
  have hszAllIff : sizesEq = true ↔ ∀ s, (sizesU s).val = c.size := by
    simp only [sizesEq, decide_eq_true_eq, Agreement.valuesEqual_iff]
    constructor
    · intro h s
      have hs := congrFun (h s 0) ⟨0, by decide⟩
      simp only [one_val, List.getElem!_eq_getElem?_getD, List.getElem?_cons_zero, Option.getD_some] at hs
      rw [hs, hsize0]
    · intro h s q
      funext i
      have hi : i.val = 0 := Nat.lt_one_iff.mp i.isLt
      simp only [hi, one_val, List.getElem!_eq_getElem?_getD, List.getElem?_cons_zero, Option.getD_some]
      rw [h s, h q]
  refine ⟨sizesEq, hszEq, ?_, ?_⟩
  · intro hf
    have hnot : ¬ ∀ s, (sizesU s).val = c.size := fun h => by
      have := hszAllIff.mpr h; rw [hf] at this; cases this
    unfold NamedScan.scanFileBounded
    rw [ite_eq_left hnot]
    rfl
  · intro ht
    have hallSz : ∀ s, (sizesU s).val = c.size := hszAllIff.mp ht
    refine ⟨?_, ?_⟩
    · intro _
      let errFields : Array Std.U64 5#usize :=
        Array.make 5#usize [STATUS_CONTAINER_SIZE, 0#u64, 0#u64, 0#u64, 0#u64] (by rfl)
      obtain ⟨rep, hrep, hdec⟩ := report_roundtrip_exists errFields
      exact ⟨rep, hrep, hdec, decode_container_size⟩
    · intro sizeU hsizeU H hInst host hHost
      refine ⟨?_, ?_⟩
      · intro e tag hscanErr htag hfits
        obtain ⟨w, hwVal, host', hroot⟩ := hHost e tag hscanErr htag
        let errFields : Array Std.U64 5#usize :=
          Array.make 5#usize [w, 0#u64, 0#u64, 0#u64, 0#u64] (by rfl)
        obtain ⟨rep, hrep, hdec⟩ := report_roundtrip_exists errFields
        obtain ⟨rdec, hrdec, hmap, _⟩ := decode_named_failure_status_refines_spec w
        have hdecTag : decodeNamedStatus w.val = some tag := by
          rw [hwVal]
          exact decodeNamedStatus_encodeNamedStatus tag hfits
        rw [hdecTag] at hmap
        cases rdec with
        | none => cases hmap
        | some fk =>
          simp only [Option.map_some, Option.some.injEq] at hmap
          refine ⟨w, hwVal, ⟨host', hroot⟩, rep, hrep, hdec, fk, hrdec, hmap, ?_⟩
          unfold NamedScan.scanFileBounded
          rw [ite_eq_right (not_not.mpr hallSz)]
          simp [hscanErr, Bind.bind, Except.bind]
      · intro rs tail hscanOk tailU htailU R rInst recs nRecsU hnRecs hview hranks
        have hterm := NamedScan.scanRoot_terminates hscanOk
        have hlenLe : rs.length ≤ limitU.val := hterm.2.1
        have htailLo : 32 ≤ tail := by have := hterm.2.2.1; omega
        have htailHi : tail ≤ c.size := hterm.2.2.2
        have hchain := hterm.1
        obtain ⟨lenRes, hlenRes, hlenSpec⟩ :=
          NamedCatalogCodecRefinement.encodeCatalog_final rInst recs rs nRecsU hnRecs hview hranks
        refine ⟨lenRes, hlenRes, ?_⟩
        cases lenRes with
        | Err e =>
          obtain ⟨heEq, _, hgtU, hgtW⟩ := hlenSpec
          refine ⟨heEq, hgtU, fun hbig => ?_⟩
          have hencErr := hgtW hbig
          unfold NamedScan.scanFileBounded
          simp [hallSz, hscanOk, hencErr, Bind.bind, Except.bind]
        | Ok catLenU =>
          obtain ⟨hcatLen, hencOk, hwriteSpec⟩ := hlenSpec
          let okFields : Array Std.U64 5#usize :=
            Array.make 5#usize [0#u64, UScalar.cast .U64 catLenU,
              UScalar.cast .U64 nRecsU, UScalar.cast .U64 tailU,
              UScalar.cast .U64 sizeU] (by rfl)
          obtain ⟨rep, hrep, hdec⟩ := report_roundtrip_exists okFields
          have hminBytes : rs.length * 48 ≤ (rs.flatMap NamedScan.wire).length := wire_min_len rs
          have hzeroTail : rs.length = 0 → catLenU.val = 0 ∧ tail = 32 := by
            intro hz
            have hnil : rs = [] := List.eq_nil_of_length_eq_zero hz
            subst hnil
            cases hchain
            exact ⟨by rw [hcatLen]; rfl, rfl⟩
          have hvrep : valid_named_catalog_report okFields sizeU limitU = ok true := by
            rw [valid_named_catalog_report_spec]
            congr 1; apply decide_eq_true
            have hf1 : (okFields.val[1]!).val = catLenU.val := by simp [okFields, Array.make]
            have hf2 : (okFields.val[2]!).val = rs.length := by simp [okFields, Array.make, hnRecs]
            have hf3 : (okFields.val[3]!).val = tail := by simp [okFields, Array.make, htailU]
            have hf4 : (okFields.val[4]!).val = c.size := by simp [okFields, Array.make, hsizeU]
            rw [hf1, hf2, hf3, hf4, hsizeU]
            refine ⟨usize_val_le_max catLenU, hlenLe, htailLo, htailHi, rfl, ?_⟩
            split_ifs with hz
            · exact hzeroTail hz
            · rw [hcatLen]; exact hminBytes
          refine ⟨hcatLen, hencOk, ?_, rep, hrep, hdec, true, hvrep, rfl, ?_⟩
          · intro reservedW
            cases reservedW with
            | none => exact decode_catalog_encoding
            | some pack =>
              rcases pack with ⟨W, wInst, wModel, ⟨out, hout⟩⟩
              obtain ⟨_, out', hw, _, _, hencW⟩ := hwriteSpec (some ⟨W, wInst, wModel, ⟨out, hout⟩⟩)
              have hbytesEq : wModel.bytesOf out' = rs.flatMap NamedScan.wire :=
                (Except.ok.inj (hencOk.symm.trans hencW)).symm
              exact ⟨out', hw, hbytesEq⟩
          · intro receiveAllocOk
            let prepFlag (s : Fin k) : Bool := true && (decide (s.val = 0) || receiveAllocOk s)
            obtain ⟨wPrep, hwPrep, hstPrep⟩ := phase_final sem prepFlag r
            refine ⟨wPrep, hwPrep, fun redPrep hredPrep => ?_⟩
            refine ⟨Agreement.phase prepFlag, hstPrep redPrep hredPrep, fun _ => ?_⟩
            obtain ⟨nChunks, hnc, hncVal⟩ := IoDecisionsRefinement.chunks_final catLenU chunkU hchunk
            refine ⟨nChunks, hnc, by rw [hncVal, hcatLen], ?_⟩
            intro catSlice hcatSlice S sInst dModel dSink hdEmpty hfitU hpushOk
            have hdecAlg : NamedScan.decodeCatalog (rs.flatMap NamedScan.wire) rs.length tail c.size = some rs :=
              NamedScan.decodeCatalog_encodeCatalog_of_scanRoot hscanOk hencOk
            obtain ⟨wrapperRes, decOk, dSink', hdecK, hwrap, hsnd, hcmp⟩ :=
              NamedCatalogCodecRefinement.decodeCatalog_final catSlice nRecsU tailU sizeU
                (some ⟨S, sInst, dModel, ⟨dSink, hdEmpty⟩⟩)
            have hdecT : decOk = true := by
              cases decOk with
              | true => rfl
              | false =>
                have hnone : wrapperRes = none := by rw [hwrap]; rfl
                have hcontra := hcmp hpushOk hnone
                rw [hcatSlice, hnRecs, htailU, hsizeU, hdecAlg] at hcontra
                exact absurd hfitU hcontra
            have hrecEq : dModel.records dSink' = rs := by
              have hsome : wrapperRes = some (dModel.records dSink') := by rw [hwrap, hdecT]; rfl
              obtain ⟨hdecRes, _⟩ := hsnd _ hsome
              rw [hcatSlice, hnRecs, htailU, hsizeU, hdecAlg] at hdecRes
              cases hdecRes; rfl
            obtain ⟨wDec, hwDec, hstDec⟩ := phase_final sem (fun _ : Fin k => decOk) r
            have hDecEq : Agreement.phase (fun _ : Fin k => decOk) = true := by
              rw [hdecT]; unfold Agreement.phase PencilSpec.Algorithm.Array.Preflight.collectiveValid
              simp [PencilSpec.Algorithm.Array.Preflight.indicator]
            refine ⟨decOk, dSink', hdecK, hdecT, hrecEq, wDec, hwDec, fun redDec hredDec => ?_⟩
            refine ⟨by rw [← hDecEq]; exact hstDec redDec hredDec, ?_⟩
            unfold NamedScan.scanFileBounded
            rw [ite_eq_right (not_not.mpr hallSz)]
            have hnoGuard : ¬ (chunkU.val = 0 ∨ tail < 32 ∨ c.size < tail ∨
                limitU.val < rs.length ∨ (rs.flatMap NamedScan.wire).length < rs.length * 48) := by
              omega
            simp only [hscanOk, hencOk, hnoGuard, hdecAlg, ↓reduceIte, Bind.bind, Except.bind,
              pure, Except.pure]

end PencilSpec.Impl.Io.NamedScanProtocolRefinement
