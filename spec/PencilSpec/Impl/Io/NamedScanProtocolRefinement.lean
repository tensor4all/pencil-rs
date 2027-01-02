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
# Named MPI scan error reporting and bounded scan refinement (#445, PR 11b1a + 11b1c)

- `scanLimitError_final` covers the catalog limit reported by `named_mpi::failure_status`.
- `reportedCatalog_final` and `reportedAppend_final` separate the scan and append producers of
  `ScanContracts.reported`.
- `scanFileBounded_final` refines `NamedScan.scanFileBounded` (`named_mpi::scan_file_bounded`) with
  exact public `NamedIoError` projection (`PublicScanError`), pre-scan 32-bit `usize::try_from`
  overflow (`SizeLimit("container size")`), `containerForUsize` composition for `local_size ≤ Usize.max`,
  explicit `try_reserve` failure arms, and report/chunk broadcast + peer decode agreement.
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

/-- Exact Rust `crate::COMMIT_MARKER` (`0x434f_4d4d_4954_5445`) passed by `named_mpi::scan_root`
to `named_scan_root`. -/
def COMMIT_MARKER_U64 : Std.U64 := 0x434f_4d4d_4954_5445#u64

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

private lemma decode_catalog_bytes :
    decode_named_failure_status STATUS_CATALOG_BYTES = ok (some .CatalogBytes) := by
  apply decode_status_const STATUS_CATALOG_BYTES .catalogBytes .CatalogBytes
  · unfold STATUS_CATALOG_BYTES decodeNamedStatus; decide
  · intro x hx; cases x <;> simp [failureTag] at hx; rfl

private lemma decode_allocation :
    decode_named_failure_status STATUS_ALLOCATION = ok (some .Allocation) := by
  apply decode_status_const STATUS_ALLOCATION .allocation .Allocation
  · unfold STATUS_ALLOCATION decodeNamedStatus; decide
  · intro x hx; cases x <;> simp [failureTag] at hx; rfl

private lemma decode_dimensions_allocation :
    decode_named_failure_status STATUS_DIMENSIONS_ALLOCATION =
      ok (some .DimensionsAllocation) := by
  apply decode_status_const STATUS_DIMENSIONS_ALLOCATION .dimensionsAllocation .DimensionsAllocation
  · unfold STATUS_DIMENSIONS_ALLOCATION decodeNamedStatus; decide
  · intro x hx; cases x <;> simp [failureTag] at hx; rfl

private lemma decode_index_allocation :
    decode_named_failure_status STATUS_INDEX_ALLOCATION = ok (some .IndexAllocation) := by
  apply decode_status_const STATUS_INDEX_ALLOCATION .indexAllocation .IndexAllocation
  · unfold STATUS_INDEX_ALLOCATION decodeNamedStatus; decide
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

private lemma checkRecord_typ_zero_none' (f : NamedScan.Fields) (ml : ℕ) (pl : Option ℕ) :
    NamedScan.checkRecord { f with typ := 0 } ml pl = none := by
  unfold NamedScan.checkRecord NamedScan.checkedScalar
  cases hcp : PencilSpec.Spec.Io.IoPersistence.checkedPrefixProduct NamedScan.wordMax 1
      (f.global ++ f.extra) with
  | none =>
    simp only [guard, Bind.bind, Pure.pure, Option.bind, failure]
    split_ifs <;> rfl
  | some elems =>
    simp only [guard, Bind.bind, Pure.pure, Option.bind, failure]
    split_ifs <;> try rfl
    rename_i h1 h2 h3 h4 h5 h6
    exact absurd rfl h5

private lemma inspect_containerForUsize_advance_fits {c : NamedScan.Container}
    {seen : List IoFormat.Bytes} {p : ℕ} {rec : NamedScan.Record} {q : ℕ}
    (hadv : NamedScan.inspect (containerForUsize c) seen p = .advance rec q) :
    ∀ d ∈ rec.fields.global ++ rec.fields.extra, d ≤ Usize.max := by
  unfold NamedScan.inspect at hadv
  dsimp only at hadv
  split at hadv; · cases hadv
  split at hadv; · cases hadv
  split at hadv; · cases hadv
  split at hadv; · cases hadv
  split at hadv; · cases hadv
  cases hcr : NamedScan.checkRecord ((containerForUsize c).atOffset p).fields
      ((containerForUsize c).atOffset p).metadataLen
      (some ((containerForUsize c).atOffset p).payload) with
  | none => rw [hcr] at hadv; cases hadv
  | some pair =>
    rw [hcr] at hadv
    dsimp only at hadv
    split at hadv; · cases hadv
    split at hadv; · cases hadv
    split at hadv; · cases hadv
    cases hadv
    have hfit : CandidateDimsFitUsize (c.atOffset p) := by
      by_contra hnot
      have htyp : ((containerForUsize c).atOffset p).fields =
          { (c.atOffset p).fields with typ := 0 } := by
        unfold containerForUsize
        dsimp only
        rw [dite_eq_right (by simp [hnot])]
      rw [htyp, checkRecord_typ_zero_none'] at hcr
      cases hcr
    have heq : ((containerForUsize c).atOffset p).fields = (c.atOffset p).fields := by
      unfold containerForUsize
      dsimp only
      rw [dite_eq_left (by simp [hfit])]
    unfold NamedScan.Candidate.record
    dsimp only
    rw [heq]
    exact hfit

private lemma recordsFitUsize_of_scan_containerForUsize {c : NamedScan.Container}
    {left p : ℕ} {seen : List IoFormat.Bytes} {rs : List NamedScan.Record} {tail : ℕ}
    (hscan : NamedScan.scan (containerForUsize c) left p seen = .ok (rs, tail)) :
    RecordsFitUsize rs := by
  induction left generalizing p seen rs tail with
  | zero =>
    unfold NamedScan.scan at hscan
    split_ifs at hscan
    cases hscan
    intro rec hmem; cases hmem
  | succ left ih =>
    unfold NamedScan.scan at hscan
    split_ifs at hscan with hlt
    · cases hinsp : NamedScan.inspect (containerForUsize c) seen p with
      | stop => rw [hinsp] at hscan; cases hscan; intro rec hmem; cases hmem
      | fail _ => rw [hinsp] at hscan; cases hscan
      | advance rec q =>
        rw [hinsp] at hscan
        dsimp only at hscan
        cases hrest : NamedScan.scan (containerForUsize c) left q (rec.fields.name :: seen) with
        | error _ => rw [hrest] at hscan; cases hscan
        | ok pair =>
          rw [hrest] at hscan
          simp only [Except.map, Except.ok.injEq, Prod.mk.injEq] at hscan
          obtain ⟨rfl, _⟩ := hscan
          intro r' hr'
          rcases List.mem_cons.mp hr' with rfl | hmem
          · exact inspect_containerForUsize_advance_fits hinsp
          · exact ih hrest r' hmem
    · cases hscan
      intro rec hmem; cases hmem

/-- Every record accepted by `NamedScan.scanRoot (containerForUsize c) limit` fits `Usize.max`
in all global and extra dimensions (on both 32-bit and 64-bit targets). -/
theorem recordsFitUsize_of_scanRoot_containerForUsize {c : NamedScan.Container}
    {limit : ℕ} {rs : List NamedScan.Record} {tail : ℕ}
    (hscan : NamedScan.scanRoot (containerForUsize c) limit = .ok (rs, tail)) :
    RecordsFitUsize rs := by
  unfold NamedScan.scanRoot at hscan
  split_ifs at hscan
  exact recordsFitUsize_of_scan_containerForUsize hscan

/-! ## 1. `ScanContracts.scanLimitError` & honest producer split for `ScanContracts.reported` -/

/-- The `AppendError` that `named_mpi.rs::failure_status` produces when `decode_named_failure_status`
returns `some .RecordLimit`, and `none` for the other `NamedFailureKind` variants (which map to
`UnsupportedScalar`, `InvalidFile`, `SizeLimit("container size" | "named catalog bytes")`, or
`CollectivePrecondition`, never to `InvalidTail`, `DuplicateName`, or `SizeLimit("session records")`). -/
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

/-- Honest `failure_status` half of `ScanContracts.reported`: `failure_status` produces
`ScanContracts.reported .catalogDatasetCount` iff `status = STATUS_RECORD_LIMIT`, and NEVER
produces `.invalidTail`, `.duplicateName`, or `.sizeLimit "session records"` (those come from
`named_mpi::check_append_target`). -/
theorem reportedCatalog_final (status : Std.U64) :
    ∃ r, decode_named_failure_status status = ok r ∧
      (r.bind failureKindAppendError = some (ScanContracts.reported .catalogDatasetCount) ↔
        status = STATUS_RECORD_LIMIT) ∧
      (r.bind failureKindAppendError ≠ some (ScanContracts.reported .invalidTail)) ∧
      (r.bind failureKindAppendError ≠ some (ScanContracts.reported .duplicateName)) ∧
      (r.bind failureKindAppendError ≠ some (ScanContracts.reported .sessionRecords)) := by
  obtain ⟨r, hr, hiff, _⟩ := scanLimitError_final status
  refine ⟨r, hr, ?_, ?_, ?_, ?_⟩
  · cases r with
    | none => simp [← hiff]
    | some fk =>
      cases fk <;> simp [failureKindAppendError, ScanContracts.reported,
        ScanError.sizeLimitTag, ← hiff]
  · cases r with
    | none => simp [ScanContracts.reported, ScanError.sizeLimitTag]
    | some fk =>
      cases fk <;> simp [failureKindAppendError, ScanContracts.reported, ScanError.sizeLimitTag]
  · cases r with
    | none => simp [ScanContracts.reported, ScanError.sizeLimitTag]
    | some fk =>
      cases fk <;> simp [failureKindAppendError, ScanContracts.reported, ScanError.sizeLimitTag]
  · cases r with
    | none => simp [ScanContracts.reported, ScanError.sizeLimitTag]
    | some fk =>
      cases fk <;> simp [failureKindAppendError, ScanContracts.reported, ScanError.sizeLimitTag]

/-- Mapping from `MpiProtocolKernel.AppendTargetError` (`named_mpi::check_append_target`) to
`ScanContracts.AppendError`. -/
def appendTargetErrorOf : AppendTargetError → ScanContracts.AppendError
  | .InvalidTail => .invalidTail
  | .DuplicateName => .duplicateName
  | .RecordLimit => .sizeLimit "session records"

/-- Honest `check_append_target` half of `ScanContracts.reported`: composes
`IoDecisionsRefinement.checkAppendTarget_final` to show `check_append_target` produces the exact
three append-error values of `ScanContracts.reported` (`.invalidTail`, `.duplicateName`,
`.sessionRecords`). -/
theorem reportedAppend_final {N : Type} (inst : RecordNames N)
    (records : List NamedScan.Record) (targetName : IoFormat.Bytes) (names : N)
    (tail size count : Std.Usize) (maxRecords : Option Std.Usize)
    (hcount : count.val = records.length)
    (hmatch : ∀ (i : Std.Usize) (hi : i.val < records.length),
      inst.matches names i = ok (records[i.val].fields.name == targetName)) :
    ∃ r, check_append_target inst tail size names count maxRecords = ok r ∧
      (match r with
        | .Ok () => (Except.ok size.val : Except ScanContracts.AppendError ℕ)
        | .Err err => .error (appendTargetErrorOf err)) =
        (match ScanContracts.checkAppendTarget records tail.val size.val targetName
          (maxRecords.map (·.val)) with
        | none => .ok size.val
        | some err => .error err) ∧
      (∀ err, r = .Err err → appendTargetErrorOf err = ScanContracts.reported
        (match err with
        | .InvalidTail => .invalidTail
        | .DuplicateName => .duplicateName
        | .RecordLimit => .sessionRecords)) := by
  obtain ⟨r, hr, hspec⟩ := IoDecisionsRefinement.checkAppendTarget_final inst names records targetName
    tail size count maxRecords hcount hmatch
  refine ⟨r, hr, ?_, fun err _ => ?_⟩
  · rw [← hspec]
    cases r with
    | Ok u => cases u; rfl
    | Err err => cases err <;> rfl
  · cases err <;> rfl

/-! ## 2. `NamedScan.scanFileBounded` (`named_mpi.rs::scan_file_bounded`) -/

/-- The status tag `scan_file_bounded` encodes for each `ScanStatus` returned by `scan_root` /
`encode_catalog`. -/
def scanStatusTag : NamedScan.ScanStatus → Option NamedStatusTag
  | .containerHeader => some .containerHeader
  | .recordLimit => some .recordLimit
  | .metadataRead => some .metadataRead
  | .catalogBytes => some .catalogBytes
  | .unsupportedScalar code => some (.unsupportedScalar code)
  | .agreement | .decode => none

private lemma scanStatusWord_decode {e : NamedScan.ScanStatus} {st : Std.U64}
    (hval : st.val = NamedScanRootRefinement.scanStatusWord e)
    (hroot : e = .containerHeader ∨ e = .recordLimit ∨ e = .metadataRead ∨
      (∃ code, e = .unsupportedScalar code ∧ code < 2 ^ 32)) :
    ∃ fk, decode_named_failure_status st = ok (some fk) ∧
      scanStatusTag e = some (failureTag fk) := by
  rcases hroot with rfl | rfl | rfl | ⟨code, rfl, hcode⟩
  · have hdec : decodeNamedStatus st.val = some .containerHeader := by
      rw [hval]; unfold NamedScanRootRefinement.scanStatusWord decodeNamedStatus; decide
    exact ⟨.ContainerHeader, decode_status_const st .containerHeader .ContainerHeader hdec
      (by intro x hx; cases x <;> simp [failureTag] at hx; rfl), rfl⟩
  · have hdec : decodeNamedStatus st.val = some .recordLimit := by
      rw [hval]; unfold NamedScanRootRefinement.scanStatusWord decodeNamedStatus; decide
    exact ⟨.RecordLimit, decode_status_const st .recordLimit .RecordLimit hdec
      (by intro x hx; cases x <;> simp [failureTag] at hx; rfl), rfl⟩
  · have hdec : decodeNamedStatus st.val = some .metadataRead := by
      rw [hval]; unfold NamedScanRootRefinement.scanStatusWord decodeNamedStatus; decide
    exact ⟨.MetadataRead, decode_status_const st .metadataRead .MetadataRead hdec
      (by intro x hx; cases x <;> simp [failureTag] at hx; rfl), rfl⟩
  · have hdec : decodeNamedStatus st.val = some (.unsupportedScalar code) := by
      rw [hval]
      exact decodeNamedStatus_encodeNamedStatus (.unsupportedScalar code) hcode
    obtain ⟨r, hr, hmap, _⟩ := decode_named_failure_status_refines_spec st
    rw [hdec] at hmap
    cases r with
    | none => cases hmap
    | some fk =>
      simp only [Option.map_some, Option.some.injEq] at hmap
      exact ⟨fk, hr, by rw [hmap]; rfl⟩

private lemma retired_code_lt_2_32 {f : NamedScan.Fields} {ml : ℕ} {pl : Option ℕ} {bytes : ℕ}
    (hcr : NamedScan.checkRecord f ml pl = some (bytes, false)) : f.typ < 2 ^ 32 := by
  unfold NamedScan.checkRecord NamedScan.checkedScalar at hcr
  cases hcp : PencilSpec.Spec.Io.IoPersistence.checkedPrefixProduct NamedScan.wordMax 1
      (f.global ++ f.extra) with
  | none =>
    simp only [hcp, guard, Bind.bind, Pure.pure, Option.bind, failure] at hcr
    split_ifs at hcr
  | some elems =>
    simp only [hcp, guard, Bind.bind, Pure.pure, Option.bind, failure] at hcr
    split_ifs at hcr
    rename_i h1 h2 h3 h4 h5 h6
    revert h5
    unfold IoFormat.scalarStatusImpl
    match f.typ with
    | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 => intro _; omega
    | _ + 13 =>
      simp [IoFormat.supported, IoFormat.retired, List.lookup_cons]

private lemma scanRoot_error_cases {c : NamedScan.Container} {limit : ℕ} {e : NamedScan.ScanStatus}
    (herr : NamedScan.scanRoot c limit = .error e) :
    e = .containerHeader ∨ e = .recordLimit ∨ e = .metadataRead ∨
      ∃ code, e = .unsupportedScalar code ∧ code < 2 ^ 32 := by
  unfold NamedScan.scanRoot at herr
  split_ifs at herr
  · cases herr; exact .inl rfl
  · cases herr; exact .inr (.inr (.inl rfl))
  · cases herr; exact .inl rfl
  · suffices ∀ left p seen, NamedScan.scan c left p seen = .error e →
        e = .recordLimit ∨ e = .metadataRead ∨ ∃ code, e = .unsupportedScalar code ∧ code < 2 ^ 32 by
      rcases this limit 32 [] herr with h | h | h
      · exact .inr (.inl h)
      · exact .inr (.inr (.inl h))
      · exact .inr (.inr (.inr h))
    intro left
    induction left with
    | zero =>
      intro p seen hs
      unfold NamedScan.scan at hs
      split_ifs at hs
      cases hs; exact .inl rfl
    | succ left ih =>
      intro p seen hs
      unfold NamedScan.scan at hs
      split_ifs at hs
      cases hinsp : NamedScan.inspect c seen p with
      | stop => rw [hinsp] at hs; cases hs
      | fail e' =>
        rw [hinsp] at hs; cases hs
        unfold NamedScan.inspect at hinsp
        dsimp only at hinsp
        split at hinsp; · cases hinsp
        split at hinsp; · cases hinsp; exact .inr (.inl rfl)
        split at hinsp; · cases hinsp
        split at hinsp; · cases hinsp; exact .inr (.inl rfl)
        split at hinsp; · cases hinsp
        cases hcr : NamedScan.checkRecord (c.atOffset p).fields (c.atOffset p).metadataLen
            (some (c.atOffset p).payload) with
        | none => rw [hcr] at hinsp; cases hinsp
        | some pair =>
          rw [hcr] at hinsp; dsimp only at hinsp
          split at hinsp; · cases hinsp; exact .inr (.inl rfl)
          split at hinsp; · cases hinsp
          split at hinsp
          · rename_i hnsup
            cases hinsp
            have hfalse : pair.2 = false := by cases hb : pair.2 <;> simp [hb] at hnsup ⊢
            have hcr' : NamedScan.checkRecord (c.atOffset p).fields (c.atOffset p).metadataLen
                (some (c.atOffset p).payload) = some (pair.1, false) := by rw [← hfalse]; exact hcr
            exact .inr (.inr ⟨_, rfl, retired_code_lt_2_32 hcr'⟩)
          · cases hinsp
      | advance r q =>
        rw [hinsp] at hs
        dsimp only at hs
        cases hrest : NamedScan.scan c left q (r.fields.name :: seen) with
        | ok _ => rw [hrest] at hs; simp [Except.map] at hs
        | error e' =>
          rw [hrest] at hs; simp only [Except.map, Except.error.injEq] at hs
          subst hs
          exact ih q (r.fields.name :: seen) hrest

/-- `u64::try_from(MPI_Offset).unwrap_or(u64::MAX)` at the size agreement. -/
def nativeSizeWord (size : Std.I64) : Std.U64 :=
  if 0 ≤ size.val then IScalar.hcast .U64 size else 0xffff_ffff_ffff_ffff#u64

private theorem nativeSizeWord_of_nonneg (size : Std.I64) (h : 0 ≤ size.val) :
    (nativeSizeWord size).val = size.val.toNat := by
  simp only [nativeSizeWord, h, ↓reduceIte, IScalar.hcast_val_eq]
  congr 1
  have hlt : size.val < 2 ^ 63 := by have := size.hBounds; scalar_tac
  exact Int.emod_eq_of_lt h (by simp; omega)

/-- `usize::try_from(MPI_Offset).ok()`; the checked conversion is separate from the wire word. -/
def nativeSizeUsize (size : Std.I64) : Option Std.Usize :=
  if 0 ≤ size.val ∧ size.val.toNat ≤ Usize.max then
    some (UScalar.cast .Usize (nativeSizeWord size))
  else none

private theorem nativeSizeUsize_of_agreed (size : Std.I64) {n : ℕ}
    (heq : (nativeSizeWord size).val = n) (hn : n < 2 ^ 64 - 1) :
    if n ≤ Usize.max then ∃ u, nativeSizeUsize size = some u ∧ u.val = n
    else nativeSizeUsize size = none := by
  have hnonneg : 0 ≤ size.val := by
    by_contra h
    simp only [nativeSizeWord, h, ↓reduceIte] at heq
    change 2 ^ 64 - 1 = n at heq
    omega
  have hnat : size.val.toNat = n := (nativeSizeWord_of_nonneg size hnonneg).symm.trans heq
  by_cases hfit : n ≤ Usize.max
  · have hu : (nativeSizeWord size).val ≤ Usize.max := by rw [heq]; exact hfit
    rw [ite_eq_left hfit]
    exact ⟨_, by simp [nativeSizeUsize, hnonneg, hnat, hfit],
      (cast_to_usize_val (nativeSizeWord size) hu).trans heq⟩
  · simp [nativeSizeUsize, hnonneg, hnat, hfit]

private theorem reportWord_roundtrip (u : Std.Usize) :
    UScalar.cast .Usize (UScalar.cast .U64 u) = u := by
  apply UScalar.eq_of_val_eq
  rw [cast_to_usize_val, cast_u64_val]
  rw [cast_u64_val]
  exact usize_val_le_max u

/-- Returned triple: records from the root scan or the peer decoder, tail from the
received report, and size from the checked local native offset (not the report). -/
def scanReturn (records : List NamedScan.Record) (fields : Array Std.U64 5#usize)
    (nativeSize : Option Std.Usize) : List NamedScan.Record × ℕ × ℕ :=
  (records, (UScalar.cast .Usize fields.val[3]!).val, (nativeSize.getD 0#usize).val)

/-- Exact public `NamedIoError` variants returned by `named_mpi::scan_file_bounded`
(`named_mpi.rs:630-760`, `mpi_io.rs:1363-1370`). -/
inductive PublicScanError where
  | invalidFileSizeMismatch
  | invalidFileContainerHeader
  | sizeLimitContainerSize
  | sizeLimitCatalogDatasetCount
  | sizeLimitNamedCatalogBytes
  | unsupportedScalar (code : ℕ)
  | collectivePrecondition (phase : String)
  deriving DecidableEq

/-- Exact error mapping of `named_mpi::failure_status` (`named_mpi.rs:630-656`). -/
def publicErrorOfFailureKind : NamedFailureKind → PublicScanError
  | .UnsupportedScalar code => .unsupportedScalar code.val
  | .ContainerHeader => .invalidFileContainerHeader
  | .ContainerSize => .sizeLimitContainerSize
  | .RecordLimit => .sizeLimitCatalogDatasetCount
  | .CatalogBytes => .sizeLimitNamedCatalogBytes
  | .MetadataRead => .collectivePrecondition "named metadata read"
  | .Allocation => .collectivePrecondition "named allocation"
  | .DimensionsAllocation => .collectivePrecondition "named dimensions allocation"
  | .IndexAllocation => .collectivePrecondition "named record index allocation"
  | .CatalogEncoding => .collectivePrecondition "named catalog encoding"

/-- Exact public error mapping for every `NamedScan.ScanStatus` error produced by
`NamedScan.scanFileBounded`. -/
def publicErrorOfScanStatus : NamedScan.ScanStatus → PublicScanError
  | .agreement => .invalidFileSizeMismatch
  | .containerHeader => .invalidFileContainerHeader
  | .recordLimit => .sizeLimitCatalogDatasetCount
  | .metadataRead => .collectivePrecondition "named metadata read"
  | .catalogBytes => .sizeLimitNamedCatalogBytes
  | .unsupportedScalar code => .unsupportedScalar code
  | .decode => .collectivePrecondition "named catalog decode"

/-- Public result type of `named_mpi::scan_file_bounded`:
`Result<(Vec<Rec>, usize, usize), NamedIoError>`. -/
abbrev PublicScanResult := Except PublicScanError (List NamedScan.Record × ℕ × ℕ)

private lemma publicErrorOfFailureKind_eq_scanStatus {e : NamedScan.ScanStatus}
    {fk : NamedFailureKind} (h : scanStatusTag e = some (failureTag fk)) :
    publicErrorOfFailureKind fk = publicErrorOfScanStatus e := by
  cases e <;> cases fk <;>
    simp [scanStatusTag, failureTag, publicErrorOfFailureKind, publicErrorOfScanStatus] at h ⊢
  exact h.symm

/-- Each successful native broadcast supplies exactly the next root slice to that rank. Only the
successful `scan_agree` branch consumes those slices into the receive prefixes. The first failed
agreement returns at its 1-based chunk index, without binding any subsequent chunks. -/
def stageChunkBcasts (sem : MpiSemantics k) (r : Fin k) (chunk : ℕ)
    (onFail : ℕ → Prop) (onDone : (Fin k → List UInt8) → Prop) :
    (idx remaining : ℕ) → List UInt8 → (Fin k → List UInt8) → (Fin remaining → Fin k → Bool) → Prop
  | _, 0, _, received, _ => onDone received
  | idx, remaining + 1, root, received, chunkOk =>
      ∃ wCh : Fin k → Std.I32,
        (∀ s, phase_word (chunkOk 0 s) = ok (wCh s)) ∧
        ∀ redCh : Std.I32,
          [redCh.val] = sem.allreduceMin (fun s => [(wCh s).val]) r →
          ∃ chPassed, phase_passed redCh = ok chPassed ∧
            (chPassed = false → onFail idx) ∧
            (chPassed = true →
              ∀ delivered : Fin k → List UInt8,
                (∀ s, chunkOk 0 s = true → delivered s = root.take chunk) →
                stageChunkBcasts sem r chunk onFail onDone (idx + 1) remaining (root.drop chunk)
                  (fun s => received s ++ delivered s) (fun i => chunkOk i.succ))

theorem stageChunkBcasts_holds (sem : MpiSemantics k) (r : Fin k) (chunk : ℕ)
    {onFail : ℕ → Prop} {onDone : (Fin k → List UInt8) → Prop} (hFail : ∀ i, onFail i) :
    ∀ idx remaining root received (chunkOk : Fin remaining → Fin k → Bool),
      root.length ≤ remaining * chunk →
      (∀ buf, (∀ s, buf s = received s ++ root) → onDone buf) →
      stageChunkBcasts sem r chunk onFail onDone idx remaining root received chunkOk := by
  intro idx remaining
  induction remaining generalizing idx with
  | zero =>
    intro root received _ hcover hDone
    have hn : root = [] := by simpa using hcover
    exact hDone received (by simp [hn])
  | succ rem ih =>
    intro root received chunkOk hcover hDone
    obtain ⟨wCh, hwCh, hstCh⟩ := phase_final sem (chunkOk 0) r
    refine ⟨wCh, hwCh, fun redCh hredCh => ?_⟩
    refine ⟨Agreement.phase (chunkOk 0), hstCh redCh hredCh, fun _ => hFail idx, ?_⟩
    intro hpass delivered hdelivered
    have heq : ∀ s, delivered s = root.take chunk := fun s =>
      hdelivered s ((Agreement.phase_iff (chunkOk 0)).mp hpass s)
    apply ih (idx + 1) (root.drop chunk) (fun s => received s ++ delivered s) (fun i => chunkOk i.succ)
    · rw [List.length_drop, Nat.succ_mul] at *
      omega
    · intro buf hbuf
      apply hDone buf
      intro s
      rw [hbuf s, heq s, List.append_assoc, List.take_append_drop]

private lemma catalog_chunks_cover (len chunk : ℕ) (hchunk : 0 < chunk) :
    len ≤ NamedScan.chunks len chunk * chunk := by
  unfold NamedScan.chunks
  split_ifs with hz
  · simp [hz]
  · rw [Nat.add_mul, Nat.one_mul]
    have hd := Nat.div_add_mod (len - 1) chunk
    have hm := Nat.mod_lt (len - 1) hchunk
    rw [Nat.mul_comm chunk] at hd
    omega

/-- The report broadcast and its following agreement. The native broadcast delivers the
root's report on each successful rank; a failed agreement stops before any report is decoded. -/
def stageReportBcast (sem : MpiSemantics k) (r : Fin k)
    (reportBcastOk : Fin k → Bool) (root : Array Std.U8 40#usize)
    (onFail : Prop) (onDone : (Fin k → Array Std.U8 40#usize) → Prop) : Prop :=
  ∃ wRep : Fin k → Std.I32,
    (∀ s, phase_word (reportBcastOk s) = ok (wRep s)) ∧
    ∀ redRep : Std.I32,
      [redRep.val] = sem.allreduceMin (fun s => [(wRep s).val]) r →
      ∃ repPassed, phase_passed redRep = ok repPassed ∧
        (repPassed = false → onFail) ∧
        (repPassed = true →
          ∀ delivered : Fin k → Array Std.U8 40#usize,
            (∀ s, reportBcastOk s = true → delivered s = root) → onDone delivered)

private theorem stageReportBcast_holds (sem : MpiSemantics k) (r : Fin k)
    (reportBcastOk : Fin k → Bool) (root : Array Std.U8 40#usize)
    {onFail : Prop} {onDone : (Fin k → Array Std.U8 40#usize) → Prop}
    (hFail : onFail) (hDone : onDone (fun _ => root)) :
    stageReportBcast sem r reportBcastOk root onFail onDone := by
  obtain ⟨wRep, hwRep, hstRep⟩ := phase_final sem reportBcastOk r
  refine ⟨wRep, hwRep, fun redRep hredRep =>
    ⟨Agreement.phase reportBcastOk, hstRep redRep hredRep, fun _ => hFail, ?_⟩⟩
  intro hp delivered hdelivered
  have h := funext fun s => hdelivered s ((Agreement.phase_iff reportBcastOk).mp hp s)
  exact h.symm ▸ hDone

/-- **`NamedScan.scanFileBounded`** (`named_mpi.rs::scan_file_bounded`):
refines `scan_file_bounded` across its full domain with exact public error projection
(`named_mpi.rs:681-775`):
1. `MPI_File_get_size` agreement via `scan_agree` (`phase_word`, `MPI_Allreduce(MIN)`, `phase_passed`)
   — file sizes are NOT bound unless this query gate passes;
2. `agree_file_size_value` via `agree_values` (`MPI_Allreduce(MIN/MAX, u64, 1)` + `values_equal_u64`):
   mismatched sizes exit with `.error .agreement`;
3. rank-0 scan and report encoding:
   - on 32-bit `Usize.max < c.size`, packs `STATUS_CONTAINER_SIZE` via `encode_named_report`, stages
     the report broadcast (`!repPassed → .collectivePrecondition "named catalog report broadcast"`),
     and decodes `.ContainerSize` (`PublicScanError.sizeLimitContainerSize`);
   - on `sizeU.val = c.size`, invokes `NamedScanRootRefinement.scanRoot_final` with exact
     `COMMIT_MARKER_U64` (`0x434f_4d4d_4954_5445#u64`), deriving both `containerForUsize c`
     (32-bit dimension stop + proved `RecordsFitUsize`) and host allocation/scan errors directly from
     `named_scan_root`'s output host `host'`, then encodes the catalog via
     `NamedCatalogCodecRefinement.encodeCatalog_final`;
4. report broadcast (`scan_bcast` -> `scan_agree`): failure exits immediately (4 reductions / 1
   broadcast) without decoding, preparation, or chunk broadcasts;
5. `decode_named_report`, `failure_status` (`decode_named_failure_status`) for non-zero status, or
   `valid_named_catalog_report` + per-rank `receiveAllocOk` agreed via `scan_agree` (failure exits
   before any chunk broadcast);
6. sequential chunked broadcast (`catalog_chunk_count` chunks via `stageChunkBcasts`, exiting at the
   first failing chunk);
7. non-root `decode_named_catalog` (staged behind `peerAllocOk` reservation + `RecordsFitUsize`
   proved from `containerForUsize c`) agreed via `scan_agree`: failure exits with
   `PublicScanError.collectivePrecondition "named catalog decode"` (= `publicErrorOfScanStatus .decode`),
   and success returns `Except.ok (rs, tailU.val, c.size)` matching
   `NamedScan.scanFileBounded (containerForUsize c)` (and `NamedScan.scanFileBounded c` whenever no
   32-bit dimension conversion stopped the scan). -/
theorem scanFileBounded_final (sem : MpiSemantics k)
    (c : NamedScan.Container) (limitU chunkU : Std.Usize) (hchunk : 0 < chunkU.val)
    (nativeSize : Fin k → Except Std.I32 Std.I64)
    (r : Fin k) :
    -- Only the result tag is consumed before agreement, not a size or an error code.
    ∃ wSz : Fin k → Std.I32,
      (∀ s, phase_word ((nativeSize s).isOk) = ok (wSz s)) ∧
      ∀ redSz : Std.I32,
        [redSz.val] = sem.allreduceMin (fun s => [(wSz s).val]) r →
        ∃ szQueryPassed, phase_passed redSz = ok szQueryPassed ∧
          (szQueryPassed = false →
            ∃ out : PublicScanResult,
              out = .error (.collectivePrecondition "MPI_File_get_size")) ∧
          (szQueryPassed = true →
            -- Rank zero's successful offset describes the container read by its scan host.
            (∀ offset, nativeSize 0 = .ok offset → offset.val = (c.size : ℤ)) →
            ∃ localSize : Fin k → Std.I64,
              (∀ s, nativeSize s = .ok (localSize s)) ∧
            let sizesU := fun s => nativeSizeWord (localSize s)
            ∀ minSz maxSz : Slice Std.U64,
              wireU64 minSz = sem.allreduceMin (fun s => wireU64 (one (sizesU s))) r →
              wireU64 maxSz = sem.allreduceMax (fun s => wireU64 (one (sizesU s))) r →
              ∃ sizesEq, values_equal_u64 minSz maxSz = ok sizesEq ∧
                (sizesEq = false →
                  NamedScan.scanFileBounded c limitU.val chunkU.val (fun s => (sizesU s).val) =
                    .error .agreement ∧
                  publicErrorOfScanStatus .agreement = .invalidFileSizeMismatch) ∧
                (sizesEq = true →
                  -- Stage 3a: 32-bit `usize::try_from(local_size)` overflow -> `STATUS_CONTAINER_SIZE`
                  (Usize.max < c.size →
                    (∀ s, nativeSizeUsize (localSize s) = none) ∧
                    let errFields : Array Std.U64 5#usize :=
                      Array.make 5#usize [STATUS_CONTAINER_SIZE, 0#u64, 0#u64, 0#u64, 0#u64] (by rfl)
                    ∃ rep, encode_named_report errFields = ok rep ∧
                      ∀ reportBcastOk : Fin k → Bool,
                        stageReportBcast sem r reportBcastOk rep
                          (∃ out : PublicScanResult,
                            out = .error (.collectivePrecondition "named catalog report broadcast"))
                          (fun delivered => (∀ s, decode_named_report (delivered s) = ok errFields) ∧
                            decode_named_failure_status STATUS_CONTAINER_SIZE = ok (some .ContainerSize) ∧
                            publicErrorOfFailureKind .ContainerSize = .sizeLimitContainerSize)) ∧
                  -- Stage 3b: `c.size ≤ Usize.max` -> rank 0 runs `named_scan_root` with `COMMIT_MARKER_U64`
                  (c.size ≤ Usize.max →
                  ∃ sizeU : Std.Usize,
                    (∀ s, nativeSizeUsize (localSize s) = some sizeU) ∧ sizeU.val = c.size ∧
                  ∀ {H : Type} (hInst : NamedScanHost H)
                    (model : ScanHostModel hInst c COMMIT_MARKER_U64)
                    (host : H), model.accepted host = [] →
                    ∃ scanRes host',
                      named_scan_root hInst host sizeU limitU COMMIT_MARKER_U64 = ok (scanRes, host') ∧
                      match scanRes with
                      | .Err st =>
                          let errFields : Array Std.U64 5#usize :=
                            Array.make 5#usize [st, 0#u64, 0#u64, 0#u64, 0#u64] (by rfl)
                          ∃ rep, encode_named_report errFields = ok rep ∧
                            ∀ reportBcastOk : Fin k → Bool,
                              stageReportBcast sem r reportBcastOk rep
                                (∃ out : PublicScanResult,
                                  out = .error (.collectivePrecondition "named catalog report broadcast"))
                                (fun delivered => (∀ s, decode_named_report (delivered s) = ok errFields) ∧
                                  ((∃ e, NamedScan.scanRoot c limitU.val = .error e ∧
                                      NamedScan.scanFileBounded c limitU.val chunkU.val (fun s => (sizesU s).val) =
                                        .error e ∧
                                      st.val = NamedScanRootRefinement.scanStatusWord e ∧
                                      ∃ fk, decode_named_failure_status st = ok (some fk) ∧
                                        scanStatusTag e = some (failureTag fk) ∧
                                        publicErrorOfFailureKind fk = publicErrorOfScanStatus e) ∨
                                   (st = STATUS_ALLOCATION ∧
                                     decode_named_failure_status st = ok (some .Allocation) ∧
                                     publicErrorOfFailureKind .Allocation =
                                       .collectivePrecondition "named allocation" ∧
                                     ∃ h1 len, model.bodyAllocOk h1 len = false) ∨
                                   (st = STATUS_DIMENSIONS_ALLOCATION ∧
                                     decode_named_failure_status st = ok (some .DimensionsAllocation) ∧
                                     publicErrorOfFailureKind .DimensionsAllocation =
                                       .collectivePrecondition "named dimensions allocation" ∧
                                     ∃ h2 rank, model.dimsAllocOk h2 rank = false) ∨
                                   (st = STATUS_INDEX_ALLOCATION ∧
                                     decode_named_failure_status st = ok (some .IndexAllocation) ∧
                                     publicErrorOfFailureKind .IndexAllocation =
                                       .collectivePrecondition "named record index allocation" ∧
                                     ∃ h3 nl er, model.indexAllocOk h3 nl er = false)))
                      | .Ok tailU =>
                          let rs := model.accepted host'
                          NamedScan.scanRoot (containerForUsize c) limitU.val = .ok (rs, tailU.val) ∧
                          (NamedScan.scanRoot c limitU.val = .ok (rs, tailU.val) ∨
                            (tailU.val < c.size ∧ ¬ CandidateDimsFitUsize (c.atOffset tailU.val))) ∧
                          RecordsFitUsize rs ∧
                          ∀ {R : Type} (rInst : CatalogRecords R) (recs : R) (nRecsU : Std.Usize),
                            nRecsU.val = rs.length →
                            CatalogRecordsView rInst recs rs →
                            ∃ catLenRes, named_catalog_len rInst recs nRecsU = ok catLenRes ∧
                              match catLenRes with
                              | .Err _ =>
                                  let errFields : Array Std.U64 5#usize :=
                                    Array.make 5#usize [STATUS_CATALOG_BYTES, 0#u64, 0#u64, 0#u64, 0#u64] (by rfl)
                                  ∃ rep, encode_named_report errFields = ok rep ∧
                                    ∀ reportBcastOk : Fin k → Bool,
                                      stageReportBcast sem r reportBcastOk rep
                                        (∃ out : PublicScanResult,
                                          out = .error (.collectivePrecondition "named catalog report broadcast"))
                                        (fun delivered => (∀ s, decode_named_report (delivered s) = ok errFields) ∧
                                          decode_named_failure_status STATUS_CATALOG_BYTES = ok (some .CatalogBytes) ∧
                                          publicErrorOfFailureKind .CatalogBytes = .sizeLimitNamedCatalogBytes ∧
                                          (NamedScan.encodeCatalog rs = .error .catalogBytes →
                                            NamedScan.scanFileBounded (containerForUsize c) limitU.val chunkU.val
                                              (fun s => (sizesU s).val) = .error .catalogBytes ∧
                                            publicErrorOfFailureKind .CatalogBytes =
                                              publicErrorOfScanStatus .catalogBytes))
                              | .Ok catLenU =>
                                  catLenU.val = (rs.flatMap NamedScan.wire).length ∧
                                  NamedScan.encodeCatalog rs = .ok (rs.flatMap NamedScan.wire) ∧
                                  -- Stage 3c: root catalog buffer reservation + `write_named_catalog`
                                  ∀ (reservedW : Option (Σ (W : Type) (wInst : CatalogByteSink W)
                                      (wModel : CatalogByteSinkModel wInst),
                                      { out : W // wModel.bytesOf out = [] })),
                                    match reservedW with
                                    | none =>
                                        let errFields : Array Std.U64 5#usize :=
                                          Array.make 5#usize [STATUS_CATALOG_ENCODING, 0#u64, 0#u64, 0#u64, 0#u64] (by rfl)
                                        ∃ rep, encode_named_report errFields = ok rep ∧
                                          ∀ reportBcastOk : Fin k → Bool,
                                            stageReportBcast sem r reportBcastOk rep
                                              (∃ out : PublicScanResult,
                                                out = .error (.collectivePrecondition "named catalog report broadcast"))
                                              (fun delivered => (∀ s, decode_named_report (delivered s) = ok errFields) ∧
                                                decode_named_failure_status STATUS_CATALOG_ENCODING =
                                                  ok (some .CatalogEncoding) ∧
                                                publicErrorOfFailureKind .CatalogEncoding =
                                                  .collectivePrecondition "named catalog encoding")
                                    | some ⟨W, wInst, wModel, ⟨out, _⟩⟩ =>
                                        ∃ out', write_named_catalog wInst rInst out recs nRecsU = ok out' ∧
                                          wModel.bytesOf out' = rs.flatMap NamedScan.wire ∧
                                          let okFields : Array Std.U64 5#usize :=
                                            Array.make 5#usize [0#u64, UScalar.cast .U64 catLenU,
                                              UScalar.cast .U64 nRecsU, UScalar.cast .U64 tailU,
                                              UScalar.cast .U64 sizeU] (by rfl)
                                          ∃ rep, encode_named_report okFields = ok rep ∧
                                            -- Stage 4: report broadcast (`scan_bcast`)
                                            ∀ reportBcastOk : Fin k → Bool,
                                              stageReportBcast sem r reportBcastOk rep
                                                (∃ out : PublicScanResult,
                                                  out = .error (.collectivePrecondition "named catalog report broadcast"))
                                                (fun delivered => (∀ s, decode_named_report (delivered s) = ok okFields) ∧
                                                  UScalar.cast .Usize okFields.val[1]! = catLenU ∧
                                                  UScalar.cast .Usize okFields.val[2]! = nRecsU ∧
                                                  UScalar.cast .Usize okFields.val[3]! = tailU ∧
                                                  valid_named_catalog_report okFields sizeU limitU = ok true ∧
                                                  -- The agreed report validates as above; only the test fault can override it.
                                                  ∀ (reportFaultOk receiveAllocOk : Fin k → Bool),
                                                    let prepFlag (s : Fin k) : Bool :=
                                                      reportFaultOk s && (decide (s.val = 0) || receiveAllocOk s)
                                                    ∃ wPrep : Fin k → Std.I32,
                                                      (∀ s, phase_word (prepFlag s) = ok (wPrep s)) ∧
                                                      ∀ redPrep : Std.I32,
                                                        [redPrep.val] = sem.allreduceMin (fun s => [(wPrep s).val]) r →
                                                        ∃ prepPassed, phase_passed redPrep = ok prepPassed ∧
                                                          (prepPassed = false →
                                                            ∃ out : PublicScanResult,
                                                              out = .error (.collectivePrecondition "named catalog preparation")) ∧
                                                          (prepPassed = true →
                                                            -- Stage 6: chunked broadcast (`catalog_chunk_count` chunks)
                                                            ∃ nChunks, catalog_chunk_count catLenU chunkU = ok nChunks ∧
                                                              nChunks.val = NamedScan.chunks (rs.flatMap NamedScan.wire).length chunkU.val ∧
                                                              ∀ (chunkBcastOk : Fin nChunks.val → Fin k → Bool),
                                                                stageChunkBcasts sem r chunkU.val
                                                                  (fun _ => ∃ out : PublicScanResult,
                                                                    out = .error (.collectivePrecondition "named catalog broadcast"))
                                                                  -- Stage 7: decode each peer's accumulated receive buffer.
                                                                  (fun receive => ∀ (catSlice : Fin k → Slice Std.U8),
                                                                    (∀ s, toBytes (catSlice s) = receive s) →
                                                                    ∀ {S : Type} (sInst : CatalogDecodeSink S)
                                                                      (dModel : DecodeSinkModel sInst)
                                                                      (dSink : Fin k → S),
                                                                      (∀ s, dModel.records (dSink s) = []) →
                                                                      ∀ (peerAllocOk decodeFaultOk : Fin k → Bool),
                                                                        ∃ (decOk : Fin k → Bool) (dSink' : Fin k → S),
                                                                          (∀ s,
                                                                            if s.val = 0 then
                                                                              decOk s = true ∧ dSink' s = dSink s
                                                                            else if peerAllocOk s then
                                                                              decode_named_catalog sInst (catSlice s) nRecsU tailU sizeU (dSink s) =
                                                                                ok (decOk s, dSink' s) ∧
                                                                              (decOk s = true → dModel.records (dSink' s) = rs) ∧
                                                                              ((∀ sk nm tp wd gl ex off b sk',
                                                                                sInst.push_record sk nm tp wd gl ex off = ok (b, sk') → b = true) →
                                                                                decOk s = true ∧ dModel.records (dSink' s) = rs)
                                                                            else
                                                                              decOk s = false ∧ dSink' s = dSink s) ∧
                                                                          let finalDecFlag (s : Fin k) : Bool :=
                                                                            decide (s.val = 0) || (peerAllocOk s && decOk s && decodeFaultOk s)
                                                                          ∃ wDec : Fin k → Std.I32,
                                                                            (∀ s, phase_word (finalDecFlag s) = ok (wDec s)) ∧
                                                                            ∀ redDec : Std.I32,
                                                                              [redDec.val] = sem.allreduceMin (fun s => [(wDec s).val]) r →
                                                                              ∃ decPassed, phase_passed redDec = ok decPassed ∧
                                                                                (decPassed = false →
                                                                                  ∃ out : PublicScanResult,
                                                                                    out = .error (.collectivePrecondition "named catalog decode") ∧
                                                                                    publicErrorOfScanStatus .decode =
                                                                                      .collectivePrecondition "named catalog decode") ∧
                                                                                (decPassed = true →
                                                                                  (∀ s, (Except.ok (scanReturn
                                                                                    (if s.val = 0 then rs else dModel.records (dSink' s))
                                                                                    okFields (nativeSizeUsize (localSize s))) : PublicScanResult) =
                                                                                    .ok (rs, tailU.val, c.size)) ∧
                                                                                  NamedScan.scanFileBounded (containerForUsize c) limitU.val chunkU.val
                                                                                    (fun s => (sizesU s).val) =
                                                                                    .ok (fun _ => ⟨rs, tailU.val, c.size,
                                                                                      NamedScan.trace (rs.flatMap NamedScan.wire).length chunkU.val⟩) ∧
                                                                                  (NamedScan.scanRoot c limitU.val = .ok (rs, tailU.val) →
                                                                                    NamedScan.scanFileBounded c limitU.val chunkU.val
                                                                                      (fun s => (sizesU s).val) =
                                                                                      .ok (fun _ => ⟨rs, tailU.val, c.size,
                                                                                        NamedScan.trace (rs.flatMap NamedScan.wire).length chunkU.val⟩))))
                                                                  1 nChunks.val (wModel.bytesOf out') (fun _ => []) chunkBcastOk))))) := by
  -- Stage 1
  let sizeQueryOk := fun s => (nativeSize s).isOk
  obtain ⟨wSz, hwSz, hstSz⟩ := phase_final sem sizeQueryOk r
  refine ⟨wSz, hwSz, fun redSz hredSz => ?_⟩
  refine ⟨Agreement.phase sizeQueryOk, hstSz redSz hredSz, fun _ => ⟨_, rfl⟩, ?_⟩
  -- Stage 2
  intro hpass hroot
  have hex (s : Fin k) : ∃ size, nativeSize s = .ok size := by
    have hs := (Agreement.phase_iff sizeQueryOk).mp hpass s
    cases h : nativeSize s with
    | ok size => exact ⟨size, rfl⟩
    | error _ => simp [sizeQueryOk, h, Except.isOk, Except.toBool] at hs
  choose localSize hlocal using hex
  refine ⟨localSize, hlocal, ?_⟩
  let sizesU := fun s => nativeSizeWord (localSize s)
  have hrootVal := hroot (localSize 0) (hlocal 0)
  have hsize0 : (sizesU 0).val = c.size := by
    rw [nativeSizeWord_of_nonneg _ (by omega), hrootVal, Int.toNat_natCast]
  have hsizeLt : c.size < 2 ^ 64 - 1 := by
    have hlt : (localSize 0).val < 2 ^ 63 := by have := (localSize 0).hBounds; scalar_tac
    omega
  intro _ minSz maxSz hminSz hmaxSz
  have hlen1 : ∀ s : Fin k, (one (sizesU s)).length = 1 := fun _ => by
    simp [Slice.length, one_val]
  have hveq := valuesEqual_final sem (fun s => one (sizesU s)) hlen1 r minSz maxSz hminSz hmaxSz
  have hvalEq : (fun s (i : Fin 1) => ((one (sizesU s)).val[i.val]!).val) =
      fun s (_ : Fin 1) => (sizesU s).val := by
    funext s i; fin_cases i; simp [one_val]
  rw [hvalEq] at hveq
  refine ⟨_, hveq, ?_, ?_⟩
  · intro hf
    have hnot : ¬ ∀ s : Fin k, (sizesU s).val = c.size := by
      intro hall
      have heqAll : Agreement.valuesEqual (fun s (_ : Fin 1) => (sizesU s).val) := by
        rw [Agreement.valuesEqual_iff]
        intro a b; funext i; rw [hall a, hall b]
      rw [decide_eq_true heqAll] at hf; cases hf
    refine ⟨?_, rfl⟩
    unfold NamedScan.scanFileBounded
    rw [ite_eq_left hnot]
    rfl
  · intro ht
    have hve : Agreement.valuesEqual (fun s (_ : Fin 1) => (sizesU s).val) := of_decide_eq_true ht
    have hallSz : ∀ s : Fin k, (sizesU s).val = c.size := fun s => by
      have hs0 := congrFun ((Agreement.valuesEqual_iff _).mp hve s 0) 0
      exact hs0.trans hsize0
    refine ⟨?_, ?_⟩
    · -- Stage 3a: 32-bit `c.size > Usize.max`
      intro hoverflow
      refine ⟨fun s => ?_, ?_⟩
      · simpa [Nat.not_le.mpr hoverflow] using
          nativeSizeUsize_of_agreed (localSize s) (hallSz s) hsizeLt
      let errFields : Array Std.U64 5#usize :=
        Array.make 5#usize [STATUS_CONTAINER_SIZE, 0#u64, 0#u64, 0#u64, 0#u64] (by rfl)
      obtain ⟨rep, hrep, hdec⟩ := report_roundtrip_exists errFields
      exact ⟨rep, hrep, fun reportBcastOk =>
        stageReportBcast_holds sem r reportBcastOk rep ⟨_, rfl⟩
          ⟨fun _ => hdec, decode_container_size, rfl⟩⟩
    · -- Stage 3b: invoke `NamedScanRootRefinement.scanRoot_final` with `COMMIT_MARKER_U64`
      intro hfit
      have hc (s : Fin k) : ∃ u, nativeSizeUsize (localSize s) = some u ∧ u.val = c.size := by
        simpa [hfit] using nativeSizeUsize_of_agreed (localSize s) (hallSz s) hsizeLt
      obtain ⟨sizeU, _, hsizeU⟩ := hc 0
      have hsizeAll (s : Fin k) : nativeSizeUsize (localSize s) = some sizeU := by
        obtain ⟨u, hsome, hu⟩ := hc s
        rw [hsome, UScalar.eq_of_val_eq (hu.trans hsizeU.symm)]
      refine ⟨sizeU, hsizeAll, hsizeU, ?_⟩
      intro H hInst model host hempty
      obtain ⟨scanRes, host', hscanK, hscanSpec⟩ :=
        NamedScanRootRefinement.scanRoot_final hInst model host sizeU limitU hsizeU hempty
      refine ⟨scanRes, host', hscanK, ?_⟩
      cases scanRes with
      | Err st =>
        let errFields : Array Std.U64 5#usize :=
          Array.make 5#usize [st, 0#u64, 0#u64, 0#u64, 0#u64] (by rfl)
        obtain ⟨rep, hrep, hdec⟩ := report_roundtrip_exists errFields
        refine ⟨rep, hrep, fun reportBcastOk =>
          stageReportBcast_holds sem r reportBcastOk rep ⟨_, rfl⟩ ⟨fun _ => hdec, ?_⟩⟩
        rcases hscanSpec with ⟨e, he, hstv⟩ | ⟨hstEq, hba⟩ | ⟨hstEq, hda⟩ | ⟨hstEq, hia⟩
        · left
          obtain ⟨fk, hfkDec, hfkTag⟩ := scanStatusWord_decode hstv (scanRoot_error_cases he)
          refine ⟨e, he, ?_, hstv, fk, hfkDec, hfkTag, publicErrorOfFailureKind_eq_scanStatus hfkTag⟩
          unfold NamedScan.scanFileBounded
          rw [ite_eq_right (not_not.mpr hallSz)]
          simp [he, Bind.bind, Except.bind]
        · right; left; subst hstEq; exact ⟨rfl, decode_allocation, rfl, hba⟩
        · right; right; left; subst hstEq; exact ⟨rfl, decode_dimensions_allocation, rfl, hda⟩
        · right; right; right; subst hstEq; exact ⟨rfl, decode_index_allocation, rfl, hia⟩
      | Ok tailU =>
        obtain ⟨hscanU, hscanC⟩ := hscanSpec
        let rs := model.accepted host'
        have hfitU : RecordsFitUsize rs := recordsFitUsize_of_scanRoot_containerForUsize hscanU
        refine ⟨hscanU, hscanC, hfitU, ?_⟩
        intro R rInst recs nRecsU hnRecs hview
        obtain ⟨hchain, hlenLe, htailLo, htailHi⟩ := NamedScan.scanRoot_terminates hscanU
        have hrankU : ∀ rec ∈ rs, rec.fields.global.length + rec.fields.extra.length ≤ Usize.max := by
          have hU := usize_max_ge
          have hchain_rank : ∀ {sz p entries tail}, NamedScan.Chain sz p entries tail →
              ∀ rec ∈ entries, rec.fields.global.length + rec.fields.extra.length ≤ 1024 := by
            intro sz p entries tail hch
            induction hch with
            | nil _ => intro _ hmem; cases hmem
            | cons _ hacc _ ih =>
              intro rec hmem
              rcases List.mem_cons.mp hmem with rfl | hmem'
              · unfold NamedScan.nextOffset NamedScan.acceptRecord NamedScan.checkRecord at hacc
                simp only [guard, Bind.bind, Pure.pure, Option.bind, failure] at hacc
                split_ifs at hacc
                all_goals
                  rename_i _ hlay _
                  unfold NamedScan.recordLayout at hlay
                  exact (of_decide_eq_true hlay).2.1
              · exact ih rec hmem'
          intro rec hmem
          have h1024 := hchain_rank hchain rec hmem
          omega
        obtain ⟨catLenRes, hlenK, hlenSpec⟩ :=
          NamedCatalogCodecRefinement.encodeCatalog_final rInst recs rs nRecsU hnRecs hview hrankU
        refine ⟨catLenRes, hlenK, ?_⟩
        cases catLenRes with
        | Err _ =>
          let errFields : Array Std.U64 5#usize :=
            Array.make 5#usize [STATUS_CATALOG_BYTES, 0#u64, 0#u64, 0#u64, 0#u64] (by rfl)
          obtain ⟨rep, hrep, hdec⟩ := report_roundtrip_exists errFields
          refine ⟨rep, hrep, fun reportBcastOk =>
            stageReportBcast_holds sem r reportBcastOk rep ⟨_, rfl⟩
              ⟨fun _ => hdec, decode_catalog_bytes, rfl, fun hencErr => ⟨?_, rfl⟩⟩⟩
          unfold NamedScan.scanFileBounded
          have hcSz : (containerForUsize c).size = c.size := rfl
          rw [hcSz, ite_eq_right (not_not.mpr hallSz)]
          simp [hscanU, hencErr, Bind.bind, Except.bind]
        | Ok catLenU =>
          obtain ⟨hcatLen, hencOk, hwriteSpec⟩ := hlenSpec
          refine ⟨hcatLen, hencOk, fun reservedW => ?_⟩
          cases reservedW with
          | none =>
            let errFields : Array Std.U64 5#usize :=
              Array.make 5#usize [STATUS_CATALOG_ENCODING, 0#u64, 0#u64, 0#u64, 0#u64] (by rfl)
            obtain ⟨rep, hrep, hdec⟩ := report_roundtrip_exists errFields
            exact ⟨rep, hrep, fun reportBcastOk =>
              stageReportBcast_holds sem r reportBcastOk rep ⟨_, rfl⟩
                ⟨fun _ => hdec, decode_catalog_encoding, rfl⟩⟩
          | some pack =>
            rcases pack with ⟨W, wInst, wModel, ⟨out, hout⟩⟩
            obtain ⟨_, out', hw, _, _, hencW⟩ := hwriteSpec (some ⟨W, wInst, wModel, ⟨out, hout⟩⟩)
            have hbytesEq : wModel.bytesOf out' = rs.flatMap NamedScan.wire :=
              (Except.ok.inj (hencOk.symm.trans hencW)).symm
            let okFields : Array Std.U64 5#usize :=
              Array.make 5#usize [0#u64, UScalar.cast .U64 catLenU,
                UScalar.cast .U64 nRecsU, UScalar.cast .U64 tailU,
                UScalar.cast .U64 sizeU] (by rfl)
            obtain ⟨rep, hrep, hdec⟩ := report_roundtrip_exists okFields
            have hminBytes : rs.length * 48 ≤ (rs.flatMap NamedScan.wire).length := wire_min_len rs
            have hzeroTail : rs.length = 0 → catLenU.val = 0 ∧ tailU.val = 32 := by
              intro hz
              have hnil : rs = [] := List.eq_nil_of_length_eq_zero hz
              have hch' : NamedScan.Chain (containerForUsize c).size 32 [] tailU.val := by
                simpa [rs, hnil] using hchain
              generalize ht : tailU.val = t at hch'
              cases hch'
              exact ⟨by rw [hcatLen, hnil]; rfl, rfl⟩
            have hvrep : valid_named_catalog_report okFields sizeU limitU = ok true := by
              rw [valid_named_catalog_report_spec]
              congr 1; apply decide_eq_true
              have hf1 : (okFields.val[1]!).val = catLenU.val := by simp [okFields, Array.make]
              have hf2 : (okFields.val[2]!).val = rs.length := by
                simp [okFields, Array.make, hnRecs, rs]
              have hf3 : (okFields.val[3]!).val = tailU.val := by simp [okFields, Array.make]
              have hf4 : (okFields.val[4]!).val = c.size := by simp [okFields, Array.make, hsizeU]
              have hcSz : (containerForUsize c).size = c.size := rfl
              rw [hcSz] at htailHi
              rw [hf1, hf2, hf3, hf4, hsizeU]
              refine ⟨usize_val_le_max catLenU, hlenLe, by omega, htailHi, rfl, ?_⟩
              split_ifs with hz
              · exact hzeroTail hz
              · rw [hcatLen]; exact hminBytes
            have hcastLen : UScalar.cast .Usize okFields.val[1]! = catLenU := reportWord_roundtrip catLenU
            have hcastCount : UScalar.cast .Usize okFields.val[2]! = nRecsU := reportWord_roundtrip nRecsU
            have hcastTail : UScalar.cast .Usize okFields.val[3]! = tailU := reportWord_roundtrip tailU
            refine ⟨out', hw, hbytesEq, rep, hrep, fun reportBcastOk =>
              stageReportBcast_holds sem r reportBcastOk rep ⟨_, rfl⟩
                ⟨fun _ => hdec, hcastLen, hcastCount, hcastTail, hvrep, fun reportFaultOk receiveAllocOk => ?_⟩⟩
            let prepFlag (s : Fin k) : Bool :=
              reportFaultOk s && (decide (s.val = 0) || receiveAllocOk s)
            obtain ⟨wPrep, hwPrep, hstPrep⟩ := phase_final sem prepFlag r
            refine ⟨wPrep, hwPrep, fun redPrep hredPrep => ?_⟩
            refine ⟨Agreement.phase prepFlag, hstPrep redPrep hredPrep,
              fun _ => ⟨_, rfl⟩, fun _ => ?_⟩
            obtain ⟨nChunks, hnc, hncVal⟩ := IoDecisionsRefinement.chunks_final catLenU chunkU hchunk
            refine ⟨nChunks, hnc, by rw [hncVal, hcatLen], fun chunkBcastOk => ?_⟩
            apply stageChunkBcasts_holds sem r chunkU.val (fun _ => ⟨_, rfl⟩)
            · rw [hbytesEq, hncVal, hcatLen]
              exact catalog_chunks_cover _ _ hchunk
            intro receive hreceive catSlice hcatSlice S sInst dModel dSink hdEmpty peerAllocOk decodeFaultOk
            have hslice (s : Fin k) : toBytes (catSlice s) = rs.flatMap NamedScan.wire :=
              (hcatSlice s).trans ((hreceive s).trans hbytesEq)
            have hdecAlg : NamedScan.decodeCatalog (rs.flatMap NamedScan.wire) rs.length tailU.val c.size = some rs :=
              NamedScan.decodeCatalog_encodeCatalog_of_scanRoot (c := containerForUsize c) hscanU hencOk
            have hperRank : ∀ s : Fin k, ∃ (dOk : Bool) (ds' : S),
                if s.val = 0 then dOk = true ∧ ds' = dSink s
                else if peerAllocOk s then
                  decode_named_catalog sInst (catSlice s) nRecsU tailU sizeU (dSink s) = ok (dOk, ds') ∧
                  (dOk = true → dModel.records ds' = rs) ∧
                  ((∀ sk nm tp wd gl ex off b sk',
                    sInst.push_record sk nm tp wd gl ex off = ok (b, sk') → b = true) →
                    dOk = true ∧ dModel.records ds' = rs)
                else
                  dOk = false ∧ ds' = dSink s := by
              intro s
              by_cases hroot : s.val = 0
              · simp only [hroot, ↓reduceIte]
                exact ⟨true, dSink s, rfl, rfl⟩
              simp only [hroot, ↓reduceIte]
              by_cases hpa : peerAllocOk s
              · simp only [hpa, ↓reduceIte]
                obtain ⟨wrapperRes, dOk, ds', hdecK, hwrap, hsnd, hcmp⟩ :=
                  NamedCatalogCodecRefinement.decodeCatalog_final (catSlice s) nRecsU tailU sizeU
                    (some ⟨S, sInst, dModel, ⟨dSink s, hdEmpty s⟩⟩)
                have hrecEq (hdT : dOk = true) : dModel.records ds' = rs := by
                  have hsome : wrapperRes = some (dModel.records ds') := by rw [hwrap, hdT]; rfl
                  obtain ⟨hdecRes, _⟩ := hsnd _ hsome
                  rw [hslice s, hnRecs, hsizeU, hdecAlg] at hdecRes
                  exact (Option.some.inj hdecRes).symm
                refine ⟨dOk, ds', hdecK, hrecEq, fun hpush => ?_⟩
                have hdT : dOk = true := by
                  cases dOk with
                  | true => rfl
                  | false =>
                    have hnone : wrapperRes = none := by rw [hwrap]; rfl
                    have hcontra := hcmp hpush hnone
                    rw [hslice s, hnRecs, hsizeU, hdecAlg] at hcontra
                    exact absurd hfitU hcontra
                exact ⟨hdT, hrecEq hdT⟩
              · simp only [hpa, Bool.false_eq_true, ↓reduceIte]
                exact ⟨false, dSink s, rfl, rfl⟩
            choose decOk dSink' hdecSpec using hperRank
            let finalDecFlag (s : Fin k) : Bool :=
              decide (s.val = 0) || (peerAllocOk s && decOk s && decodeFaultOk s)
            obtain ⟨wDec, hwDec, hstDec⟩ := phase_final sem finalDecFlag r
            refine ⟨decOk, dSink', hdecSpec, wDec, hwDec, fun redDec hredDec => ?_⟩
            refine ⟨Agreement.phase finalDecFlag, hstDec redDec hredDec,
              fun _ => ⟨_, rfl, rfl⟩, fun hpass => ?_⟩
            refine ⟨?_, ?_⟩
            · intro s
              congr 1
              unfold scanReturn
              rw [hcastTail, hsizeAll s, Option.getD_some, hsizeU]
              split_ifs with hroot
              · rfl
              · have hs := (Agreement.phase_iff finalDecFlag).mp hpass s
                have hroot' : s ≠ 0 := fun h => hroot (congrArg Fin.val h)
                have hflags : peerAllocOk s = true ∧ decOk s = true ∧ decodeFaultOk s = true := by
                  simpa [finalDecFlag, hroot', Bool.and_eq_true, and_assoc] using hs
                have hd := hdecSpec s
                simp only [hroot, hflags.1, ↓reduceIte] at hd
                rw [hd.2.1 hflags.2.1]
            have hcSz : (containerForUsize c).size = c.size := rfl
            have htailHi' : tailU.val ≤ c.size := by simpa [hcSz] using htailHi
            have hlenLe' : rs.length ≤ limitU.val := hlenLe
            have htailLo' : 32 + 105 * rs.length ≤ tailU.val := htailLo
            have hnoGuard : ¬ (chunkU.val = 0 ∨ tailU.val < 32 ∨ c.size < tailU.val ∨
                limitU.val < rs.length ∨ (rs.flatMap NamedScan.wire).length < rs.length * 48) := by
              omega
            have hencOk' : NamedScan.encodeCatalog (model.accepted host') =
                .ok ((model.accepted host').flatMap NamedScan.wire) := hencOk
            have hnoGuard' : ¬ (chunkU.val = 0 ∨ tailU.val < 32 ∨ c.size < tailU.val ∨
                limitU.val < (model.accepted host').length ∨
                ((model.accepted host').flatMap NamedScan.wire).length <
                  (model.accepted host').length * 48) := hnoGuard
            have hdecAlg' : NamedScan.decodeCatalog ((model.accepted host').flatMap NamedScan.wire)
                (model.accepted host').length tailU.val c.size = some (model.accepted host') := hdecAlg
            refine ⟨?_, fun hscanCEq => ?_⟩
            · unfold NamedScan.scanFileBounded
              rw [hcSz, ite_eq_right (not_not.mpr hallSz)]
              simp only [hscanU, hencOk', hnoGuard', hdecAlg', ↓reduceIte, Bind.bind, Except.bind,
                pure, Except.pure]
              congr 1; funext s; simp
            · unfold NamedScan.scanFileBounded
              rw [ite_eq_right (not_not.mpr hallSz)]
              simp only [hscanCEq, hencOk', hnoGuard', hdecAlg', ↓reduceIte, Bind.bind, Except.bind,
                pure, Except.pure]
              congr 1; funext s; simp

end PencilSpec.Impl.Io.NamedScanProtocolRefinement
