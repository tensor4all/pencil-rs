import PencilSpec.Algorithm.Io.IoChunkedRaw
import PencilSpec.Algorithm.Io.IoSession.NamedScan

/-! What each reader checks between the first byte of a dataset header and its payload, in the order
of the Rust code: `mpi_io.rs`, `chunked.rs`, `serial_hdf5.rs`, `hdf5_io.rs` and `named_mpi.rs`. The
place of the commit marker differs between the formats. -/
namespace PencilSpec.Algorithm.Io.HeaderDecisions

open PencilSpec.Spec.Io.IoPersistence PencilSpec.Algorithm.Io.IoFormat
open PencilSpec.Algorithm.Io.IoChunkedRaw (markerOf)
open PencilSpec.Algorithm.Io.IoSession.NamedScan (wordMax)

variable {n : ℕ}

/-- The public `CatalogError::Malformed` reasons of `read_mpi_catalog`, with the exact public
strings of `CatalogMalformed.text`. -/
inductive CatalogMalformed where
  | size | header | headerBounds | type | tail | grid | shape | shapeGridPermutation
  deriving DecidableEq

def CatalogMalformed.text : CatalogMalformed → String
  | .size => "size"
  | .header => "header"
  | .headerBounds => "header bounds"
  | .type => "type"
  | .tail => "tail"
  | .grid => "grid"
  | .shape => "shape"
  | .shapeGridPermutation => "shape/grid/permutation"

/-- The errors of a header check. A retired scalar keeps its original code; a catalog malformed
header keeps its exact public reason. -/
inductive HeaderError where
  | unsupportedScalar (code : ℕ)
  | failed (failure : Failure)
  | malformed (reason : CatalogMalformed)
  deriving DecidableEq

abbrev Check := Except HeaderError Unit

/-- A failed check as an outcome of `PublicHeaderDecision`. The other failures are not outcomes. -/
def scalarOutcome : Check → Option ScalarOutcome
  | .ok _ => some .decode
  | .error (.unsupportedScalar _) => some .unsupportedScalar
  | .error (.failed .invalidFile) => some .invalidFile
  | .error (.failed .incompleteFile) => some .incompleteFile
  | .error (.failed .metadataMismatch) => some .metadataMismatch
  | .error _ => none

/-- A check as an outcome of `CommitContract`. An unsupported scalar is not an outcome; a
catalog malformed reason is the catalog's malformed header. -/
def failureOutcome : Check → Option (Option Failure)
  | .ok _ => some none
  | .error (.failed e) => some (some e)
  | .error (.unsupportedScalar _) => none
  | .error (.malformed _) => some (some .malformedHeader)

/-- `if !ok { return Err(e) }` -/
def require (ok : Bool) (e : HeaderError) : Check := if ok then .ok () else .error e

@[simp] lemma require_true (e : HeaderError) : require true e = .ok () := rfl
@[simp] lemma require_false (e : HeaderError) : require false e = .error e := rfl

/-! ## The marker and the scalar type -/

/-- `schema_kernel::commit_state`: `COMMIT_MARKER` and `INCOMPLETE_MARKER`. -/
def commitState (word : ℕ) : Marker :=
  if word = 0x434f4d4d49545445 then .committed
  else if word = 0x494e434f4d504c45 then .incomplete else .invalid

/-- `accept_commit`, and the same branch of `v1_check_identity`. -/
def acceptCommit (word : ℕ) : Check :=
  match commitState word with
  | .committed => .ok ()
  | .incomplete => .error (.failed .incompleteFile)
  | .invalid => .error (.failed .invalidFile)

/-- The non-strict `mpi_protocol_kernel::scalar_status` decision of `chunked::parse` and
`mpi_io::Header::parse_prefix`, on the widths of `format::scalar_table_widths`: the supported
code at its canonical width is accepted, a retired code is `unsupportedScalar` whatever its width,
and any other code or width is an invalid file. -/
def checkType (code width : ℕ) : Check :=
  if supported.lookup code = some width then .ok ()
  else if (retired.lookup code).isSome then .error (.unsupportedScalar code)
  else .error (.failed .invalidFile)

lemma checkType_eq (fmt : Format) (flat : fmt ≠ .namedMpi) (code width : ℕ) :
    checkType code width = match PublicScalarCodes fmt code width with
      | .supported => .ok ()
      | .retired => .error (.unsupportedScalar code)
      | .unknown => .error (.failed .invalidFile) := by
  rw [← scalarStatus_refines_spec]
  unfold checkType scalarStatusImpl
  by_cases h : supported.lookup code = some width
  · rw [ite_eq_left h, ite_eq_left h]
  · rw [ite_eq_right h, ite_eq_right h]
    cases retired.lookup code <;> simp [flat]

/-- Every HDF5 reader calls a type retired by its code alone. -/
lemma retired_iff (code width : ℕ) : (retired.lookup code).isSome =
    (PublicScalarCodes .serialHdf5 code width == .retired) := by
  match code with
  | 0 | 1 | 2 | 3 | 4 | 6 | 8 => rfl
  | 5 | 7 | 9 | 10 | 11 | 12 =>
    simp only [PublicScalarCodes]
    split <;> rfl
  | _ + 13 => rfl

/-! ## MPI v1 -/

/-- The words of an MPI v1 file. `global`, `extra`, `grid` and `perm` are the arrays after the
prefix. The reader cuts them by the declared ranks, so in a stored file they have these lengths.
The structure does not enforce that. -/
structure V1File where
  size : ℕ
  /-- The target's `usize::MAX`. `read_mpi_catalog` converts the native size to `usize`, and
  `v1_declared_header_len` the declared header length; a 32-bit target has `2 ^ 32 - 1`. -/
  usizeMax : ℕ := 2 ^ 64 - 1
  magicOk : Bool
  version : ℕ
  commit : ℕ
  rank : ℕ
  extraRank : ℕ
  gridRank : ℕ
  code : ℕ
  width : ℕ
  headerLen : ℕ
  payloadOffset : ℕ
  payloadBytes : ℕ
  reservedOk : Bool
  global : List ℕ
  extra : List ℕ
  grid : List ℕ
  perm : List ℕ

/-- The dataset that the caller asks for. -/
structure Requested where
  global : List ℕ
  extra : List ℕ
  code : ℕ
  width : ℕ

namespace V1File

/-- The rank bounds of `parse_prefix` for a read. -/
def ranksOk (f : V1File) : Bool :=
  decide (f.rank + f.extraRank ≤ 1024 ∧ f.gridRank ≤ f.rank)

def lengthOk (f : V1File) : Bool :=
  decide (f.headerLen = 96 + 8 * (f.rank + f.extraRank + f.gridRank + f.rank) ∧
    f.headerLen ≤ 1024 * 1024)

/-- `validate_arrays`: the shape, the writer grid, the permutation, then the payload size. -/
def arraysOk (f : V1File) : Bool :=
  !f.global.isEmpty && (elementCountImpl wordMax f.global).isSome &&
    (!f.grid.isEmpty && decide (f.grid.length ≤ f.global.length) && f.grid.all (0 < ·) &&
      decide (f.grid.prod ≤ wordMax)) &&
    isPermutationImpl f.global.length f.perm &&
    (elementCountImpl wordMax (f.global ++ f.extra)).any fun count =>
      decide (count * f.width ≤ wordMax ∧ count * f.width = f.payloadBytes)

/-- `matches_view` after `validate_arrays`, which has fixed the payload size already. -/
def matchesView (f : V1File) (view : Requested) : Bool :=
  decide (f.global.length = view.global.length ∧ f.code = view.code ∧ f.width = view.width) &&
    decide (f.extra = view.extra) && decide (f.global = view.global)

/-- `Header::parse_prefix`: identity and marker, ranks, header length, payload offset, type. -/
def parsePrefix (f : V1File) : Check := do
  require f.magicOk (.failed .invalidFile)
  require (f.version == 4) (.failed .invalidFile)
  acceptCommit f.commit
  require f.ranksOk (.failed .invalidFile)
  require f.lengthOk (.failed .invalidFile)
  require (f.payloadOffset == f.headerLen) (.failed .invalidFile)
  checkType f.code f.width

/-- `read_mpi_inner` from the file size to the payload. `decode_inner` parses the prefix again. -/
def read (f : V1File) (view : Requested) : Check := do
  require (decide (96 ≤ f.size)) (.failed .invalidFile)
  f.parsePrefix
  require (decide (f.headerLen ≤ f.size)) (.failed .invalidFile)
  f.parsePrefix
  require f.reservedOk (.failed .invalidFile)
  require f.arraysOk (.failed .invalidFile)
  require (f.matchesView view) (.failed .metadataMismatch)
  require (decide (f.payloadOffset + f.payloadBytes = f.size)) (.failed .invalidFile)

/-- What is wrong with a file besides its marker and its type. -/
def defect (f : V1File) : Option FileDefect :=
  if f.size < 96 then some .shortPrefix
  else if !(f.magicOk && f.version == 4 && f.ranksOk && f.lengthOk &&
      f.payloadOffset == f.headerLen) then some .malformed
  else if f.size < f.headerLen then some .truncatedHeader
  else if !(f.reservedOk && f.arraysOk) then some .malformed
  else if f.size < f.payloadOffset + f.payloadBytes then some .truncatedPayload
  else if f.payloadOffset + f.payloadBytes < f.size then some .trailingBytes
  else none

/-- The marker and the type decide a file without another defect. -/
lemma read_sound (f : V1File) (view : Requested) (sound : f.defect = none)
    (asked : PublicScalarCodes .mpiV1 f.code f.width = .supported → f.matchesView view = true) :
    f.read view = (acceptCommit f.commit).bind fun _ => checkType f.code f.width := by
  unfold defect at sound
  split_ifs at sound with h1 h2 h3 h4 h5 h6
  simp only [Bool.not_eq_true', Bool.not_eq_false, Bool.and_eq_true] at h2 h4
  obtain ⟨⟨⟨⟨magic, version⟩, ranks⟩, length⟩, offset⟩ := h2
  unfold read parsePrefix
  simp only [magic, version, ranks, length, offset, h4.1, h4.2, require_true,
    decide_eq_true (not_lt.mp h1), decide_eq_true (not_lt.mp h3),
    decide_eq_true (le_antisymm (not_lt.mp h5) (not_lt.mp h6))]
  cases acceptCommit f.commit with
  | error _ => rfl
  | ok _ =>
    rw [checkType_eq .mpiV1 (by decide)]
    cases h : PublicScalarCodes .mpiV1 f.code f.width with
    | supported => rw [asked h]; rfl
    | retired => rfl
    | unknown => rfl

/-- **`PublicHeaderDecision`** for MPI v1: the marker comes before the type. -/
theorem read_headerDecision (f : V1File) (view : Requested) (sound : f.defect = none)
    (asked : PublicScalarCodes .mpiV1 f.code f.width = .supported → f.matchesView view = true) :
    ∃ o, scalarOutcome (f.read view) = some o ∧
      PublicHeaderDecision .mpiV1 f.code f.width (commitState f.commit) o := by
  rw [f.read_sound view sound asked, checkType_eq .mpiV1 (by decide)]
  unfold acceptCommit PublicHeaderDecision PublicScalarDecoder ScalarDecoderContract
  cases commitState f.commit <;> cases h : PublicScalarCodes .mpiV1 f.code f.width <;>
    simp [Except.bind, scalarOutcome]

/-- **`MpiFileContract`** and `FileDefect` for a file with the v1 magic and version (or too short to
have them), a supported type, and the shape that the caller asks for. -/
theorem read_fileContract (f : V1File) (view : Requested)
    (identified : 96 ≤ f.size → f.magicOk = true ∧ f.version = 4)
    (type : PublicScalarCodes .mpiV1 f.code f.width = .supported)
    (asked : f.matchesView view = true) :
    ∃ outcome, failureOutcome (f.read view) = some outcome ∧
      MpiFileContract f.defect (commitState f.commit) outcome := by
  have ok : checkType f.code f.width = .ok () := by rw [checkType_eq .mpiV1 (by decide), type]
  by_cases short : f.size < 96
  · refine ⟨some .invalidFile, ?_, ?_⟩
    · unfold read; rw [decide_eq_false (not_le.mpr short)]; rfl
    · unfold defect; rw [ite_eq_left short]; rfl
  obtain ⟨magic, version⟩ := identified (not_lt.mp short)
  have prefixed : f.parsePrefix = (acceptCommit f.commit).bind fun _ =>
      require (f.ranksOk && f.lengthOk && f.payloadOffset == f.headerLen)
        (.failed .invalidFile) := by
    unfold parsePrefix
    rw [magic, version, ok]
    cases acceptCommit f.commit with
    | error _ => rfl
    | ok _ => cases f.ranksOk <;> cases f.lengthOk <;> cases f.payloadOffset == f.headerLen <;> rfl
  have start : require (decide (96 ≤ f.size)) (.failed .invalidFile) = .ok () := by
    rw [decide_eq_true (not_lt.mp short)]; rfl
  unfold read
  rw [start, prefixed]
  unfold acceptCommit
  cases marker : commitState f.commit with
  | incomplete =>
    refine ⟨some .incompleteFile, rfl, ?_⟩
    unfold defect; rw [ite_eq_right short]
    split_ifs <;> rfl
  | invalid =>
    refine ⟨some .invalidFile, rfl, ?_⟩
    unfold defect; rw [ite_eq_right short]
    split_ifs <;> rfl
  | committed =>
    unfold defect
    rw [ite_eq_right short, magic, version, asked]
    cases f.ranksOk <;> cases f.lengthOk <;> cases f.payloadOffset == f.headerLen <;>
      try exact ⟨some .invalidFile, rfl, rfl⟩
    by_cases head : f.size < f.headerLen
    · rw [decide_eq_false (not_le.mpr head)]
      exact ⟨some .invalidFile, rfl, by simp [head, MpiFileContract]⟩
    rw [decide_eq_true (not_lt.mp head)]
    cases f.reservedOk <;> cases f.arraysOk <;>
      try exact ⟨some .invalidFile, rfl, by simp [head, MpiFileContract]⟩
    by_cases tail : f.payloadOffset + f.payloadBytes = f.size
    · rw [decide_eq_true tail]
      exact ⟨none, rfl, by simp [head, tail, MpiFileContract, CommitContract]⟩
    · rw [decide_eq_false tail]
      refine ⟨some .invalidFile, rfl, ?_⟩
      rcases Nat.lt_or_gt_of_ne tail with h | h
      · simp [head, h, not_lt.mpr h.le, MpiFileContract]
      · simp [head, h, MpiFileContract]

/-- `read_mpi_catalog`: the file-size conversion, then `v1_header_len` (identity, then the
declared-length conversion to `usize`, then the declared-length bounds), then `decode_v1_catalog`. In the catalog mode the scalar type comes before
the payload offset, the payload end before the arrays, and the catalog array validation reports
writer-grid overflow, then shape overflow, then the combined defect. Every defect is its public
`CatalogError::Malformed` reason, a retired scalar keeps its code, and the bounds and size errors are
not collapsed into `Malformed("header")`. The composed wrapper (agreements, native reads and
allocations) stays pending for 11g. -/
def catalog (f : V1File) : Check := do
  require (decide (f.size ≤ f.usizeMax)) (.malformed .size)
  require (decide (96 ≤ f.size)) (.malformed .header)
  identity
  require (decide (f.headerLen ≤ f.usizeMax)) (.malformed .header)
  require (decide (96 ≤ f.headerLen ∧ f.headerLen ≤ 1024 * 1024 ∧ f.headerLen ≤ f.size))
    (.malformed .headerBounds)
  require (decide (f.rank + f.extraRank ≤ 1024 ∧ f.gridRank ≤ 1024 ∧ f.rank ≠ 0 ∧ f.gridRank ≠ 0))
    (.malformed .headerBounds)
  require (decide (f.headerLen = 96 + 8 * (f.rank + f.extraRank + f.gridRank + f.rank)))
    (.malformed .headerBounds)
  match checkType f.code f.width with
    | .ok () => pure ()
    | .error (.unsupportedScalar code) => throw (.unsupportedScalar code)
    | .error _ => throw (.malformed .type)
  require (f.payloadOffset == f.headerLen) (.malformed .tail)
  require f.reservedOk (.malformed .tail)
  require (decide (f.payloadOffset + f.payloadBytes = f.size)) (.malformed .tail)
  let gridOverflow := (checkedPrefixProduct wordMax 1 f.grid).isNone
  let gridInvalid := f.grid.isEmpty ∨ f.grid.length > f.global.length ∨ 0 ∈ f.grid
  let globalProduct := elementCountImpl wordMax f.global
  let payloadProduct := elementCountImpl wordMax (f.global ++ f.extra)
  let payloadElements := payloadProduct.isNone
  let globalOverflow := !f.global.isEmpty ∧ 0 ∉ f.global ∧ globalProduct.isNone
  let payloadMatches := payloadProduct.any fun count =>
    decide (count * f.width ≤ wordMax ∧ count * f.width = f.payloadBytes)
  if gridOverflow then throw (.malformed .grid)
  else if payloadElements ∨ globalOverflow then throw (.malformed .shape)
  else if (f.global.isEmpty ∨ globalProduct.isNone ∨
      !isPermutationImpl f.global.length f.perm ∨ gridInvalid ∨ !payloadMatches) then
    throw (.malformed .shapeGridPermutation)
  else pure ()
where
  identity : Check := do
    require f.magicOk (.malformed .header)
    require (f.version == 4) (.malformed .header)
    require (commitState f.commit == .committed) (.malformed .header)


/-- A file whose catalog checks all pass, including the array validation, returns `ok ()`. -/
private theorem catalog_ok_of_arrays (f : V1File) (hsize : f.size ≤ f.usizeMax)
    (hmagic : f.magicOk = true) (hversion : f.version = 4)
    (hcommit : commitState f.commit = .committed) (hsize96 : 96 ≤ f.size)
    (hdecl : 96 ≤ f.headerLen ∧ f.headerLen ≤ 1024 * 1024 ∧ f.headerLen ≤ f.size)
    (hranks : f.rank + f.extraRank ≤ 1024 ∧ f.gridRank ≤ 1024 ∧ f.rank ≠ 0 ∧ f.gridRank ≠ 0)
    (hlen : f.headerLen = 96 + 8 * (f.rank + f.extraRank + f.gridRank + f.rank))
    (htype : checkType f.code f.width = .ok ())
    (hoff : f.payloadOffset = f.headerLen) (hres : f.reservedOk = true)
    (htail : f.payloadOffset + f.payloadBytes = f.size)
    (harrays : f.arraysOk = true) :
    f.catalog = .ok () := by
  have hNonempty : f.global.isEmpty = false := by
    by_contra h; simp [V1File.arraysOk, h] at harrays
  have hGlobalSome : (elementCountImpl wordMax f.global).isSome = true := by
    by_contra h; simp [V1File.arraysOk, h] at harrays
  have hGridNonempty : f.grid.isEmpty = false := by
    by_contra h; simp [V1File.arraysOk, h] at harrays
  have hGridLen : f.grid.length ≤ f.global.length := by
    by_contra h; simp [V1File.arraysOk, h] at harrays
  have hGridPos : ∀ x ∈ f.grid, 0 < x := by
    have hall : f.grid.all (fun x => decide (0 < x)) = true := by
      by_contra h; simp [V1File.arraysOk, h] at harrays
    simpa [List.all_eq_true] using hall
  have hGridProd : f.grid.prod ≤ wordMax := by
    by_contra h; simp [V1File.arraysOk, h] at harrays
  have hPerm : isPermutationImpl f.global.length f.perm = true := by
    by_contra h; simp [V1File.arraysOk, h] at harrays
  have hPayloadAny : (elementCountImpl wordMax (f.global ++ f.extra)).any (fun count =>
      decide (count * f.width ≤ wordMax) && decide (count * f.width = f.payloadBytes)) = true := by
    by_contra h; simp [V1File.arraysOk, h] at harrays
  cases hp : elementCountImpl wordMax (f.global ++ f.extra) with
  | none => simp [hp] at hPayloadAny
  | some count =>
  have hCountOk : count * f.width ≤ wordMax ∧ count * f.width = f.payloadBytes := by
    simpa [hp] using hPayloadAny
  cases hg : elementCountImpl wordMax f.global with
  | none => simp [hg] at hGlobalSome
  | some g =>
  have hnz : 0 ∉ f.grid := by
    intro mem; have := hGridPos 0 mem; omega
  have hGridCP : checkedPrefixProduct wordMax 1 f.grid = some f.grid.prod := by
    have hcp := checkedPrefix_eq (cap := wordMax) (acc := 1)
      (show 1 ≤ wordMax by unfold wordMax; omega) hnz
    rw [one_mul, ite_eq_left hGridProd] at hcp
    exact hcp
  have hTail' : f.headerLen + f.payloadBytes = f.size := by omega
  have hPayloadFalse : (!(decide (count * f.width ≤ wordMax ∧
      count * f.width = f.payloadBytes))) = false := by
    have hd : decide (count * f.width ≤ wordMax ∧ count * f.width = f.payloadBytes) = true :=
      decide_eq_true hCountOk
    rw [hd]; rfl
  have hGridNotGt : ¬ f.grid.length > f.global.length := not_lt.mpr hGridLen
  unfold catalog catalog.identity
  simp only [decide_eq_true hsize, decide_eq_true (hdecl.2.2.trans hsize), hmagic, hversion, hcommit, decide_eq_true hsize96,
    decide_eq_true hdecl, decide_eq_true hranks, decide_eq_true hlen, htype,
    require_true, hoff, beq_self_eq_true, hres, decide_eq_true hTail',
    hGridCP, hp, hg, Option.isNone_some, Bool.false_eq_true, ↓reduceIte,
    Bool.not_false, Bool.not_true, hNonempty, hGridNonempty, hPerm, hGridNotGt,
    hnz, hPayloadFalse, Option.any_some, or_false, and_false, pure]
  rfl

/-- **`CommitContract`** for the MPI v1 reader and its catalog: a file that is right except for its
marker. The catalog also needs a nonzero rank and grid rank and a size that converts to `usize`. -/
theorem commitContract (f : V1File) (view : Requested) (sound : f.defect = none)
    (type : PublicScalarCodes .mpiV1 f.code f.width = .supported)
    (asked : f.matchesView view = true) (ranks : f.rank ≠ 0 ∧ f.gridRank ≠ 0) :
    (∃ o, failureOutcome (f.read view) = some o ∧ CommitContract .mpiV1 (commitState f.commit) o) ∧
    (f.size ≤ f.usizeMax → ∃ o, failureOutcome f.catalog = some o ∧
      CommitContract .mpiV1Catalog (commitState f.commit) o) := by
  have ok : checkType f.code f.width = .ok () := by rw [checkType_eq .mpiV1 (by decide), type]
  constructor
  · rw [f.read_sound view sound fun _ => asked, ok]
    unfold acceptCommit
    cases commitState f.commit <;> exact ⟨_, rfl, rfl⟩
  intro sizeFits
  unfold defect at sound
  split_ifs at sound with h1 h2 h3 h4 h5 h6
  simp only [Bool.not_eq_true', Bool.not_eq_false, Bool.and_eq_true] at h2 h4
  obtain ⟨⟨⟨⟨magic, version⟩, rank⟩, length⟩, offset⟩ := h2
  have r := of_decide_eq_true rank
  have l := of_decide_eq_true length
  have declared : 96 ≤ f.headerLen ∧ f.headerLen ≤ 1024 * 1024 ∧ f.headerLen ≤ f.size :=
    ⟨l.1 ▸ Nat.le_add_right _ _, l.2, not_lt.mp h3⟩
  have bounds : f.rank + f.extraRank ≤ 1024 ∧ f.gridRank ≤ 1024 ∧ f.rank ≠ 0 ∧ f.gridRank ≠ 0 :=
    ⟨r.1, r.2.trans ((Nat.le_add_right _ _).trans r.1), ranks⟩
  have hoff : f.payloadOffset = f.headerLen := by
    exact beq_iff_eq.mp (by simpa using offset)
  have hver : f.version = 4 := beq_iff_eq.mp version
  have htail : f.payloadOffset + f.payloadBytes = f.size := le_antisymm (not_lt.mp h5) (not_lt.mp h6)
  cases hmark : commitState f.commit with
  | committed =>
    have hcat := catalog_ok_of_arrays f sizeFits magic hver hmark (not_lt.mp h1) declared bounds
      l.1 ok hoff h4.1 htail h4.2
    rw [hcat]
    exact ⟨none, rfl, rfl⟩
  | incomplete =>
    have hreq : (Marker.incomplete == Marker.committed) = false := by decide
    have hcat : f.catalog = .error (.malformed .header) := by
      unfold catalog catalog.identity
      simp only [decide_eq_true sizeFits, magic, version, decide_eq_true (not_lt.mp h1), require_true,
        hmark, hreq]
      rfl
    rw [hcat]
    exact ⟨some .malformedHeader, rfl, rfl⟩
  | invalid =>
    have hreq : (Marker.invalid == Marker.committed) = false := by decide
    have hcat : f.catalog = .error (.malformed .header) := by
      unfold catalog catalog.identity
      simp only [decide_eq_true sizeFits, magic, version, decide_eq_true (not_lt.mp h1), require_true,
        hmark, hreq]
      rfl
    rw [hcat]
    exact ⟨some .malformedHeader, rfl, rfl⟩

end V1File

/-! ## Chunked -/

/-- A chunked header. `lengthsOk` and `ranksOk` are the checks of the length and rank words.
Rust compares all bytes with the header that it rebuilds. Here `marker` is the commit word, and
`tableOk` is that comparison for the other bytes. -/
structure ChunkedHeader where
  magicOk : Bool
  version : ℕ
  lengthsOk : Bool
  code : ℕ
  width : ℕ
  ranksOk : Bool
  marker : ℕ
  tableOk : Bool

/-- `chunked_validate_prefix` and `parse`: the type first, then the whole table, whose commit word
is 1. -/
def ChunkedHeader.read (f : ChunkedHeader) : Check := do
  require (f.magicOk && f.version == 4) (.failed .invalidFile)
  require f.lengthsOk (.failed .invalidFile)
  checkType f.code f.width
  require f.ranksOk (.failed .invalidFile)
  require (f.tableOk && f.marker == 1) (.failed .invalidFile)

lemma markerOf_committed (word : ℕ) : markerOf word = .committed ↔ word = 1 := by
  unfold markerOf; split_ifs <;> simp_all

/-- **`PublicHeaderDecision`** for the chunked format: the type comes before the marker, and an
incomplete file is an invalid one. -/
theorem ChunkedHeader.read_headerDecision (f : ChunkedHeader)
    (sound : (f.magicOk && f.version == 4 && f.lengthsOk && f.ranksOk && f.tableOk) = true) :
    ∃ o, scalarOutcome f.read = some o ∧
      PublicHeaderDecision .chunked f.code f.width (markerOf f.marker) o := by
  simp only [Bool.and_eq_true] at sound
  obtain ⟨⟨⟨⟨magic, version⟩, lengths⟩, ranks⟩, table⟩ := sound
  unfold ChunkedHeader.read
  rw [magic, version, lengths, ranks, table, checkType_eq .chunked (by decide)]
  unfold PublicHeaderDecision PublicScalarDecoder ScalarDecoderContract
  have one := markerOf_committed f.marker
  by_cases marker : f.marker = 1
  · rw [one.mpr marker, marker]
    cases PublicScalarCodes .chunked f.code f.width <;>
      exact ⟨_, rfl, rfl⟩
  · have other : (f.marker == 1) = false := beq_eq_false_iff_ne.mpr marker
    rw [other]
    cases m : markerOf f.marker with
    | committed => exact absurd (one.mp m) marker
    | incomplete =>
      cases PublicScalarCodes .chunked f.code f.width <;> exact ⟨_, rfl, by simp⟩
    | invalid =>
      cases PublicScalarCodes .chunked f.code f.width <;> exact ⟨_, rfl, by simp⟩

/-! ## HDF5 -/

/-- The scalar attributes of a dataset. `shapesOk` covers the shape attributes: that they can be
read, their type and lengths, the presence of the extra shape, and `metadata_acceptance`. -/
structure Attributes where
  version : ℕ
  commit : ℕ
  rank : ℕ
  code : ℕ
  width : ℕ
  extraRank : ℕ
  shapesOk : Bool

namespace Attributes

def matchesView (a : Attributes) (view : Requested) : Bool :=
  a.version == 4 && a.rank == view.global.length && a.code == view.code && a.width == view.width &&
    a.extraRank == view.extra.length

/-- `serial_hdf5::validate_metadata`: a retired type, the other scalar attributes, the marker, then
the shapes. -/
def readSerial (a : Attributes) (view : Requested) : Check := do
  require (!(a.version == 4 && (retired.lookup a.code).isSome)) (.unsupportedScalar a.code)
  require (a.matchesView view) (.failed .metadataMismatch)
  acceptCommit a.commit
  require a.shapesOk (.failed .metadataMismatch)

section Parallel
variable [NeZero n]

/-- `hdf5_io::read_schema_metadata` on rank `r` of `n`. `agree_bytes` has made the attributes equal
on all ranks. `metadata_gate` combines the local results. -/
def readParallel (a : Attributes) (view : Requested) (r : Fin n) : Check := do
  require (!(a.version == 4 && (retired.lookup a.code).isSome)) (.unsupportedScalar a.code)
  let scalars := a.matchesView view && decide (a.extraRank ≤ 1024)
  let commit : Option Failure := match acceptCommit a.commit with
    | .error (.failed e) => some e
    | _ => none
  match metadataGateImpl .metadataMismatch (fun _ : Fin n => scalars && commit.isNone)
      (fun _ => if scalars then commit else none) r with
    | some e => .error (.failed e)
    | none => .ok ()
  match metadataGateImpl .metadataMismatch (fun _ : Fin n => a.shapesOk) (fun _ => none) r with
    | some e => .error (.failed e)
    | none => .ok ()

/-- The parallel reader decides like the serial one on every rank. -/
theorem readParallel_eq (a : Attributes) (view : Requested) (bound : view.extra.length ≤ 1024)
    (r : Fin n) : a.readParallel view r = a.readSerial view := by
  have gate (ok : Bool) (err : Option Failure) : metadataGateImpl .metadataMismatch
      (fun _ : Fin n => ok) (fun _ => err) r =
      if ok then none else some (err.getD .metadataMismatch) := by
    have spec := metadataGateImpl_refines_spec Failure.metadataMismatch (fun _ : Fin n => ok)
      fun _ => err
    cases ok with
    | true => exact spec.1 (fun _ => rfl) r
    | false => exact spec.2.2 (fun _ => rfl) r
  have rank : (a.matchesView view && decide (a.extraRank ≤ 1024)) = a.matchesView view := by
    cases h : a.matchesView view with
    | false => rfl
    | true =>
      simp only [matchesView, Bool.and_eq_true, beq_iff_eq] at h
      rw [h.2, decide_eq_true bound]; rfl
  unfold readParallel readSerial
  dsimp only
  rw [rank, gate, gate]
  cases require _ (HeaderError.unsupportedScalar a.code) with
  | error _ => rfl
  | ok _ =>
    unfold acceptCommit
    cases a.matchesView view <;> cases commitState a.commit <;> cases a.shapesOk <;> rfl

end Parallel

/-- **`PublicHeaderDecision`** for serial HDF5: the type comes before the marker. -/
theorem readSerial_headerDecision (a : Attributes) (view : Requested) (version : a.version = 4)
    (shapes : a.shapesOk = true) (known : PublicScalarCodes .serialHdf5 view.code view.width =
      .supported)
    (asked : PublicScalarCodes .serialHdf5 a.code a.width = .supported →
      a.matchesView view = true) :
    ∃ o, scalarOutcome (a.readSerial view) = some o ∧
      PublicHeaderDecision .serialHdf5 a.code a.width (commitState a.commit) o := by
  unfold readSerial PublicHeaderDecision PublicScalarDecoder ScalarDecoderContract acceptCommit
  rw [version, shapes, retired_iff a.code a.width]
  cases h : PublicScalarCodes .serialHdf5 a.code a.width with
  | supported =>
    rw [asked h]
    cases commitState a.commit <;> exact ⟨_, rfl, by simp⟩
  | retired => cases commitState a.commit <;> exact ⟨_, rfl, by simp⟩
  | unknown =>
    have other : a.matchesView view = false := by
      by_contra yes
      simp only [Bool.not_eq_false, matchesView, Bool.and_eq_true, beq_iff_eq] at yes
      rw [yes.1.1.2, yes.1.2, known] at h; cases h
    rw [other]
    cases commitState a.commit <;> exact ⟨_, rfl, by simp⟩

/-- **`PublicHeaderDecision`** for parallel HDF5, on every rank. -/
theorem readParallel_headerDecision [NeZero n] (a : Attributes) (view : Requested)
    (bound : view.extra.length ≤ 1024) (version : a.version = 4) (shapes : a.shapesOk = true)
    (known : PublicScalarCodes .parallelHdf5 view.code view.width = .supported)
    (asked : PublicScalarCodes .parallelHdf5 a.code a.width = .supported →
      a.matchesView view = true) (r : Fin n) :
    ∃ o, scalarOutcome (a.readParallel view r) = some o ∧
      PublicHeaderDecision .parallelHdf5 a.code a.width (commitState a.commit) o := by
  rw [a.readParallel_eq view bound r]
  obtain ⟨o, value, decision⟩ := a.readSerial_headerDecision view version shapes known asked
  refine ⟨o, value, ?_⟩
  unfold PublicHeaderDecision PublicScalarDecoder ScalarDecoderContract at decision ⊢
  rw [show PublicScalarCodes .parallelHdf5 a.code a.width =
    PublicScalarCodes .serialHdf5 a.code a.width from rfl]
  cases h : commitState a.commit <;> rw [h] at decision <;> simpa using decision

/-- **`CommitContract`** for both HDF5 readers: a dataset that is right except for its marker. -/
theorem read_commitContract [NeZero n] (a : Attributes) (view : Requested)
    (bound : view.extra.length ≤ 1024) (asked : a.matchesView view = true)
    (fresh : (retired.lookup a.code).isSome = false) (shapes : a.shapesOk = true) (r : Fin n) :
    ∃ o, failureOutcome (a.readSerial view) = some o ∧
      failureOutcome (a.readParallel view r) = some o ∧
      CommitContract .serialHdf5 (commitState a.commit) o ∧
      CommitContract .parallelHdf5 (commitState a.commit) o := by
  rw [a.readParallel_eq view bound r]
  unfold readSerial acceptCommit
  rw [fresh, asked, shapes, Bool.and_false]
  cases commitState a.commit <;> exact ⟨_, rfl, rfl, rfl, rfl⟩

end Attributes

end PencilSpec.Algorithm.Io.HeaderDecisions
