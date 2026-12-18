import PencilSpec.Spec.Distribution
import PencilSpec.Spec.Collectives
import PencilSpec.Spec.ArrayOps

/-! Persistence contracts at the boundary of a single operation. Each gate
assumes preceding checks succeeded. These are not byte parsers or MPI traces. -/
namespace PencilSpec.Spec.IoPersistence

open PencilSpec.Spec.Distribution PencilSpec.Spec.ArrayOps

variable {α β Code Width : Type} {N M Mw Mr ranks : ℕ}

def PublicPerRankDescriptorMax : ℕ := 64 * 1024
def PublicTotalDescriptorMax : ℕ := 64 * 1024 * 1024
def PublicAgreementChunkBytes : ℕ := 512

/-! ## Scalar decoding and committed prefixes -/

inductive Format where
  | mpiV1 | chunked | namedMpi | parallelHdf5 | serialHdf5
  deriving DecidableEq

inductive ScalarStatus where
  | supported | retired | unknown
  deriving DecidableEq

/-- A scanner may stop without rejecting records it already accepted. -/
inductive ScalarOutcome where
  | decode | unsupportedScalar | invalidFile | incompleteFile | metadataMismatch | stopAtTail
  deriving DecidableEq

/-- Scalar check for dataset reads, not catalog inspection. `namedRecordValid`
includes the commit and other record metadata only for the named MPI scanner.
Use `PublicHeaderDecision` for competing scalar and marker errors. -/
def ScalarDecoderContract (fmt : Format) (status : Code → Width → ScalarStatus)
    (code : Code) (width : Width) (namedRecordValid : Bool)
    (outcome : ScalarOutcome) : Prop :=
  outcome = if fmt = .namedMpi ∧ namedRecordValid = false then .stopAtTail
    else match status code width with
      | .supported => .decode
      | .retired => .unsupportedScalar
      | .unknown => match fmt with
        | .namedMpi => .stopAtTail
        | .parallelHdf5 | .serialHdf5 => .metadataMismatch
        | .mpiV1 | .chunked => .invalidFile

/-- The classification is for an identified format/version, before comparing
with a caller's requested type. Only a named record needs its historical width
to distinguish a retired scalar from a broken tail. -/
def PublicScalarCodes (fmt : Format) (code width : ℕ) : ScalarStatus :=
  let retired := fun historical =>
    if fmt = .namedMpi ∧ width ≠ historical then ScalarStatus.unknown else .retired
  match code with
  | 5 | 9 => if width = 4 then .supported else .unknown
  | 7 | 10 | 11 => if width = 8 then .supported else .unknown
  | 12 => if width = 16 then .supported else .unknown
  | 1 | 2 => retired 1
  | 3 | 4 => retired 2
  | 6 => retired 4
  | 8 => retired 8
  | _ => .unknown

def PublicScalarDecoder (fmt : Format) (code width : ℕ) (namedRecordValid : Bool)
    (outcome : ScalarOutcome) : Prop :=
  ScalarDecoderContract fmt (PublicScalarCodes fmt) code width namedRecordValid outcome

/-- The six public catalog entry points. Session variants inspect an open handle. -/
inductive CatalogKind where
  | mpiV1 | chunked | namedMpiPath | namedMpiSession | parallelHdf5 | hdf5Session
  deriving DecidableEq

inductive CatalogScalarOutcome where
  | accept | unsupportedScalar | malformedType | invalidFile | invalidTail | collectivePrecondition
  deriving DecidableEq

def CatalogKind.format : CatalogKind → Format
  | .mpiV1 => .mpiV1
  | .chunked => .chunked
  | .namedMpiPath | .namedMpiSession => .namedMpi
  | .parallelHdf5 | .hdf5Session => .parallelHdf5

/-- Catalog scalar classification applies after format framing has been
validated. Chunked framing also requires `code ≤ usizeMax` and `width ≤ usizeMax`
in `chunked_parse_scalar_header`. Catalog errors differ from dataset-read
errors for unknown codes. -/
def CatalogScalarContract (kind : CatalogKind) (code width : ℕ)
    (namedRecordValid : Bool) (outcome : CatalogScalarOutcome) : Prop :=
  outcome = if (kind = .namedMpiPath ∨ kind = .namedMpiSession) ∧ namedRecordValid = false then
      .invalidTail
    else match PublicScalarCodes kind.format code width with
      | .supported => .accept
      | .retired => .unsupportedScalar
      | .unknown => match kind with
        | .mpiV1 => .malformedType
        | .chunked => .invalidFile
        | .namedMpiPath | .namedMpiSession => .invalidTail
        | .parallelHdf5 | .hdf5Session => .collectivePrecondition

/-- A stopped scan still exposes the earlier records for named reads. Strict
catalog and append operations check the tail separately. -/
def NamedScanContract (accepted : List α) (record : α) (outcome : ScalarOutcome)
    (visible : Except ScalarOutcome (List α)) : Prop :=
  match outcome with
  | .decode => visible = .ok (accepted ++ [record])
  | .stopAtTail => visible = .ok accepted
  | .unsupportedScalar => visible = .error .unsupportedScalar
  | .invalidFile | .incompleteFile | .metadataMismatch => False

/-! ## Counts and physical axes -/

/-- Only `format::element_count`, `ExtraShape::new`, and
`region_spatial_len`. Named record and MPI collection checks use a checked
prefix product and can reject overflow before reaching a zero extent. -/
def ZeroFirstCheckedProductSpec (cap : ℕ) (dims : List ℕ) (res : Option ℕ) : Prop :=
  res = if 0 ∈ dims then some 0 else if dims.prod ≤ cap then some dims.prod else none

/-- Multiplies left to right and stops at the first prefix over `cap`. -/
def checkedPrefixProduct (cap : ℕ) : ℕ → List ℕ → Option ℕ
  | acc, [] => some acc
  | acc, d :: ds =>
      if acc * d ≤ cap then checkedPrefixProduct cap (acc * d) ds else none

theorem checkedPrefixProduct_vs_zeroFirst :
    let cap := 2 ^ 64 - 1
    checkedPrefixProduct cap 1 [cap, 2, 0] = none ∧
    ZeroFirstCheckedProductSpec cap [cap, 2, 0] (some 0) ∧
    checkedPrefixProduct cap 1 [0, cap, 2] = some 0 := by
  norm_num [checkedPrefixProduct, ZeroFirstCheckedProductSpec]

theorem catalog_vs_dataset_scalar_split :
    CatalogScalarContract .mpiV1 0 4 true .malformedType ∧
    PublicScalarDecoder .mpiV1 0 4 false .invalidFile ∧
    CatalogScalarContract .namedMpiPath 0 4 true .invalidTail ∧
    CatalogScalarContract .namedMpiSession 0 4 true .invalidTail ∧
    PublicScalarDecoder .namedMpi 0 4 true .stopAtTail ∧
    CatalogScalarContract .parallelHdf5 0 4 true .collectivePrecondition ∧
    CatalogScalarContract .hdf5Session 0 4 true .collectivePrecondition ∧
    PublicScalarDecoder .parallelHdf5 0 4 false .metadataMismatch ∧
    CatalogScalarContract .chunked 0 4 true .invalidFile ∧
    PublicScalarDecoder .chunked 0 4 false .invalidFile := by
  simp [CatalogScalarContract, PublicScalarDecoder, ScalarDecoderContract, PublicScalarCodes]

/-- A named record is structurally valid only after framing, name, rank,
metadata, shape, payload size and commit checks all pass. -/
def namedCatalogRecordValid (cap : ℕ) (headerFramed nameValid : Bool)
    (seenNames : List (List UInt8)) (name : List UInt8)
    (global extra : List ℕ) (metadataLen payload code width : ℕ)
    (committed : Bool) : Bool :=
  headerFramed && nameValid && decide (name ∉ seenNames) &&
  decide (0 < global.length ∧ global.length + extra.length ≤ 1024 ∧
    metadataLen = 16 + (global.length + extra.length) * 8) &&
  decide (code ≤ cap ∧ width ≤ cap ∧ ∀ d ∈ global ++ extra, d ≤ cap) &&
  (match checkedPrefixProduct cap 1 (global ++ extra) with
   | some elems => decide (elems * width ≤ cap ∧ payload = elems * width)
   | none => false) && committed

/-- Named path and session catalogs distinguish an invalid record tail from a
valid retired scalar record. -/
def NamedCatalogRecordContract (kind : CatalogKind) (cap : ℕ)
    (headerFramed nameValid : Bool) (seenNames : List (List UInt8)) (name : List UInt8)
    (global extra : List ℕ) (metadataLen payload code width : ℕ)
    (committed : Bool) (outcome : CatalogScalarOutcome) : Prop :=
  (kind = .namedMpiPath ∨ kind = .namedMpiSession) ∧
  CatalogScalarContract kind code width
    (namedCatalogRecordValid cap headerFramed nameValid seenNames name
      global extra metadataLen payload code width committed)
    outcome

def rowMajorOffset (dims coords : List ℕ) : ℕ :=
  (coords.zipWith Prod.mk dims).foldl (fun acc p => p.1 + p.2 * acc) 0

theorem hdf5_axis_reversal {dims coords : List ℕ} {offset : List ℕ → ℕ}
    (layout : PublicColMajorContract dims offset) (valid : List.Forall₂ (· < ·) coords dims) :
    offset coords = rowMajorOffset dims.reverse coords.reverse := by
  rw [layout coords valid, rowMajorOffset, ← List.reverse_zipWith valid.length_eq,
    List.foldl_reverse]

theorem hdf5_extra_slot (dims : List ℕ) (e : Extra dims) :
    (extraEquiv dims e).val = rowMajorOffset dims.reverse e.val.reverse := by
  rw [extraEquiv_val]
  exact hdf5_axis_reversal (offset := extraColMajor dims) (fun _ _ => rfl) e.property

/-! ## File identity and corruption -/

inductive Marker where
  | committed | incomplete | invalid
  deriving DecidableEq

/-- After format/version identification and with otherwise matching metadata,
MPI v1 checks the marker before the type. Chunked and HDF5 readers check the
type first. Named MPI stops at a broken record before reporting retirement. -/
def PublicHeaderDecision (fmt : Format) (code width : ℕ) (marker : Marker)
    (outcome : ScalarOutcome) : Prop :=
  let scalar := PublicScalarDecoder fmt code width (marker == .committed)
  match fmt, marker with
  | .namedMpi, _ | _, .committed => scalar outcome
  | .mpiV1, .incomplete => outcome = .incompleteFile
  | .mpiV1, .invalid => outcome = .invalidFile
  | _, _ => if PublicScalarCodes fmt code width = .supported then
      outcome = if fmt ≠ .chunked ∧ marker = .incomplete then .incompleteFile else .invalidFile
    else scalar outcome

inductive Failure where
  | invalidFile | incompleteFile | malformedHeader | invalidTail
  | collectivePrecondition | collectiveDescriptorMismatch | sizeLimit | metadataMismatch
  deriving DecidableEq

inductive Reader where
  | mpiV1 | parallelHdf5 | serialHdf5 | mpiV1Catalog | strictNamedTail

/-- Strict tail validation for append is separate from reading an earlier
named record. The MPI v1 catalog maps commit defects to a malformed header. -/
def CommitContract (reader : Reader) (marker : Marker) (outcome : Option Failure) : Prop :=
  outcome = match reader, marker with
    | _, .committed => none
    | .mpiV1Catalog, _ => some .malformedHeader
    | .strictNamedTail, _ => some .invalidTail
    | _, .incomplete => some .incompleteFile
    | _, .invalid => some .invalidFile

inductive FileDefect where
  | shortPrefix | truncatedHeader | truncatedPayload | malformed | trailingBytes

/-- A short header prefix cannot supply a marker. For defects after that
prefix the v1 reader checks the marker before the payload extent. -/
def MpiFileContract (defect : Option FileDefect) (marker : Marker)
    (outcome : Option Failure) : Prop :=
  match defect, marker with
  | some .shortPrefix, _ => outcome = some .invalidFile
  | some _, .committed => outcome = some .invalidFile
  | _, _ => CommitContract .mpiV1 marker outcome

def ChunkedFileContract (prefixBytes available : ℕ) (defect : Option FileDefect)
    (marker : Marker) (outcome : Option Failure) : Prop :=
  outcome = if available < prefixBytes then some .collectivePrecondition
    else if defect.isSome ∨ marker ≠ .committed then some .invalidFile else none

def PublicChunkedPrefixBytes : ℕ := 96

def PublicChunkedFile := ChunkedFileContract PublicChunkedPrefixBytes

/-! ## Logical and physical value preservation -/

/-- A serial participant has one coordinate (the empty function) and owns all
valid global points. This does not require a zero-dimensional MPI topology. -/
def serialDist (shape : Fin N → ℕ) : PencilDist N 0 where
  globalShape := shape
  grid := Fin.elim0
  decomp := Fin.elim0
  decomp_inj := fun i => Fin.elim0 i
  axisPart t := Fin.elim0 t

/-- Each side exposes its local storage through logical spatial indices and a
flat extra slot. Writer and reader need not use the same rank space. -/
def LogicalPersistenceRoundTrip (writer : PencilDist N Mw) (reader : PencilDist N Mr)
    (writerExtra readerExtra : List ℕ)
    (src : (Fin Mw → ℕ) → (Fin N → ℕ) → Fin writerExtra.prod → α)
    (dst : (Fin Mr → ℕ) → (Fin N → ℕ) → Fin readerExtra.prod → α) : Prop :=
  writer.globalShape = reader.globalShape ∧ writerExtra = readerExtra ∧
  ∀ g w r, writer.Owns w g → reader.Owns r g →
    ∀ e (hw : ValidExtra writerExtra e) (hr : ValidExtra readerExtra e),
      dst r g (extraEquiv readerExtra ⟨e, hr⟩) = src w g (extraEquiv writerExtra ⟨e, hw⟩)

/-- In particular an empty reader domain cannot hide a missing writer point. -/
theorem logical_readback {writer : PencilDist N Mw} {reader : PencilDist N Mr}
    {we re : List ℕ} {src dst}
    (roundTrip : LogicalPersistenceRoundTrip (α := α) writer reader we re src dst)
    {g w} (owned : writer.Owns w g) (e : Extra we) :
    ∃ r, reader.Owns r g ∧ ∃ hr : ValidExtra re e.val,
      dst r g (extraEquiv re ⟨e.val, hr⟩) = src w g (extraEquiv we e) := by
  have valid : reader.ValidGlobal g := by
    rw [PencilDist.ValidGlobal, ← roundTrip.1]; exact owned.2.1
  obtain ⟨r, h, _⟩ := reader.unique_owner g valid
  have hr : ValidExtra re e.val := roundTrip.2.1 ▸ e.property
  exact ⟨r, h, hr, roundTrip.2.2 g w r owned h _ e.property hr⟩

/-- Metadata that identifies each rank's physical slice, not an in-process
communicator identity. Rank coordinates are in communicator rank order. -/
structure ChunkedLayout (N M ranks : ℕ) where
  globalShape : Fin N → ℕ
  extra : List ℕ
  grid : Fin M → ℕ
  rankCoord : Fin ranks → Fin M → ℕ
  decomp : Fin M → Fin N
  perm : Equiv.Perm (Fin N)

/-- Given validated layouts and complete physical slices, successful chunked
readback preserves rank-local order. It cannot redistribute the payload. -/
def ChunkedPersistenceContract (writer reader : ChunkedLayout N M ranks)
    (src dst : Fin ranks → List α) : Prop :=
  writer = reader ∧ ∀ r, dst r = src r

/-- The scanner reconstructs the header using the reader's communicator.
Grid or rank-map disagreement invalidates that reconstruction. A different
requested layout is a later agreement error, before payload publication. -/
def ChunkedReadContract (writer reader : ChunkedLayout N M ranks) (headerValid : Bool)
    (src dst : Fin ranks → List α) (error : Option Failure) : Prop := by
  classical
  exact if !headerValid ∨ writer.grid ≠ reader.grid ∨ writer.rankCoord ≠ reader.rankCoord then
    error = some .invalidFile
  else if writer ≠ reader then error = some .collectivePrecondition
  else error = none ∧ ChunkedPersistenceContract writer reader src dst

inductive ByteOrder where
  | little | big

/-- A caller-supplied component decoder consumes canonical little-endian bytes.
For a complex number the two components keep their order. Neither a prefix
nor a suffix participates in decoding. `order` is the resolved byte order. -/
def RawReadContract (dims : List ℕ) (offset : ℕ) (order : ByteOrder)
    (components width : ℕ) (decodeLE : (Fin components → Fin width → UInt8) → α)
    (file : List UInt8) (read : Extra dims → α) : Prop :=
  0 < components ∧ 0 < width ∧ offset + dims.prod * components * width ≤ file.length ∧
  ∀ p, ∃ bytes, read p = decodeLE bytes ∧ ∀ component byte,
    let base := offset + ((extraEquiv dims p).val * components + component.val) * width
    let j := match order with
      | .little => byte.val
      | .big => width - 1 - byte.val
    file[base + j]? = some (bytes component byte)

structure Hdf5Filters where
  chunks : Option (List ℕ)
  shuffle : Bool
  deflate : Option ℕ

/-- Only configurations accepted by the backend participate. -/
def Hdf5FilterInvariance (accepted : Hdf5Filters → Prop) (logical : β → α)
    (read : Hdf5Filters → β → α) : Prop :=
  ∀ config, accepted config → ∀ p, read config p = logical p

/-! ## Publication and preflight boundaries -/

def ExclusiveCreateContract (before after : Option α) (success : Bool) : Prop :=
  (∀ existing, before = some existing → success = false ∧ after = before) ∧
  (success = true → after.isSome = true)

def ReadErrorPreservesDestination (result : Except β Unit) (before after : α) : Prop :=
  ∀ err, result = .error err → after = before

inductive Boundary where
  | fileOpen | memberAccess | packingOrStaging
  deriving DecidableEq

/-- `proceed` passes this gate, not necessarily the entire operation. -/
inductive Gate where
  | proceed
  | rejectBefore (boundary : Boundary) (error : Failure)
  deriving DecidableEq

inductive Access where
  | single | session

def Access.boundary : Access → Boundary
  | .single => .fileOpen
  | .session => .memberAccess

/-- Agreement after successful descriptor construction, size checks and
allocation. `descriptor` includes all primary fields for this operation. -/
def Agrees (values : Fin ranks → α) : Prop :=
  Collectives.CollectiveAgree Finset.univ values true

def DescriptorAgreement (access : Access) (descriptor : Fin ranks → α)
    (result : Fin ranks → Gate) : Prop :=
  (Agrees descriptor → ∀ r, result r = .proceed) ∧
  (¬ Agrees descriptor → ∀ r, result r = .rejectBefore access.boundary .collectiveDescriptorMismatch)

inductive PreAgreementError where
  | invalidPath | invalidInput | sizeLimit | allocationFailed
  | collectivePrecondition | collectiveDescriptorMismatch
  deriving DecidableEq

inductive PreAgreementGate where
  | proceed
  | rejectBefore (boundary : Boundary) (error : PreAgreementError)
  deriving DecidableEq

def Gate.toPreAgreement : Gate → Option PreAgreementGate
  | .proceed => some .proceed
  | .rejectBefore b .collectiveDescriptorMismatch =>
      some (.rejectBefore b .collectiveDescriptorMismatch)
  | .rejectBefore b .collectivePrecondition =>
      some (.rejectBefore b .collectivePrecondition)
  | .rejectBefore b .sizeLimit => some (.rejectBefore b .sizeLimit)
  | _ => none

structure PrimaryDescriptorInput (α : Type) where
  operation : ℕ
  osBytesOk : Bool
  hasNoNul : Bool
  byteLen : ℕ
  payload : α
  gatherAllocOk : Bool

def PrimaryDescriptorInput.localError (input : PrimaryDescriptorInput α) : Option PreAgreementError :=
  if !input.osBytesOk || !input.hasNoNul then some .invalidPath
  else if PublicPerRankDescriptorMax < input.byteLen then some .sizeLimit
  else none

/-- The variable words in the fixed five-word agreement header. The namespace
and format-version words are constants; invalid local descriptors report length zero. -/
def PrimaryDescriptorInput.header (input : PrimaryDescriptorInput α) : ℕ × ℕ × Bool :=
  (input.operation, if input.localError.isSome then 0 else input.byteLen, input.localError.isNone)

noncomputable def fullDescriptorGate (access : Access)
    (input : Fin ranks → PrimaryDescriptorInput α) (r : Fin ranks) : PreAgreementGate := by
  classical
  let localError := (input r).localError
  if headerAgree : Agrees (fun i => (input i).header) then
    match localError with
    | some error => exact .rejectBefore access.boundary error
    | none =>
      if PublicTotalDescriptorMax < ranks * (input r).byteLen then
        exact .rejectBefore access.boundary .sizeLimit
      else if (input r).gatherAllocOk = false then
        exact .rejectBefore access.boundary .allocationFailed
      else if allocationAgree : ∀ i, (input i).gatherAllocOk = true then
        if payloadAgree : Agrees (fun i => (input i).payload) then exact .proceed
        else exact .rejectBefore access.boundary .collectiveDescriptorMismatch
      else exact .rejectBefore access.boundary .collectivePrecondition
  else
    match localError with
    | some error => exact .rejectBefore access.boundary error
    | none => exact .rejectBefore access.boundary .collectiveDescriptorMismatch

def FullDescriptorAgreementContract (access : Access)
    (input : Fin ranks → PrimaryDescriptorInput α) (result : Fin ranks → PreAgreementGate) : Prop :=
  ∀ r, result r = fullDescriptorGate access input r

theorem fullDescriptorAgreement_reduces_to_descriptorAgreement [NeZero ranks]
    (access : Access) (input : Fin ranks → PrimaryDescriptorInput α)
    (result : Fin ranks → Gate)
    (hOp : Agrees (fun r => (input r).operation))
    (hValid : ∀ r, (input r).osBytesOk = true ∧ (input r).hasNoNul = true)
    (hLen : Agrees (fun r => (input r).byteLen) ∧
      ∀ r, (input r).byteLen ≤ PublicPerRankDescriptorMax)
    (hTotal : ranks * (input 0).byteLen ≤ PublicTotalDescriptorMax)
    (hAlloc : ∀ r, (input r).gatherAllocOk = true) :
    (∃ out, FullDescriptorAgreementContract access input out ∧
      ∀ r, (result r).toPreAgreement = some (out r)) ↔
      DescriptorAgreement access (fun r => (input r).payload) result := by
  classical
  let expected : Fin ranks → PreAgreementGate := fun r =>
    if Agrees (fun i => (input i).payload) then .proceed
    else .rejectBefore access.boundary .collectiveDescriptorMismatch
  have localNone : ∀ r, (input r).localError = none := by
    intro r
    simp [PrimaryDescriptorInput.localError, (hValid r).1, (hValid r).2,
      not_lt.mpr (hLen.2 r)]
  have headerAgree : Agrees (fun r => (input r).header) := by
    apply (show Agrees (fun r => (input r).header) ↔ ∀ r s, (input r).header = (input s).header from by
      simp [Agrees, Collectives.CollectiveAgree]).2
    intro r s
    have hops := (show Agrees (fun i => (input i).operation) from hOp)
    have hlens := (show Agrees (fun i => (input i).byteLen) from hLen.1)
    have ho := (hops.mp rfl) r (Finset.mem_univ _) s (Finset.mem_univ _)
    have hl := (hlens.mp rfl) r (Finset.mem_univ _) s (Finset.mem_univ _)
    simp [PrimaryDescriptorInput.header, localNone, ho, hl]
  have hTotalR (r : Fin ranks) : ranks * (input r).byteLen ≤ PublicTotalDescriptorMax := by
    have sameLen := (hLen.1.mp rfl) r (Finset.mem_univ _) 0 (Finset.mem_univ _)
    change (input r).byteLen = (input 0).byteLen at sameLen
    rw [sameLen]
    exact hTotal
  have full_eq : ∀ r, fullDescriptorGate access input r = expected r := by
    intro r
    have totalBound := hTotalR r
    have notTooLarge : ¬ PublicTotalDescriptorMax < ranks * (input r).byteLen := by omega
    simp [fullDescriptorGate, headerAgree, localNone, notTooLarge, hAlloc, expected]
  constructor
  · rintro ⟨out, hContract, hMap⟩
    have outEq : out = expected := by
      funext r
      rw [hContract r, full_eq]
    have mapExpected : ∀ r, (result r).toPreAgreement = some (expected r) := by
      simpa [outEq] using hMap
    constructor
    · intro hAgree r
      have mapped := mapExpected r
      cases hResult : result r with
      | proceed => simp [Gate.toPreAgreement, hResult] at mapped ⊢
      | rejectBefore boundary error =>
        cases error <;> simp [Gate.toPreAgreement, hResult, expected, hAgree] at mapped ⊢
    · intro hDisagree r
      have mapped := mapExpected r
      cases hResult : result r with
      | proceed => simp [Gate.toPreAgreement, hResult, expected, hDisagree] at mapped ⊢
      | rejectBefore boundary error =>
        cases error <;> simp [Gate.toPreAgreement, hResult, expected, hDisagree] at mapped
        cases mapped
        rfl
  · intro hDescriptor
    refine ⟨expected, ?_, ?_⟩
    · intro r
      rw [full_eq]
    · rcases hDescriptor with ⟨agree, disagree⟩
      intro r
      by_cases h : Agrees (fun i => (input i).payload)
      · have gate := agree h r
        simp [expected, h, gate, Gate.toPreAgreement]
      · have gate := disagree h r
        simp [expected, h, gate, Gate.toPreAgreement]

structure OptionsControlInput (α : Type) where
  sizeBytes : Option ℕ
  localAllocOk : Bool
  hintsValidAndSorted : Bool
  payload : α
  gatherAllocOk : Bool

def OptionsControlInput.localError (input : OptionsControlInput α) : Option PreAgreementError :=
  if input.sizeBytes.isNone || PublicPerRankDescriptorMax < input.sizeBytes.getD 0 then
    some .sizeLimit
  else if input.localAllocOk = false then some .allocationFailed
  else if input.hintsValidAndSorted = false then some .invalidInput
  else none

noncomputable def optionsControlGate (input : Fin ranks → OptionsControlInput α)
    (r : Fin ranks) : PreAgreementGate := by
  classical
  let localError := (input r).localError
  if localValid : ∀ i, (input i).localError.isNone then
    if lengthsAgree : Agrees (fun i => (input i).sizeBytes) then
      if PublicTotalDescriptorMax < ranks * ((input r).sizeBytes.getD 0) then
        exact .rejectBefore .fileOpen .sizeLimit
      else if (input r).gatherAllocOk = false then
        exact .rejectBefore .fileOpen .allocationFailed
      else if allocationAgree : ∀ i, (input i).gatherAllocOk = true then
        if payloadAgree : Agrees (fun i => (input i).payload) then exact .proceed
        else exact .rejectBefore .fileOpen .collectiveDescriptorMismatch
      else exact .rejectBefore .fileOpen .collectivePrecondition
    else exact .rejectBefore .fileOpen .collectiveDescriptorMismatch
  else
    match localError with
    | some error => exact .rejectBefore .fileOpen error
    | none => exact .rejectBefore .fileOpen .collectivePrecondition

def OptionsControlAgreementContract (input : Fin ranks → OptionsControlInput α)
    (result : Fin ranks → PreAgreementGate) : Prop :=
  ∀ r, result r = optionsControlGate input r

/-- Raw path gate for MPI v1, parallel HDF5 and named MPI path catalogs.
Chunked MPI and session-handle catalogs use different entry checks. -/
structure CatalogPathInput where
  operation : ℕ
  pathBytes : Option (List UInt8)
  deriving DecidableEq

def CatalogPathInput.valid (input : CatalogPathInput) : Bool :=
  match input.pathBytes with
  | none => false
  | some bytes => !bytes.isEmpty && bytes.length ≤ PublicPerRankDescriptorMax && !bytes.contains 0

def catalogPathValues (input : Fin ranks → CatalogPathInput) : Fin ranks → List UInt8 :=
  fun r => (input r).pathBytes.getD []

def ChunkedByteAgreement (bytes : Fin ranks → List UInt8) : Prop :=
  Agrees (fun r => (bytes r).length) ∧
  ∀ chunk, Agrees (fun r =>
    ((bytes r).drop (chunk * PublicAgreementChunkBytes)).take PublicAgreementChunkBytes)

private theorem agrees_iff_pairwise {α : Type} (values : Fin ranks → α) :
    Agrees values ↔ ∀ r s, values r = values s := by
  simp [Agrees, Collectives.CollectiveAgree]

theorem chunkedByteAgrees_iff_agrees (bytes : Fin ranks → List UInt8) :
    ChunkedByteAgreement bytes ↔ Agrees bytes := by
  constructor
  · rintro ⟨lengths, chunks⟩
    apply (agrees_iff_pairwise bytes).2
    intro r s
    have sameLength := (agrees_iff_pairwise (fun x => (bytes x).length)).1 lengths r s
    apply List.ext_getElem sameLength
    intro i hiR hiS
    let chunk := i / PublicAgreementChunkBytes
    let offset := i % PublicAgreementChunkBytes
    have offsetLt : offset < PublicAgreementChunkBytes :=
      Nat.mod_lt _ (by decide)
    have indexEq : chunk * PublicAgreementChunkBytes + offset = i := by
      dsimp [chunk, offset]
      have := Nat.div_add_mod i PublicAgreementChunkBytes
      nlinarith [this]
    have getChunk (rank : Fin ranks) (bound : i < (bytes rank).length) :
        (((bytes rank).drop (chunk * PublicAgreementChunkBytes)).take PublicAgreementChunkBytes)[offset]? =
          some (bytes rank)[i] := by
      simp only [List.getElem?_take, offsetLt, ↓reduceIte, List.getElem?_drop, indexEq,
        List.getElem?_eq_getElem bound]
    have sameChunk := (agrees_iff_pairwise
      (fun x => ((bytes x).drop (chunk * PublicAgreementChunkBytes)).take PublicAgreementChunkBytes)).1
      (chunks chunk) r s
    have sameAt := congrArg (fun part : List UInt8 => part[offset]?) sameChunk
    rw [getChunk r hiR, getChunk s hiS] at sameAt
    exact Option.some.inj sameAt
  · intro agree
    constructor
    · apply (agrees_iff_pairwise (fun x => (bytes x).length)).2
      intro r s
      exact congrArg List.length ((agrees_iff_pairwise bytes).1 agree r s)
    · intro chunk
      apply (agrees_iff_pairwise
        (fun x => ((bytes x).drop (chunk * PublicAgreementChunkBytes)).take PublicAgreementChunkBytes)).2
      intro r s
      exact congrArg (fun xs : List UInt8 =>
        (xs.drop (chunk * PublicAgreementChunkBytes)).take PublicAgreementChunkBytes)
        ((agrees_iff_pairwise bytes).1 agree r s)

noncomputable def catalogPathGate (input : Fin ranks → CatalogPathInput)
    (r : Fin ranks) : PreAgreementGate := by
  classical
  if headerAgree : Agrees (fun i => (input i).operation) then
    if everyValid : ∀ i, (input i).valid = true then
      if lengthsAgree : Agrees (fun i => ((catalogPathValues input i).length)) then
        if bytesAgree : ChunkedByteAgreement (catalogPathValues input) then exact .proceed
        else exact .rejectBefore .fileOpen .collectiveDescriptorMismatch
      else exact .rejectBefore .fileOpen .collectiveDescriptorMismatch
    else if (input r).valid = false then exact .rejectBefore .fileOpen .invalidPath
    else exact .rejectBefore .fileOpen .collectiveDescriptorMismatch
  else exact .rejectBefore .fileOpen .collectiveDescriptorMismatch

def CatalogPathAgreementContract (input : Fin ranks → CatalogPathInput)
    (result : Fin ranks → PreAgreementGate) : Prop :=
  ∀ r, result r = catalogPathGate input r

/-- MPI and parallel HDF5 flat names share byte-length and content checks.
This gate assumes valid names. The HDF5 session group-path check maps any
disagreement to a precondition error instead. -/
inductive SecondaryKey where
  | flatName (access : Access)
  | hdf5Group

def KeyAgreement (kind : SecondaryKey) (key : Fin ranks → List UInt8)
    (result : Fin ranks → Gate) : Prop :=
  let access := match kind with | .flatName a => a | .hdf5Group => Access.session
  let lengthMismatch := match kind with
    | .flatName _ => ¬ Agrees (fun r => (key r).length)
    | .hdf5Group => False
  (lengthMismatch → ∀ r, result r = .rejectBefore access.boundary .collectiveDescriptorMismatch) ∧
  (¬ lengthMismatch → Agrees key → ∀ r, result r = .proceed) ∧
  (¬ lengthMismatch → ¬ Agrees key → ∀ r,
    result r = .rejectBefore access.boundary .collectivePrecondition)

/-- Only MPI payload transfers have this gate. Neither HDF5 nor metadata-only
catalog operations have a constructor. A session checks each record separately. -/
inductive MpiPayload where
  | single (bytes : ℕ)
  | named (bytes : ℕ)
  | raw (bytes : ℕ)
  | chunked (bytes : ℕ)
  | collection (count memberBytes : ℕ)
  | sessionRecord (bytes : ℕ)

def MpiPayload.localBytes : MpiPayload → ℕ
  | .single n | .named n | .raw n | .chunked n | .sessionRecord n => n
  | .collection count bytes => count * bytes

def PayloadByteLimitContract (limit : ℕ) (payload : Fin ranks → MpiPayload)
    (result : Fin ranks → Gate) : Prop :=
  ((∀ r, (payload r).localBytes ≤ limit) → ∀ r, result r = .proceed) ∧
  ((∃ r, limit < (payload r).localBytes) → ∀ r,
    result r = .rejectBefore .packingOrStaging .sizeLimit)

def PublicMpiByteLimit : ℕ := 2 ^ 31 - 1

def PublicPayloadByteLimit (payload : Fin ranks → MpiPayload) (result : Fin ranks → Gate) :=
  PayloadByteLimitContract PublicMpiByteLimit payload result

/-- The metadata gate uses both the all-success and any-success decisions.
An absent local error on an all-failure path falls back to `MetadataMismatch`. -/
def MixedHdf5MetadataContract (mismatch : α) (ok : Fin ranks → Bool)
    (localError result : Fin ranks → Option α) : Prop :=
  ((∀ r, ok r = true) → ∀ r, result r = none) ∧
  ((∃ r, ok r = true) → (∃ r, ok r = false) → ∀ r, result r = some mismatch) ∧
  ((∀ r, ok r = false) → ∀ r, result r = some ((localError r).getD mismatch))

end PencilSpec.Spec.IoPersistence
