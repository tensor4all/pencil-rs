import PencilSpec.Spec.Distribution
import PencilSpec.Spec.Collectives
import PencilSpec.Spec.ArrayOps

/-! Persistence contracts at the boundary of a single operation. Each gate
assumes preceding checks succeeded. These are not byte parsers or MPI traces. -/
namespace PencilSpec.Spec.IoPersistence

open PencilSpec.Spec.Distribution PencilSpec.Spec.ArrayOps

variable {α β Code Width : Type} {N M Mw Mr ranks : ℕ}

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

/-- Only `format::element_count`. Named record and MPI collection checks can
reject an overflowing prefix before reaching a zero extent. -/
def ZeroFirstCheckedProductSpec (cap : ℕ) (dims : List ℕ) (res : Option ℕ) : Prop :=
  res = if 0 ∈ dims then some 0 else if dims.prod ≤ cap then some dims.prod else none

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
