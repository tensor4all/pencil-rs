import PencilSpec.Algorithm.Io.HeaderDecisions
import PencilSpec.Algorithm.Io.IoSession.ScanContracts

/-! Named files, records and sessions for the header, scan and append models: one that is accepted
and one for each way to be rejected. -/
namespace PencilSpec.Algorithm.Io.HeaderWitness

open PencilSpec.Spec.Io.IoPersistence PencilSpec.Spec.Io.IoSession

/-! ## Headers -/

section Headers
open HeaderDecisions

def commitWord : ℕ := 0x434f4d4d49545445
def incompleteWord : ℕ := 0x494e434f4d504c45

def asked : Requested := ⟨[4], [], 10, 8⟩

/-- Four `f64` values from one process. -/
def file : V1File where
  size := 152
  magicOk := true
  version := 4
  commit := commitWord
  rank := 1
  extraRank := 0
  gridRank := 1
  code := 10
  width := 8
  headerLen := 120
  payloadOffset := 120
  payloadBytes := 32
  reservedOk := true
  global := [4]
  extra := []
  grid := [1]
  perm := [0]

theorem v1_accepted : file.read asked = .ok () ∧ file.catalog = .ok () ∧ file.defect = none := by
  decide +kernel

/-- A short prefix, another version, both other markers, a truncated header, a wrong permutation, a
short and a long payload, an unknown type, and another shape than the caller's. -/
theorem v1_rejected :
    { file with size := 95 }.read asked = .error (.failed .invalidFile) ∧
    { file with version := 3 }.read asked = .error (.failed .invalidFile) ∧
    { file with commit := incompleteWord }.read asked = .error (.failed .incompleteFile) ∧
    { file with commit := 0 }.read asked = .error (.failed .invalidFile) ∧
    { file with size := 119 }.read asked = .error (.failed .invalidFile) ∧
    { file with perm := [1] }.read asked = .error (.failed .invalidFile) ∧
    { file with size := 151 }.read asked = .error (.failed .invalidFile) ∧
    { file with size := 153 }.read asked = .error (.failed .invalidFile) ∧
    { file with code := 99 }.read asked = .error (.failed .invalidFile) ∧
    file.read { asked with global := [5] } = .error (.failed .metadataMismatch) := by
  decide +kernel

/-- A retired type is reported only behind the commit marker and keeps its code. The catalog
reports an incomplete marker as malformed header. -/
theorem v1_retired :
    { file with code := 1 }.read asked = .error (.unsupportedScalar 1) ∧
    { file with code := 1, commit := incompleteWord }.read asked =
      .error (.failed .incompleteFile) ∧
    { file with code := 1 }.catalog = .error (.unsupportedScalar 1) ∧
    { file with commit := incompleteWord }.catalog = .error (.malformed .header) := by
  decide +kernel

/-- The public `Malformed` reason strings are exactly the Rust strings. -/
theorem catalog_malformed_text :
    [CatalogMalformed.size, .header, .headerBounds, .type, .tail, .grid, .shape,
      .shapeGridPermutation].map CatalogMalformed.text =
      ["size", "header", "header bounds", "type", "tail", "grid", "shape",
        "shape/grid/permutation"] := rfl

/-- The catalog keeps every public malformed reason and its order: size conversion, identity and
short prefix, the declared-length conversion before its bounds (a 32-bit `usize` turns a declared
`2 ^ 32` into `header`, a 64-bit one into `header bounds`), bounds before type, type before offset, tail checks, then the catalog array order. -/
theorem v1_catalog_errors :
    { file with size := 2 ^ 32, usizeMax := 2 ^ 32 - 1 }.catalog = .error (.malformed .size) ∧
    { file with headerLen := 2 ^ 32, usizeMax := 2 ^ 32 - 1 }.catalog =
      .error (.malformed .header) ∧
    { file with headerLen := 2 ^ 32 }.catalog = .error (.malformed .headerBounds) ∧
    { file with size := 95 }.catalog = .error (.malformed .header) ∧
    { file with magicOk := false }.catalog = .error (.malformed .header) ∧
    { file with commit := incompleteWord }.catalog = .error (.malformed .header) ∧
    { file with headerLen := 95 }.catalog = .error (.malformed .headerBounds) ∧
    { file with rank := 0 }.catalog = .error (.malformed .headerBounds) ∧
    { file with gridRank := 0 }.catalog = .error (.malformed .headerBounds) ∧
    { file with headerLen := 128 }.catalog = .error (.malformed .headerBounds) ∧
    { file with rank := 0, code := 99 }.catalog = .error (.malformed .headerBounds) ∧
    { file with code := 99 }.catalog = .error (.malformed .type) ∧
    { file with code := 99, payloadOffset := 128 }.catalog = .error (.malformed .type) ∧
    { file with payloadOffset := 128 }.catalog = .error (.malformed .tail) ∧
    { file with reservedOk := false }.catalog = .error (.malformed .tail) ∧
    { file with payloadBytes := 33 }.catalog = .error (.malformed .tail) ∧
    { file with grid := [2 ^ 32, 2 ^ 32] }.catalog = .error (.malformed .grid) ∧
    { file with global := [2 ^ 32, 2 ^ 32], grid := [2 ^ 32, 2 ^ 32] }.catalog =
      .error (.malformed .grid) ∧
    { file with global := [2 ^ 32, 2 ^ 32], grid := [1], perm := [1, 0, 0] }.catalog =
      .error (.malformed .shape) ∧
    { file with global := [2 ^ 32, 2 ^ 32], extra := [0] }.catalog =
      .error (.malformed .shape) ∧
    { file with grid := [0] }.catalog = .error (.malformed .shapeGridPermutation) ∧
    { file with perm := [1] }.catalog = .error (.malformed .shapeGridPermutation) := by
  decide +kernel

def chunked : ChunkedHeader := ⟨true, 4, true, 10, 8, true, 1, true⟩

/-- The chunked reader checks the type before the marker. -/
theorem chunked_witness : chunked.read = .ok () ∧
    { chunked with lengthsOk := false }.read = .error (.failed .invalidFile) ∧
    { chunked with ranksOk := false }.read = .error (.failed .invalidFile) ∧
    { chunked with code := 1, marker := 0 }.read = .error (.unsupportedScalar 1) ∧
    { chunked with marker := 0 }.read = .error (.failed .invalidFile) ∧
    { chunked with tableOk := false }.read = .error (.failed .invalidFile) := by
  decide +kernel

def attributes : Attributes := ⟨4, commitWord, 1, 10, 8, 0, true⟩

/-- Both HDF5 readers, on two ranks for the parallel one. The type comes before the marker, and the
marker before the shapes. A version 3 file has no retired types. -/
theorem hdf5_witness :
    let both (a : Attributes) (result : Check) :=
      a.readSerial asked = result ∧ ∀ r : Fin 2, a.readParallel asked r = result
    both attributes (.ok ()) ∧
    both { attributes with code := 1, commit := incompleteWord } (.error (.unsupportedScalar 1)) ∧
    both { attributes with code := 1, version := 3 } (.error (.failed .metadataMismatch)) ∧
    both { attributes with rank := 2 } (.error (.failed .metadataMismatch)) ∧
    both { attributes with commit := incompleteWord, shapesOk := false }
      (.error (.failed .incompleteFile)) ∧
    both { attributes with commit := 0 } (.error (.failed .invalidFile)) ∧
    both { attributes with shapesOk := false } (.error (.failed .metadataMismatch)) := by
  decide +kernel

end Headers

/-! ## Scan steps and appends -/

section Scan
open IoSession.NamedScan IoSession.ScanContracts

/-- One `f64` under the name `a`. -/
def candidate : Candidate where
  fields := ⟨[97], 10, 8, [1], []⟩
  metadataLen := 24
  payload := 8
  total := 113

/-- A container with this record alone. -/
def container (record : Candidate) : Container where
  size := 145
  fits := by decide
  atOffset _ := record

theorem scan_accepted : visible (scanStep (container candidate) [] 32) =
      some (.ok [candidate.record 32]) ∧
    scanLoop (container candidate) 1 [] 32 = .ok ([candidate.record 32], 145) := by
  decide +kernel

/-- A record without its marker and a repeated name end the scan. A retired type fails it, and so
does a record past the limit. -/
theorem scan_rejected :
    visible (scanStep (container { candidate with committed := false }) [] 32) = some (.ok []) ∧
    visible (scanStep (container candidate) [candidate.record 32] 32) =
      some (.ok [candidate.record 32]) ∧
    visible (scanStep (container { candidate with fields := ⟨[97], 8, 8, [1], []⟩ }) [] 32) =
      some (.error .unsupportedScalar) ∧
    scanLoop (container candidate) 0 [] 32 = .error .recordLimit := by
  decide +kernel

/-- An append to a complete container with another name, and its three refusals. -/
theorem append_witness :
    checkAppendTarget [candidate.record 32] 145 145 [98] (some 2) = none ∧
    checkAppendTarget [candidate.record 32] 145 146 [98] (some 2) = some .invalidTail ∧
    checkAppendTarget [candidate.record 32] 145 145 [97] (some 1) = some .duplicateName ∧
    checkAppendTarget [candidate.record 32] 145 145 [98] (some 1) =
      some (.sizeLimit "session records") := by
  decide +kernel

end Scan

/-! ## Sessions -/

section Sessions
open IoSession.Protocol IoSession.ScanContracts

def options : Options := ⟨.collective, [("cb_nodes", "2")]⟩

/-- A new session, and an exhausted counter on both backends. -/
theorem session_witness :
    (∃ s, (mpiSessions 2 options).init s ∧ s.options = options) ∧
    openingError (openResult .mpi 0 options .create () (.ok ())) = some .idExhausted ∧
    openingError (openResult .hdf5 0 options .create () (.ok ())) =
      some (.invalid "open identity exhausted") :=
  ⟨⟨_, ⟨1, .create, {}, container candidate, none, _, rfl, rfl⟩, rfl⟩, rfl, rfl⟩

end Sessions

end PencilSpec.Algorithm.Io.HeaderWitness
