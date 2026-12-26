import PencilSpecTests.Fixtures

namespace PencilSpecTests.Persistence

open PencilSpec.Spec.Array.Distribution
open PencilSpec.Spec.Array.Remap
open PencilSpec.Spec.Array.Transpose
open PencilSpec.Spec.Array.Collectives
open PencilSpec.Spec.Array.ArrayOps
open PencilSpec.Spec.Array.ArrayConstruction
open PencilSpec.Spec.Fft.FftApi
open PencilSpecTests.Fixtures

section Persistence
open PencilSpec.Spec.Array.ArrayOps PencilSpec.Spec.Io.IoPersistence

theorem scalar_widths :
    PublicScalarDecoder .mpiV1 5 4 true .decode ∧
    PublicScalarDecoder .chunked 7 8 true .decode ∧
    PublicScalarDecoder .serialHdf5 9 4 true .decode ∧
    PublicScalarDecoder .parallelHdf5 10 8 true .decode ∧
    PublicScalarDecoder .namedMpi 11 8 true .decode ∧
    PublicScalarDecoder .mpiV1 12 16 true .decode ∧
    ¬ PublicScalarDecoder .mpiV1 12 8 true .decode ∧
    PublicScalarDecoder .mpiV1 99 4 true .invalidFile ∧
    PublicScalarDecoder .serialHdf5 99 4 true .metadataMismatch ∧
    PublicScalarDecoder .parallelHdf5 99 4 true .metadataMismatch ∧
    ¬ PublicScalarDecoder .parallelHdf5 99 4 true .invalidFile ∧
    PublicScalarDecoder .chunked 99 4 true .invalidFile := by
  unfold PublicScalarDecoder ScalarDecoderContract; decide

theorem retired_widths :
    PublicScalarDecoder .mpiV1 1 99 true .unsupportedScalar ∧
    PublicScalarDecoder .chunked 2 99 true .unsupportedScalar ∧
    PublicScalarDecoder .parallelHdf5 3 99 true .unsupportedScalar ∧
    PublicScalarDecoder .serialHdf5 4 99 true .unsupportedScalar ∧
    PublicScalarDecoder .namedMpi 6 4 true .unsupportedScalar ∧
    PublicScalarDecoder .namedMpi 8 8 true .unsupportedScalar ∧
    PublicScalarDecoder .namedMpi 8 4 true .stopAtTail ∧
    PublicScalarDecoder .namedMpi 8 8 false .stopAtTail ∧
    ¬ PublicScalarDecoder .namedMpi 8 8 false .unsupportedScalar := by
  unfold PublicScalarDecoder ScalarDecoderContract; decide

theorem named_prefix :
    PublicScalarDecoder .namedMpi 99 4 true .stopAtTail ∧
    NamedScanContract [1, 2] 3 .decode (.ok [1, 2, 3]) ∧
    NamedScanContract [1, 2] 3 .stopAtTail (.ok [1, 2]) ∧
    ¬ NamedScanContract [1, 2] 3 .stopAtTail (.ok [1, 2, 3]) ∧
    NamedScanContract [1, 2] 3 .unsupportedScalar (.error .unsupportedScalar) :=
  ⟨rfl, rfl, rfl, (by intro h; cases h), rfl⟩

theorem zero_first (cap : ℕ) :
    ZeroFirstCheckedProductSpec cap [cap + 1, 2, 0] (some 0) ∧
    ¬ ZeroFirstCheckedProductSpec cap [cap + 1, 2, 0] none ∧
    ZeroFirstCheckedProductSpec cap [cap + 1] none ∧
    ZeroFirstCheckedProductSpec cap [cap] (some cap) := by
  simp [ZeroFirstCheckedProductSpec]; exact Eq.symm

theorem reversed_axes :
    extraColMajor [2, 3] [1, 0] = rowMajorOffset [3, 2] [0, 1] ∧
    extraColMajor [2, 3] [1, 0] ≠ rowMajorOffset [2, 3] [1, 0] := by
  exact ⟨hdf5_axis_reversal (dims := [2, 3]) (coords := [1, 0]) (offset := extraColMajor [2, 3])
    (fun _ _ => rfl) (.cons (by decide) (.cons (by decide) .nil)), by decide⟩

theorem competing_defects :
    PublicHeaderDecision .mpiV1 1 1 .incomplete .incompleteFile ∧
    ¬ PublicHeaderDecision .mpiV1 1 1 .incomplete .unsupportedScalar ∧
    PublicHeaderDecision .mpiV1 1 1 .invalid .invalidFile ∧
    PublicHeaderDecision .chunked 1 1 .incomplete .unsupportedScalar ∧
    PublicHeaderDecision .chunked 5 4 .incomplete .invalidFile ∧
    PublicHeaderDecision .parallelHdf5 1 1 .incomplete .unsupportedScalar ∧
    PublicHeaderDecision .serialHdf5 1 1 .incomplete .unsupportedScalar ∧
    PublicHeaderDecision .serialHdf5 5 4 .incomplete .incompleteFile ∧
    PublicHeaderDecision .parallelHdf5 99 4 .invalid .metadataMismatch ∧
    PublicHeaderDecision .namedMpi 1 1 .incomplete .stopAtTail ∧
    PublicHeaderDecision .namedMpi 1 1 .committed .unsupportedScalar := by
  unfold PublicHeaderDecision PublicScalarDecoder ScalarDecoderContract
  decide

theorem commit_errors :
    MpiFileContract none .incomplete (some .incompleteFile) ∧
    CommitContract .parallelHdf5 .incomplete (some .incompleteFile) ∧
    CommitContract .serialHdf5 .invalid (some .invalidFile) ∧
    CommitContract .mpiV1Catalog .incomplete (some .malformedHeader) ∧
    CommitContract .strictNamedTail .incomplete (some .invalidTail) ∧
    CommitContract .strictNamedTail .invalid (some .invalidTail) ∧
    CommitContract .mpiV1Catalog .invalid (some .malformedHeader) ∧
    ¬ CommitContract .mpiV1Catalog .invalid (some .invalidFile) ∧
    MpiFileContract (some .trailingBytes) .committed (some .invalidFile) ∧
    MpiFileContract (some .shortPrefix) .incomplete (some .invalidFile) ∧
    MpiFileContract (some .truncatedHeader) .incomplete (some .incompleteFile) ∧
    ¬ MpiFileContract (some .truncatedHeader) .incomplete (some .invalidFile) ∧
    MpiFileContract (some .truncatedPayload) .incomplete (some .incompleteFile) ∧
    ¬ MpiFileContract (some .truncatedPayload) .committed none ∧
    ¬ CommitContract .mpiV1 .invalid (some .incompleteFile) := by
  unfold MpiFileContract CommitContract; decide

theorem short_chunked_prefix :
    PublicChunkedFile 95 (some .shortPrefix) .invalid (some .collectivePrecondition) ∧
    ¬ PublicChunkedFile 95 (some .shortPrefix) .invalid (some .invalidFile) ∧
    PublicChunkedFile 96 (some .truncatedHeader) .invalid (some .invalidFile) ∧
    PublicChunkedFile 96 none .incomplete (some .invalidFile) ∧
    PublicChunkedFile 96 none .committed none := by
  unfold PublicChunkedFile ChunkedFileContract; decide

private def splitAxis (axis : Fin 2) (n : ℕ) (hn : 0 < n) : PencilDist 2 1 where
  globalShape _ := 6
  grid _ := n
  decomp _ := axis
  decomp_inj := fun _ _ _ => Subsingleton.elim _ _
  axisPart _ := remFirstPartition1D 6 n hn

private def writer := splitAxis 0 2 (by decide)
private def reader := splitAxis 1 3 (by decide)
private def field (g : Fin 2 → ℕ) (i : Fin [2, 3].prod) := g 0 + 6 * (g 1 + 6 * i.val)

theorem cross_grid : writer.grid 0 ≠ reader.grid 0 ∧ writer.decomp 0 ≠ reader.decomp 0 ∧
    LogicalPersistenceRoundTrip writer reader [2, 3] [2, 3] (fun _ => field) (fun _ => field) ∧
    ¬ LogicalPersistenceRoundTrip writer reader [2, 3] [2, 3] (fun _ => field)
      (fun _ g i => field g i + 1) := by
  refine ⟨by decide, by decide, ⟨rfl, rfl, fun _ _ _ _ _ _ _ _ => rfl⟩, ?_⟩
  intro h
  have owned : writer.Owns (fun _ => 1) (fun _ => 5) :=
    ⟨fun _ => Nat.lt_succ_self 1, fun _ => Nat.lt_succ_self 5,
      fun _ => ⟨by change 3 ≤ 5; decide, Nat.lt_succ_self 5⟩⟩
  obtain ⟨_, _, _, bad⟩ := logical_readback h owned
    ⟨[1, 2], .cons (by decide) (.cons (by decide) .nil)⟩
  exact Nat.succ_ne_self _ bad

theorem serial_shape :
    LogicalPersistenceRoundTrip writer (serialDist writer.globalShape) [2, 3] [2, 3]
      (fun _ => field) (fun _ => field) ∧
    ¬ LogicalPersistenceRoundTrip writer (serialDist writer.globalShape) [2, 3] [3, 2]
      (fun _ => field) (fun _ _ _ => 0) ∧
    ¬ LogicalPersistenceRoundTrip writer (serialDist (fun _ => 0)) [] []
      (fun _ _ _ => 0) (fun _ _ _ => 0) := by
  refine ⟨⟨rfl, rfl, fun _ _ _ _ _ _ _ _ => rfl⟩, fun h => absurd h.2.1 (by decide), ?_⟩
  intro h; exact absurd (congrFun h.1 0) (by decide)

private def chunks : ChunkedLayout 2 1 2 :=
  ⟨writer.globalShape, [], writer.grid, fun r _ => r.val, writer.decomp, Equiv.refl _⟩

theorem chunked_no_repartition :
    let slices := fun r : Fin 2 => List.replicate 18 r.val
    ChunkedPersistenceContract chunks chunks slices slices ∧
    ¬ ChunkedPersistenceContract chunks { chunks with decomp := reader.decomp } slices slices ∧
    ¬ ChunkedPersistenceContract chunks { chunks with rankCoord := fun r _ => 1 - r.val }
      slices slices ∧
    ¬ ChunkedPersistenceContract chunks { chunks with perm := Equiv.swap 0 1 } slices slices ∧
    ¬ ChunkedPersistenceContract chunks chunks slices (fun r => List.replicate 18 (1 - r.val)) := by
  intro slices
  refine ⟨⟨rfl, fun _ => rfl⟩, ?_, ?_, ?_, ?_⟩
  · intro h; exact cross_grid.2.1 (congrArg (fun a => a.decomp 0) h.1)
  · intro h; exact Nat.zero_ne_one (congrArg (fun a => a.rankCoord 0 0) h.1)
  · intro h; exact Fin.zero_ne_one (congrArg (fun a => a.perm 0) h.1)
  · intro h; exact absurd (congrArg List.head? (h.2 1)) (by decide)

theorem chunked_layout_errors :
    let src := fun r : Fin 2 => List.replicate 18 r.val
    let moved := { chunks with rankCoord := fun r _ => 1 - r.val }
    let changed := { chunks with decomp := reader.decomp }
    ChunkedReadContract chunks chunks true src src none ∧
    ChunkedReadContract chunks chunks false src src (some .invalidFile) ∧
    ChunkedReadContract chunks moved true src src (some .invalidFile) ∧
    ChunkedReadContract chunks { chunks with grid := fun _ => 3 } true src src (some .invalidFile) ∧
    ChunkedReadContract chunks changed true src src (some .collectivePrecondition) ∧
    ¬ ChunkedReadContract chunks changed true src src none ∧
    ¬ ChunkedReadContract chunks changed true src src (some .invalidFile) := by
  intro src moved changed
  have ne : chunks ≠ changed := fun h => cross_grid.2.1 (congrArg (fun a => a.decomp 0) h)
  have remap : chunks.rankCoord ≠ moved.rankCoord :=
    fun h => Nat.zero_ne_one (congrFun (congrFun h 0) 0)
  have grid : chunks.grid ≠ (fun _ => 3) := fun h => absurd (congrFun h 0) (by decide)
  simp [ChunkedReadContract, ChunkedPersistenceContract, remap, ne, grid,
    show changed.grid = chunks.grid from rfl, show changed.rankCoord = chunks.rankCoord from rfl]

theorem raw_components :
    let raw := RawReadContract [] 1 .big 2 2 id [99, 2, 1, 4, 3, 88]
    raw (fun _ c j => if c = 0 then (if j = 0 then 1 else 2) else (if j = 0 then 3 else 4)) ∧
    ¬ raw (fun _ _ _ => 3) := by
  intro raw
  constructor
  · refine ⟨by decide, by decide, by decide, fun p => ⟨_, rfl, ?_⟩⟩
    intro c j
    have h : (extraEquiv [] p).val = 0 := Nat.eq_zero_of_le_zero
      (Nat.le_of_lt_succ (show (extraEquiv [] p).val < 1 from (extraEquiv [] p).isLt))
    simp only [h]; fin_cases c <;> fin_cases j <;> rfl
  · intro h
    obtain ⟨bytes, eq, bad⟩ := h.2.2.2 ⟨[], .nil⟩
    change _ = bytes at eq
    subst bytes
    have := bad 0 0
    contradiction

theorem raw_column_major :
    let file : List UInt8 := [9, 1, 2, 3, 4, 5, 6, 8]
    let decode := fun bytes : Fin 1 → Fin 1 → UInt8 => bytes 0 0
    let read := fun p : Extra [2, 3] => file[1 + (extraEquiv [2, 3] p).val]?.getD 0
    RawReadContract [2, 3] 1 .little 1 1 decode file read ∧
    ¬ RawReadContract [2, 3] 0 .little 1 1 decode file read ∧
    ¬ RawReadContract [2, 3] 1 .little 1 1 decode [9, 1, 2, 3, 4, 5] read := by
  intro file decode read
  refine ⟨⟨by decide, by decide, by decide, ?_⟩, ?_, fun h => absurd h.2.2.1 (by decide)⟩
  · intro p
    refine ⟨fun _ _ => read p, rfl, ?_⟩
    intro c j
    have bound : 1 + (extraEquiv [2, 3] p).val < file.length := by
      have h : (extraEquiv [2, 3] p).val < 6 := (extraEquiv [2, 3] p).isLt
      change 1 + _ < 8; omega
    fin_cases c; fin_cases j
    simp only [read, Nat.mul_one, Nat.add_zero, List.getElem?_eq_getElem bound]
    rfl
  · intro h
    obtain ⟨bytes, eq, index⟩ := h.2.2.2 ⟨[0, 0], .cons (by decide) (.cons (by decide) .nil)⟩
    have value : (1 : UInt8) = bytes 0 0 := eq
    have first : (9 : UInt8) = bytes 0 0 := Option.some.inj (index 0 0)
    exact absurd (value.trans first.symm) (by decide)

theorem filter_values : Hdf5FilterInvariance (fun _ => True) id (fun _ (n : ℕ) => n) ∧
    ¬ Hdf5FilterInvariance (fun _ => True) id (fun _ (n : ℕ) => n + 1) := by
  exact ⟨fun _ _ _ => rfl, fun h => Nat.one_ne_zero (h ⟨some [2], true, some 5⟩ trivial 0)⟩

theorem publication :
    ExclusiveCreateContract none (some 1) true ∧
    ExclusiveCreateContract none (some 1) false ∧
    ExclusiveCreateContract (some 1) (some 1) false ∧
    ¬ ExclusiveCreateContract (some 1) (some 2) true ∧
    ReadErrorPreservesDestination (.error 7) [1, 2] [1, 2] ∧
    ¬ ReadErrorPreservesDestination (.error 7) [1, 2] [1, 3] := by
  exact ⟨⟨by simp, fun _ => rfl⟩, ⟨by simp, by simp⟩,
    ⟨fun _ _ => ⟨rfl, rfl⟩, by simp⟩, (fun h => by cases (h.1 _ rfl).1),
    fun _ _ => rfl, fun h => absurd (h _ rfl) (by decide)⟩

theorem descriptor_boundary :
    DescriptorAgreement .single (fun r : Fin 2 => r.val)
      (fun _ => .rejectBefore .fileOpen .collectiveDescriptorMismatch) ∧
    DescriptorAgreement .session (fun r : Fin 2 => r.val)
      (fun _ => .rejectBefore .memberAccess .collectiveDescriptorMismatch) ∧
    ¬ DescriptorAgreement .session (fun r : Fin 2 => r.val) (fun _ => .proceed) ∧
    DescriptorAgreement .single (fun _ : Fin 2 => 5) (fun _ => .proceed) := by
  simp [DescriptorAgreement, Agrees, CollectiveAgree, Fin.forall_fin_two, Access.boundary]

theorem key_errors :
    let sizes := fun r : Fin 2 => if r = 0 then [65] else [65, 66]
    let bytes := fun r : Fin 2 => if r = 0 then [65] else [66]
    KeyAgreement (.flatName .single) sizes
      (fun _ => .rejectBefore .fileOpen .collectiveDescriptorMismatch) ∧
    KeyAgreement (.flatName .session) sizes
      (fun _ => .rejectBefore .memberAccess .collectiveDescriptorMismatch) ∧
    ¬ KeyAgreement (.flatName .session) sizes
      (fun _ => .rejectBefore .memberAccess .collectivePrecondition) ∧
    KeyAgreement (.flatName .single) bytes
      (fun _ => .rejectBefore .fileOpen .collectivePrecondition) ∧
    ¬ KeyAgreement (.flatName .single) bytes
      (fun _ => .rejectBefore .fileOpen .collectiveDescriptorMismatch) ∧
    KeyAgreement .hdf5Group sizes
      (fun _ => .rejectBefore .memberAccess .collectivePrecondition) ∧
    KeyAgreement (.flatName .session) (fun _ : Fin 2 => [65]) (fun _ => .proceed) := by
  simp [KeyAgreement, Agrees, CollectiveAgree, Fin.forall_fin_two, Access.boundary]

theorem byte_boundary :
    PublicPayloadByteLimit (fun _ : Fin 2 => .raw 2147483647)
      (fun _ => .proceed) ∧
    ¬ PublicPayloadByteLimit (fun _ : Fin 2 => .single 2147483648)
      (fun _ => .proceed) ∧
    PublicPayloadByteLimit (fun _ : Fin 2 => .named 2147483648)
      (fun _ => .rejectBefore .packingOrStaging .sizeLimit) ∧
    PublicPayloadByteLimit (fun _ : Fin 2 => .chunked 2147483648)
      (fun _ => .rejectBefore .packingOrStaging .sizeLimit) ∧
    PublicPayloadByteLimit (fun _ : Fin 2 => .sessionRecord 2147483648)
      (fun _ => .rejectBefore .packingOrStaging .sizeLimit) := by
  simp [PublicPayloadByteLimit, PayloadByteLimitContract, MpiPayload.localBytes, PublicMpiByteLimit]

theorem combined_limit :
    let payload := fun r : Fin 2 => MpiPayload.collection 2 (if r = 0 then 0 else 6)
    let rejected := Gate.rejectBefore .packingOrStaging .sizeLimit
    PayloadByteLimitContract 10 payload (fun _ => rejected) ∧
    ¬ PayloadByteLimitContract 10 payload (fun r => if r = 0 then .proceed else rejected) := by
  simp [PayloadByteLimitContract, MpiPayload.localBytes, Fin.forall_fin_two, Fin.exists_fin_two]

theorem metadata_mixed :
    let ok := fun r : Fin 2 => decide (r = 0)
    let errors := fun r : Fin 2 => if r = 0 then none else some Failure.invalidFile
    MixedHdf5MetadataContract .metadataMismatch ok errors (fun _ => some .metadataMismatch) ∧
    ¬ MixedHdf5MetadataContract .metadataMismatch ok errors errors ∧
    MixedHdf5MetadataContract .metadataMismatch (fun _ => true) errors (fun _ => none) ∧
    MixedHdf5MetadataContract .metadataMismatch (fun _ => false) errors
      (fun r => if r = 0 then some .metadataMismatch else some .invalidFile) ∧
    ¬ MixedHdf5MetadataContract .metadataMismatch (fun _ => false) errors
      (fun _ => some .metadataMismatch) := by
  simp [MixedHdf5MetadataContract, Fin.forall_fin_two, Fin.exists_fin_two]

end Persistence

end PencilSpecTests.Persistence
