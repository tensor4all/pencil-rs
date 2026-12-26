import PencilSpecTests.Fixtures

namespace PencilSpecTests.DistributedIoAndTranspose

open PencilSpec.Spec.Array.Distribution
open PencilSpec.Spec.Array.Remap
open PencilSpec.Spec.Array.Transpose
open PencilSpec.Spec.Array.Collectives
open PencilSpec.Spec.Array.ArrayOps
open PencilSpec.Spec.Array.ArrayConstruction
open PencilSpec.Spec.Fft.FftApi
open PencilSpecTests.Fixtures

open PencilSpec.Spec.Io.IoPersistence PencilSpec.Spec.Array.Collectives

/-! ## pencil-io pre-agreement and catalog scalar contracts -/

private def primaryAgreed : Fin 2 → PrimaryDescriptorInput Nat := fun _ => ⟨7, true, true, 104, 9, true⟩

private theorem primary_agreement_reduction :
    DescriptorAgreement .single (fun r => (primaryAgreed r).payload) (fun _ => .proceed) := by
  have hOp : Agrees (fun r => (primaryAgreed r).operation) := by
    simp [Agrees, CollectiveAgree, primaryAgreed]
  have hValid : ∀ r, (primaryAgreed r).osBytesOk = true ∧ (primaryAgreed r).hasNoNul = true := by
    intro r; simp [primaryAgreed]
  have hLen : Agrees (fun r => (primaryAgreed r).byteLen) ∧
      ∀ r, (primaryAgreed r).byteLen ≤ PublicPerRankDescriptorMax :=
    ⟨by simp [Agrees, CollectiveAgree, primaryAgreed],
      fun r => by simp [primaryAgreed, PublicPerRankDescriptorMax]⟩
  apply (fullDescriptorAgreement_reduces_to_descriptorAgreement .single primaryAgreed
    (fun _ => .proceed) hOp hValid hLen (by decide) (fun _ => rfl)).mp
  exact ⟨fun _ => .proceed, fun r => by
    simp [fullDescriptorGate, primaryAgreed, PrimaryDescriptorInput.localError,
      PrimaryDescriptorInput.header, Agrees, CollectiveAgree,
      PublicPerRankDescriptorMax, PublicTotalDescriptorMax], fun _ => rfl⟩

private def mixedPrimary : Fin 2 → PrimaryDescriptorInput Nat :=
  twoRank ⟨7, true, true, 104, 9, true⟩ ⟨7, true, false, 104, 9, true⟩

private theorem mixed_primary_preflight :
    FullDescriptorAgreementContract .single mixedPrimary
      (twoRank (.rejectBefore .fileOpen .collectiveDescriptorMismatch) (.rejectBefore .fileOpen .invalidPath)) := by
  intro r
  fin_cases r <;> simp [fullDescriptorGate, mixedPrimary, PrimaryDescriptorInput.localError,
    PrimaryDescriptorInput.header, Agrees, CollectiveAgree, Access.boundary, PublicPerRankDescriptorMax]

private def heterogeneousPrimary : Fin 2 → PrimaryDescriptorInput Nat :=
  twoRank ⟨7, false, true, 104, 9, true⟩ ⟨7, true, true, 65537, 9, true⟩

private theorem heterogeneous_primary_errors :
    FullDescriptorAgreementContract .single heterogeneousPrimary
      (twoRank (.rejectBefore .fileOpen .invalidPath) (.rejectBefore .fileOpen .sizeLimit)) := by
  intro r
  fin_cases r <;> simp [fullDescriptorGate, heterogeneousPrimary, PrimaryDescriptorInput.localError,
    PrimaryDescriptorInput.header, Agrees, CollectiveAgree, Access.boundary, PublicPerRankDescriptorMax]

private def allocationFailurePrimary : Fin 2 → PrimaryDescriptorInput Nat :=
  twoRank ⟨7, true, true, 104, 9, true⟩ ⟨7, true, true, 104, 9, false⟩

private theorem primary_gather_reservation_failure :
    FullDescriptorAgreementContract .single allocationFailurePrimary
      (twoRank (.rejectBefore .fileOpen .collectivePrecondition) (.rejectBefore .fileOpen .allocationFailed)) := by
  intro r
  fin_cases r <;> simp [fullDescriptorGate, allocationFailurePrimary,
    PrimaryDescriptorInput.localError, PrimaryDescriptorInput.header, Agrees, CollectiveAgree,
    Access.boundary, PublicPerRankDescriptorMax, PublicTotalDescriptorMax]

private def mixedOptions : Fin 2 → OptionsControlInput Nat :=
  twoRank ⟨some 1, true, true, 3, true⟩ ⟨none, true, true, 3, true⟩

private theorem mixed_options_preflight :
    OptionsControlAgreementContract mixedOptions
      (twoRank (.rejectBefore .fileOpen .collectivePrecondition) (.rejectBefore .fileOpen .sizeLimit)) := by
  intro r
  fin_cases r <;> simp [optionsControlGate, mixedOptions, OptionsControlInput.localError,
    PublicPerRankDescriptorMax]

private def mismatchPathBytes : List UInt8 := List.replicate 520 97
private def mismatchPathBytes' : List UInt8 :=
  List.replicate 515 97 ++ (98 : UInt8) :: List.replicate 4 97
private def mismatchedCatalogPaths : Fin 2 → CatalogPathInput :=
  Fin.cases ⟨1, some mismatchPathBytes⟩ (fun _ => ⟨1, some mismatchPathBytes'⟩)

private theorem replicate_bytes_valid (bs : List UInt8)
    (hlen : bs.length ≤ PublicPerRankDescriptorMax) (hne : bs ≠ []) (h0 : (0 : UInt8) ∉ bs) :
    CatalogPathInput.valid ⟨1, some bs⟩ = true := by
  have noNul : bs.contains 0 = false := by
    cases h : bs.contains 0 with
    | false => rfl
    | true => exact False.elim (h0 (List.contains_iff_mem.mp h))
  change (!bs.isEmpty && bs.length ≤ PublicPerRankDescriptorMax && !bs.contains 0) = true
  rw [List.isEmpty_eq_false_iff.mpr hne, noNul]
  simp [hlen]

private theorem mismatched_catalog_paths_rejected :
    CatalogPathAgreementContract mismatchedCatalogPaths
      (fun _ => .rejectBefore .fileOpen .collectiveDescriptorMismatch) ∧
    ¬ ChunkedByteAgreement (catalogPathValues mismatchedCatalogPaths) ∧
    (ChunkedByteAgreement (catalogPathValues mismatchedCatalogPaths) ↔
      Agrees (catalogPathValues mismatchedCatalogPaths)) := by
  have bytesNe : mismatchPathBytes ≠ mismatchPathBytes' := fun eq => by
    have hmem : (98 : UInt8) ∈ mismatchPathBytes := eq ▸ List.mem_append_right _ List.mem_cons_self
    simp only [mismatchPathBytes, List.mem_replicate] at hmem; norm_num at hmem
  have length0 : mismatchPathBytes.length = 520 := by simp only [mismatchPathBytes, List.length_replicate]
  have length1 : mismatchPathBytes'.length = 520 := by
    simp only [mismatchPathBytes', List.length_append, List.length_cons, List.length_replicate]
  have noChunk : ¬ ChunkedByteAgreement (catalogPathValues mismatchedCatalogPaths) := fun h =>
    bytesNe (((chunkedByteAgrees_iff_agrees _).mp h).mp rfl 0 (Finset.mem_univ _) 1 (Finset.mem_univ _))
  have ops : Agrees (fun r => (mismatchedCatalogPaths r).operation) := by
    simp only [Agrees, CollectiveAgree, true_iff]; intro r _ s _; fin_cases r <;> fin_cases s <;> rfl
  have valid : ∀ r, (mismatchedCatalogPaths r).valid = true := fun r => by
    fin_cases r
    · exact replicate_bytes_valid _ (by rw [length0]; decide) (fun h => by simp [h] at length0)
        (by simp only [mismatchPathBytes, List.mem_replicate]; norm_num)
    · exact replicate_bytes_valid _ (by rw [length1]; decide) (fun h => by simp [h] at length1)
        (by simp only [mismatchPathBytes', List.mem_append, List.mem_replicate, List.mem_cons]; norm_num)
  have lengths : Agrees (fun r => (catalogPathValues mismatchedCatalogPaths r).length) := by
    have hlen : ∀ r, (catalogPathValues mismatchedCatalogPaths r).length = 520 := fun r => by
      fin_cases r; exact length0; exact length1
    simp only [Agrees, CollectiveAgree, true_iff]; intro r _ s _; rw [hlen r, hlen s]
  exact ⟨fun r => by simp [catalogPathGate, ops, valid, lengths, noChunk], noChunk,
    chunkedByteAgrees_iff_agrees _⟩

private def exactLimitPrimary : Fin 1024 → PrimaryDescriptorInput Nat :=
  fun _ => ⟨7, true, true, 65536, 9, true⟩

private theorem exact_descriptor_limits_pass :
    FullDescriptorAgreementContract .single exactLimitPrimary (fun _ => .proceed) := by
  intro r
  simp [fullDescriptorGate, exactLimitPrimary, PrimaryDescriptorInput.localError,
    PrimaryDescriptorInput.header, Agrees, CollectiveAgree, PublicPerRankDescriptorMax,
    PublicTotalDescriptorMax]

private def totalLimitExceededPrimary : Fin 1613 → PrimaryDescriptorInput Nat :=
  fun _ => ⟨7, true, true, 41605, 9, true⟩

private theorem total_descriptor_limit_rejects :
    FullDescriptorAgreementContract .single totalLimitExceededPrimary
      (fun _ => .rejectBefore .fileOpen .sizeLimit) := by
  intro r
  simp [fullDescriptorGate, totalLimitExceededPrimary, PrimaryDescriptorInput.localError,
    PrimaryDescriptorInput.header, Agrees, CollectiveAgree, Access.boundary,
    PublicPerRankDescriptorMax, PublicTotalDescriptorMax]

private def primary1025Ranks : Fin 1025 → PrimaryDescriptorInput Nat :=
  fun _ => ⟨7, true, true, 65536, 9, true⟩

private theorem primary_1025_rank_total_limit_rejects :
    FullDescriptorAgreementContract .single primary1025Ranks
      (fun _ => .rejectBefore .fileOpen .sizeLimit) := by
  intro r
  simp [fullDescriptorGate, primary1025Ranks, PrimaryDescriptorInput.localError,
    PrimaryDescriptorInput.header, Agrees, CollectiveAgree, Access.boundary,
    PublicPerRankDescriptorMax, PublicTotalDescriptorMax]

private def largePathBytes : List UInt8 := List.replicate 65536 97
private def largeCatalogPath : Fin 1025 → CatalogPathInput :=
  fun _ => ⟨1, some largePathBytes⟩

private theorem large_path_is_valid :
    CatalogPathInput.valid ⟨1, some largePathBytes⟩ = true := by
  have hlen : largePathBytes.length = 65536 := by
    simp only [largePathBytes, List.length_replicate]
  exact replicate_bytes_valid largePathBytes
    (by rw [hlen]; decide)
    (fun h => by simp [h] at hlen)
    (by simp only [largePathBytes, List.mem_replicate]; norm_num)

private theorem large_catalog_path_has_no_total_cap :
    CatalogPathAgreementContract largeCatalogPath (fun _ => .proceed) := by
  have ops : Agrees (fun r => (largeCatalogPath r).operation) := by
    simp [Agrees, CollectiveAgree, largeCatalogPath]
  have valid : ∀ r, (largeCatalogPath r).valid = true := by
    intro r
    simpa [largeCatalogPath] using large_path_is_valid
  have lengths : Agrees (fun r => (catalogPathValues largeCatalogPath r).length) := by
    simp [Agrees, CollectiveAgree, catalogPathValues, largeCatalogPath]
  have bytes : Agrees (catalogPathValues largeCatalogPath) := by
    simp [Agrees, CollectiveAgree, catalogPathValues, largeCatalogPath]
  have chunks : ChunkedByteAgreement (catalogPathValues largeCatalogPath) :=
    (chunkedByteAgrees_iff_agrees _).2 bytes
  intro r
  simp [catalogPathGate, ops, valid, lengths, chunks]

private theorem options_local_error_precedence :
    OptionsControlInput.localError ⟨none, false, false, 0, true⟩ = some .sizeLimit ∧
    OptionsControlInput.localError ⟨some 1, false, false, 0, true⟩ = some .allocationFailed ∧
    OptionsControlInput.localError ⟨some 1, true, false, 0, true⟩ = some .invalidInput := by
  decide

private def embeddedNulCatalogPaths : Fin 2 → CatalogPathInput :=
  twoRank ⟨1, some [97]⟩ ⟨1, some [97, 0, 98]⟩

private theorem embedded_nul_catalog_path_asymmetry :
    CatalogPathAgreementContract embeddedNulCatalogPaths
      (twoRank (.rejectBefore .fileOpen .collectiveDescriptorMismatch) (.rejectBefore .fileOpen .invalidPath)) ∧
    ¬ CatalogPathAgreementContract embeddedNulCatalogPaths
      (fun _ => .rejectBefore .fileOpen .invalidPath) := by
  refine ⟨fun r => by fin_cases r <;> simp [catalogPathGate, embeddedNulCatalogPaths,
      CatalogPathInput.valid, Agrees, CollectiveAgree, PublicPerRankDescriptorMax],
    fun hall => by have h0 := hall 0; simp [catalogPathGate, embeddedNulCatalogPaths,
      CatalogPathInput.valid, Agrees, CollectiveAgree, PublicPerRankDescriptorMax] at h0⟩

private def optionsLengthMismatch : Fin 2 → OptionsControlInput Nat :=
  twoRank ⟨some 1, true, true, 0, true⟩ ⟨some 2, true, true, 0, true⟩

private theorem options_length_stage_rejects :
    OptionsControlAgreementContract optionsLengthMismatch
      (fun _ => .rejectBefore .fileOpen .collectiveDescriptorMismatch) := by
  intro r
  fin_cases r <;> simp [optionsControlGate, optionsLengthMismatch, OptionsControlInput.localError,
    Agrees, CollectiveAgree, PublicPerRankDescriptorMax]

private def optionsTotalLimitExceeded : Fin 1025 → OptionsControlInput Nat := fun _ => ⟨some 65536, true, true, 0, true⟩

private theorem options_total_limit_rejects :
    OptionsControlAgreementContract optionsTotalLimitExceeded
      (fun _ => .rejectBefore .fileOpen .sizeLimit) := by
  intro r
  simp [optionsControlGate, optionsTotalLimitExceeded, OptionsControlInput.localError,
    Agrees, CollectiveAgree, PublicPerRankDescriptorMax, PublicTotalDescriptorMax]

theorem pre_agreement_descriptor_gates :
    Gate.proceed.toPreAgreement = some .proceed ∧
    (Gate.rejectBefore .fileOpen .invalidFile).toPreAgreement = none ∧
    CatalogPathInput.valid ⟨1, none⟩ = false ∧
    CatalogPathInput.valid ⟨1, some []⟩ = false ∧
    CatalogPathInput.valid ⟨1, some [97]⟩ = true ∧
    CatalogPathInput.valid ⟨1, some [97, 0, 98]⟩ = false ∧
    PublicPerRankDescriptorMax = 65536 ∧ PublicTotalDescriptorMax = 67108864 ∧
    PublicAgreementChunkBytes = 512 ∧ 1613 * 41605 = PublicTotalDescriptorMax + 1 ∧
    1025 * 65536 = 67174400 ∧
    PrimaryDescriptorInput.localError ⟨7, true, false, 65537, 0, true⟩ = some .invalidPath := by
  decide

theorem catalog_scalar_contracts :
    (∀ k ∈ ([.mpiV1, .chunked, .namedMpiPath, .namedMpiSession, .parallelHdf5, .hdf5Session] : List CatalogKind),
      CatalogScalarContract k 5 4 true .accept ∧
      CatalogScalarContract k 1 1 true .unsupportedScalar ∧
      CatalogScalarContract k 0 4 true
        (match k with
         | .mpiV1 => .malformedType
         | .chunked => .invalidFile
         | .namedMpiPath | .namedMpiSession => .invalidTail
         | .parallelHdf5 | .hdf5Session => .collectivePrecondition)) ∧
    (let cap := 2 ^ 64 - 1
     ∀ r ∈ ([(.namedMpiPath, [], [cap, 2, 0], 40, 0, 1, 1, true, .invalidTail),
             (.namedMpiPath, [], [0, cap, 2], 40, 0, 1, 1, true, .unsupportedScalar),
             (.namedMpiSession, [[97]], [1], 24, 1, 1, 1, true, .invalidTail),
             (.namedMpiPath, [], [1], 24, 1, 1, 1, true, .unsupportedScalar),
             (.namedMpiPath, [], [1], 24, 2, 1, 2, true, .invalidTail),
             (.namedMpiPath, [], [1], 24, 0, 1, 1, true, .invalidTail),
             (.namedMpiPath, [], [1], 24, 1, 1, 1, false, .invalidTail)] :
       List (CatalogKind × List (List UInt8) × List Nat × Nat × Nat × Nat × Nat × Bool × CatalogScalarOutcome)),
      NamedCatalogRecordContract r.1 cap true true r.2.1 [97] r.2.2.1 []
        r.2.2.2.1 r.2.2.2.2.1 r.2.2.2.2.2.1 r.2.2.2.2.2.2.1 r.2.2.2.2.2.2.2.1 r.2.2.2.2.2.2.2.2) ∧
    PublicScalarDecoder .mpiV1 0 4 false .invalidFile ∧
    PublicScalarDecoder .namedMpi 0 4 true .stopAtTail ∧
    PublicScalarDecoder .parallelHdf5 0 4 false .metadataMismatch ∧
    PublicScalarDecoder .chunked 0 4 false .invalidFile := by
  norm_num [List.forall_mem_cons, CatalogScalarContract, CatalogKind.format, PublicScalarCodes,
    PublicScalarDecoder, ScalarDecoderContract, NamedCatalogRecordContract,
    namedCatalogRecordValid, checkedPrefixProduct, PublicPerRankDescriptorMax,
    PublicTotalDescriptorMax]

private def twoRankLocal : Fin 2 → Except String Nat := twoRank (.error "rank-local") (.ok 5)
private def twoRankAgreed : Fin 2 → Except String Nat := agreePreflightWithPeer Finset.univ "peer" twoRankLocal
private def allRanksFail : Fin 2 → Except String Nat := twoRank (.error "zero") (.error "one")
private def allRanksFailAgreed : Fin 2 → Except String Nat := agreePreflightWithPeer Finset.univ "peer" allRanksFail
private def clobberedAllRanks : Fin 2 → Except String Nat := fun _ => .error "peer"
private def mixedCollectiveGate : Fin 2 → Except String Unit := twoRank (.ok ()) (.error "peer")
private def mixedCollectiveResult : Fin 2 → Except String Nat := twoRank (.ok 7) (.error "peer")

private def preparationHeader : Fin 2 → Nat := fun _ => 9
private def preparationReady : Fin 2 → Bool := fun _ => false
private def preparationDescriptor : Fin 2 → Nat := fun _ => 1
private def preparationOutcome : Fin 2 → Except String Unit := fun _ => .error "preparation"

private def mismatchHeader : Fin 2 → Nat := fun rank => rank.val
private def mismatchOutcome : Fin 2 → Except String Unit := fun _ => .error "mismatch"

private theorem uniform_preparation_preflight :
    CollectivePreflightContract "mismatch" "preparation" "peer"
      preparationHeader preparationReady preparationDescriptor
      (fun _ => Except.ok ()) preparationOutcome := by
  classical
  simp [CollectivePreflightContract, CollectiveAgree, CollectiveAllValid,
    preparationHeader, preparationReady, preparationDescriptor, preparationOutcome]

private theorem uniform_descriptor_mismatch_preflight :
    CollectivePreflightContract "mismatch" "preparation" "peer"
      mismatchHeader (fun _ => true) (fun _ => 1)
      (fun _ => Except.ok ()) mismatchOutcome := by
  classical
  simp [CollectivePreflightContract, CollectiveAgree, CollectiveAllValid,
    mismatchHeader, mismatchOutcome]

theorem asymmetric_preflight :
    AsymmetricPreflightContract "peer" twoRankLocal twoRankAgreed ∧
    twoRankAgreed 0 = .error "rank-local" ∧ twoRankAgreed 1 = .error "peer" ∧
    AsymmetricPreflightContract "peer" allRanksFail allRanksFailAgreed ∧
    AsymmetricNormContract
      ⟨false, false, true⟩ (fun _ : Nat => (0 : NNReal)) [[]]
      (fun _ => (Except.ok () : Except String Unit))
      (fun _ => (Except.ok (.zero, some 0) : Except String (NormEdge × Option Real))) ∧
    AsymmetricMapReduceContract (fun x : Nat => x) (· + ·) 0 [[2, 3], []]
      (fun _ => (Except.ok () : Except String Unit))
      (fun _ => (Except.ok 5 : Except String Nat)) ∧
    ¬ AsymmetricCollectiveResult mixedCollectiveGate 7 mixedCollectiveResult ∧
    ¬ AsymmetricPreflightContract "peer" allRanksFail clobberedAllRanks ∧
    ¬ PreflightPreservesStateOnError twoRankAgreed (fun r => r.val) (fun _ => 99) := by
  refine ⟨agreePreflightWithPeer_satisfies_contract "peer" twoRankLocal, by decide, by decide,
    agreePreflightWithPeer_satisfies_contract "peer" allRanksFail,
    by simp [AsymmetricNormContract, AsymmetricCollectiveResult, normEdge, normSq, foldShards, foldMonoid, Except.map],
    by simp [AsymmetricMapReduceContract, AsymmetricCollectiveResult, foldShards, foldMonoid, Except.map],
    fun h => by have hs := h.1 0 1; simp [mixedCollectiveGate, Except.isOk, Except.toBool] at hs,
    fun h => ?_, fun h => ?_⟩
  · classical
    have hinv : CollectiveAllValid Finset.univ (fun r => (allRanksFail r).isOk) false := by
      simp [CollectiveAllValid, allRanksFail, Except.isOk, Except.toBool]
    have hzero := h.2 hinv 0
    simp [allRanksFail, clobberedAllRanks] at hzero
  · exact absurd (h 0 (by decide)) (by decide)

def oneDimensionalDecomposition : { f : Fin 1 → Fin 1 // Function.Injective f } :=
  ⟨fun _ => 0, fun _ _ _ => Subsingleton.elim _ _⟩

private def threeCycle : Equiv.Perm (Fin 3) :=
  match validatePermutation 3 [2, 0, 1] (by decide) with
  | .ok permutation => permutation
  | .error _ => Equiv.refl _

theorem axis_and_decomposition_priority :
    (validateSpatialAxis 2 2 = .error (.outOfBounds 2 2) ∧
      firstAxisError 3 [0, 0, 9] = some (.duplicate 0) ∧
      firstAxisError 3 [3, 0, 0] = some (.outOfBounds 3 3)) ∧
    (permute threeCycle (fun axis => axis.val + 10) 0 = 12 ∧
      permute threeCycle (fun axis => axis.val + 10) 1 = 10 ∧
      permute threeCycle (fun axis => axis.val + 10) 2 = 11) ∧
    inversePosition threeCycle 0 = 1 ∧ inversePosition threeCycle 1 = 2 ∧
    inversePosition threeCycle 2 = 0 ∧
    validateDecomposition 2 3 [9, 0, 0] (by decide) =
      .error (.invalidDecompositionRank 2 3) ∧
    (validateDecomposition 3 3 [2, 0, 1] (by decide)).isOk = true ∧
    completeProcessGrid (fun _ : Fin 1 => (0 : Fin 2)) (fun _ => 4) 1 = 1 ∧
    completeProcessCoords (fun _ : Fin 1 => (0 : Fin 2)) (fun _ => 4) 1 = 0 ∧
    validateExtraShape 5 [5, 2, 0] = some 0 ∧ validateExtraShape 5 [5, 2] = none := by
  decide

private def topoDifferentDimensions : Fin 2 → Nat := twoRank 1 2
private def topoDifferentDimensionGrids : Fin 2 → List Nat := twoRank [1] [1, 1]
private def topoGridFailure : Fin 2 → List Nat := twoRank [0] [1]
private def topoInconsistentGrids : Fin 2 → List Nat := twoRank [1, 2] [2, 1]

noncomputable def topoStageOne := topologyNewOutcome (ranks := 2) 100 10 true (fun _ => 1) 1 (fun _ => [1]) (fun _ => rfl)
noncomputable def topoStageTwo := topologyNewOutcome (ranks := 2) 100 10 false topoDifferentDimensions 1 topoDifferentDimensionGrids (by intro r; fin_cases r <;> rfl)
noncomputable def topoStageThree := topologyNewOutcome (ranks := 2) 100 10 false (fun _ => 0) 1 (fun _ => []) (fun _ => rfl)
noncomputable def topoStageFour := topologyNewOutcome (ranks := 2) 100 0 false (fun _ => 1) 1 (fun _ => [1]) (fun _ => rfl)
noncomputable def topoStageFive := topologyNewOutcome (ranks := 2) 100 10 false (fun _ => 1) 1 topoGridFailure (by intro r; fin_cases r <;> rfl)
noncomputable def topoStageSix := topologyNewOutcome (ranks := 2) 100 10 false (fun _ => 2) 2 topoInconsistentGrids (by intro r; fin_cases r <;> rfl)

theorem topology_construction_order :
    (∀ r, topoStageOne r = .error .interCommunicatorUnsupported) ∧
    (∀ r, topoStageTwo r = .error .inconsistentDimensions) ∧
    (∀ r, topoStageThree r = .error .zeroDimensions) ∧
    (∀ r, topoStageFour r = .error .dimCountOverflow) ∧
    topoStageFive 0 = .error (.localGrid (.zeroExtent 0)) ∧
    topoStageFive 1 = .error .collectivePreconditionFailed ∧
    (∀ r, topoStageSix r = .error .inconsistentProcessGrid) ∧
    TopologyNewError.toPublic .dimCountOverflow = .countOverflow ∧
    TopologyNewError.toPublic (.localGrid .countOverflow) = .countOverflow ∧
    subcommunicatorSizeOutcome 2 3 2 = .error (.axisOutOfBounds 2 2) ∧
    subcommunicatorSizeOutcome 2 (-1) 2 = .error (.axisOutOfBounds 2 2) ∧
    validateRankCoords 1 [2] [2] (by decide) =
      some (.coordinateOutOfBounds 0 2 2) ∧
    validateRankCoords 1 [2, 2] [0, 2] (by decide) =
      some (.coordinateOutOfBounds 1 2 2) ∧
    validateRankCoords 2 [4, 1] [3, 1] (by decide) = some .countOverflow ∧
    rankAtOutcome 10 [2] [1] (fun _ => 42) = .ok 42 := by
  classical
  simp [topoStageOne, topoStageTwo, topoStageThree, topoStageFour, topoStageFive, topoStageSix,
    topologyNewOutcome, topoDifferentDimensions, topoGridFailure,
    topoInconsistentGrids, CollectiveAgree, CollectiveAllValid, validateGridLocal,
    firstZeroAxis, TopologyNewError.toPublic, subcommunicatorSizeOutcome,
    validateRankCoords, validateRankCoordsAux, rankAtOutcome]

theorem pencil_construction_order :
    validatePencilNew 5 2 3 [0, 9] [0, 0, 9] (by decide) (by decide) =
      some (.invalidDimensionRelation 2 3) ∧
    validatePencilNew 100 2 2 [4, 6] [1, 0] (by decide) (by decide) = none ∧
    validatePencilNew 5 3 1 [5, 2, 0] [0] (by decide) (by decide) =
      some (.zeroGlobalExtent 2) ∧
    validatePencilNew 5 2 1 [5, 2] [2] (by decide) (by decide) =
      some .sizeOverflow ∧
    validatePencilNew 5 2 1 [5, 1] [2] (by decide) (by decide) =
      some (.invalidDecomposition (.outOfBounds 2 2)) ∧
    (validateDecomposition 2 2 [1, 0] (by decide)).isOk = true ∧
    defaultDecomposition 4 2 = [2, 3] ∧
    (pencilRangesAtOutcome 10 1 1 (fun _ => 1) [2] (by decide)
      oneDimensionalDecomposition [0] (by decide)).map (fun ranges => ranges 0) = .ok (0, 0) ∧
    (pencilRangesAtOutcome 10 1 1 (fun _ => 3) [2] (by decide)
      oneDimensionalDecomposition [1] (by decide)).map (fun ranges => ranges 0) = .ok (1, 3) ∧
    (pencilRangesAtOutcome 10 2 1 (fun axis => if axis.val = 0 then 3 else 7)
      [2] (by decide) (show { f : Fin 1 → Fin 2 // Function.Injective f } from
        ⟨fun _ => (0 : Fin 2), fun _ _ _ => Subsingleton.elim _ _⟩) [0] (by decide)).map
      (fun ranges => ranges 1) = .ok (0, 7) ∧
    pencilRangesAtOutcome 10 1 1 (fun _ => 3) [2] (by decide)
      oneDimensionalDecomposition [2] (by decide) =
        .error (.topology (.coordinateOutOfBounds 0 2 2)) ∧
    pencilNewPermutedOutcome 100 10 2 1 [4, 6] [0] (by decide) (by decide)
      [1] [0] (by decide) (by decide) = none ∧
    pencilNewOutcome 100 10 2 1 [4, 6] [0] (by decide) (by decide)
      [1] [0] (by decide) (by decide) = none ∧
    pencilNewDefaultOutcome 100 10 2 1 [4, 6] (by decide)
      [1] [0] (by decide) (by decide) = none ∧
    pencilReconfiguredOutcome 100 10 2 1 [4, 6] [0] (by decide) (by decide)
      [1] [0] (by decide) (by decide) = none := by
  decide

private def transposeThreePeers : List PeerSpatialSegment := [⟨3, 3, 0, 0⟩, ⟨3, 3, 3, 3⟩, ⟨1, 1, 6, 6⟩]
private def transposeAsymmetricPeers : List PeerSpatialSegment := [⟨1, 2, 0, 0⟩, ⟨3, 1, 1, 2⟩]
private def transposeReceiveOverflowPeers : List PeerSpatialSegment := [⟨1, 4, 0, 0⟩]
private def transposeAccumulationOverflowPeers : List PeerSpatialSegment := [⟨3, 3, 0, 0⟩, ⟨3, 3, 0, 0⟩, ⟨3, 3, 0, 0⟩]
private def transposeLargeTotalPeers : List PeerSpatialSegment := [⟨3, 3, 0, 0⟩, ⟨3, 3, 3, 3⟩]

private def transposeGoodPeers : List PlanPeerDescriptor := [⟨0, 0, ⟨1, 1, 0, 0⟩, true⟩, ⟨1, 1, ⟨1, 1, 1, 1⟩, true⟩]
private def transposeBadRankPeers : List PlanPeerDescriptor := [⟨2, 0, ⟨1, 1, 0, 0⟩, true⟩, ⟨1, 1, ⟨1, 1, 1, 1⟩, true⟩]
private def transposeDuplicateRankPeers : List PlanPeerDescriptor := [⟨0, 0, ⟨1, 1, 0, 0⟩, true⟩, ⟨0, 1, ⟨1, 1, 1, 1⟩, true⟩]
private def transposeDuplicateCoordPeers : List PlanPeerDescriptor := [⟨0, 0, ⟨1, 1, 0, 0⟩, true⟩, ⟨1, 0, ⟨1, 1, 1, 1⟩, true⟩]
private def transposeBadRegionPeers : List PlanPeerDescriptor := [⟨0, 0, ⟨1, 1, 0, 0⟩, false⟩, ⟨1, 1, ⟨1, 1, 1, 1⟩, true⟩]
private def transposeWorkspacePeers : List PlanPeerDescriptor := [⟨0, 0, ⟨2, 1, 0, 0⟩, true⟩]
private def transposeOverflowPeers : List PlanPeerDescriptor := [⟨0, 0, ⟨4, 1, 0, 0⟩, true⟩]

private def transposeShortWorkspace : WorkspaceLengths := ⟨1, 100, 1, 100⟩
private def transposeReceiveShortWorkspace : WorkspaceLengths := ⟨2, 100, 0, 100⟩
private def transposeEnoughWorkspace : WorkspaceLengths := ⟨2, 100, 1, 100⟩

private def transposeGoodWfpPostCounts : Prop :=
  (∀ p ∈ transposeGoodPeers,
    p.peerRank < transposeGoodPeers.length ∧ p.peerCoord < 2) ∧
  (∃ p ∈ transposeGoodPeers, p.peerCoord = 0) ∧
  (∀ p ∈ transposeGoodPeers,
    scaledSegmentValid 7 3 .allToAllv p.seg.sendSpatialLen p.seg.sendSpatialDisp 1 = true ∧
    scaledSegmentValid 7 3 .allToAllv p.seg.recvSpatialLen p.seg.recvSpatialDisp 1 = true ∧
    p.seg.sendSpatialLen + p.seg.sendSpatialDisp ≤ 2 ∧
    p.seg.recvSpatialLen + p.seg.recvSpatialDisp ≤ 2) ∧
  (transposeGoodPeers.map (fun p => p.seg.sendSpatialLen)).sum = 2 ∧
  (transposeGoodPeers.map (fun p => p.seg.recvSpatialLen)).sum = 2 ∧
  (∀ p ∈ transposeGoodPeers, p.regionBoundsOk = true)

private def transposeCountAndWorkspaceChecks : Prop :=
  let vPref p a b c d e f g w ok := transposeViewsLocalPreflight 7 3 .allToAllv p a b c d e f g w ok
  let ipPref p a b c d e w ok := transposeInPlaceLocalPreflight 7 3 .allToAllv p a b c d e w ok
  let wp := transposeWorkspacePeers
  let op := transposeOverflowPeers
  let sw := transposeShortWorkspace
  let rw := transposeReceiveShortWorkspace
  let ew := transposeEnoughWorkspace
  scaledSegmentValid 7 3 .allToAllv 2 6 1 = false ∧
  scaledSegmentValid 7 3 .pointToPoint 2 6 1 = false ∧
  scaledSegmentValid 7 3 .allToAllv 99 99 0 = true ∧
  workspaceRequirementsSpec 7 3 .pointToPoint transposeThreePeers 1 = some (7, 7) ∧
  workspaceRequirementsSpec 7 3 .allToAllv transposeThreePeers 1 = none ∧
  workspaceRequirementsSpec 7 3 .pointToPoint transposeLargeTotalPeers 1 = some (6, 6) ∧
  workspaceRequirementsSpec 7 3 .allToAllv transposeLargeTotalPeers 1 = some (6, 6) ∧
  workspaceRequirementsSpec 7 3 .allToAllv transposeReceiveOverflowPeers 1 = none ∧
  workspaceRequirementsSpec 7 3 .pointToPoint transposeAccumulationOverflowPeers 1 = none ∧
  (¬ WorkspaceSufficient (2, 1) sw) ∧ sw.sendCap ≥ 2 ∧ sw.recvCap ≥ 1 ∧
  (¬ WorkspaceSufficient (2, 1) rw) ∧
  vPref wp 10 20 11 21 [1] [2] 1 sw false = .error .sourceLayoutMismatch ∧
  vPref wp 10 20 10 21 [1] [2] 1 sw false = .error .destinationLayoutMismatch ∧
  vPref op 10 20 10 20 [1] [2] 1 sw false = .error .extraShapeMismatch ∧
  vPref op 10 20 10 20 [1] [1] 1 sw false = .error .countOverflow ∧
  vPref wp 10 20 10 20 [1] [1] 1 sw false = .error (.workspaceTooSmall 2 1 1 1) ∧
  vPref wp 10 20 10 20 [1] [1] 1 rw false = .error (.workspaceTooSmall 2 2 1 0) ∧
  vPref wp 10 20 10 20 [1] [1] 1 ew false = .error .preparationFailed ∧
  vPref wp 10 20 10 20 [1] [1] 1 ew true = .ok (2, 1) ∧
  ipPref wp 10 10 true false 1 sw false = .error .poisoned ∧
  ipPref wp 10 11 true false 1 sw false = .error .poisoned ∧
  ipPref wp 10 11 false false 1 sw false = .error .sourceLayoutMismatch ∧
  ipPref wp 10 10 false false 1 sw false = .error .destinationLayoutMismatch ∧
  ipPref op 10 10 false true 1 sw false = .error .countOverflow ∧
  ipPref wp 10 10 false true 1 sw false = .error (.workspaceTooSmall 2 1 1 1) ∧
  ipPref wp 10 10 false true 1 ew false = .error .preparationFailed ∧
  ipPref wp 10 10 false true 1 ew true = .ok (2, 1)

private def transposeMismatchHeader (r : Fin 2) : Nat := r.val
private def transposeCommonHeader (_r : Fin 2) : Nat := 19
private def transposeCommonDescriptor (_r : Fin 2) : List Nat := [4]
private def transposeMismatchLocal : Fin 2 → Except TransposePreflightError Unit :=
  twoRank (.error .sourceLayoutMismatch) (.ok ())
private def transposeMismatchReserved (_r : Fin 2) : Bool := false
private def transposeMismatchAgreed (_r : Fin 2) : Except TransposePreflightError Unit :=
  .error .collectiveDescriptorMismatch

private abbrev transposeSelect (loc : Fin 2 → Except TransposePreflightError Unit)
    (res : Fin 2 → Bool) : Fin 2 → Except TransposePreflightError Unit :=
  fun r => match loc r with
  | .error e => .error e
  | .ok v => if res r then .ok v else .error .preparationFailed

private def transposeP2pInput (loc : Fin 2 → Except TransposePreflightError Unit)
    (res : Fin 2 → Bool) : PencilSpec.Spec.Array.P2pTransposeContract.Input 2 :=
  ⟨fun r => (loc r).isOk, fun r => (loc r).isOk && res r, fun _ => false, fun _ => false⟩

private def transposeStage4Local := transposeMismatchLocal
private def transposeStage4Reserved := transposeMismatchReserved
private def transposeStage4Agreed : Fin 2 → Except TransposePreflightError Unit :=
  agreePreflightWithPeer Finset.univ .collectivePreconditionFailed transposeStage4Local
private def transposeStage4Input := transposeP2pInput transposeStage4Local transposeStage4Reserved

private def transposeStage5Local (_r : Fin 2) : Except TransposePreflightError Unit := .ok ()
private def transposeStage5Reserved (r : Fin 2) : Bool := r.val = 1
private def transposeStage5Selected := transposeSelect transposeStage5Local transposeStage5Reserved
private def transposeStage5Agreed : Fin 2 → Except TransposePreflightError Unit :=
  agreePreflightWithPeer Finset.univ .collectivePreconditionFailed transposeStage5Selected
private def transposeStage5Input := transposeP2pInput transposeStage5Local transposeStage5Reserved

private def transposeAllReserved (_r : Fin 2) : Bool := true
private def transposeAllPassSelected := transposeSelect transposeStage5Local transposeAllReserved
private def transposeAllPass : Fin 2 → Except TransposePreflightError Unit :=
  agreePreflightWithPeer Finset.univ .collectivePreconditionFailed transposeAllPassSelected

private def transposeAllToAllvMismatchContract : Prop :=
  AllToAllvExecutionPreflightContract transposeMismatchHeader transposeCommonDescriptor
    transposeMismatchLocal transposeMismatchAgreed
private def transposeP2pMismatchContract : Prop :=
  PointToPointExecutionPreflightContract transposeMismatchHeader transposeCommonDescriptor
    transposeMismatchLocal transposeMismatchReserved transposeMismatchAgreed
private def transposeStage4Contract : Prop :=
  PointToPointExecutionPreflightContract transposeCommonHeader transposeCommonDescriptor
    transposeStage4Local transposeStage4Reserved transposeStage4Agreed
private def transposeStage5Contract : Prop :=
  PointToPointExecutionPreflightContract transposeCommonHeader transposeCommonDescriptor
    transposeStage5Local transposeStage5Reserved transposeStage5Agreed
private def transposeAllPassContract : Prop :=
  PointToPointExecutionPreflightContract transposeCommonHeader transposeCommonDescriptor
    transposeStage5Local transposeAllReserved transposeAllPass
private def transposeAllToAllvPeerAgreed : Fin 2 → Except TransposePreflightError Unit :=
  agreePreflightWithPeer Finset.univ .collectivePreconditionFailed transposeMismatchLocal
private def transposeAllToAllvPeerContract : Prop :=
  AllToAllvExecutionPreflightContract transposeCommonHeader transposeCommonDescriptor
    transposeMismatchLocal transposeAllToAllvPeerAgreed
private def transposeUniformPreparationFailed (_r : Fin 2) : Except TransposePreflightError Unit :=
  .error .preparationFailed
private def transposeAllToAllvUniformPreparationRejected : Prop :=
  ¬ AllToAllvExecutionPreflightContract transposeCommonHeader transposeCommonDescriptor
    transposeStage5Local transposeUniformPreparationFailed
private def transposeP2pUniformPreparationRejected : Prop :=
  ¬ PointToPointExecutionPreflightContract transposeCommonHeader transposeCommonDescriptor
    transposeStage5Local transposeAllReserved transposeUniformPreparationFailed

private theorem transposeMismatchHeader_not_agree :
    ¬ CollectiveAgree Finset.univ transposeMismatchHeader true := fun h => by
  have h01 := h.mp rfl (0 : Fin 2) (Finset.mem_univ _) (1 : Fin 2) (Finset.mem_univ _)
  norm_num [transposeMismatchHeader] at h01

private theorem transposeCommonHeader_agrees :
    CollectiveAgree Finset.univ transposeCommonHeader true := by
  simp [CollectiveAgree, transposeCommonHeader]

private theorem transposeCommonDescriptor_agrees :
    CollectiveAgree Finset.univ transposeCommonDescriptor true := by
  simp [CollectiveAgree, transposeCommonDescriptor]

private theorem transposeReady_false_impossible :
    ¬ CollectiveAllValid Finset.univ (fun _ : Fin 2 => true) false := by
  simp [CollectiveAllValid]

private theorem transposeStage4Local_not_all_valid :
    ¬ ∀ r : Fin 2, (transposeStage4Local r).isOk = true := fun h => by
  have h0 := h (0 : Fin 2)
  simp [transposeStage4Local, transposeMismatchLocal, Except.isOk, Except.toBool] at h0

private theorem transposeStage5Local_valid :
    CollectiveAllValid Finset.univ (fun r => (transposeStage5Local r).isOk) true := by
  simp [CollectiveAllValid, transposeStage5Local, Except.isOk, Except.toBool]

private theorem transposeStage4_asymmetric :
    AsymmetricPreflightContract .collectivePreconditionFailed transposeStage4Local transposeStage4Agreed :=
  agreePreflightWithPeer_satisfies_contract (k := 2) .collectivePreconditionFailed transposeStage4Local

private theorem transposeStage5_asymmetric :
    AsymmetricPreflightContract .collectivePreconditionFailed transposeStage5Selected transposeStage5Agreed :=
  agreePreflightWithPeer_satisfies_contract (k := 2) .collectivePreconditionFailed transposeStage5Selected

private theorem transposeAllPass_asymmetric :
    AsymmetricPreflightContract .collectivePreconditionFailed transposeAllPassSelected transposeAllPass :=
  agreePreflightWithPeer_satisfies_contract (k := 2) .collectivePreconditionFailed transposeAllPassSelected

private theorem transposeAllToAllvMismatchContract_proof : transposeAllToAllvMismatchContract :=
  ⟨fun _ _ => rfl, fun h _ _ => absurd h transposeMismatchHeader_not_agree,
    fun h _ _ _ => absurd h transposeMismatchHeader_not_agree,
    fun h _ _ => absurd h transposeMismatchHeader_not_agree⟩

private theorem transposeP2pMismatchContract_proof : transposeP2pMismatchContract :=
  ⟨fun _ _ => rfl, fun h _ _ => absurd h transposeMismatchHeader_not_agree,
    fun h _ _ _ => absurd h transposeMismatchHeader_not_agree,
    fun h _ _ _ => absurd h transposeMismatchHeader_not_agree,
    fun h _ _ _ => absurd h transposeMismatchHeader_not_agree⟩

private theorem transposeStage4Contract_proof : transposeStage4Contract :=
  ⟨fun h _ => absurd transposeCommonHeader_agrees h, fun _ h _ => absurd h transposeReady_false_impossible,
    fun _ _ h _ => absurd transposeCommonDescriptor_agrees h, fun _ _ _ _ => transposeStage4_asymmetric,
    fun _ _ _ hV => absurd (fun r => hV.mp rfl r (Finset.mem_univ r)) transposeStage4Local_not_all_valid⟩

private theorem transposeStage5Contract_proof : transposeStage5Contract :=
  ⟨fun h _ => absurd transposeCommonHeader_agrees h, fun _ h _ => absurd h transposeReady_false_impossible,
    fun _ _ h _ => absurd transposeCommonDescriptor_agrees h,
    fun _ _ _ hI => (by cases hI.mpr (transposeStage5Local_valid.mp rfl)),
    fun _ _ _ _ => by
      convert transposeStage5_asymmetric using 1; funext r
      unfold transposeStage5Selected transposeSelect; cases transposeStage5Local r <;> rfl⟩

private theorem transposeAllPassContract_proof : transposeAllPassContract :=
  ⟨fun h _ => absurd transposeCommonHeader_agrees h, fun _ h _ => absurd h transposeReady_false_impossible,
    fun _ _ h _ => absurd transposeCommonDescriptor_agrees h,
    fun _ _ _ hI => (by cases hI.mpr (fun _ _ => rfl)),
    fun _ _ _ _ => by
      convert transposeAllPass_asymmetric using 1; funext r
      unfold transposeAllPassSelected transposeSelect; cases transposeStage5Local r <;> rfl⟩

private def transposeP2pPreflightChecks : Prop :=
  let p2pRes := p2pExecutionPreflightResult
  let p2pFail := PencilSpec.Spec.Array.P2pTransposeContract.failure
  let toErr := p2pOutcomeToError
  (transposeMismatchHeader 0 ≠ transposeMismatchHeader 1) ∧
  (transposeMismatchLocal 0 = .error .sourceLayoutMismatch) ∧
  (transposeMismatchReserved 0 = false) ∧
  (∀ r : Fin 2, transposeMismatchAgreed r = .error .collectiveDescriptorMismatch) ∧
  transposeAllToAllvMismatchContract ∧ transposeP2pMismatchContract ∧
  transposeStage4Contract ∧ transposeStage5Contract ∧
  (p2pRes transposeStage4Local transposeStage4Reserved 0 = .error .sourceLayoutMismatch) ∧
  (p2pRes transposeStage4Local transposeStage4Reserved 1 = .error .collectivePreconditionFailed) ∧
  (p2pFail transposeStage4Input 0 = .localPreflightErr) ∧
  (p2pFail transposeStage4Input 1 = .peerPreflightErr) ∧
  (toErr .sourceLayoutMismatch (p2pFail transposeStage4Input 0) = some .sourceLayoutMismatch) ∧
  (toErr .preparationFailed (p2pFail transposeStage4Input 1) = some .collectivePreconditionFailed) ∧
  (p2pRes transposeStage5Local transposeStage5Reserved 0 = .error .preparationFailed) ∧
  (p2pRes transposeStage5Local transposeStage5Reserved 1 = .error .collectivePreconditionFailed) ∧
  (p2pFail transposeStage5Input 0 = .localReserveErr) ∧
  (p2pFail transposeStage5Input 1 = .peerReserveErr) ∧
  (toErr .preparationFailed (p2pFail transposeStage5Input 0) = some .preparationFailed) ∧
  (toErr .preparationFailed (p2pFail transposeStage5Input 1) = some .collectivePreconditionFailed) ∧
  transposeAllPassContract ∧ transposeAllToAllvPeerContract ∧
  transposeAllToAllvUniformPreparationRejected ∧ transposeP2pUniformPreparationRejected

private theorem transposeThreePeers_prefix : PrefixConsistentPeers transposeThreePeers := fun i hi => by
  have hi3 : i < 3 := by simpa [transposeThreePeers] using hi
  interval_cases i <;> simp [transposeThreePeers]

private theorem transposeAsymmetricPeers_prefix : PrefixConsistentPeers transposeAsymmetricPeers := fun i hi => by
  have hi2 : i < 2 := by simpa [transposeAsymmetricPeers] using hi
  interval_cases i <;> simp [transposeAsymmetricPeers]

private theorem transposeAllToAllvPeerContract_proof : transposeAllToAllvPeerContract :=
  ⟨fun h _ => absurd transposeCommonHeader_agrees h,
    fun _ h _ => absurd h transposeReady_false_impossible,
    fun _ _ h _ => absurd transposeCommonDescriptor_agrees h,
    fun _ _ _ => agreePreflightWithPeer_satisfies_contract (k := 2)
      .collectivePreconditionFailed transposeMismatchLocal⟩

private theorem transposeAllToAllvUniformPreparationRejected_proof :
    transposeAllToAllvUniformPreparationRejected := fun hContract => by
  have h := (hContract.2.2.2 transposeCommonHeader_agrees (by simp [CollectiveAllValid])
    transposeCommonDescriptor_agrees).1
    (by simp [CollectiveAllValid, transposeStage5Local, Except.isOk, Except.toBool]) 0
  simp [transposeUniformPreparationFailed, transposeStage5Local] at h

private theorem transposeP2pUniformPreparationRejected_proof :
    transposeP2pUniformPreparationRejected := fun hContract => by
  have h := (hContract.2.2.2.2 transposeCommonHeader_agrees (by simp [CollectiveAllValid])
    transposeCommonDescriptor_agrees
    (by simp [CollectiveAllValid, transposeStage5Local, Except.isOk, Except.toBool])).1
    (by simp [CollectiveAllValid, transposeStage5Local, transposeAllReserved, Except.isOk, Except.toBool]) 0
  simp [transposeUniformPreparationFailed, transposeStage5Local, transposeAllReserved] at h

theorem transpose_count_and_workspace_limits :
    transposeCountAndWorkspaceChecks ∧
    PrefixConsistentPeers transposeThreePeers ∧
    PrefixConsistentPeers transposeAsymmetricPeers ∧
    WellFormedPlanPeers 2 2 2 0 transposeGoodPeers ∧
    transposeGoodWfpPostCounts ∧
    (∀ p ∈ transposeBadRankPeers, p.peerCoord < 2) ∧
    ¬ WellFormedPlanPeers 2 2 2 0 transposeBadRankPeers ∧
    ¬ WellFormedPlanPeers 2 2 2 0 transposeBadRegionPeers ∧
    ¬ WellFormedPlanPeers 2 2 2 0 transposeDuplicateRankPeers ∧
    ¬ WellFormedPlanPeers 2 2 2 0 transposeDuplicateCoordPeers ∧
    ¬ WellFormedPlanPeers 2 2 2 2 transposeGoodPeers ∧
    ¬ WellFormedPlanPeers 2 3 2 0 transposeGoodPeers ∧
    ¬ WellFormedPlanPeers 3 2 2 0 transposeGoodPeers ∧
    transposeP2pPreflightChecks := by
  have hGoodWf : WellFormedPlanPeers 2 2 2 0 transposeGoodPeers := by
    refine ⟨by decide, by decide, fun i hi => ?_, by decide, by decide, by decide, by decide, by decide, by decide, by decide⟩
    have hi2 : i < 2 := by simpa [transposeGoodPeers] using hi
    interval_cases i <;> simp [transposeGoodPeers]
  have hPost : transposeGoodWfpPostCounts := by
    simpa [transposeGoodWfpPostCounts, transposeGoodPeers] using
      wellFormedPlanPeers_discharges_postCountsChecks 7 3 2 2 2 0 1 2 2 2 2 .allToAllv
        transposeGoodPeers hGoodWf (by decide) (by decide) (by decide)
  exact ⟨by unfold transposeCountAndWorkspaceChecks; dsimp only; repeat' first | decide | apply And.intro,
    transposeThreePeers_prefix, transposeAsymmetricPeers_prefix, hGoodWf, hPost, by decide,
    fun h => absurd (h.2.2.2.2.1 _ (.head _)) (by decide),
    fun h => absurd (h.2.2.2.2.2.2.2.2.2 _ (.head _)) (by decide),
    fun h => absurd h.2.2.2.1 (by decide),
    fun h => absurd h.2.2.2.2.2.1 (by decide),
    fun h => absurd h.2.1 (by decide),
    fun h => absurd h.2.2.2.2.2.2.2.1 (by decide),
    fun h => absurd h.1 (by decide),
    by unfold transposeP2pPreflightChecks; exact
      ⟨by decide, by decide, by decide, by decide,
       transposeAllToAllvMismatchContract_proof, transposeP2pMismatchContract_proof,
       transposeStage4Contract_proof, transposeStage5Contract_proof,
       by decide, by decide, by decide, by decide, by decide, by decide,
       by decide, by decide, by decide, by decide, by decide, by decide,
       transposeAllPassContract_proof, transposeAllToAllvPeerContract_proof,
       transposeAllToAllvUniformPreparationRejected_proof,
       transposeP2pUniformPreparationRejected_proof⟩⟩

private def transposeTimedFieldsAllToAllv (r : Fin 2) : TransposeTimingFields :=
  ⟨twoRank 2 5 r, 0, 0, 3, 4, 0, twoRank 9 12 r⟩
private def transposeTimedAllToAllv (r : Fin 2) : TransposeTimingObs :=
  ⟨true, 20, true, false, .ok (), 3, 4, some (transposeTimedFieldsAllToAllv r)⟩
private def transposeUntimedAllToAllv (_r : Fin 2) : TransposeTimingObs :=
  ⟨false, 19, true, false, .ok (), 3, 4, none⟩
private def transposeMixedTiming (r : Fin 2) : TransposeTimingObs :=
  ⟨r.val = 0, twoRank 20 19 r, true, false, .error .collectiveDescriptorMismatch, 3, 3, none⟩
private def transposeFailedTiming (_r : Fin 2) : TransposeTimingObs :=
  ⟨true, 20, false, true, .error (.workspaceTooSmall 4 1 2 0), 3, 3, none⟩
private def transposeFailedWithTiming (r : Fin 2) : TransposeTimingObs :=
  { transposeTimedAllToAllv r with
    execValid := r.val = 0, result := .error .preparationFailed, stateAfter := 3,
    timing := twoRank (some (transposeTimedFieldsAllToAllv r)) none r }
private def transposeNonzeroSendWait (r : Fin 2) : TransposeTimingObs :=
  { transposeTimedAllToAllv r with timing := some ({ transposeTimedFieldsAllToAllv r with sendWait := 1 }) }
private def transposeMixedMutatedState (r : Fin 2) : TransposeTimingObs :=
  { transposeMixedTiming r with stateAfter := twoRank 4 3 r }
private def transposeUntimedSomeTiming (r : Fin 2) : TransposeTimingObs :=
  { transposeUntimedAllToAllv r with
    execValid := r.val = 0, result := twoRank (.ok ()) (.error .sourceLayoutMismatch) r,
    stateAfter := 3, timing := twoRank (some (transposeTimedFieldsAllToAllv r)) none r }
private def transposeRejectedMutatesState (r : Fin 2) : TransposeTimingObs :=
  { transposeFailedTiming r with result := .error .preparationFailed, stateAfter := 4 }
private def transposeSuccessfulInvalid (r : Fin 2) : TransposeTimingObs :=
  { transposeUntimedAllToAllv r with execValid := false, stateAfter := 3 }
private def transposeAllTimedOneFailed (r : Fin 2) : TransposeTimingObs :=
  { transposeTimedAllToAllv r with
    result := twoRank (.ok ()) (.error .sourceLayoutMismatch) r, stateAfter := 3,
    timing := twoRank (some (transposeTimedFieldsAllToAllv r)) none r }
private def transposeTimedFieldsP2p (r : Fin 2) : TransposeTimingFields :=
  ⟨twoRank 2 6 r, 3, 4, 0, 5, 7, twoRank 21 25 r⟩
private def transposeTimedP2p (r : Fin 2) : TransposeTimingObs :=
  ⟨true, 30, true, false, .ok (), 3, 4, some (transposeTimedFieldsP2p r)⟩
private def transposeNonzeroCollectiveWait (r : Fin 2) : TransposeTimingObs :=
  { transposeTimedP2p r with timing := some ({ transposeTimedFieldsP2p r with collectiveWait := 1 }) }

theorem transpose_timing_observations :
    TransposeTimingContract .allToAllv 19 20 transposeTimedAllToAllv ∧
    ¬ TransposeTimingContract .allToAllv 20 20 transposeTimedAllToAllv ∧
    ¬ TransposeTimingContract .allToAllv 19 20 transposeFailedWithTiming ∧
    ¬ TransposeTimingContract .allToAllv 19 20 transposeNonzeroSendWait ∧
    ¬ TransposeTimingContract .pointToPoint 29 30 transposeNonzeroCollectiveWait ∧
    (transposeTimedFieldsAllToAllv 0).pack ≠ (transposeTimedFieldsAllToAllv 1).pack ∧
    TransposeTimingContract .allToAllv 19 20 transposeUntimedAllToAllv ∧
    TransposeTimingContract .allToAllv 19 20 transposeMixedTiming ∧
    (∀ r : Fin 2, (transposeMixedTiming r).result = .error .collectiveDescriptorMismatch ∧
      (transposeMixedTiming r).stateAfter = (transposeMixedTiming r).stateBefore ∧
      (transposeMixedTiming r).timing = none) ∧
    ¬ TransposeTimingContract .allToAllv 19 20 transposeMixedMutatedState ∧
    ¬ TransposeTimingContract .allToAllv 19 20 transposeUntimedSomeTiming ∧
    ¬ TransposeTimingContract .allToAllv 19 20 transposeRejectedMutatesState ∧
    ¬ TransposeTimingContract .allToAllv 19 20 transposeSuccessfulInvalid ∧
    ¬ TransposeTimingContract .allToAllv 19 20 transposeAllTimedOneFailed ∧
    TransposeTimingContract .allToAllv 19 20 transposeFailedTiming ∧
    TransposeTimingContract .pointToPoint 29 30 transposeTimedP2p ∧
    (transposeTimedFieldsP2p 0).pack ≠ (transposeTimedFieldsP2p 1).pack := by
  simp [TransposeTimingContract, TransposeTimingObs.validForMode,
    transposeTimedFieldsAllToAllv, transposeTimedAllToAllv, transposeUntimedAllToAllv,
    transposeMixedTiming, transposeFailedTiming, transposeTimedFieldsP2p,
    transposeTimedP2p, transposeFailedWithTiming, transposeNonzeroSendWait,
    transposeNonzeroCollectiveWait, transposeMixedMutatedState, transposeUntimedSomeTiming,
    transposeRejectedMutatesState, transposeSuccessfulInvalid, transposeAllTimedOneFailed,
    Except.isOk, Except.toBool]

end PencilSpecTests.DistributedIoAndTranspose
