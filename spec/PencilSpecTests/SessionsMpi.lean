import PencilSpecTests.Fixtures

namespace PencilSpecTests.SessionsMpi

open PencilSpec.Spec.Array.Distribution
open PencilSpec.Spec.Array.Remap
open PencilSpec.Spec.Array.Transpose
open PencilSpec.Spec.Array.Collectives
open PencilSpec.Spec.Array.ArrayOps
open PencilSpec.Spec.Array.ArrayConstruction
open PencilSpec.Spec.Fft.FftApi
open PencilSpecTests.Fixtures

section Sessions
open PencilSpec.Spec.Io.IoSession

private def logOne : MpiNamedStore := { committed := [("a", oldRec)] }
private def broken : MpiNamedStore := { logOne with incompleteTail := true }
private def clean := SessionPhase.open_ .append logOne
private abbrev mpi := MpiSessionStep PublicMpiMaxRecords

theorem flat_key : ValidKey 2 "é" ∧ ¬ ValidKey 1 "é" ∧
    ValidKey PublicNamedKeyMax "a/b" ∧ ¬ ValidKey PublicNamedKeyMax "" ∧
    ¬ ValidKey PublicNamedKeyMax "a\x00b" := by
  unfold ValidKey; decide

theorem prefix_read :
    MpiOpen 2 .read broken ∧ ¬ MpiOpen 2 .append broken ∧
    Readable 2 false broken "a" oldRec ∧
    MpiSessionStep 2 (.data (.read "a" 0)) (.data (.readOk 7))
      (.open_ .read broken) (.open_ .read broken) ∧
    Catalog 2 true broken (.error .invalidTail) ∧ Catalog 2 false broken (.error .invalidTail) ∧
    appendError 2 true broken "b" = some .invalidTail ∧
    appendError 2 false broken "b" = some .invalidTail := by
  have valid : ValidKey PublicNamedKeyMax "a" := by unfold ValidKey; decide
  refine ⟨⟨by simp [broken, logOne], by simp [broken, logOne], ?_, rfl⟩,
    fun h => absurd h.2.2.2 (by decide),
    ⟨rfl, List.mem_cons_self⟩, .data (.readOk (r := oldRec) valid ⟨rfl, List.mem_cons_self⟩),
    rfl, rfl, rfl, rfl⟩
  simpa [broken, logOne] using valid

theorem bounded_scan :
    let empty : MpiNamedStore := { committed := [] }
    let trailing := { logOne with trailingBytesAfterLimit := true }
    PublicMpiMaxRecords = 65536 ∧ PublicNamedKeyMax = 1024 ∧
    ScanError.catalogDatasetCount.sizeLimitTag = some "catalog dataset count" ∧
    ScanError.sessionRecords.sizeLimitTag = some "session records" ∧
    Catalog 1 true empty (.ok []) ∧ Catalog 1 false empty (.error .invalidTail) ∧
    scanError 1 .openRead trailing = some .catalogDatasetCount ∧
    scanError 1 .sessionCatalog broken = some .catalogDatasetCount ∧
    scanError 1 .openAppend broken = some .catalogDatasetCount ∧
    scanError 1 .sessionRead (appendRecord logOne "b" newRec) = some .catalogDatasetCount ∧
    scanError 1 .pathRead (appendRecord logOne "b" newRec) = none ∧
    scanError 1 .pathCatalog trailing = some .catalogDatasetCount ∧
    scanError 1 .pathRead trailing = none ∧
    appendError 1 false trailing "b" = some .invalidTail ∧
    appendError 1 false logOne "b" = none ∧
    appendError 1 true logOne "a" = some .duplicateName ∧
    appendError 1 true logOne "b" = some .sessionRecords := by
  intro empty trailing
  repeat' first | rfl | constructor

theorem flush_retry : mpi (.data .flush) (.data .flushErr) clean clean ∧
    mpi (.data .flush) (.data .flushOk) clean clean ∧
    ¬ mpi (.data .flush) (.data .flushErr) clean (.poisoned logOne) := by
  refine ⟨.data .flushErr, .data .flushOk, ?_⟩
  intro step; cases step with | data h => cases h

theorem mpi_reset :
    mpi (.data (.read "a" 3)) (.data (.normalReadErr 3)) clean clean ∧
    mpi (.data (.read "a" 3)) (.data (.cleanupResetErr (some 3))) clean (.poisoned logOne) ∧
    ¬ mpi (.data (.read "a" 3)) (.data (.cleanupResetErr (some 3))) clean clean ∧
    ¬ mpi (.data (.read "a" 3)) (.data (.cleanupResetErr (some 7))) clean (.poisoned logOne) ∧
    ¬ (mpiSystem PublicMpiMaxRecords).Allowed (.poisoned logOne) clean := by
  refine ⟨.data .normalReadErr, .data (.resetRead (r := oldRec) ?_ ⟨rfl, List.mem_cons_self⟩),
    ?_, ?_, poisoned_never_reopens _ _ _ _ _⟩
  · unfold ValidKey; decide
  all_goals intro step; cases step with | data h => cases h

private def writeB := Operation.data (MpiOp.write "b" newRec)
private def extended := appendRecord logOne "b" newRec

theorem uncertain_append :
    mpi writeB (.data .preMutationWriteErr) clean clean ∧
    mpi writeB (.data .writeCommit) clean (.open_ .append extended) ∧
    mpi writeB (.data .postMutationWriteErr) clean (.poisoned logOne) ∧
    mpi writeB (.data .postMutationWriteErr) clean (.poisoned extended) ∧
    mpi writeB (.data (.cleanupResetErr none)) clean (.poisoned broken) ∧
    ¬ mpi writeB (.data .postMutationWriteErr) clean (.poisoned (appendRecord logOne "c" newRec)) ∧
    ¬ mpi writeB (.data .writeCommit) (.poisoned logOne) (.open_ .append extended) := by
  have ready : CanAppend PublicMpiMaxRecords .append logOne "b" := by
    unfold CanAppend ValidKey; decide
  refine ⟨.data (.preMutationWriteErr ready), .data (.writeCommit ready),
    .data (.writeFailure ready (.inl rfl) (.inl rfl)),
    .data (.writeFailure ready (.inl rfl) (.inr (.inr rfl))),
    .data (.writeFailure ready (.inr rfl) (.inr (.inl rfl))), ?_,
    poisoned_rejects_data_ops _ _ _ _ _⟩
  intro step
  cases step with
  | data h =>
    cases h with
    | writeFailure _ _ possible => revert possible; unfold UncertainAppend; decide

theorem mpi_no_overwrite :
    mpi (.data (.write "a" newRec)) (.data (.preflightOrLimitOrDupReject .duplicateName)) clean clean ∧
    ¬ mpi (.data (.write "a" newRec)) (.data .writeCommit) clean
      (.open_ .append (appendRecord logOne "a" newRec)) := by
  refine ⟨.data (.rejected (by decide) (by unfold ValidKey; decide) rfl), ?_⟩
  intro step
  cases step with
  | data h => cases h with | writeCommit ready => exact absurd ready.2.2 (by decide)

theorem mpi_open_modes :
    let fresh : MpiNamedStore := { committed := [] }
    (mpiSystem 1).init (.open_ .create fresh) ∧
    ¬ (mpiSystem 1).init (.open_ .create logOne) ∧
    ¬ (mpiSystem 1).init (.open_ .read { logOne with trailingBytesAfterLimit := true }) ∧
    ¬ MpiOpen 2 .read { logOne with trailingBytesAfterLimit := true } ∧
    ¬ (mpiSystem 1).init (.open_ .append broken) := by
  intro fresh
  refine ⟨⟨_, _, ⟨by simp [fresh], by simp [fresh], by simp [fresh], rfl⟩, rfl⟩, ?_, ?_,
    fun h => absurd (h.1 rfl) (by decide), ?_⟩
  all_goals
    rintro ⟨m, s, h, eq⟩
    cases eq
    exact absurd h.2.2.2 (by decide)

theorem mpi_permissions :
    Catalog 1 true logOne (.ok [("a", 1, 0, 0)]) ∧
    ¬ Catalog 1 true logOne (.ok []) ∧
    ¬ mpi writeB (.data .writeCommit) (.open_ .read logOne) (.open_ .read extended) ∧
    ¬ mpi writeB (.data .writeCommit) (.open_ .append broken)
        (.open_ .append (appendRecord broken "b" newRec)) ∧
    ¬ mpi (.data .flush) (.data .flushOk) (.closed logOne) (.closed logOne) := by
  refine ⟨rfl, (by intro h; cases h), ?_, ?_, (by intro h; cases h)⟩
  · intro step
    cases step with | data h => cases h with | writeCommit ready => exact ready.1 rfl
  · intro step
    cases step with | data h => cases h with | writeCommit ready => exact absurd ready.2.2 (by decide)

theorem mpi_shutdown :
    mpi .close .closePreflightErr (.poisoned logOne) (.poisoned logOne) ∧
    mpi .close .closeOk (.poisoned logOne) (.closed logOne) ∧
    mpi .close .closePreflightErr (.closed logOne) (.closed logOne) ∧
    mpi .close .closeIdempotent (.closed logOne) (.closed logOne) ∧
    mpi .drop .dropClosed (.closed logOne) (.closed logOne) ∧
    mpi .drop .dropActive clean .aborted ∧ ¬ mpi .drop .dropActive clean (.closed logOne) ∧
    (mpiSystem PublicMpiMaxRecords).Reachable .aborted ∧
    ¬ (mpiSystem PublicMpiMaxRecords).next .aborted .aborted := by
  have init : MpiOpen PublicMpiMaxRecords .append logOne := by
    refine ⟨by simp [logOne], by simp [logOne], ?_, rfl⟩
    simp [logOne]; unfold ValidKey; decide
  obtain ⟨drop, _, _, reaches⟩ := abort_routes _ (MpiEffect PublicMpiMaxRecords) init
  exact ⟨.closePreflightErr (by intro h; cases h), .closeOk .poisoned,
    .closePreflightErr (by intro h; cases h), .closeIdempotent,
    .dropClosed, drop.2, (by intro step; cases step), reaches, aborted_terminal _ _ _⟩
end Sessions

end PencilSpecTests.SessionsMpi
