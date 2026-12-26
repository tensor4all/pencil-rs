import PencilSpecTests.Fixtures

namespace PencilSpecTests.DistributedFft

open PencilSpec.Spec.Array.Distribution
open PencilSpec.Spec.Array.Remap
open PencilSpec.Spec.Array.Transpose
open PencilSpec.Spec.Array.Collectives
open PencilSpec.Spec.Array.ArrayOps
open PencilSpec.Spec.Array.ArrayConstruction
open PencilSpec.Spec.Fft.FftApi
open PencilSpecTests.Fixtures

section Distributed
open PencilSpec.Spec.Fft.DistributedFft PencilSpec.Spec.Fft.DistributedFftExecution PencilSpec.Spec.Array.ArrayOps PencilSpec.Spec.Fft.Dft PencilSpec.Spec.Array.Transpose

private def fftPlan : Plan 2 :=
  ⟨fun _ => 2, [0, 1], by decide, by decide, .c2c .backward, [2]⟩

private def slab (axis : Fin 2) : PencilDist 2 1 where
  globalShape _ := 2
  grid _ := 2
  decomp _ := axis
  decomp_inj := fun _ _ _ => Subsingleton.elim _ _
  axisPart _ := remFirstPartition1D 2 2 (by decide)

private def sourceLayout : Layout 2 1 := ⟨0, slab 1, Equiv.refl _⟩
private def targetLayout (perm : Equiv.Perm (Fin 2)) : Layout 2 1 := ⟨0, slab 0, perm⟩
private def route (perm : Equiv.Perm (Fin 2)) : List (Stage 2 1) :=
  [⟨0, sourceLayout⟩, ⟨1, targetLayout perm⟩]

private theorem legal_route (perm) : ValidRoute fftPlan sourceLayout (targetLayout perm) (route perm) := by
  refine ⟨⟨by decide, by decide, fun _ => Nat.zero_lt_succ _, ⟨rfl, ?_⟩,
    rfl, fun _ => Nat.zero_lt_succ _, [], none, [], resolveAxes_empty 2, rfl⟩, rfl, rfl, rfl, ⟨List.Perm.refl _, trivial⟩, ?_,
    ⟨⟨1, targetLayout perm⟩, rfl, rfl, rfl⟩⟩
  · intro i; fin_cases i; rfl
  · intro stage h
    simp only [route, List.mem_cons, List.not_mem_nil, or_false] at h
    rcases h with rfl | rfl
    · exact ⟨rfl, rfl, fun _ => Ne.symm Fin.zero_ne_one, rfl⟩
    · exact ⟨rfl, rfl, fun _ => Fin.zero_ne_one, rfl⟩

theorem two_layouts :
    let plain := Equiv.refl (Fin 2)
    let swap := Equiv.swap (0 : Fin 2) 1
    let x := fun (_ : Fin fftPlan.extra.prod) (_ : Coord 2) => (1 : ℂ)
    plain ≠ swap ∧ (∀ perm, ∃ src dst, Represents src x ∧
      DistributedFftPreservesGlobal fftPlan sourceLayout (targetLayout perm) (route perm)
        .forward src dst) ∧ globalTransform fftPlan .forward (fun _ => 1) (fun _ => 0) = 4 := by
  intro plain swap x
  refine ⟨fun h => Fin.zero_ne_one (congrArg (fun f => f 0) h), ?_, ?_⟩
  · intro perm
    obtain ⟨src, hs⟩ := storage_exists sourceLayout.dist fftPlan.extra x
    obtain ⟨dst, hd⟩ := storage_exists (targetLayout perm).dist fftPlan.extra
      (fun e => globalTransform fftPlan .forward (x e))
    exact ⟨src, dst, hs, legal_route perm, x, hs, by simp [fftPlan, Transform.realAxis], hd⟩
  · norm_num [globalTransform, fftPlan, Plan.scale, FftNorm.forwardScale,
      Transform.direction, PencilSpec.Spec.Fft.R2cNd.applyAxisList, PencilSpec.Spec.Fft.R2cNd.applyAxis,
      fourierKernel, dftKernel, Finset.sum_range_succ]

theorem illegal_route : ¬ ValidRoute fftPlan sourceLayout (targetLayout (Equiv.refl _))
    [⟨1, sourceLayout⟩, ⟨0, targetLayout (Equiv.refl _)⟩] := by
  intro h
  exact (h.2.2.2.2.2.1 _ List.mem_cons_self).2.2.1 0 rfl

private def realPlan : Plan 2 :=
  ⟨fun _ => 4, [1, 0], by decide, by decide, .c2r 0 .backward, []⟩

theorem real_direction :
    realPlan.transform.direction .forward = .backward ∧
    realPlan.transform.direction .inverse = .forward ∧
    realPlan.endpoint .forward 0 = 3 ∧ realPlan.endpoint .forward 1 = 4 ∧
    realPlan.endpoint .inverse 0 = 4 ∧ StageOrder realPlan [1, 0] ∧ ¬ StageOrder realPlan [0, 1] := by
  exact ⟨rfl, rfl, rfl, rfl, rfl, ⟨List.Perm.refl _, rfl⟩, fun h => Fin.zero_ne_one (Option.some.inj h.2).symm⟩

theorem real_dc :
    globalTransform realPlan .inverse (fun _ => 1) (fun _ => 0) = 16 ∧
    globalTransform realPlan .forward (fun _ => 1) (fun _ => 0) = 1 := by
  norm_num [globalTransform, realPlan, Plan.scale, Plan.factor, Transform.direction,
    FftNorm.forwardScale, FftNorm.backwardScale, r2cNd, c2rNd, transverseInverse,
    PencilSpec.Spec.Fft.R2cNd.applyAxisList, PencilSpec.Spec.Fft.R2cNd.applyAxis,
    PencilSpec.Spec.Fft.R2cNd.r2c, PencilSpec.Spec.Fft.R2cNd.c2r, PencilSpec.Spec.Fft.R2cNd.c2rExtend,
    fourierKernel, dft, dftKernel, Finset.sum_range_succ]

theorem real_boundary :
    let plan := { realPlan with transform := .r2c 0 .backward }
    ValidRequest realPlan [1, 0] (some [4, 4]) [] ∧
    ValidRequest plan [1, 0] none [] ∧ StageOrder plan [0, 1] ∧ ¬ StageOrder plan [1, 0] := by
  intro plan
  refine ⟨⟨rfl, [1, 0], [4, 4], by decide, rfl, rfl, rfl, rfl, ?_, ?_⟩,
    ⟨rfl, rfl, [1, 0], by decide, rfl, rfl, by decide, ?_⟩,
    ⟨List.Perm.swap _ _ _, rfl⟩, fun h => Fin.zero_ne_one (Option.some.inj h.2).symm⟩
  · intro i hi
    have : i = 0 ∨ i = 1 := by change i < 2 at hi; omega
    rcases this with rfl | rfl
    · rfl
    · exact ⟨Nat.zero_lt_succ _, rfl⟩
  · intro a; fin_cases a <;> rfl
  · intro a; fin_cases a <;> rfl

theorem real_shapes :
    let check := c2rShapeError (realPlan.endpoint .forward) realPlan.axes
    check (some [4, 4]) = none ∧ check none = some .invalidShape ∧
    check (some [4]) = some .invalidShape ∧ check (some [4, 0]) = some .invalidShape ∧
    check (some [3, 4]) = some .unsupported ∧ check (some [4, 8]) = some .unsupported := by
  intro check; repeat' first | rfl | constructor

theorem r2r_factors :
    let p := { fftPlan with full := fun _ => 4, transform := .r2r (fun _ => .dctI) .inverse }
    p.factor 0 = 6 ∧ p.factor 0 ≠ p.full 0 ∧ p.scale .forward = (36 : ℝ)⁻¹ ∧
    p.scale .inverse = (36 : ℝ)⁻¹ ∧ effectiveKind .inverse .dctII = .dctIII ∧
    ¬ ValidRequest { p with full := fun _ => 1 } [] none [.dctI] := by
  intro p
  refine ⟨rfl, by decide, ?_, ?_, rfl, ?_⟩
  · norm_num [Plan.scale, p, fftPlan, Plan.factor, R2rKind.normalizationFactor, R2rNorm.scale]
  · norm_num [Plan.scale, p, fftPlan, Plan.factor, R2rKind.normalizationFactor, R2rNorm.scale]
  · intro h; exact dct1_rejects_len_one (h.2.2.2.2 0 List.mem_cons_self)

theorem r2r_representable_factor :
    R2rKind.normalizationFactor .dctI 5 = 8 ∧
    R2rKind.normalizationFactor .dstI 3 = 8 ∧
    R2rKind.normalizationFactor .dctII 4 = 8 ∧
    r2rErrorBounded 8 (fun _ : Fin 1 => 5) [0] none [.dctI] = none ∧
    r2rErrorBounded 9 (fun _ : Fin 1 => 5) [0] none [.dctI] = none ∧
    r2rErrorBounded 7 (fun _ : Fin 1 => 5) [0] none [.dctI] = some .invalidShape ∧
    r2rError (fun _ : Fin 1 => 5) [0] none [.dctI] = none ∧
    r2rErrorBounded 8 (fun _ : Fin 1 => 3) [0] none [.dstI] = none ∧
    r2rErrorBounded 9 (fun _ : Fin 1 => 3) [0] none [.dstI] = none ∧
    r2rErrorBounded 7 (fun _ : Fin 1 => 3) [0] none [.dstI] = some .invalidShape ∧
    r2rError (fun _ : Fin 1 => 3) [0] none [.dstI] = none ∧
    r2rErrorBounded 8 (fun _ : Fin 1 => 4) [0] none [.dctII] = none ∧
    r2rErrorBounded 9 (fun _ : Fin 1 => 4) [0] none [.dctII] = none ∧
    r2rErrorBounded 7 (fun _ : Fin 1 => 4) [0] none [.dctII] = some .invalidShape ∧
    r2rError (fun _ : Fin 1 => 4) [0] none [.dctII] = none ∧
    r2rErrorBounded 8 (fun _ : Fin 2 => 4) [0, 1] none [.dctII] = none ∧
    r2rErrorBounded 8 (fun i : Fin 2 => if i = 0 then 5 else 3) [0, 1] none [.dctI, .dstI] = none := by
  norm_num [r2rErrorBounded, r2rError, R2rKind.ValidLen, R2rKind.normalizationFactor,
    List.replicate_succ]

private def oop : Run := ⟨3, .forward, false, .pointToPoint, false⟩
private def ip : Run := { oop with inPlace := true }
private def initialMember : Member ℕ := ⟨5, 0, 3, .active .forward⟩
private def workspace : Workspace := ⟨3, false, .usable, 0⟩
private def scratch : Workspace := { workspace with scratch := 8 }
private def dead : Workspace := { scratch with state := .unusable }
private def doneMember := { initialMember with dst := 10 }
private def poisonedMember := { initialMember with carrier := .poisoned }

theorem dht_and_r2r_values :
    let dhtPlan := { fftPlan with transform := .dht .inverse }
    let cosine := { fftPlan with transform := .r2r (fun _ => .dctII) .none }
    globalTransform dhtPlan .forward (fun _ => 1) (fun _ => 0) = 1 ∧
    globalTransform dhtPlan .inverse (fun _ => 1) (fun _ => 0) = 1 ∧
    globalTransform cosine .forward (fun _ => 1) (fun _ => 0) = 16 := by
  norm_num [globalTransform, fftPlan, Plan.scale, Plan.factor, R2rNorm.scale, effectiveKind,
    PencilSpec.Spec.Fft.R2cNd.applyAxisList, PencilSpec.Spec.Fft.R2cNd.applyAxis,
    r2rCoeff, dftKernel, Finset.sum_range_succ]

theorem invalid_plan :
    inputError sourceLayout = none ∧ inputError (targetLayout (Equiv.refl _)) = some .invalidInputLayout ∧
    r2rError (fun _ : Fin 2 => 1) [0] none [.dctI] = some .invalidShape ∧
    r2rError (fun _ : Fin 2 => 2) [0, 1] none [.dctII] = none ∧
    r2rError (fun _ : Fin 2 => 2) [0] none [] = some .invalidKinds := by
  simp [inputError, sourceLayout, targetLayout, slab, Canonical, r2rError,
    R2rKind.ValidLen, List.replicate_succ]

theorem engine_options :
    let cpuOne : Engine := ⟨1, .cpu, false⟩
    let cpuTwo : Engine := ⟨2, .cpu, false⟩
    let fftwTwoSerial : Engine := ⟨1, .fftw false 2 (by decide), false⟩
    let fftwTwoNested : Engine := ⟨2, .fftw false 2 (by decide), false⟩
    let fftwOneWide : Engine := ⟨2, .fftw true 1 (by decide), false⟩
    let broken : Engine := ⟨2, .cpu, true⟩
    EngineAgreement (twoRank cpuOne cpuTwo) ∧
    EngineAgreement (fun _ : Fin 2 => fftwTwoSerial) ∧
    ¬ EngineAgreement (fun _ : Fin 2 => fftwTwoNested) ∧
    ¬ EngineAgreement (twoRank cpuOne broken) ∧
    EngineAgreement (fun _ : Fin 2 => fftwOneWide) ∧
    ¬ EngineAgreement (twoRank cpuOne fftwOneWide) ∧
    ¬ EngineAgreement (twoRank fftwTwoSerial ⟨1, .fftw true 2 (by decide), false⟩) ∧
    executionEngineError .cpu cpuTwo = none ∧
    executionEngineError .cpu broken = some .otherPreflight ∧
    executionEngineError .cpu fftwTwoNested = some .unsupported ∧
    OverlapContract false true .pointToPoint none ∧
    OverlapContract false true .allToAllv (some .unsupported) ∧
    OverlapContract true true .pointToPoint (some .unsupported) := by
  dsimp only
  unfold EngineAgreement OverlapContract
  decide

theorem local_times :
    let times := fun r : Fin 2 => r.val + 4
    TimingContract true true times (fun r => some (times r)) 8 8 ∧
    TimingContract true false times (fun _ => none) 9 8 ∧
    ¬ TimingContract true true times (fun _ => some 9) 8 8 ∧
    ¬ TimingContract true true times (fun r => some (times r)) 7 8 := by
  intro times
  exact ⟨⟨fun _ => rfl, fun _ => rfl⟩, ⟨by simp, fun _ => rfl⟩,
    fun h => absurd (h.2 0) (by decide), fun h => absurd (h.1 rfl) (by decide)⟩

theorem workspace_reuse :
    RunContract oop .sameType 10 .oopStageErr initialMember doneMember workspace scratch ∧
    RunContract oop .sameType 10 .success initialMember doneMember scratch workspace ∧
    RunContract { oop with overlap := true } .sameType 10 .oopOverlapPanic
      initialMember doneMember workspace dead ∧
    ¬ RunContract oop .sameType 10 .success initialMember doneMember dead workspace := by
  simp [RunContract, resourceError, overlapUnsupported, OwnershipContract, Completed, oop, initialMember,
    doneMember, workspace, scratch, dead]

theorem rank_failures :
    let localErrors := fun r : Fin 2 => RankFailure.localError r.val
    let panic := fun r : Fin 2 => if r = 0 then RankFailure.unwind else .peerPanicked
    AgreedFailure ip .sameType (fun _ => 10) .ipExecErr localErrors (fun _ => initialMember)
      (fun _ => poisonedMember) (fun _ => workspace) (fun _ => scratch) ∧
    AgreedFailure { oop with overlap := true } .sameType (fun _ => 10) .oopOverlapPanic panic
      (fun _ => initialMember) (fun _ => doneMember) (fun _ => workspace) (fun _ => dead) ∧
    ¬ AgreedFailure ip .sameType (fun _ => 10) .ipExecErr localErrors (fun _ => initialMember)
      (fun r => if r = 0 then poisonedMember else initialMember) (fun _ => workspace)
      (fun _ => scratch) := by
  intro localErrors panic
  refine ⟨⟨fun _ => ?_, fun r => ⟨r.val, rfl⟩⟩,
    ⟨fun _ => workspace_reuse.2.2.1, ⟨0, rfl⟩, ?_⟩, ?_⟩
  · simp [RunContract, resourceError, overlapUnsupported, OwnershipContract, ip, oop,
      initialMember, workspace, scratch, poisonedMember]
  · intro r; fin_cases r; exact .inl rfl; exact .inr rfl
  · intro h; have wrong := h.1 1
    simp [RunContract, initialMember] at wrong

theorem carrier_poison :
    RunContract ip .sameType 10 .success initialMember { doneMember with carrier := .active .inverse }
      workspace scratch ∧
    RunContract ip .sameType 10 .ipExecErr initialMember poisonedMember workspace scratch ∧
    ¬ RunContract ip .sameType 10 .success poisonedMember doneMember workspace scratch ∧
    ¬ carrierSystem.Allowed .poisoned (.active .inverse) := by
  refine ⟨?_, ?_, ?_, poisoned_never_recovers _⟩ <;>
    simp [RunContract, resourceError, overlapUnsupported, OwnershipContract, Completed, ip, oop, initialMember,
      doneMember, workspace, scratch, poisonedMember, ApiDir.flip]

theorem owner_rejection :
    resourceError ip true { initialMember with carrierOwner := 0 } workspace = some .workspaceMismatch ∧
    resourceError ip true poisonedMember workspace = some .invalidCarrierState ∧
    resourceError { ip with dir := .inverse } true initialMember workspace = some .invalidCarrierState ∧
    resourceError ip false initialMember workspace = some .unsupported ∧
    resourceError oop true initialMember { workspace with inPlaceOnly := true } = some .workspaceMismatch ∧
    ¬ RunContract ip .sameType 10 (.preflightErr .invalidCarrierState)
      poisonedMember poisonedMember workspace scratch := by
  simp [resourceError, overlapUnsupported, OwnershipContract, RunContract, PreflightFailurePreservesState,
    ip, oop, initialMember, workspace, scratch, poisonedMember]

theorem preflight_order :
    let only := { workspace with inPlaceOnly := true }
    resourceError oop true initialMember only (some .invalidInputLayout) = some .invalidInputLayout ∧
    resourceError oop true initialMember { only with owner := 1 } (some .invalidInputLayout) =
      some .workspaceMismatch ∧
    RunContract oop .sameType 10 (.preflightErr .otherPreflight) initialMember initialMember only only ∧
    ¬ RunContract oop .sameType 10 (.preflightErr .workspaceMismatch) initialMember initialMember dead dead := by
  exact ⟨rfl, rfl, ⟨rfl, .inr rfl, rfl⟩, unusable_outside_contract _ _ _ _ _ _ _ _ rfl⟩

private def asymmetricStandaloneMembers : Fin 2 → Member ℕ := fun _ => initialMember
private def asymmetricStandaloneWorkspaces : Fin 2 → Workspace := twoRank { workspace with owner := 4 } workspace
private def noStandaloneStructural : Fin 2 → Option Error := fun _ => none
private def asymmetricStandaloneErrors : Fin 2 → Error := twoRank .workspaceMismatch .otherPreflight
private def mutatedStandaloneMembers : Fin 2 → Member ℕ := twoRank initialMember { initialMember with dst := 99 }
private def structuralPrecedenceWorkspace : Fin 2 → Workspace := twoRank { workspace with inPlaceOnly := true } workspace
private def structuralPrecedence : Fin 2 → Option Error := twoRank (some .otherPreflight) none
private def overlapPrecedenceRun : Run := { oop with overlap := true, method := .allToAllv }

private def standaloneWitnessEncode (dir : ApiDir) (inPlace timing overlap : Bool) : ℕ :=
  (if dir = .inverse then 8 else 0) + (if inPlace then 4 else 0) +
    (if timing then 2 else 0) + (if overlap then 1 else 0)

private theorem standaloneWitnessEncode_injective : StandaloneOpEncodeInjective standaloneWitnessEncode := by
  intro d1 i1 t1 o1 d2 i2 t2 o2 h
  cases d1 <;> cases d2 <;> cases i1 <;> cases i2 <;>
    cases t1 <;> cases t2 <;> cases o1 <;> cases o2 <;>
    simp [standaloneWitnessEncode] at h ⊢

private def standaloneWitnessHeader : StandaloneHeader :=
  ⟨.single, standaloneWitnessEncode .forward false false false, 2, 2, 0⟩
private def standaloneWitnessHeaders : Fin 2 → StandaloneHeader := fun _ => standaloneWitnessHeader
private def standaloneWitnessOutputs : Fin 2 → Member ℕ := fun _ => Completed oop initialMember 10
private def standaloneWitnessWorkspaces : Fin 2 → Workspace := fun _ => workspace
private def inconsistentStandaloneHeaders : Fin 2 → StandaloneHeader :=
  twoRank standaloneWitnessHeader { standaloneWitnessHeader with operation := standaloneWitnessHeader.operation + 1 }
private def constantStandaloneEncode (_ : ApiDir) (_ _ _ : Bool) : ℕ := 0
private def inconsistentStandaloneRun : Run := { oop with dir := .inverse }
private def unwoundStandaloneOutputs : Fin 2 → Member ℕ :=
  twoRank { initialMember with carrier := .poisoned } { initialMember with dst := 99 }
private def unwoundStandaloneWorkspaces : Fin 2 → Workspace := twoRank workspace dead

private theorem asymmetricStandalone_preflight_errors :
    standalonePreflightErrors oop .sameType asymmetricStandaloneMembers
      asymmetricStandaloneWorkspaces noStandaloneStructural true = some asymmetricStandaloneErrors := by
  decide

private theorem unwindStandalone_no_preflight :
    standalonePreflightErrors ip .sameType (fun _ : Fin 2 => initialMember)
      (fun _ => workspace) noStandaloneStructural true = none := by
  decide

private theorem standaloneWitness_entry :
    standaloneEntryError standaloneWitnessHeaders .agreed = none := by
  simp [standaloneEntryError, standaloneWitnessHeaders, standaloneWitnessHeader]

private theorem standaloneWitness_no_preflight :
    standalonePreflightErrors oop .sameType asymmetricStandaloneMembers
      standaloneWitnessWorkspaces noStandaloneStructural true = none := by
  decide

theorem checked_standalone_fft_preflight :
    let exp : Fin 2 → ℕ := fun _ => 10
    let asymM := asymmetricStandaloneMembers
    let asymW := asymmetricStandaloneWorkspaces
    let noStruct := noStandaloneStructural
    let witH := standaloneWitnessHeaders
    let witO := standaloneWitnessOutputs
    let witW := standaloneWitnessWorkspaces
    let runOop out m1 m2 w1 w2 := CheckedStandaloneRun oop .sameType exp noStruct true out m1 m2 w1 w2
    let call enc hdr d r out m2 w :=
      CheckedStandaloneCall enc hdr d r .sameType exp noStruct out asymM m2 w w
    standalonePreflightErrors oop .sameType asymM asymW noStruct true =
      some asymmetricStandaloneErrors ∧
    runOop (.preflightRejected asymmetricStandaloneErrors) asymM asymM asymW asymW ∧
    RunContract oop .sameType 10 (.preflightErr .workspaceMismatch) initialMember initialMember
      (asymW 0) (asymW 0) ∧
    RunContract oop .sameType 10 (.preflightErr .otherPreflight) initialMember initialMember
      (asymW 0) (asymW 0) ∧
    ¬ runOop (.preflightRejected (fun _ => .workspaceMismatch)) asymM asymM asymW asymW ∧
    ¬ runOop (.preflightRejected (fun _ => .otherPreflight)) asymM asymM asymW asymW ∧
    ¬ runOop (.preflightRejected asymmetricStandaloneErrors) asymM mutatedStandaloneMembers asymW asymW ∧
    (standalonePreflightErrors oop .sameType (fun _ : Fin 2 => initialMember)
      structuralPrecedenceWorkspace structuralPrecedence true).map (fun errs => errs 0) =
        some .otherPreflight ∧
    resourceError oop true initialMember (structuralPrecedenceWorkspace 0) none true =
      some .workspaceMismatch ∧
    (standalonePreflightErrors overlapPrecedenceRun .sameType (fun _ : Fin 2 => initialMember)
      structuralPrecedenceWorkspace structuralPrecedence true).map (fun errs => errs 0) =
        some .unsupported ∧
    ¬ runOop (.completed .success) asymM asymM (fun _ => dead) (fun _ => dead) ∧
    ¬ CheckedStandaloneRun oop .sameType exp (fun _ => some .invalidShape) true
      (.completed .success) asymM asymM asymW asymW ∧
    CheckedStandaloneRun ip .sameType exp noStruct true (.unwound 0)
      (fun _ => initialMember) unwoundStandaloneOutputs (fun _ => workspace) unwoundStandaloneWorkspaces ∧
    standaloneEntryError witH .agreed = none ∧
    call standaloneWitnessEncode witH .agreed oop (.completed .success) witO witW ∧
    standaloneEntryError witH .mismatch = some .otherPreflight ∧
    resourceError oop true (asymM 0) (asymW 0) = some .workspaceMismatch ∧
    standalonePreflightErrors oop .sameType asymM asymW noStruct false =
      some (fun _ => .otherPreflight) ∧
    ¬ call standaloneWitnessEncode witH .mismatch oop
      (.preflightRejected asymmetricStandaloneErrors) asymM asymW ∧
    ¬ call standaloneWitnessEncode witH .mismatch oop (.completed .success) witO asymW ∧
    ¬ CheckedStandaloneRun ip .sameType exp noStruct true (.completed .ipPanic)
      (fun _ => initialMember) (fun _ => poisonedMember) (fun _ => workspace) (fun _ => workspace) ∧
    ¬ runOop (.completed (.preflightErr .otherPreflight)) asymM asymM witW witW ∧
    standaloneEntryError inconsistentStandaloneHeaders .agreed = some .otherPreflight ∧
    ¬ call constantStandaloneEncode witH .agreed oop (.completed .success) witO witW ∧
    ¬ call standaloneWitnessEncode witH .agreed inconsistentStandaloneRun
      (.completed .success) witO witW := by
  dsimp only
  have hAsym := asymmetricStandalone_preflight_errors
  have hAsymChecked : CheckedStandaloneRun oop .sameType (fun _ : Fin 2 => 10)
      noStandaloneStructural true (.preflightRejected asymmetricStandaloneErrors)
      asymmetricStandaloneMembers asymmetricStandaloneMembers asymmetricStandaloneWorkspaces
      asymmetricStandaloneWorkspaces := by
    unfold CheckedStandaloneRun; rw [hAsym]
    simp [PreflightFailurePreservesState, asymmetricStandaloneMembers,
      asymmetricStandaloneWorkspaces, noStandaloneStructural, workspace]
  have hUnwind : CheckedStandaloneRun ip .sameType (fun _ : Fin 2 => 10)
      noStandaloneStructural true (.unwound 0) (fun _ => initialMember)
      unwoundStandaloneOutputs (fun _ => workspace) unwoundStandaloneWorkspaces := by
    unfold CheckedStandaloneRun; rw [unwindStandalone_no_preflight]
    refine ⟨fun _ => by simp [workspace], fun _ => .inl rfl, ?_⟩
    simp [RunContract, resourceError, OwnershipContract, overlapUnsupported,
      unwoundStandaloneOutputs, unwoundStandaloneWorkspaces, ip, oop, initialMember, workspace]
  have hGoodEntry := standaloneWitness_entry
  have hGoodRun : CheckedStandaloneRun oop .sameType (fun _ : Fin 2 => 10)
      noStandaloneStructural true (.completed .success) asymmetricStandaloneMembers
      standaloneWitnessOutputs standaloneWitnessWorkspaces standaloneWitnessWorkspaces := by
    unfold CheckedStandaloneRun; rw [standaloneWitness_no_preflight]
    refine ⟨fun _ => by simp [standaloneWitnessWorkspaces, workspace], fun _ => .inl rfl, ?_⟩
    simp [RunContract, resourceError, OwnershipContract, overlapUnsupported,
      asymmetricStandaloneMembers, standaloneWitnessOutputs, standaloneWitnessWorkspaces,
      oop, initialMember, workspace, Completed]
  have hDead := checkedStandaloneRun_unusable_rejected oop .sameType (fun _ : Fin 2 => 10)
    noStandaloneStructural true (.completed .success) asymmetricStandaloneMembers
    asymmetricStandaloneMembers (fun _ => dead) (fun _ => dead) 0 rfl
  have hBadStruct := checkedStandaloneRun_invalid_structural_rejected oop .sameType
    (fun _ : Fin 2 => 10) (fun _ => some .invalidShape) true (.completed .success)
    asymmetricStandaloneMembers asymmetricStandaloneMembers asymmetricStandaloneWorkspaces
    asymmetricStandaloneWorkspaces 0 ⟨by decide, by decide⟩
  have hPrec := checkedStandaloneRun_pins_structural_before_inPlaceOnly oop
    overlapPrecedenceRun .sameType 0 (fun _ : Fin 2 => initialMember)
    structuralPrecedenceWorkspace structuralPrecedence rfl rfl rfl rfl rfl (by decide)
  have hGoodCall : CheckedStandaloneCall standaloneWitnessEncode standaloneWitnessHeaders .agreed
      oop .sameType (fun _ : Fin 2 => 10) noStandaloneStructural (.completed .success)
      asymmetricStandaloneMembers standaloneWitnessOutputs standaloneWitnessWorkspaces
      standaloneWitnessWorkspaces :=
    ⟨standaloneWitnessEncode_injective, fun _ => ⟨rfl, ⟨false, rfl⟩⟩, by simpa [hGoodEntry] using hGoodRun⟩
  have hMisEntry : standaloneEntryError standaloneWitnessHeaders .mismatch = some .otherPreflight := by
    simp [standaloneEntryError, standaloneWitnessHeaders, standaloneWitnessHeader]
  have hMisPref : standalonePreflightErrors oop .sameType asymmetricStandaloneMembers
      asymmetricStandaloneWorkspaces noStandaloneStructural false = some (fun _ => .otherPreflight) := by
    decide
  refine ⟨hAsym, hAsymChecked,
    ⟨rfl, .inl (by simp [resourceError, OwnershipContract, overlapUnsupported, asymmetricStandaloneWorkspaces, oop, initialMember, workspace]), rfl⟩,
    ⟨rfl, .inr (by simp [resourceError, oop]), rfl⟩,
    ?_, ?_, ?_, by simpa using hPrec.1, by simpa using hPrec.2.1, by simpa using hPrec.2.2,
    hDead, hBadStruct, hUnwind, hGoodEntry, hGoodCall, hMisEntry, by decide, hMisPref,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro h; simp [CheckedStandaloneRun, hAsym] at h
    have h1 := congrFun h.2.2.1 1; simp [asymmetricStandaloneErrors] at h1
  · intro h; simp [CheckedStandaloneRun, hAsym] at h
    have h0 := congrFun h.2.2.1 0; simp [asymmetricStandaloneErrors] at h0
  · intro h; simp only [CheckedStandaloneRun, hAsym] at h
    have hdst := congrArg (fun p : Member ℕ × Workspace => p.1.dst) (h.2.2.2 1)
    norm_num [PreflightFailurePreservesState, mutatedStandaloneMembers, asymmetricStandaloneMembers, initialMember] at hdst
  · intro h; have hrun := h.2.2; simp [CheckedStandaloneRun, hMisEntry, hMisPref] at hrun
    have h0 := congrFun hrun.2.2.1 0; simp [asymmetricStandaloneErrors] at h0
  · intro h; have hrun := h.2.2; simp [CheckedStandaloneRun, hMisEntry, hMisPref] at hrun
  · intro h; have hrun := h.2; simp [unwindStandalone_no_preflight] at hrun
  · intro h; have hrun := h.2; simp [standaloneWitness_no_preflight] at hrun
  · simp [standaloneEntryError, inconsistentStandaloneHeaders, standaloneWitnessHeader]
  · exact fun h => absurd (h.1 .forward false false false .inverse false false false rfl).1 (by decide)
  · intro h
    rcases h.2.1 hGoodEntry with ⟨_, timing, hop⟩
    have henc : standaloneWitnessEncode .forward false false false =
        standaloneWitnessEncode .inverse false timing false := by
      simpa [standaloneWitnessHeaders, standaloneWitnessHeader, inconsistentStandaloneRun, oop] using hop
    exact absurd (standaloneWitnessEncode_injective _ _ _ _ _ _ _ _ henc).1 (by decide)

private def cpuEngineOne : Engine := ⟨1, .cpu, false⟩
private def cpuEngineTwo : Engine := ⟨2, .cpu, false⟩
private def asymmetricCpuEngines : Fin 2 → Engine := twoRank cpuEngineOne cpuEngineTwo
private def brokenCpuEngines : Fin 2 → Engine :=
  twoRank cpuEngineOne { cpuEngineTwo with broken := true }
private def mismatchedProviderEngines : Fin 2 → Engine :=
  twoRank cpuEngineOne ⟨2, .fftw true 1 (by decide), false⟩
private def cpuBackends : Fin 2 → Provider := fun _ => .cpu
private def brokenEngineErrors : Fin 2 → Error := fun _ => .otherPreflight
private def mismatchedProviderErrors : Fin 2 → Error := twoRank .otherPreflight .unsupported

theorem checked_standalone_engine_preflight :
    let checked engines out member ws :=
      CheckedStandaloneRun oop .sameType (fun _ : Fin 2 => 10) noStandaloneStructural true
        out (fun _ => initialMember) (fun _ => member) (fun _ => workspace) (fun _ => ws)
        cpuBackends engines
    let rejected := StandaloneOutcome.preflightRejected brokenEngineErrors
    EngineAgreement asymmetricCpuEngines ∧
    checked asymmetricCpuEngines (.completed .success) doneMember workspace ∧
    checked brokenCpuEngines rejected initialMember workspace ∧
    ¬ checked brokenCpuEngines (.completed .success) doneMember workspace ∧
    ¬ checked brokenCpuEngines rejected poisonedMember workspace ∧
    ¬ checked brokenCpuEngines rejected initialMember scratch ∧
    checked mismatchedProviderEngines (.preflightRejected mismatchedProviderErrors)
      initialMember workspace := by
  dsimp only
  have good : standalonePreflightErrors oop .sameType (fun _ : Fin 2 => initialMember)
      (fun _ => workspace) noStandaloneStructural true cpuBackends asymmetricCpuEngines = none := by decide
  have broken : standalonePreflightErrors oop .sameType (fun _ : Fin 2 => initialMember)
      (fun _ => workspace) noStandaloneStructural true cpuBackends brokenCpuEngines =
      some brokenEngineErrors := by decide
  have mismatch : standalonePreflightErrors oop .sameType (fun _ : Fin 2 => initialMember)
      (fun _ => workspace) noStandaloneStructural true cpuBackends mismatchedProviderEngines =
      some mismatchedProviderErrors := by decide
  refine ⟨by unfold EngineAgreement; decide, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold CheckedStandaloneRun; rw [good]
    refine ⟨fun _ => rfl, fun _ => .inl rfl, ?_⟩
    simp [RunContract, runPreflightError, resourceError, OwnershipContract, overlapUnsupported,
      oop, initialMember, workspace, Completed, doneMember, Fin.forall_fin_two,
      executionEngineError, cpuBackends, asymmetricCpuEngines, cpuEngineOne, cpuEngineTwo,
      EngineAdmissible]
  · unfold CheckedStandaloneRun; rw [broken]
    exact ⟨fun _ => rfl, fun _ => .inl rfl, rfl, fun _ => rfl⟩
  · simp [CheckedStandaloneRun, broken]
  · intro h; unfold CheckedStandaloneRun at h; rw [broken] at h
    have same := congrArg (fun p : Member ℕ × Workspace => p.1.carrier) (h.2.2.2 0)
    cases same
  · intro h; unfold CheckedStandaloneRun at h; rw [broken] at h
    have same := congrArg (fun p : Member ℕ × Workspace => p.2.scratch) (h.2.2.2 0)
    cases same
  · unfold CheckedStandaloneRun; rw [mismatch]
    exact ⟨fun _ => rfl, fun _ => .inl rfl, rfl, fun _ => rfl⟩

private def badMember := { poisonedMember with carrierOwner := 0 }
private def overlapIp : Run := { ip with overlap := true }

/-- #371: `descriptorReady = false` reports `otherPreflight` before overlap/ownership/carrier checks (same-type only) without mutation. -/
theorem pre_resource_preparation_failed :
    resourceError ip true { initialMember with carrierOwner := 0 } workspace none false =
      some .otherPreflight ∧
    resourceError ip true poisonedMember workspace none false = some .otherPreflight ∧
    resourceError overlapIp true badMember workspace none false = some .otherPreflight ∧
    resourceError ip false initialMember workspace none false = some .unsupported ∧
    resourceError overlapIp true badMember workspace (descriptorReady := true) = some .unsupported ∧
    resourceError ip true badMember workspace (descriptorReady := true) = some .workspaceMismatch ∧
    resourceError oop true initialMember workspace (some .invalidInputLayout)
      (descriptorReady := true) = some .invalidInputLayout ∧
    RunContract overlapIp .sameType 10 (.preflightErr .otherPreflight) badMember badMember
      workspace workspace ∧
    RunContract overlapIp .sameType 10 (.preflightErr .unsupported) badMember badMember
      workspace workspace ∧
    ¬ RunContract overlapIp .sameType 10 (.preflightErr .workspaceMismatch) badMember badMember
      workspace workspace ∧
    ¬ RunContract ip .sameType 10 (.preflightErr .invalidCarrierState) badMember badMember
      workspace workspace ∧
    ¬ RunContract ip .sameType 10 (.preflightErr .otherPreflight) poisonedMember initialMember
      workspace workspace ∧
    ¬ RunContract ip .sameType 10 (.preflightErr .otherPreflight) poisonedMember poisonedMember
      workspace scratch ∧
    ¬ RunContract ip .sameType 10 (.preflightErr .otherPreflight) poisonedMember poisonedMember
      dead dead ∧
    ¬ RunContract ip .realToComplex 10 (.preflightErr .otherPreflight) initialMember initialMember
      workspace workspace := by
  simp [resourceError, overlapUnsupported, OwnershipContract, RunContract,
    PreflightFailurePreservesState, ip, oop, overlapIp, initialMember, poisonedMember, badMember,
    workspace, scratch, dead]

theorem misplaced_real_axis :
    let p := { fftPlan with transform := .r2c 0 .backward }
    ∀ planes x y ws next, ¬ SingleRun p oop 0 0 planes .success x y ws next := by
  intro p planes x y ws next h
  obtain ⟨listed, shape, _, resolved, _, axes, _, eq, last, _⟩ := h.1.2
  rw [resolved] at eq
  cases Option.some.inj eq
  exact Fin.zero_ne_one last

theorem invalid_spectrum :
    RunContract oop (.complexToReal false) 10 .invalidSpectrum initialMember initialMember
      workspace scratch ∧
    ¬ RunContract oop (.complexToReal false) 10 .invalidSpectrum initialMember doneMember
      workspace scratch ∧
    ¬ RunContract oop (.complexToReal false) 10 .success initialMember doneMember workspace scratch := by
  simp [RunContract, resourceError, overlapUnsupported, OwnershipContract, oop, initialMember, doneMember, workspace, scratch]

private def zeroPlane : Plane := ⟨true, 0, 0, 0⟩
private def badPlane : Plane := ⟨true, 1, 0, 1⟩

theorem endpoint_planes :
    SpectrumAccepted 1 2 0 0 (fun _ _ => zeroPlane) ∧
    ¬ SpectrumAccepted 1 2 0 0 (fun b _ => if b = 1 then badPlane else zeroPlane) ∧
    ¬ SpectrumAccepted 4 1 0 0 (fun _ k => if k = 2 then badPlane else zeroPlane) ∧
    SpectrumAccepted 5 1 0 0 (fun _ k => if k = 2 then badPlane else zeroPlane) ∧
    ¬ SpectrumAccepted 1 1 0 0 (fun _ _ => { zeroPlane with finite := false }) := by
  have good : SpectrumPlaneAccepted 0 0 0 0 0 := exactHermitian_accepted 0 0 0 le_rfl le_rfl le_rfl
  have bad : ¬ SpectrumPlaneAccepted 0 0 1 0 1 := by norm_num [SpectrumPlaneAccepted]
  refine ⟨fun _ _ _ => ⟨rfl, good⟩, fun h => bad (h 1 0 (.inl ⟨by decide, rfl⟩)).2,
    fun h => bad (h 0 2 (.inr ⟨by decide, by decide, rfl⟩)).2, ?_, ?_⟩
  · intro b k hk
    obtain ⟨_, rfl⟩ := (odd_gt_one_only_dc 5 k (by decide)).mp hk
    exact ⟨rfl, good⟩
  · intro h; exact Bool.noConfusion (h 0 0 (.inl ⟨by decide, rfl⟩)).1

private def headers (src dst : ℕ) : Fin 2 → Header := fun _ => ⟨.collection, 7, 1, src, dst⟩

theorem count_rejection :
    let c : PencilSpec.Spec.Fft.DistributedFftExecution.Collection 2 1 ℕ :=
      ⟨oop, headers 1 0, rfl, .agreed, fun _ => .cpu, fun _ => serialEngine,
        fun _ _ => none, fun _ _ => .sameType, fun _ _ => 10⟩
    ∀ b, CollectionStep c .enter (.rejected (fun _ => .countMismatch)) (.ready b) (.returned b) ∧
      ¬ CollectionStep c .enter .accepted (.ready b) (.running b) := by
  intro c b
  have err : entryError c.headers c.descriptor c.run c.backends c.engines =
      some (fun _ => .countMismatch) := by
    simp [c, headers, entryError]
  refine ⟨.entryFailure err, ?_⟩
  intro step
  cases step with | begin ok => exact absurd ok.1 (by rw [err]; simp)

theorem single_spectrum :
    let p : Plan 2 := ⟨fun _ => 1, [0], by decide, by decide, .c2r 0 .backward, []⟩
    let data : Member (Fin p.extra.prod → Field 2) :=
      ⟨fun _ _ => Complex.I, fun _ _ => 0, 3, .active .forward⟩
    SingleRun p oop 0 0 (fun _ _ => badPlane) .invalidSpectrum data data workspace scratch ∧
    ¬ SingleRun p oop 0 0 (fun _ _ => badPlane) .success data data workspace scratch := by
  intro p data
  have rejected : ¬ SpectrumAccepted 1 p.extra.prod 0 0 (fun _ _ => badPlane) := by
    intro h
    have := (h ⟨0, by decide⟩ 0 (.inl ⟨by decide, rfl⟩)).2
    norm_num [SpectrumPlaneAccepted, badPlane] at this
  constructor
  · have valid : ValidTransform p := by
      refine ⟨fun _ => Nat.zero_lt_succ _, [0], some [1], [], rfl, [0], [1],
        by decide, rfl, rfl, rfl, rfl, ?_, ?_⟩
      · intro i hi
        have eq : i = 0 := by change i < 1 at hi; omega
        subst i; exact ⟨Nat.zero_lt_succ _, rfl⟩
      · intro a; fin_cases a <;> rfl
    refine ⟨valid, .complexToReal false, ⟨?_, false, rfl, iff_of_false (by decide) rejected⟩, ?_⟩
    · intro b k hk _
      obtain ⟨_, rfl⟩ := (odd_gt_one_only_dc 1 k (by decide)).mp hk
      refine ⟨{fun _ => 0}, ?_, ?_⟩
      · intro g
        simp only [Finset.mem_singleton]
        constructor
        · rintro rfl; exact ⟨rfl, fun _ => Nat.zero_lt_succ _⟩
        · intro h; funext i; exact Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ (h.2 i))
      · simp [boundaryValues, p, data, oop, badPlane, FftNorm.backwardScale, transverseInverse,
          PencilSpec.Spec.Fft.R2cNd.applyAxisList]
    · simp [RunContract, resourceError, overlapUnsupported, OwnershipContract, oop, workspace, scratch]
  · rintro ⟨_, kind, ⟨_, accepted, rfl, ha⟩, ok⟩
    have hf : accepted = false := Bool.eq_false_iff.mpr (fun h => rejected (ha.mp h))
    subst accepted
    exact ok.2.2.2.2.2.2.1 rfl

theorem entry_precedence :
    entryErrorAt (headers 0 1) .mismatch oop (fun _ => .cpu) (fun _ => serialEngine) 0 =
      some .countMismatch ∧
    entryErrorAt (headers 0 0) .mismatch oop (fun _ => .cpu) (fun _ => serialEngine) 0 =
      some .headerMismatch ∧
    entryErrorAt (headers 0 0) .agreed oop (fun _ => .cpu) (fun _ => serialEngine) 0 =
      some .empty ∧
    entryErrorAt (headers 2 2) .mismatch oop (fun _ => .cpu) (fun _ => serialEngine) 0 =
      some .headerMismatch ∧
    entryErrorAt (headers 2 2) .preparationError oop (fun _ => .cpu) (fun _ => serialEngine) 0 =
      some .descriptor ∧
    entryErrorAt (headers 2 2) .agreed { ip with overlap := true }
      (fun _ => .cpu) (fun _ => serialEngine) 0 = some (.member 0 .unsupported) ∧
    entryErrorAt (fun r : Fin 2 => { headers 0 1 r with call := if r = 0 then .collection else .single })
      .agreed oop (fun _ => .cpu) (fun _ => serialEngine) 0 = some .headerMismatch := by
  unfold entryErrorAt entryError; decide

private def calls : PencilSpec.Spec.Fft.DistributedFftExecution.Collection 2 3 ℕ :=
  ⟨oop, headers 3 3, rfl, .agreed, fun _ => .cpu, fun _ => serialEngine,
    fun _ _ => none, fun _ _ => .sameType, fun _ _ => 10⟩
theorem collection_dc :
    let c : PencilSpec.Spec.Fft.DistributedFftExecution.Collection 2 3 ℂ :=
      ⟨oop, headers 3 3, rfl, .agreed, fun _ => .cpu, fun _ => serialEngine,
        fun _ _ => none, fun _ _ => .sameType, fun _ _ => 4⟩
    let project := fun (_ : Fin 2) (field : Fin fftPlan.extra.prod → PencilSpec.Spec.Fft.DistributedFft.Field 2) =>
      field ⟨0, by decide⟩ (fun _ => 0)
    let values := fun config => CollectionValues fftPlan config (fun _ _ _ => 1) project
      0 0 (fun _ _ _ => zeroPlane)
    values c ∧ ¬ values { c with expected := fun _ _ => 1 } := by
  intro c project values
  have valid : ValidTransform fftPlan := (legal_route (Equiv.refl _)).1.2.2.2.2.2
  refine ⟨⟨valid, fun _ _ => ⟨rfl, two_layouts.2.2.symm⟩⟩, ?_⟩
  intro h
  have bad : (1 : ℂ) = 4 := (h.2 0 0).2.trans two_layouts.2.2
  norm_num at bad

private def batch : Batch 2 3 ℕ := ⟨fun _ _ => initialMember, fun _ => workspace⟩
private def afterFailure : Batch 2 3 ℕ :=
  ⟨fun _ i => if i = 2 then initialMember else doneMember, fun _ => scratch⟩
private def failure : Fin 2 → CollectionError := fun _ => .member 1 .stage
private def brokenEntryErrors : Fin 2 → CollectionError :=
  fun _ => .member 0 .otherPreflight
private def mismatchedEntryErrors : Fin 2 → CollectionError :=
  twoRank (.member 0 .otherPreflight) (.member 0 .unsupported)
private def brokenEngineCollection : Collection 2 3 ℕ :=
  { calls with engines := brokenCpuEngines }
private def mismatchedEngineCollection : Collection 2 3 ℕ :=
  { calls with engines := mismatchedProviderEngines }
private def emptyBrokenCollection : Collection 2 0 ℕ where
  run := oop
  headers := headers 0 0
  count := rfl
  descriptor := .agreed
  backends := fun _ => .cpu
  engines := brokenCpuEngines
  checks := fun _ i => Fin.elim0 i
  kinds := fun _ i => Fin.elim0 i
  expected := fun _ i => Fin.elim0 i
private def emptyValidCollection : Collection 2 0 ℕ :=
  { emptyBrokenCollection with engines := asymmetricCpuEngines }
private def emptyBatch : Batch 2 0 ℕ :=
  ⟨fun _ i => Fin.elim0 i, fun _ => workspace⟩

theorem collection_engine_preflight :
    CollectionStep brokenEngineCollection .enter (.rejected brokenEntryErrors)
      (.ready batch) (.returned batch) ∧
    CollectionStep mismatchedEngineCollection .enter (.rejected mismatchedEntryErrors)
      (.ready batch) (.returned batch) ∧
    CollectionStep emptyBrokenCollection .enter (.rejected brokenEntryErrors)
      (.ready emptyBatch) (.returned emptyBatch) ∧
    entryError emptyValidCollection.headers emptyValidCollection.descriptor emptyValidCollection.run
      emptyValidCollection.backends emptyValidCollection.engines = some (fun _ => .empty) := by
  have broken : entryError brokenEngineCollection.headers brokenEngineCollection.descriptor
      brokenEngineCollection.run brokenEngineCollection.backends brokenEngineCollection.engines =
        some brokenEntryErrors := by decide
  have mismatched : entryError mismatchedEngineCollection.headers mismatchedEngineCollection.descriptor
      mismatchedEngineCollection.run mismatchedEngineCollection.backends mismatchedEngineCollection.engines =
        some mismatchedEntryErrors := by decide
  have emptyBroken : entryError emptyBrokenCollection.headers emptyBrokenCollection.descriptor
      emptyBrokenCollection.run emptyBrokenCollection.backends emptyBrokenCollection.engines =
        some brokenEntryErrors := by decide
  exact ⟨.entryFailure broken, .entryFailure mismatched, .entryFailure emptyBroken, by decide⟩

private theorem canRun : Prepared calls batch := by
  refine ⟨?_, fun _ => rfl, fun _ _ => ?_⟩
  · simp [entryError, calls, headers, oop, overlapUnsupported, executionEngineError,
      serialEngine, EngineAdmissible]
  · rfl

theorem member_panic : (collectionSystem calls).Reachable .aborted ∧
    ∀ t, ¬ (collectionSystem calls).next .aborted t :=
  ⟨panic_reachable calls batch canRun 1 (by intro _ _ _ h; cases h), aborted_terminal calls⟩

theorem member_preflight :
    let check : Fin 2 → Fin 3 → Option PencilSpec.Spec.Fft.DistributedFft.Error :=
      fun r i => if r = 1 ∧ i = 2 then some .invalidInputLayout else none
    let rejected := { calls with checks := check }
    let errors : Fin 2 → CollectionError := fun r =>
      if r = 1 then .member 2 .invalidInputLayout else .peerPreflight 2
    CollectionStep rejected .enter (.rejected errors) (.ready batch) (.returned batch) ∧
    ¬ Prepared rejected batch := by
  intro check rejected errors
  have first : FirstRejected rejected batch 2 := by
    refine ⟨?_, ⟨1, by intro h; cases h⟩⟩
    intro i hi r
    fin_cases i <;> fin_cases r <;> first | rfl | contradiction
  have eq : errors = memberError rejected batch 2 := by funext r; fin_cases r <;> rfl
  rw [eq]
  exact ⟨.memberFailure canRun.1 first, (by intro h; cases h.2.2 1 2)⟩

theorem execution_prefix :
    CollectionStep calls (.fail 1) (.rejected failure) (.running batch) (.returned afterFailure) ∧
    ¬ FailureAt calls 1 batch batch failure ∧
    ¬ FailureAt calls 1 batch { afterFailure with member := fun _ _ => doneMember } failure ∧
    ¬ FailureAt calls 1 batch afterFailure (fun _ => .peerExecution 1) := by
  refine ⟨.fail canRun ⟨⟨0, .stage, rfl⟩, fun _ => ⟨?_, ?_⟩,
    .inr fun _ => .inr ⟨rfl, .inr (.inl ⟨rfl, workspace_reuse.1⟩)⟩⟩, ?_, ?_, ?_⟩
  · intro j hj
    have eq : j = 0 := Fin.ext (by change j.val < 1 at hj; omega)
    subst j; exact ⟨rfl, by intro h; cases h⟩
  · intro j hj
    have eq : j = 2 := Fin.ext (by change 1 < j.val at hj; change _ = 2; omega)
    subst j; rfl
  · intro h; exact absurd (h.2.1 0 |>.1 0 (by decide)).1 (by decide)
  · intro h; exact absurd ((h.2.1 0).2 2 (by decide)) (by decide)
  · rintro ⟨⟨_, _, eq⟩, _⟩; cases eq

private def ipCalls : PencilSpec.Spec.Fft.DistributedFftExecution.Collection 2 3 ℕ := { calls with run := ip }
private def ipDone : Batch 2 3 ℕ :=
  ⟨fun _ i => if i = 0 then { doneMember with carrier := .active .inverse } else initialMember,
    fun _ => workspace⟩
private def oopDone : Batch 2 3 ℕ :=
  ⟨fun _ i => if i = 0 then doneMember else initialMember, fun _ => workspace⟩
private def written (b : Batch 2 3 ℕ) : Batch 2 3 ℕ :=
  { b with member := fun r i => if i = 1 then doneMember else b.member r i }
private def unready : Fin 2 → CollectionError := fun _ => .member 1 .otherPreflight

/-- #358: member 1 pre-transaction failure preserves committed member 0, active in-place carriers, and member 1/workspace state. -/
theorem member_before_transaction :
    CollectionStep ipCalls (.fail 1) (.rejected unready) (.running batch) (.returned ipDone) ∧
    CollectionStep calls (.fail 1) (.rejected unready) (.running batch) (.returned oopDone) ∧
    ¬ FailureAt ipCalls 1 batch (written ipDone) unready ∧
    ¬ FailureAt calls 1 batch (written oopDone) unready ∧
    ¬ FailureAt ipCalls 1 batch ipDone (fun _ => .member 1 .workspaceMismatch) ∧
    ¬ FailureAt ipCalls 1 batch { ipDone with work := fun _ => scratch } unready ∧
    ¬ FailureAt calls 1 batch { oopDone with work := fun _ => scratch } unready := by
  have head (c : PencilSpec.Spec.Fft.DistributedFftExecution.Collection 2 3 ℕ) (after : Batch 2 3 ℕ)
      (done : ∀ r, after.member r 0 = Completed c.run initialMember 10)
      (kinds : ∀ r i, c.kinds r i = .sameType) (expected : ∀ r i, c.expected r i = 10) (r) :
      ∀ i < (1 : Fin 3), after.member r i = Completed c.run (batch.member r i) (c.expected r i) ∧
        c.kinds r i ≠ .complexToReal false := fun i hi => by
    obtain rfl : i = 0 := Fin.ext (by change i.val < 1 at hi; omega)
    rw [kinds, expected]; exact ⟨done r, by intro h; cases h⟩
  have tail (after : Batch 2 3 ℕ) (r) (same : after.member r 2 = initialMember) :
      ∀ i > (1 : Fin 3), after.member r i = batch.member r i := fun i hi => by
    obtain rfl : i = 2 := Fin.ext (by change 1 < i.val at hi; change _ = 2; omega)
    exact same
  have canRunIp : Prepared ipCalls batch :=
    ⟨by simp [entryError, ipCalls, calls, headers, ip, oop, overlapUnsupported,
      executionEngineError, serialEngine, EngineAdmissible],
      fun _ => rfl, fun _ _ => rfl⟩
  have noIp {after errs}
      (hpre : ¬ PreTransactionFailure ipCalls.run (ipCalls.kinds 0 1) (ipCalls.expected 0 1)
        (1 : Fin 3).val (batch.member 0 1) (after.member 0 1) (batch.work 0) (after.work 0) (errs 0))
      (hrc : (after.member 0 1).carrier ≠ .poisoned) : ¬ FailureAt ipCalls 1 batch after errs :=
    fun h => h.2.2.elim (fun pre => hpre (pre 0)) fun failed =>
      (failed 0).elim (fun ⟨_, _, rc⟩ => hrc rc.2.2.2.2.2.2.2.1) (fun ⟨op, _⟩ => Bool.noConfusion op)
  have noOop {after}
      (hpre : ¬ PreTransactionFailure calls.run (calls.kinds 0 1) (calls.expected 0 1)
        (1 : Fin 3).val (batch.member 0 1) (after.member 0 1) (batch.work 0) (after.work 0) (unready 0)) :
      ¬ FailureAt calls 1 batch after unready :=
    fun h => h.2.2.elim (fun pre => hpre (pre 0)) fun failed => by
      rcases failed 0 with ⟨hip, -⟩ | ⟨-, ⟨e, -⟩ | ⟨e, -⟩ | ⟨e, -⟩⟩
      · exact Bool.noConfusion hip
      all_goals exact absurd e (by decide)
  exact ⟨.fail canRunIp ⟨⟨0, _, rfl⟩, fun r => ⟨head ipCalls ipDone (fun _ => rfl)
      (fun _ _ => rfl) (fun _ _ => rfl) r, tail ipDone r rfl⟩,
      .inl fun _ => ⟨_, rfl, rfl, .inr rfl, rfl⟩⟩,
    .fail canRun ⟨⟨0, _, rfl⟩, fun r => ⟨head calls oopDone (fun _ => rfl)
      (fun _ _ => rfl) (fun _ _ => rfl) r, tail oopDone r rfl⟩,
      .inl fun _ => ⟨_, rfl, rfl, .inr rfl, rfl⟩⟩,
    noIp (fun ⟨_, _, _, _, s⟩ => absurd (congrArg Prod.fst s) (by decide)) (by decide),
    noOop (fun ⟨_, _, _, _, s⟩ => absurd (congrArg Prod.fst s) (by decide)),
    noIp (fun ⟨_, he, _, err, _⟩ => by
      obtain ⟨-, rfl⟩ := CollectionError.member.inj he; exact absurd err (by decide)) (by decide),
    noIp (fun ⟨_, _, _, _, s⟩ => absurd (congrArg Prod.snd s) (by decide)) (by decide),
    noOop (fun ⟨_, _, _, _, s⟩ => absurd (congrArg Prod.snd s) (by decide))⟩

private def mixedIp : Batch 2 3 ℕ :=
  { ipDone with member := fun r i =>
      if r = 0 ∧ i = 1 then { initialMember with carrier := .poisoned } else ipDone.member r i }
private def mixedErrors : Fin 2 → CollectionError := twoRank (.member 1 .stage) (.member 1 .otherPreflight)

/-- #358: `FailureAt` rejects mixing rank 0 poisoned member 1 with rank 1 pre-transaction failure. -/
theorem mixed_member_outcome :
    (∀ r, (∀ i < (1 : Fin 3), mixedIp.member r i = Completed ip (batch.member r i) 10 ∧
        ipCalls.kinds r i ≠ .complexToReal false) ∧
      ∀ i > (1 : Fin 3), mixedIp.member r i = batch.member r i) ∧
    FailedMember ip .sameType 10 1 initialMember (mixedIp.member 0 1) workspace workspace
      (mixedErrors 0) ∧
    PreTransactionFailure ip .sameType 10 1 initialMember (mixedIp.member 1 1) workspace workspace
      (mixedErrors 1) ∧
    ¬ FailureAt ipCalls 1 batch mixedIp mixedErrors := by
  refine ⟨fun r => ⟨fun i hi => ?_, fun i hi => ?_⟩,
    .inl ⟨rfl, ⟨_, rfl⟩, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩,
    ⟨_, rfl, rfl, .inr rfl, rfl⟩,
    fun h => h.2.2.elim (fun pre => let ⟨_, _, _, _, s⟩ := pre 0; absurd (congrArg Prod.fst s) (by decide))
      fun failed => (failed 1).elim (fun ⟨_, _, rc⟩ => absurd rc.2.2.2.2.2.2.2.1 (by decide))
        (fun ⟨op, _⟩ => Bool.noConfusion op)⟩
  · obtain rfl : i = 0 := Fin.ext (by change i.val < 1 at hi; omega)
    fin_cases r <;> exact ⟨rfl, by intro h; cases h⟩
  · obtain rfl : i = 2 := Fin.ext (by change 1 < i.val at hi; change _ = 2; omega)
    fin_cases r <;> rfl

end Distributed

end PencilSpecTests.DistributedFft
