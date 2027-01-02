import PencilSpec.Algorithm.Fft.FftCollectionProtocol.Safety

/-! The nine protocol mutations of #339 and #358. -/
namespace PencilSpec.Algorithm.Fft.FftCollectionProtocol.Mutations

open PencilSpec.Spec.Fft.DistributedFft PencilSpec.Spec.Fft.DistributedFftExecution PencilSpec.Spec.Protocol
open FftCollectionProtocol.WireEntry FftCollectionProtocol.RouteWalk FftCollectionProtocol.SingleRun
  FftCollectionProtocol.Collection FftCollectionProtocol.Safety

/-! ## Fixtures -/

/-- Representative abstract descriptor fixture (`scalarWidth = 8` for `f64`, abstract revision tag
`0`). -/
def desc (method : Method) : DescriptorFields :=
  ⟨[4, 4], [2], [], 8, [1, 1], (1, 1), 0, 0, 0, method, false, [0, 0, 0], 0⟩

def call (ip ov : Bool) (method : Method) : RankCall :=
  ⟨true, .forward, ip, false, ov, 1, 2, 2, desc method, .cpu, rfl, serialEngine⟩

def member : Member ℕ := ⟨0, 0, 0, .active .forward⟩

def oopWs : Ws := ⟨0, some true, none, 0⟩

def ipWs : Ws := ⟨0, none, none, 0⟩

def batch (w : Ws) : CBatch 2 2 ℕ := ⟨fun _ _ => member, fun _ => w⟩

/-- No fault; a failed write leaves `2`, the expected value is `1`. -/
def quiet : Faults 2 ℕ := ⟨fun _ _ => none, fun _ => none, none, none, fun _ => 2⟩

/-- Rank 0's first local stage fails. -/
def stageFault : Faults 2 ℕ := { quiet with stage := fun r p => if r = 0 ∧ p = 0 then some 7 else none }

/-- Rank 0's overlapped callback panics in the transition at gate 1. -/
def overlapFault : Faults 2 ℕ := { quiet with overlapPanic := some (0, 1, .intermediate) }

def single (ip ov : Bool) (kind : Execution) (f : Faults 2 ℕ) : Job 2 ℕ :=
  { run := ⟨0, .forward, ip, .pointToPoint, ov⟩, kind, transitions := 1
    structural := fun _ => none, faults := f, expected := fun _ => 1
    directFinal := !ip && !ov, backends := fun _ => .cpu, engines := fun _ => serialEngine }

def setup (calls : Fin 2 → RankCall) (coll : (calls 0).collection = true)
    (bounded : ∀ r, (calls r).Bounded) (wf : ∀ r, (calls r).WellFormed)
    (count : (calls 0).sources = 2) (checks : Fin 2 → Fin 2 → Option Error)
    (faults : Fin 2 → Faults 2 ℕ) : Setup 2 2 ℕ :=
  { calls, plan := 0, collection := coll, bounded, wellFormed := wf, count, checks
    kind := fun _ => .sameType, transitions := 1, faults, expected := fun _ _ => 1
    directFinal := !(calls 0).inPlace && !(calls 0).overlap }

theorem call_bounded (ip ov : Bool) (method : Method) : (call ip ov method).Bounded := by
  simp [RankCall.Bounded, call, desc]

/-- Every rank makes the same call. -/
def uniform (ip ov : Bool) (checks : Fin 2 → Fin 2 → Option Error)
    (faults : Fin 2 → Faults 2 ℕ) : Setup 2 2 ℕ :=
  setup (fun _ => call ip ov .pointToPoint) rfl (fun _ => call_bounded ..) (fun _ => rfl) rfl
    checks faults

def accept : Fin 2 → Fin 2 → Option Error := fun _ _ => none

/-- The real path: entry, both member preflights, then the agreed begin. -/
theorem reach_executing (s : Setup 2 2 ℕ) (b : CBatch 2 2 ℕ)
    (usable : ∀ r, (b.work r).poisoned = false) (entry : ∀ r, entryAt s.calls r = none)
    (pass : ∀ r i, s.pre b r i = none) : (system s).Reachable (.executing b b 0) := by
  have start : (system s).Reachable (.ready b) := (system s).initial ⟨b, rfl, usable⟩
  have c0 := (system s).advance start ⟨_, .agree entry⟩
  have c1 := (system s).advance c0 ⟨_, .pass (by decide) (memberResult_none.2 fun r => pass r 0)⟩
  have c2 := (system s).advance c1 ⟨_, .pass (by decide) (memberResult_none.2 fun r => pass r 1)⟩
  exact (system s).advance c2 ⟨_, .begin⟩

theorem ready_returned {n m : ℕ} {α : Type} [NeZero n] {c : Collection n m α}
    {B B' : Batch n m α} (h : (collectionSystem c).Allowed (.ready B) (.returned B')) : B' = B := by
  rcases h with ⟨_, _, step⟩ | eq
  · cases step <;> rfl
  · cases eq

theorem running_returned {n m : ℕ} {α : Type} [NeZero n] {c : Collection n m α}
    {B B' : Batch n m α} (h : (collectionSystem c).Allowed (.running B) (.returned B')) :
    (∀ r i, RunContract c.run (c.kinds r i) (c.expected r i) .success (B.member r i)
      (B'.member r i) (B.work r) (B'.work r)) ∨ ∃ k errors, FailureAt c k B B' errors := by
  rcases h with ⟨_, _, step⟩ | eq
  · cases step with
    | success _ done => exact .inl done
    | fail _ bad => exact .inr ⟨_, _, bad⟩
  · cases eq

/-- With two members, a return needs member 0 completed (success or a failure at member 1) unless
the failure is at member 0. -/
theorem reject_two {n : ℕ} [NeZero n] {α : Type} {c : Collection n 2 α} {B B' : Batch n 2 α}
    (ρ : Fin n) (notDone : B'.member ρ 0 ≠ Completed c.run (B.member ρ 0) (c.expected ρ 0))
    (first : ∀ errors, ¬ FailureAt c 0 B B' errors) :
    ¬ (collectionSystem c).Allowed (.running B) (.returned B') := by
  intro h
  rcases running_returned h with done | ⟨k, errors, bad⟩
  · obtain ⟨-, -, -, -, -, -, -, eq, -⟩ := done ρ 0
    exact notDone eq
  · fin_cases k
    · exact first errors bad
    · exact notDone ((bad.2.1 ρ).1 0 (by decide))

/-! ## Collection mutations -/

/-- Rank 1 rejects member 1. -/
def rejectSecond : Fin 2 → Fin 2 → Option Error :=
  fun r i => if r = 1 ∧ i = 1 then some .otherPreflight else none

def s1 : Setup 2 2 ℕ := uniform false false rejectSecond fun _ => quiet

/-- Executing member 0 before member 1 is preflighted publishes a write together with a preflight
rejection, which must leave every array unchanged. -/
theorem m_exec_before_all_preflight :
    (system s1).Reachable (.checking (batch oopWs) 1) ∧
    ∃ f y next errors, (s1.job 0).invoke ((batch oopWs).column 0) (batch oopWs).work =
        .done .success f y next ∧
      memberResult 1 true (fun r => s1.pre ((batch oopWs).update 0 y next) r 1) = some errors ∧
      ¬ (collectionSystem s1.spec).Allowed (view (.checking (batch oopWs) 1))
        (view (.returned ((batch oopWs).update 0 y next) (.rejected errors))) := by
  refine ⟨?_, _, _, _, _, rfl, rfl, fun h => ?_⟩
  · have start : (system s1).Reachable (.ready (batch oopWs)) :=
      (system s1).initial ⟨_, rfl, fun _ => rfl⟩
    have c0 := (system s1).advance start ⟨_, .agree fun r => by fin_cases r <;> decide⟩
    exact (system s1).advance c0 ⟨_, .pass (by decide)
      (memberResult_none.2 fun r => by fin_cases r <;> decide)⟩
  · exact absurd (congrArg (fun B : Batch 2 2 ℕ => (B.member 0 0).dst) (ready_returned h))
      (by decide)

/-- Without the closing agreement each rank sees only its own stage errors. -/
def alone {n : ℕ} {α : Type} (j : Job n α) (r : Fin n) : Job n α :=
  { j with faults := { j.faults with stage := fun r' p => if r' = r then j.faults.stage r' p else none } }

/-- Rank `r`'s member after a call that skipped the closing agreement. -/
def skipped {n : ℕ} {α : Type} (j : Job n α) (x : Fin n → Member α) (ws : Fin n → Ws)
    (r : Fin n) : Member α :=
  match (alone j r).invoke x ws with
  | .done _ _ y _ => y r
  | _ => x r

def ipJob : Job 2 ℕ := single true false .sameType stageFault

def s2 : Setup 2 2 ℕ := uniform true false accept fun i => if i = 0 then stageFault else quiet

/-- Skipping `StageOutcome::agree` commits rank 1's carrier while rank 0 is poisoned: no shared
outcome describes the call, and inside a collection the in-place carriers desynchronize. -/
theorem m_skip_inner_agreement :
    (¬ ∃ out, ∀ r, RunContract ipJob.run ipJob.kind (ipJob.expected r) out member
      (skipped ipJob (fun _ => member) (fun _ => ipWs) r) ipWs.abs ipWs.abs) ∧
    (system s2).Reachable (.executing (batch ipWs) (batch ipWs) 0) ∧
    ¬ (collectionSystem s2.spec).Allowed (view (.executing (batch ipWs) (batch ipWs) 0))
      (view (.returned ((batch ipWs).update 0
        (skipped (s2.job 0) ((batch ipWs).column 0) (batch ipWs).work) (batch ipWs).work)
        (.rejected fun _ => .member 0 .stage))) := by
  refine ⟨?_, reach_executing s2 _ (fun _ => rfl) (fun r => by fin_cases r <;> decide)
    (fun r i => by fin_cases r <;> fin_cases i <;> decide), ?_⟩
  · rintro ⟨out, h⟩
    have h0 := h 0
    have h1 := h 1
    have e0 : skipped ipJob (fun _ => member) (fun _ => ipWs) 0 = ⟨0, 2, 0, .poisoned⟩ := rfl
    have e1 : skipped ipJob (fun _ => member) (fun _ => ipWs) 1 = ⟨0, 1, 0, .active .inverse⟩ := rfl
    rw [e0] at h0
    rw [e1] at h1
    cases out <;> simp [RunContract, ipJob, single, member, Completed, ApiDir.flip,
      PencilSpec.Spec.Array.Transpose.PreflightFailurePreservesState] at h0 h1
  · refine reject_two 0 (by decide) fun errors bad => ?_
    rcases bad.2.2 with pre | failed
    · obtain ⟨-, -, -, -, same⟩ := pre 1
      exact absurd (congrArg Prod.fst same) (by decide)
    rcases failed 1 with ⟨-, -, rc⟩ | ⟨ip, -⟩
    · obtain ⟨-, -, -, -, -, -, -, carrier, -⟩ := rc
      exact absurd carrier (by decide)
    · exact absurd ip (by decide)

/-- A generic callback that is `Ok` on rank 1 and `Err` on rank 0. -/
def mixed : Fin 2 → Option Error := fun r => if r = 0 then some .stage else none

def s3 : Setup 2 2 ℕ := uniform false false accept fun _ => quiet

/-- Rank 0 returns its error; rank 1, without `member_result`, also runs member 1. -/
def diverged : CBatch 2 2 ℕ :=
  ⟨fun r _ => if r = 1 then Completed s3.run member 1 else member, fun _ => oopWs⟩

/-- Without `member_result` rank 1 continues into member 1 while rank 0 returns. -/
theorem m_generic_execute_member_skip_agreement :
    (system s3).Reachable (.executing (batch oopWs) (batch oopWs) 0) ∧
    memberResult 0 false mixed =
      some (fun r => if r = 0 then .member 0 .stage else .peerExecution 0) ∧
    ¬ (collectionSystem s3.spec).Allowed (view (.executing (batch oopWs) (batch oopWs) 0))
      (view (.returned diverged (.rejected fun _ => .member 0 .stage))) := by
  refine ⟨reach_executing s3 _ (fun _ => rfl) (fun r => by fin_cases r <;> decide)
    (fun r i => by fin_cases r <;> fin_cases i <;> decide), ?_, ?_⟩
  · have bad : ¬ ∀ r, mixed r = none := fun h => by simpa [mixed] using h 0
    simp only [memberResult, bad, ↓reduceIte, Option.some.injEq]
    funext r
    fin_cases r <;> rfl
  · refine reject_two 0 (by decide) fun errors bad => ?_
    exact absurd ((bad.2.1 1).2 1 (by decide)) (by decide)

theorem failedMember_usable {α : Type} {run : Run} {kind : Execution} {expected : α} {index : ℕ}
    {x y : Member α} {ws next : Workspace} {error : CollectionError}
    (h : FailedMember run kind expected index x y ws next error) : next.state = .usable := by
  rcases h with ⟨-, -, rc⟩ | ⟨-, ⟨-, rc⟩ | ⟨-, rc⟩⟩ <;>
    exact rc.2.2.2.2.2.2.2.2

def s4 : Setup 2 2 ℕ := uniform false true accept fun i => if i = 0 then overlapFault else quiet

/-- Joining a recovery collective after an overlapped callback panic returns a workspace that no
specified failure may leave behind; the model aborts instead. -/
theorem m_panic_collective_recovery :
    (system s4).Reachable (.executing (batch oopWs) (batch oopWs) 0) ∧
    ∃ f y next, (s4.job 0).invoke ((batch oopWs).column 0) (batch oopWs).work =
        .done .oopOverlapPanic f y next ∧
      (system s4).next (.executing (batch oopWs) (batch oopWs) 0) .aborted ∧
      ¬ (collectionSystem s4.spec).Allowed (view (.executing (batch oopWs) (batch oopWs) 0))
        (view (.returned ((batch oopWs).update 0 y next) (.rejected fun _ => .member 0 .peerPanicked))) := by
  refine ⟨reach_executing s4 _ (fun _ => rfl) (fun r => by fin_cases r <;> decide)
    (fun r i => by fin_cases r <;> fin_cases i <;> decide), _, _, _, rfl,
    ⟨_, .panic (by decide) (.inr ⟨_, _, _, rfl⟩)⟩, fun h => ?_⟩
  rcases running_returned h with done | ⟨k, errors, bad⟩
  · obtain ⟨-, -, -, -, -, -, -, -, usable⟩ := done 0 0
    revert usable; decide
  · rcases bad.2.2 with pre | failed
    · obtain ⟨-, -, -, -, same⟩ := pre 0
      have work := (Prod.mk.inj same).2
      revert work; decide
    · have usable := failedMember_usable (failed 0)
      revert usable; decide

def mismatchCalls : Fin 2 → RankCall :=
  fun r => if r = 0 then call false false .pointToPoint else call false false .allToAllv

def s5 : Setup 2 2 ℕ :=
  setup mismatchCalls rfl (fun r => by fin_cases r <;> exact call_bounded ..)
    (fun r => by fin_cases r <;> rfl) rfl accept fun _ => quiet

/-- A descriptor mismatch is a `HeaderMismatch`; reporting it as `Descriptor` is a label the
specification never takes. -/
theorem m_descriptor_mismatch_wrong_variant :
    (system s5).Reachable (.ready (batch oopWs)) ∧
    (∀ r, entryAt s5.calls r = some .headerMismatch) ∧
    (system s5).next (.ready (batch oopWs)) (.returned (batch oopWs) (.rejected fun _ => .headerMismatch)) ∧
    ¬ CollectionStep s5.spec .enter (.rejected fun _ => .descriptor) (view (.ready (batch oopWs)))
      (view (.returned (batch oopWs) (.rejected fun _ => .descriptor))) := by
  have entry : ∀ r, entryAt s5.calls r = some .headerMismatch := fun r => by fin_cases r <;> decide
  refine ⟨(system s5).initial ⟨_, rfl, fun _ => rfl⟩, entry, ⟨_, .refuse entry⟩, fun step => ?_⟩
  have e : entryError s5.spec.headers s5.spec.descriptor s5.spec.run
      s5.spec.backends s5.spec.engines = some (fun _ => .headerMismatch) := by decide
  generalize hl : CollectionOutcome.rejected (fun _ : Fin 2 => CollectionError.descriptor) = out at step
  cases step with
  | entryFailure bad =>
    injection hl with hf
    rw [e] at bad
    cases bad
    exact absurd (congrFun hf 0) (by decide)
  | memberFailure ok => rw [e] at ok; cases ok

/-! ## Single-call mutations -/

theorem idle_reachable (w : Ws) (h : w.poisoned = false) :
    (runner (n := 2) (α := ℕ)).Reachable (.idle (fun _ => member) fun _ => w) :=
  runner.initial ⟨_, _, rfl, fun _ => ⟨rfl, h⟩⟩

/-- Committing the carrier before the closing agreement publishes the target state together with
an agreed in-place error, which must leave the carrier poisoned. -/
theorem m_early_carrier_commit :
    (runner (n := 2) (α := ℕ)).Reachable (.idle (fun _ => member) fun _ => ipWs) ∧
    ∃ f y, ipJob.invoke (fun _ => member) (fun _ => ipWs) = .done .ipExecErr f y (fun _ => ipWs) ∧
      (∀ r, (y r).carrier = .poisoned) ∧
      ∀ r, ¬ RunContract ipJob.run ipJob.kind (ipJob.expected r) .ipExecErr member
        { y r with carrier := ApiDir.forward.flip |> .active } ipWs.abs ipWs.abs := by
  refine ⟨idle_reachable _ rfl, _, _, rfl, fun r => by fin_cases r <;> rfl, fun r h => ?_⟩
  obtain ⟨-, -, -, -, -, -, -, carrier, -⟩ := h
  cases carrier

def overlapJob : Job 2 ℕ := { single false true .sameType overlapFault with transitions := 2 }

def poisonedWs : Ws := ⟨0, some false, none, 0⟩

def reuseJob : Job 2 ℕ := single true false .sameType quiet

/-- After an overlapped panic the workspace is `unusable`. -/
theorem m_reuse_unusable_workspace_single_run :
    (runner (n := 2) (α := ℕ)).Reachable (.idle (fun _ => member) fun _ => poisonedWs) ∧
    ¬ Obliged reuseJob (fun _ => poisonedWs) ∧
    (∃ f y next, reuseJob.invoke (fun _ => member) (fun _ => poisonedWs) = .done .success f y next) ∧
    (∀ out y next r, ¬ RunContract reuseJob.run reuseJob.kind (reuseJob.expected r) out member y
      poisonedWs.abs next) ∧
    ∃ errors, (single false false .sameType quiet).invoke (fun _ => member) (fun _ => poisonedWs) =
      .rejected errors := by
  have h : overlapJob.invoke (fun _ => member) (fun _ => oopWs) =
      .done .oopOverlapPanic (fun r => if r = 0 then .unwind else .peerPanicked) (fun _ => member)
        (fun _ => poisonedWs) := rfl
  have obliged : Obliged overlapJob (fun _ => oopWs) := fun ip => absurd ip (by decide)
  have busy := runner.advance (idle_reachable oopWs rfl) (RunMove.start obliged h)
  have b2 := runner.advance (runner.advance (runner.advance busy .advance) .advance) .advance
  have b0 := runner.advance (runner.advance b2 .advance) .advance
  refine ⟨runner.advance b0 (.finish obliged h), fun o => absurd (o rfl 0) (by decide),
    ⟨_, _, _, rfl⟩, fun out y next r => unusable_outside_contract _ _ _ _ _ _ _ _ rfl, _, rfl⟩

def s9 : Setup 2 2 ℕ := uniform false false accept fun i => if i = 0 then stageFault else quiet

/-- Rewrites rank 0's member 1 as well. -/
def touchSuffix (b : CBatch 2 2 ℕ) : CBatch 2 2 ℕ :=
  ⟨fun r i => if r = 0 ∧ i = 1 then { b.member r i with dst := 2 } else b.member r i, b.work⟩

/-- A failure at member 0 must leave every later member untouched. -/
theorem m_fail_mutates_suffix :
    (system s9).Reachable (.executing (batch oopWs) (batch oopWs) 0) ∧
    ∃ f y next errors, (s9.job 0).invoke ((batch oopWs).column 0) (batch oopWs).work =
        .done .oopStageErr f y next ∧
      Move s9 (.step (.fail 0) (.rejected errors)) (.executing (batch oopWs) (batch oopWs) 0)
        (.returned ((batch oopWs).update 0 y next) (.rejected errors)) ∧
      ¬ (collectionSystem s9.spec).Allowed (view (.executing (batch oopWs) (batch oopWs) 0))
        (view (.returned (touchSuffix ((batch oopWs).update 0 y next)) (.rejected errors))) := by
  refine ⟨reach_executing s9 _ (fun _ => rfl) (fun r => by fin_cases r <;> decide)
    (fun r i => by fin_cases r <;> fin_cases i <;> decide), _, _, _, _, rfl,
    .fail (by decide) rfl (by decide) rfl, ?_⟩
  refine reject_two 0 (by decide) fun errors bad => ?_
  exact absurd ((bad.2.1 0).2 1 (by decide)) (by decide)

/-- The single-stage inverse `rfftn` from `uneven_staged_c2r_empty_boundary_checks` has no
transverse stage. A fault in the real boundary still commits the staging layout, and a successful
reverse initial move writes every destination. A fault before the check prevents that write. -/
theorem w_staged_c2r :
    let j := { single false true .complexToReal quiet with
      run := ⟨0, .inverse, false, .pointToPoint, true⟩, transitions := 0, initial := some true }
    let codes : Fin 2 → ℕ := fun r => if r = 0 then 7 else Acc.peerCode
    let boundaryFault := { quiet with
      stage := fun r p => if r = 0 ∧ p = 1 then some 7 else none
      overlapPanic := some (0, 2, .staging) }
    let badMove (p : ℕ) : Option (Fin 2 → ℕ) := if p = 2 then some (fun _ => 8) else none
    j.route = [.check, .stage true false, .transition true] ∧
    { j with faults := boundaryFault }.halt = .failed codes (fun _ => true) ∧
    { j with faults := { boundaryFault with transition := badMove } }.halt =
      .failed (fun _ => 8) (fun _ => false) ∧
    { j with transitions := 1, faults := stageFault }.halt = .failed codes (fun _ => false) := by
  intro j codes boundaryFault badMove
  refine ⟨rfl, ?_, rfl, ?_⟩
  · change Halt.failed (Acc.start.stage boundaryFault 1 true false).codes (fun _ => true) = _
    exact congrArg (fun c => Halt.failed c (fun _ => true)) (funext fun r => by fin_cases r <;> rfl)
  · change Halt.failed (Acc.start.stage stageFault 0 true false).codes (fun _ => false) = _
    exact congrArg (fun c => Halt.failed c (fun _ => false)) (funext fun r => by fin_cases r <;> rfl)

/-- Direct single-stage output, staged R2C with a real-layout callback, and the single-stage
reverse `has_init` path all reach the common invocation contract. -/
theorem w_route_variants :
    let direct := { single false false .sameType quiet with transitions := 0 }
    let staged := { single false true .realToComplex quiet with initial := some true }
    let reverse := { direct with run := { direct.run with dir := .inverse }, initial := some true }
    let x : Fin 2 → Member ℕ := fun _ => member
    let ws : Fin 2 → Ws := fun _ => { oopWs with staging := some true }
    direct.route = [.stage false true] ∧
    staged.route = [.transition false (some .staging), .stage true false,
      .transition false (some .intermediate), .stage false true] ∧
    reverse.route = [.stage true false, .transition true] ∧
    ∀ j ∈ [direct, staged, reverse], (j.invoke x ws).toStandalone = .completed .success ∧
      Contract j x ws (j.invoke x ws) := by
  refine ⟨rfl, rfl, rfl, ?_⟩
  intro j hj
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hj
  rcases hj with rfl | rfl | rfl <;> exact ⟨rfl, invoke_contract _ _ _ (fun _ => .inl rfl) (fun _ => rfl)⟩

/-- `irfftn` forward calls its identity initial move. `rfftn` inverse stops the complex moves
at the boundary, with a separate trailing real move when staged. Same-type reverse
copy-out and in-place runs have no extra FFT stages. -/
theorem w_gate_order :
    route .complexToReal 2 (dir := .forward) =
      [.transition false none false, .stage false false, .transition, .stage false false,
        .transition, .check, .stage false true] ∧
    route .complexToReal 2 (dir := .inverse) (initial := some true) =
      [.stage true false, .transition, .stage false false, .transition,
        .check, .stage true false, .transition true] ∧
    route .sameType 1 (dir := .inverse) (overlap := true) =
      [.stage true false, .transition false (some .intermediate), .stage false false, .copyOut] ∧
    route .sameType 0 (initial := some false) =
      [.transition false none false, .stage false false, .copyOut] ∧
    route .sameType 2 (dir := .inverse) (inPlace := true) (initial := some true) =
      [.stage false false, .transition, .stage false false, .transition, .stage false false,
        .transition] := by
  exact ⟨rfl, rfl, rfl, rfl, rfl⟩

/-- On the final forward move the split FFT runs inside the callback, so the panic agreement
can follow destination writes. A failed earlier stage still suppresses that rank's FFT. -/
theorem w_final_overlap_may_write :
    let faults := { stageFault with overlapPanic := overlapFault.overlapPanic }
    (single false true .sameType faults).halt =
      .overlapPanic 0 .intermediate (fun r => r != 0) := by
  change Halt.overlapPanic 0 .intermediate _ = _
  congr 1
  funext r
  fin_cases r <;> rfl

/-- Only the initial real buffer is poisoned if the staged R2C callback unwinds. -/
theorem w_staged_r2c_poison :
    let j := { single false true .realToComplex quiet with
      initial := some true
      faults := { quiet with overlapPanic := some (0, 0, .staging) } }
    let ws := { oopWs with staging := some true }
    j.invoke (fun _ => member) (fun _ => ws) =
      .done .oopOverlapPanic (fun r => if r = 0 then .unwind else .peerPanicked)
        (fun _ => member) (fun _ => ws.poison .staging) := rfl

/-! ## Allocation-free collection inner `begin_run` & fused standalone descriptor agreement -/

def s10 : Setup 2 2 ℕ := uniform true false accept fun _ => quiet

/-- Member 0 has completed on every rank. -/
def afterFirst : CBatch 2 2 ℕ :=
  (batch ipWs).update 0 (fun _ => Completed s10.run member 1) (batch ipWs).work

theorem reach_afterFirst : (system s10).Reachable (.executing (batch ipWs) afterFirst 1) :=
  (system s10).advance (reach_executing s10 _ (fun _ => rfl) (fun r => by fin_cases r <;> decide)
    (fun r i => by fin_cases r <;> fin_cases i <;> decide))
    ⟨_, .member (k := 0) (by decide) rfl rfl⟩

/-- Once collection entry agrees the plan descriptor and all member preflights pass, member 1's
allocation-free inner `begin_run` never rejects and advances cleanly to completion. -/
theorem w_collection_member_descriptor_infallible :
    (system s10).Reachable (.executing (batch ipWs) afterFirst 1) ∧
    (∀ errors, (s10.job 1).invoke (afterFirst.column 1) afterFirst.work ≠ .rejected errors) ∧
    (system s10).Reachable (.returned
      (afterFirst.update 1 (fun _ => Completed s10.run member 1) afterFirst.work) .success) := by
  have c2 : (system s10).Reachable
      (.executing (batch ipWs)
        (afterFirst.update 1 (fun _ => Completed s10.run member 1) afterFirst.work) 2) :=
    (system s10).advance reach_afterFirst ⟨_, .member (k := 1) (by decide) rfl rfl⟩
  have c3 := (system s10).advance c2 ⟨_, .finish⟩
  exact ⟨reach_afterFirst, executing_invoke_not_rejected s10 (by decide) reach_afterFirst, c3⟩

/-! ## Standalone fused descriptor + preflight agreement (`begin_run`) -/

/-- A workspace that plan `1` owns, used by a run of plan `0`. -/
def wrongOwnerWs : Ws := ⟨1, none, none, 0⟩

/-- Standalone inverse calls: when `matched = false`, rank 1 passes an `allToAllv` plan descriptor
while rank 0 passes `pointToPoint` (same length, different method word in the chunked
complemented-MAX comparison). -/
def standaloneInverseCalls (ov matched : Bool) : Fin 2 → RankCall :=
  fun r =>
    ⟨false, .inverse, true, false, ov, 0, 0, 0,
      desc (if matched || r == 0 then .pointToPoint else .allToAllv), .cpu, rfl, serialEngine⟩

/-- Standalone inverse job wired through `Job.withEntry` on `standaloneInverseCalls`. -/
def inverseJob (ov matched : Bool) : Job 2 ℕ :=
  Job.withEntry
    { single true ov .sameType quiet with run := ⟨0, .inverse, true, .pointToPoint, ov⟩ }
    (standaloneInverseCalls ov matched)

/-- In `agree_execution_descriptor_and_preflight`, a descriptor-word mismatch in the chunked
complemented-MAX reduction preempts `run.validate` (`unsupported`) and all resource checks
(`workspaceMismatch`, `invalidCarrierState`), returning `otherPreflight` on every rank. -/
theorem w_standalone_descriptor_preempts_resource :
    (runner (n := 2) (α := ℕ)).Reachable (.idle (fun _ => member) fun _ => wrongOwnerWs) ∧
    (inverseJob true false).invoke (fun _ => member) (fun _ => wrongOwnerWs) =
      .rejected (fun _ => .otherPreflight) ∧
    Contract (inverseJob true false) (fun _ => member) (fun _ => wrongOwnerWs)
      ((inverseJob true false).invoke (fun _ => member) (fun _ => wrongOwnerWs)) ∧
    (inverseJob true true).invoke (fun _ => member) (fun _ => wrongOwnerWs) =
      .rejected (fun _ => .unsupported) ∧
    (inverseJob false true).invoke (fun _ => member) (fun _ => wrongOwnerWs) =
      .rejected (fun _ => .workspaceMismatch) ∧
    (inverseJob false true).invoke (fun _ => member) (fun _ => ipWs) =
      .rejected fun _ => .invalidCarrierState :=
  ⟨idle_reachable _ rfl, rfl, invoke_contract _ _ _ (fun _ => .inl rfl) (fun _ => rfl), rfl, rfl, rfl⟩

/-- Non-emptiness proof for the descriptor word list of `standaloneInverseCalls true false`. -/
theorem standaloneInverseWordLen : 0 < (standaloneInverseCalls true false 0).desc.words.length := by
  decide

/-- Actual descriptor words of `standaloneInverseCalls true false` indexed by `Fin len`. -/
def standaloneInverseWords (q : Fin 2)
    (i : Fin (standaloneInverseCalls true false 0).desc.words.length) : ℕ :=
  (standaloneInverseCalls true false q).desc.words[i.val]'(by fin_cases q <;> exact i.isLt)

/-- Real `fusedDescriptorAndPreflight` evaluated on `standaloneInverseCalls true false`. -/
def standaloneInverseFused (r : Fin 2) : Option Error :=
  fusedDescriptorAndPreflight standaloneInverseWordLen standaloneInverseWords
    (fun q => (standaloneInverseCalls true false q).validateErr)
    (fun q => (inverseJob true false).pre (fun _ => member) (fun _ => wrongOwnerWs) q) r

/-- One-line mutation `fusedDescriptorAndPreflightNoDescCheck` evaluated on the exact same
`standaloneInverseCalls true false` descriptor words and preflight inputs. -/
def standaloneInverseFusedNoDesc (r : Fin 2) : Option Error :=
  fusedDescriptorAndPreflightNoDescCheck standaloneInverseWordLen standaloneInverseWords
    (fun q => (standaloneInverseCalls true false q).validateErr)
    (fun q => (inverseJob true false).pre (fun _ => member) (fun _ => wrongOwnerWs) q) r

/-- Omitting the descriptor-word check in `fusedDescriptorAndPreflight`
(`fusedDescriptorAndPreflightNoDescCheck`) actually produces `some .unsupported` on
`standaloneInverseCalls true false` (while real `fusedDescriptorAndPreflight` and `(inverseJob
true false).invoke` produce `otherPreflight`), and `CheckedStandaloneCall` rejects that
mutated outcome. -/
theorem m_fused_without_descriptor_check :
    (∀ r, standaloneInverseFused r = some .otherPreflight) ∧
    (inverseJob true false).invoke (fun _ => member) (fun _ => wrongOwnerWs) =
      .rejected (fun _ => .otherPreflight) ∧
    (∀ r, standaloneInverseFusedNoDesc r = some .unsupported) ∧
    ¬ CheckedStandaloneCall standaloneWireEncode
        (fun r => (standaloneInverseCalls true false r).standaloneHeader)
        (specDescriptor (standaloneInverseCalls true false))
        (inverseJob true false).run .sameType (inverseJob true false).expected (fun _ => none)
        (.preflightRejected fun r => (standaloneInverseFusedNoDesc r).getD .otherPreflight)
        (fun _ => member) (fun _ => member) (fun _ => wrongOwnerWs.abs) (fun _ => wrongOwnerWs.abs) := by
  have hreal : ∀ r, standaloneInverseFused r = some .otherPreflight := by
    intro r
    have hplan : Agreed fun q => (standaloneInverseCalls true false q).planWords := by
      refine (agreed_iff _ fun s => (standaloneInverseCalls true false s).planWords_lt).2 fun q => ?_
      fin_cases q <;> rfl
    have hbridge := fusedDescriptorAndPreflight_eq_withEntry_invoke
      { single true true .sameType quiet with run := ⟨0, .inverse, true, .pointToPoint, true⟩ }
      (standaloneInverseCalls true false) (fun _ => member) (fun _ => wrongOwnerWs)
      rfl (fun q => by fin_cases q <;> decide) (fun q => by fin_cases q <;> rfl)
      hplan standaloneInverseWordLen
      (fun q i => by
        fin_cases q <;> fin_cases i <;>
          simp [standaloneInverseCalls, desc, DescriptorFields.words, methodWord]) rfl
    exact (hbridge.2 r .otherPreflight).2 ⟨fun _ => .otherPreflight, rfl, rfl⟩
  have hmut : ∀ r, standaloneInverseFusedNoDesc r = some .unsupported := by
    intro r
    fin_cases r <;> decide
  refine ⟨hreal, rfl, hmut, fun h => ?_⟩
  have hrun := h.2.2.2.2
  have hspec : standaloneEntryError
      (fun r => (standaloneInverseCalls true false r).standaloneHeader)
      (specDescriptor (standaloneInverseCalls true false)) = some .otherPreflight := by
    decide
  simp only [hspec, reduceCtorEq, decide_false] at hrun
  have hpre : standalonePreflightErrors (inverseJob true false).run .sameType
      (fun _ : Fin 2 => member) (fun _ : Fin 2 => wrongOwnerWs.abs)
      (fun _ : Fin 2 => none) false = some (fun _ : Fin 2 => .otherPreflight) := by
    decide
  rw [hpre] at hrun
  have h0 := congrFun hrun.1 0
  rw [hmut 0] at h0
  cases h0

end PencilSpec.Algorithm.Fft.FftCollectionProtocol.Mutations
