import PencilSpec.Algorithm.FftCollectionProtocol.Safety

/-! The ten protocol mutations of #339 and #358. Each starts from a state the
concrete model reaches, takes the real step with one targeted edit, and shows
that the specification rejects the edited step. Two ranks, two members, one
transition. Two witnesses show steps the specification accepts. -/
namespace PencilSpec.Algorithm.FftCollectionProtocol.Mutations

open PencilSpec.Spec.DistributedFft PencilSpec.Spec.Protocol
open PencilSpec.Algorithm.FftCollectionProtocol.Model PencilSpec.Algorithm.FftCollectionProtocol.Safety

/-! ## Fixtures -/

def desc (method : Method) : DescriptorFields :=
  ⟨[4, 4], [2], [], 16, [1, 1], (1, 1), 0, 0, 0, method, false, [0, 0, 0], 0⟩

def call (ip ov : Bool) (method : Method) : RankCall :=
  ⟨true, .forward, ip, false, ov, 1, 2, 2, true, desc method⟩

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
  ⟨⟨0, .forward, ip, .pointToPoint, ov⟩, kind, 1, fun _ => none, f, fun _ => 1, fun _ => true⟩

def setup (calls : Fin 2 → RankCall) (coll : (calls 0).collection = true)
    (bounded : ∀ r, (calls r).Bounded) (wf : ∀ r, (calls r).WellFormed)
    (count : (calls 0).sources = 2) (checks : Fin 2 → Fin 2 → Option Error)
    (faults : Fin 2 → Faults 2 ℕ) : Setup 2 2 ℕ :=
  ⟨calls, 0, coll, bounded, wf, count, checks, fun _ => .sameType, 1, faults, fun _ _ => 1,
    fun _ _ => true⟩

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

/-- With two members, a return needs member 0 completed (success or a failure at
member 1) unless the failure is at member 0. -/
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
    · exact notDone ((bad.2.1 ρ).1 0 (by decide)).1

/-! ## Collection mutations -/

/-- Rank 1 rejects member 1. -/
def rejectSecond : Fin 2 → Fin 2 → Option Error :=
  fun r i => if r = 1 ∧ i = 1 then some .otherPreflight else none

def s1 : Setup 2 2 ℕ := uniform false false rejectSecond fun _ => quiet

/-- Executing member 0 before member 1 is preflighted publishes a write together
with a preflight rejection, which must leave every array unchanged. -/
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

/-- Skipping `StageOutcome::agree` commits rank 1's carrier while rank 0 is
poisoned: no shared outcome describes the call, and inside a collection the
in-place carriers desynchronize. -/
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
      PencilSpec.Spec.Transpose.PreflightFailurePreservesState] at h0 h1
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

/-- Without `member_result` rank 1 continues into member 1 while rank 0 returns.
The agreed form labels rank 1 `PeerExecution`, which concrete checked callbacks
never produce (`fftCollection_safety_and_progress`). -/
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
  rcases h with ⟨-, -, rc⟩ | ⟨-, ⟨-, rc⟩ | ⟨-, rc⟩ | ⟨-, rc⟩⟩ <;>
    exact rc.2.2.2.2.2.2.2.2

def s4 : Setup 2 2 ℕ := uniform false true accept fun i => if i = 0 then overlapFault else quiet

/-- Joining a recovery collective after an overlapped callback panic returns a
workspace that no specified failure may leave behind; the model aborts instead. -/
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

/-- A descriptor mismatch is a `HeaderMismatch`; reporting it as `Descriptor` is a
label the specification never takes. -/
theorem m_descriptor_mismatch_wrong_variant :
    (system s5).Reachable (.ready (batch oopWs)) ∧
    (∀ r, entryAt s5.calls r = some .headerMismatch) ∧
    (system s5).next (.ready (batch oopWs)) (.returned (batch oopWs) (.rejected fun _ => .headerMismatch)) ∧
    ¬ CollectionStep s5.spec .enter (.rejected fun _ => .descriptor) (view (.ready (batch oopWs)))
      (view (.returned (batch oopWs) (.rejected fun _ => .descriptor))) := by
  have entry : ∀ r, entryAt s5.calls r = some .headerMismatch := fun r => by fin_cases r <;> decide
  refine ⟨(system s5).initial ⟨_, rfl, fun _ => rfl⟩, entry, ⟨_, .refuse entry⟩, fun step => ?_⟩
  have e : entryError s5.spec.headers s5.spec.descriptor s5.spec.run = some .headerMismatch :=
    (entry_spec s5 0).symm.trans (entry 0)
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

/-- Committing the carrier before the closing agreement publishes the target state
together with an agreed in-place error, which must leave the carrier poisoned. -/
theorem m_early_carrier_commit :
    (runner (n := 2) (α := ℕ)).Reachable (.idle (fun _ => member) fun _ => ipWs) ∧
    ∃ f y, ipJob.invoke (fun _ => member) (fun _ => ipWs) = .done .ipExecErr f y (fun _ => ipWs) ∧
      (∀ r, (y r).carrier = .poisoned) ∧
      ∀ r, ¬ RunContract ipJob.run ipJob.kind (ipJob.expected r) .ipExecErr member
        { y r with carrier := ApiDir.forward.flip |> .active } ipWs.abs ipWs.abs := by
  refine ⟨idle_reachable _ rfl, _, _, rfl, fun r => by fin_cases r <;> rfl, fun r h => ?_⟩
  obtain ⟨-, -, -, -, -, -, -, carrier, -⟩ := h
  cases carrier

def c2rJob : Job 2 ℕ := single false false (.complexToReal false) quiet

/-- A rejected spectrum returns before `dst` is written. -/
theorem m_invalid_spectrum_publishes_dst :
    (runner (n := 2) (α := ℕ)).Reachable (.idle (fun _ => member) fun _ => oopWs) ∧
    ∃ f, c2rJob.invoke (fun _ => member) (fun _ => oopWs) =
        .done .invalidSpectrum f (fun _ => member) (fun _ => oopWs) ∧
      ∀ r, ¬ RunContract c2rJob.run c2rJob.kind (c2rJob.expected r) .invalidSpectrum member
        { member with dst := c2rJob.faults.leftover r } oopWs.abs oopWs.abs := by
  refine ⟨idle_reachable _ rfl, _, rfl, fun r h => ?_⟩
  obtain ⟨-, -, -, -, -, -, -, eq, -⟩ := h
  have dst := congrArg Member.dst eq
  fin_cases r <;> exact absurd dst (by decide)

def overlapJob : Job 2 ℕ := single false true .sameType overlapFault

def poisonedWs : Ws := ⟨0, some false, none, 0⟩

def reuseJob : Job 2 ℕ := single true false .sameType quiet

/-- After an overlapped panic the workspace is `unusable`. Rust's in-place
preflight still accepts it, so reuse is the caller's obligation: the model's
`start` refuses it, and the specification rejects every outcome of such a run.
An out-of-place reuse is rejected by its preflight. -/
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
  have b4 := runner.advance (idle_reachable oopWs rfl) (RunMove.start obliged h)
  have b0 := runner.advance (runner.advance (runner.advance (runner.advance b4 .advance) .advance)
    .advance) .advance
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

/-! ## The inner descriptor re-agreement (#358) -/

/-- In place, rank 1's allocation fails when member 1 re-agrees the descriptor. -/
def s10 : Setup 2 2 ℕ :=
  { uniform true false accept fun _ => quiet with reagreed := fun i r => !(i == 1 && r == 1) }

/-- Member 0 has completed on every rank. -/
def afterFirst : CBatch 2 2 ℕ :=
  (batch ipWs).update 0 (fun _ => Completed s10.run member 1) (batch ipWs).work

def reagreeErrors : Fin 2 → CollectionError := fun _ => .member 1 .otherPreflight

theorem reach_afterFirst : (system s10).Reachable (.executing (batch ipWs) afterFirst 1) :=
  (system s10).advance (reach_executing s10 _ (fun _ => rfl) (fun r => by fin_cases r <;> decide)
    (fun r i => by fin_cases r <;> fin_cases i <;> decide))
    ⟨_, .member (k := 0) (by decide) rfl rfl⟩

/-- The real path: member 1 returns `.member 1 .otherPreflight` on every rank with
its in-place carriers still active, and the specification takes the step. -/
theorem w_reagree_failure :
    (system s10).Reachable (.returned afterFirst (.rejected reagreeErrors)) ∧
    (∀ r, afterFirst.member r 1 = member ∧ (afterFirst.member r 1).carrier = .active .forward ∧
      afterFirst.work r = ipWs) ∧
    CollectionStep s10.spec (.fail 1) (.rejected reagreeErrors)
      (view (.executing (batch ipWs) afterFirst 1)) (view (.returned afterFirst (.rejected reagreeErrors))) := by
  have step : Move s10 (.step (.fail 1) (.rejected reagreeErrors))
      (.executing (batch ipWs) afterFirst 1) (.returned afterFirst (.rejected reagreeErrors)) :=
    .unready (by decide) rfl rfl
  exact ⟨(system s10).advance reach_afterFirst ⟨_, step⟩, fun r => by fin_cases r <;> decide,
    fftCollection_perRank_labelled_refines s10 reach_afterFirst step⟩

/-- Rank 0 runs member 1 while rank 1 returns its allocation failure. -/
def raced : CBatch 2 2 ℕ :=
  afterFirst.update 1 (fun r => if r = 0 then Completed s10.run member 1 else member) afterFirst.work

/-- Without `collective_valid` around the readiness of `collective_descriptor_ref`,
rank 1 returns `PreparationFailed` while rank 0 runs member 1 and reports
`PeerExecution`. No in-place failure leaves one rank's member committed. -/
theorem m_reagree_without_agreement :
    (system s10).Reachable (.executing (batch ipWs) afterFirst 1) ∧
    memberResult 1 false (fun r : Fin 2 => if r = 1 then some .otherPreflight else none) =
      some (fun r => if r = 1 then .member 1 .otherPreflight else .peerExecution 1) ∧
    ¬ (collectionSystem s10.spec).Allowed (view (.executing (batch ipWs) afterFirst 1))
      (view (.returned raced (.rejected fun r => if r = 1 then .member 1 .otherPreflight
        else .peerExecution 1))) := by
  refine ⟨reach_afterFirst, ?_, fun h => ?_⟩
  · have bad : ¬ ∀ r : Fin 2, (if r = 1 then some Error.otherPreflight else none) = none :=
      fun h => by simpa using h 1
    simp only [memberResult, bad, ↓reduceIte, Option.some.injEq]
    funext r
    fin_cases r <;> rfl
  rcases running_returned h with done | ⟨k, errors, bad⟩
  · obtain ⟨-, -, -, -, -, -, -, eq, -⟩ := done 1 1
    exact absurd eq (by decide)
  · fin_cases k
    · exact absurd ((bad.2.1 0).2 1 (by decide)) (by decide)
    · rcases bad.2.2 with pre | failed
      · obtain ⟨-, -, -, -, same⟩ := pre 0
        exact absurd (congrArg Prod.fst same) (by decide)
      rcases failed 0 with ⟨-, -, rc⟩ | ⟨op, -⟩
      · obtain ⟨-, -, -, -, -, -, -, carrier, -⟩ := rc
        exact absurd carrier (by decide)
      · exact absurd op (by decide)

/-! ## A standalone descriptor re-agreement failure (#371) -/

/-- A workspace that plan `1` owns, used by a run of plan `0`. -/
def wrongOwnerWs : Ws := ⟨1, none, none, 0⟩

/-- An in-place inverse run on a carrier still in the forward state. Unless
`ready`, rank 1's allocation fails when `begin_run` re-agrees the descriptor. -/
def inverseJob (ov ready : Bool) : Job 2 ℕ :=
  { single true ov .sameType quiet with
    run := ⟨0, .inverse, true, .pointToPoint, ov⟩, descriptorReady := fun r => ready || r == 0 }

/-- Rust returns `PreparationFailed` from the descriptor re-agreement before
`run.validate` and the resource preflight. With an unsupported overlap, a foreign
workspace and a carrier in the wrong state, the unready call is rejected with
`otherPreflight` and the specification accepts it. The ready call keeps the Spec
order `unsupported`, `workspaceMismatch`, `invalidCarrierState`. -/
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

end PencilSpec.Algorithm.FftCollectionProtocol.Mutations
