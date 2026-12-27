import PencilSpec.Algorithm.Fft.FftCollectionProtocol.SingleRun

/-! Engine agreement after an accepted entry, and the timing option of a run. -/
namespace PencilSpec.Algorithm.Fft.FftCollectionProtocol.RunOptions

open PencilSpec.Spec.Fft.DistributedFft PencilSpec.Spec.Fft.DistributedFftExecution
open FftCollectionProtocol.WireEntry FftCollectionProtocol.RouteWalk

variable {n : ℕ} {α : Type}

/-! ## Engine -/

lemma backendWords_length (p : Provider) : (backendWords p).length = 3 := by cases p <;> rfl

lemma backendWords_injective : Function.Injective backendWords := by
  intro a b h
  cases a with
  | cpu => cases b <;> simp [backendWords] at *
  | fftw measure count positive =>
    cases b with
    | cpu => simp [backendWords] at h
    | fftw measure' count' positive' => cases measure <;> cases measure' <;> simp_all [backendWords]

lemma words_backend (c : RankCall) :
    ∃ front : List ℕ, c.desc.words = front ++ (backendWords c.planProvider ++ [c.desc.tag]) := by
  refine ⟨c.desc.shape ++ c.desc.grid ++ [c.desc.extra.length] ++ c.desc.extra ++
    [c.desc.scalarWidth] ++ c.desc.axes ++ [c.desc.values.1, c.desc.values.2, c.desc.realAxis,
      c.desc.realLen, c.desc.norm, methodWord c.desc.method, c.desc.permute.toNat], ?_⟩
  simp [DescriptorFields.words, c.backendMatches, List.append_assoc]

/-- Agreed descriptors and no local engine error give one admissible provider. -/
theorem engineAgreement_of_checks [NeZero n] (calls : Fin n → RankCall)
    (descriptor : DescriptorAgrees calls)
    (checked : ∀ r, executionEngineError (calls r).planProvider (calls r).engine = none) :
    EngineAgreement fun r => (calls r).engine := by
  have each (r : Fin n) : EngineAdmissible (calls r).engine ∧
      (calls r).engine.provider = (calls r).planProvider := by
    have h := checked r
    unfold executionEngineError at h
    split_ifs at h
    simp_all
  refine ⟨fun r => (each r).1, fun r => ?_⟩
  rw [(each r).2, (each 0).2]
  apply backendWords_injective
  obtain ⟨xr, hr⟩ := words_backend (calls r)
  obtain ⟨x0, h0⟩ := words_backend (calls 0)
  have hw := descriptor r
  rw [hr, h0] at hw
  have len := congrArg List.length hw
  simp only [List.length_append, List.length_singleton, backendWords_length] at len
  exact (List.append_inj (List.append_inj hw (by omega)).2 (by simp only [backendWords_length])).1

/-- An accepted collection entry implies `EngineAgreement`. -/
theorem entryAt_engineAgreement [NeZero n] (calls : Fin n → RankCall)
    (ok : entryAt calls 0 = none) : EngineAgreement fun r => (calls r).engine := by
  unfold entryAt at ok
  dsimp only at ok
  split_ifs at ok with h1 h2 h3 h4 h5 h6 h7
  · rw [Option.map_eq_none_iff] at ok; exact absurd ok h5
  · exact engineAgreement_of_checks calls h4 fun r => by
      by_contra bad; exact h6 ⟨r, bad⟩

/-! ## Timing -/

lemma timing_of_planWords [NeZero n] {calls : Fin n → RankCall}
    (plan : Agreed fun s => (calls s).planWords) (r : Fin n) :
    (calls r).timing = (calls 0).timing :=
  (RankCall.opWord_inj (congrFun ((agreed_iff _ fun s => (calls s).planWords_lt).1 plan r)
      1)).2.2.2.1

/-- Ranks that disagree about `timing` do not enter a standalone call. -/
theorem mixed_timing_rejected [NeZero n] (calls : Fin n → RankCall) (r : Fin n)
    (mixed : (calls r).timing ≠ (calls 0).timing) :
    standaloneEntryAt calls = some .otherPreflight := by
  have : ¬ Agreed fun s => (calls s).planWords := fun h => mixed (timing_of_planWords h r)
  simp [standaloneEntryAt, this]

/-- Ranks that disagree about `timing` do not enter a collection. -/
theorem mixed_timing_rejected_collection [NeZero n] (calls : Fin n → RankCall) (r s : Fin n)
    (mixed : (calls r).timing ≠ (calls 0).timing) : entryAt calls s ≠ none := by
  have : ¬ Agreed fun s => (calls s).planWords := fun h => mixed (timing_of_planWords h r)
  unfold entryAt
  dsimp only
  split_ifs <;> simp_all

/-- `StageOutcome::timing` of one rank: the start of the call and one duration per gate. Rust
groups the gates of a route stage into one slot. -/
structure Timer where
  started : ℕ
  spent : ℕ → ℕ

/-- One clock pair around gate `p`. A rank that was not asked reads no clock. -/
def lap (clock : Fin n → ℕ → ℕ) (p : ℕ) (t : Fin n → Option Timer) : Fin n → Option Timer :=
  fun r => (t r).map fun t =>
    { t with spent := Function.update t.spent p (clock r (p + 1) - clock r p) }

/-- `walk` with the timing of `StageOutcome`. Only a run that ends in success builds the report;
every error return drops the `StageOutcome`. `clock r p` is the reading of rank `r` at gate `p`. -/
def timedWalk (f : Faults n α) (overlapped : Bool) (clock : Fin n → ℕ → ℕ) :
    ℕ → List Gate → Acc n → (Fin n → Option Timer) → Halt n × (Fin n → Option ℕ)
  | p, [], a, t =>
    if a.failed then (.failed a.codes a.written, fun _ => none)
    else (.success, fun r => (t r).map fun t => clock r p - t.started)
  | p, .stage c o :: gs, a, t => timedWalk f overlapped clock (p + 1) gs (a.stage f p c o)
      (lap clock p t)
  | p, .transition out :: gs, a, t =>
    match f.panicAt overlapped p with
    | some (o, site) => (.overlapPanic o site a.written, fun _ => none)
    | none =>
      if a.synced then
        match f.transition p with
        | some codes => (.failed codes a.written, fun _ => none)
        | none =>
          timedWalk f overlapped clock (p + 1) gs
            { a with layout := fun _ => some p, written := fun r => a.written r || out }
            (lap clock p t)
      else (.desync a.written, fun _ => none)
  | p, .check :: gs, a, t =>
    if a.failed then (.failed a.codes a.written, fun _ => none)
    else timedWalk f overlapped clock (p + 1) gs a (lap clock p t)

/-- The clocks do not steer the walk. -/
theorem timedWalk_halt (f : Faults n α) (ov : Bool) (clock : Fin n → ℕ → ℕ) (p : ℕ) (gs : List Gate)
    (a : Acc n) (t : Fin n → Option Timer) :
    (timedWalk f ov clock p gs a t).1 = walk f ov p gs a := by
  induction gs generalizing p a t with
  | nil => unfold timedWalk walk; split_ifs <;> rfl
  | cons g gs ih =>
    cases g with
    | stage c o => exact ih ..
    | check => unfold timedWalk walk; split_ifs <;> [rfl; exact ih ..]
    | transition out =>
      unfold timedWalk walk
      cases f.panicAt ov p with
      | some v => rfl
      | none =>
        dsimp only
        split_ifs
        · cases f.transition p with
          | some => rfl
          | none => exact ih ..
        · rfl

/-- A report exists exactly for a rank that was asked, after a successful walk. -/
theorem timedWalk_report (f : Faults n α) (ov : Bool) (clock : Fin n → ℕ → ℕ) (p : ℕ)
    (gs : List Gate) (a : Acc n) (t : Fin n → Option Timer) (r : Fin n) :
    ((timedWalk f ov clock p gs a t).1 = .success ∧ (timedWalk f ov clock p gs a t).2 r =
        (t r).map fun t => clock r (p + gs.length) - t.started) ∨
      ((timedWalk f ov clock p gs a t).1 ≠ .success ∧
        (timedWalk f ov clock p gs a t).2 r = none) := by
  have next (q : ℕ) (gs : List Gate) : q + 1 + gs.length = q + (gs.length + 1) := by omega
  have keep (q : ℕ) (e : ℕ) : ((lap clock q t r).map fun t => clock r e - t.started) =
      (t r).map fun t => clock r e - t.started := by
    unfold lap; cases t r <;> rfl
  induction gs generalizing p a t with
  | nil => unfold timedWalk; split_ifs <;> simp
  | cons g gs ih =>
    have step (a) := ih (p + 1) a (lap clock p t) fun q e => by unfold lap; cases t r <;> rfl
    simp only [keep, next] at step
    cases g with
    | stage c o => exact step _
    | check => unfold timedWalk; split_ifs <;> [simp; exact step _]
    | transition out =>
      unfold timedWalk
      cases f.panicAt ov p with
      | some v => simp
      | none =>
        dsimp only
        split_ifs
        · cases f.transition p with
          | some => simp
          | none => exact step _
        · simp

/-- `Job.invoke` with the timing option of each rank: the reply and the ranks' reports. -/
def timedInvoke (j : Job n α) (asked : Fin n → Bool) (clock : Fin n → ℕ → ℕ) (x : Fin n → Member α)
    (ws : Fin n → Ws) : Reply n α × (Fin n → Option ℕ) :=
  if j.static = false ∧ j.descriptorAgreed = false then
    (.rejected fun _ => .otherPreflight, fun _ => none)
  else if ∀ r, j.pre x ws r = none then
    match j.ipPanic with
    | some o => (.unwound o, fun _ => none)
    | none =>
      let out := timedWalk j.faults j.run.overlap clock 0 j.route .start fun r =>
        if asked r then some ⟨clock r 0, fun _ => 0⟩ else none
      (j.publish x ws out.1, out.2)
  else (.rejected fun r => (j.pre x ws r).getD .otherPreflight, fun _ => none)

/-- **Timing changes no value**: for the same inputs and faults the reply is that of the untimed
run, whoever asks and whatever the clocks show. -/
theorem timedInvoke_reply (j : Job n α) (asked : Fin n → Bool) (clock : Fin n → ℕ → ℕ)
    (x : Fin n → Member α) (ws : Fin n → Ws) :
    (timedInvoke j asked clock x ws).1 = j.invoke x ws := by
  unfold timedInvoke Job.invoke
  split_ifs
  · rfl
  · cases j.ipPanic with
    | some => rfl
    | none => simp only [timedWalk_halt]; rfl
  · rfl

def succeeded : Reply n α → Bool
  | .done .success .. => true
  | _ => false

lemma succeeded_publish (j : Job n α) (x : Fin n → Member α) (ws : Fin n → Ws) (h : Halt n) :
    succeeded (j.publish x ws h) = true ↔ h = .success := by
  cases h with
  | success => simp [Job.publish, succeeded]
  | failed | desync => simp only [Job.publish, Job.failedOutcome]; split_ifs <;> simp [succeeded]
  | overlapPanic => simp [Job.publish, succeeded]

/-- A report exists exactly for a rank that was asked, after a successful call. -/
theorem timedInvoke_report (j : Job n α) (asked : Fin n → Bool) (clock : Fin n → ℕ → ℕ)
    (x : Fin n → Member α) (ws : Fin n → Ws) (r : Fin n) :
    (timedInvoke j asked clock x ws).2 r = if asked r && succeeded (j.invoke x ws) then
      some (clock r j.route.length - clock r 0) else none := by
  rw [← timedInvoke_reply j asked clock]
  unfold timedInvoke
  by_cases h1 : j.static = false ∧ j.descriptorAgreed = false
  · simp [h1, succeeded]
  by_cases h2 : ∀ r, j.pre x ws r = none
  swap
  · simp [h1, h2, succeeded]
  rw [ite_eq_right h1, ite_eq_left h2]
  cases j.ipPanic with
  | some => simp [succeeded]
  | none =>
    dsimp only
    rcases timedWalk_report j.faults j.run.overlap clock 0 j.route .start (fun r =>
      if asked r then some ⟨clock r 0, fun _ => 0⟩ else none) r with ⟨ok, h⟩ | ⟨bad, h⟩
    · have done := (succeeded_publish j x ws _).mpr ok
      rw [h]; by_cases ask : asked r = true <;> simp [ask, done]
    · rw [h, ite_eq_right fun both => bad ((succeeded_publish ..).mp
        (Bool.and_eq_true_iff.mp both).2)]

/-- **`TimingContract` for a standalone call.** A successful call leaves every rank's completed
member, timed or not, and reports the rank's own elapsed time exactly when the call was timed. -/
theorem timedInvoke_timingContract [NeZero n] (j : Job n α) (calls : Fin n → RankCall)
    (clock : Fin n → ℕ → ℕ) (x : Fin n → Member α) (ws : Fin n → Ws) :
    let job := j.withEntry calls
    let out := timedInvoke job (fun r => (calls r).timing) clock x ws
    TimingContract (calls 0).timing (succeeded out.1)
      (fun r => clock r job.route.length - clock r 0) out.2 (out.1.postStates x ws).1
      (fun r => Completed job.run (x r) (job.expected r)) := by
  intro job out
  have reply : out.1 = job.invoke x ws := timedInvoke_reply ..
  refine ⟨fun ok => ?_, fun r => ?_⟩
  · rw [reply] at ok ⊢
    unfold Job.invoke at ok ⊢
    split_ifs at ok ⊢
    · simp [succeeded] at ok
    · cases hp : job.ipPanic with
      | some => simp [hp, succeeded] at ok
      | none =>
        simp only [hp, succeeded_publish] at ok ⊢
        rw [ok]; rfl
    · simp [succeeded] at ok
  · rw [reply]
    refine (timedInvoke_report ..).trans ?_
    by_cases ok : succeeded (job.invoke x ws) = true
    · have entered : standaloneEntryAt calls = none := by
        by_contra bad
        have agreed : job.descriptorAgreed = false := by simp [job, Job.withEntry, bad]
        have passed := FftCollectionProtocol.SingleRun.invoke_passed (j := job) (x := x) (ws := ws)
            fun errors h => by
          rw [h] at ok; simp [succeeded] at ok
        have static : job.static = false :=
          FftCollectionProtocol.SingleRun.resource_static
            (FftCollectionProtocol.SingleRun.pre_passed job (passed 0)).1
        rw [FftCollectionProtocol.SingleRun.invoke_descriptor_mismatch job x ws static agreed] at ok
        simp [succeeded] at ok
      have same : (calls r).timing = (calls 0).timing := by
        by_contra mixed
        rw [mixed_timing_rejected calls r mixed] at entered
        cases entered
      rw [same]
    · simp [ok]

/-- One rank whose clock advances by one per gate. The timed call reports two gates; the untimed
call and a call whose second stage fails report nothing. -/
theorem timing_witness :
    let j (stage : ℕ → Option ℕ) : Job 1 ℕ := {
      run := ⟨7, .forward, false, .allToAllv, false⟩, kind := .sameType, transitions := 0
      structural := fun _ => none
      faults := ⟨fun _ => stage, fun _ => none, none, none, fun _ => 0⟩
      expected := fun _ => 5, backends := fun _ => .cpu, engines := fun _ => serialEngine }
    let run (stage) (asked : Bool) := timedInvoke (j stage) (fun _ => asked) (fun _ p => 10 + p)
      (fun _ => ⟨1, 0, 7, .active .forward⟩) (fun _ => ⟨7, some true, none, 0⟩)
    (run (fun _ => none) true).2 0 = some 2 ∧ (run (fun _ => none) false).2 0 = none ∧
      (run (fun p => if p = 1 then some 3 else none) true).2 0 = none := by
  decide

end PencilSpec.Algorithm.Fft.FftCollectionProtocol.RunOptions
