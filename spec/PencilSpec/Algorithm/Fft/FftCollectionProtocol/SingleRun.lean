import PencilSpec.Algorithm.Fft.FftCollectionProtocol.RouteWalk

/-! The single-run transaction refines `RunContract` and `CheckedStandaloneCall`. -/
namespace PencilSpec.Algorithm.Fft.FftCollectionProtocol.SingleRun

open Finset
open PencilSpec.Spec.Fft.DistributedFft PencilSpec.Spec.Fft.DistributedFftExecution
  PencilSpec.Spec.Protocol

variable {n m : ℕ} {α : Type}
open FftCollectionProtocol.WireEntry FftCollectionProtocol.RouteWalk

/-! ## The transaction refines `RunContract` -/

section Contract
variable {run : Run} {sk : Bool} {x y : Member α} {ws next : Workspace}

theorem resource_none {s : Option Error} (h : resourceError run sk x ws s = none) :
    s = none ∧ (run.inPlace = true → sk = true ∧ x.carrier = .active run.dir) ∧
      (run.overlap = true → run.inPlace = false) ∧ (run.inPlace = false → ws.inPlaceOnly = false) := by
  unfold resourceError at h
  split_ifs at h with h1 h0 h2 h3 h4 h5 h6 <;> try (exfalso; simp_all; done)
  refine ⟨by simpa using h5, fun ip => ?_, fun ov => ?_, fun op => ?_⟩
  · simp only [ip, Bool.true_and, Bool.not_eq_eq_eq_not, Bool.not_true] at h1 h4
    exact ⟨by simpa using h1, by simpa using h4⟩
  · simp only [overlapUnsupported, ov, Bool.true_and, Bool.or_eq_true] at h2
    simpa using (not_or.mp h2).1
  · simpa [op] using h6

theorem resource_unready {s : Option Error} (static : (run.inPlace && !sk) = false) :
    resourceError run sk x ws s false = some .otherPreflight := by
  unfold resourceError
  split_ifs <;> simp_all

theorem resource_static {s : Option Error} (h : resourceError run sk x ws s = none) :
    (run.inPlace && !sk) = false := by
  unfold resourceError at h
  split_ifs at h with h1 <;> simp_all

theorem resource_some (e : Error) : resourceError run sk x ws (some e) ≠ none := by
  unfold resourceError
  split_ifs <;> simp_all

end Contract

/-- `RunContract` on every rank with one shared outcome, and the diagnostic agreement of
`AgreedFailure` for both agreed failures. -/
def Contract [NeZero n] (j : Job n α) (x : Fin n → Member α) (ws : Fin n → Ws) :
    Reply n α → Prop
  | .rejected errors => ∀ r, RunContract j.run j.kind (j.expected r) (.preflightErr (errors r))
      (x r) (x r) (ws r).abs (ws r).abs (j.backends r) (j.engines r)
  | .unwound o => RunContract j.run j.kind (j.expected o) .ipPanic (x o)
      { x o with carrier := .poisoned } (ws o).abs (ws o).abs
  | .done out failure y next => out ≠ .ipPanic ∧
      (∀ r, RunContract j.run j.kind (j.expected r) out (x r) (y r) (ws r).abs (next r).abs) ∧
      (out = .ipExecErr ∨ out = .oopOverlapPanic → AgreedFailure j.run j.kind j.expected out
        failure x y (fun r => (ws r).abs) (fun r => (next r).abs))

theorem pre_usable (j : Job n α) (x : Fin n → Member α) {ws : Fin n → Ws} {r : Fin n}
    (usable : (ws r).poisoned = false) :
    j.pre x ws r = runPreflightError j.run (j.kind == .sameType) (x r) (ws r).abs
      (j.structural r) true (j.backends r) (j.engines r) := by
  unfold Job.pre; split <;> simp_all

/-- A passed preflight leaves no structural error, so the specification's `err` is `none` on every
rank. -/
theorem pre_passed (j : Job n α) {x : Fin n → Member α} {ws : Fin n → Ws} {r : Fin n}
    (ok : j.pre x ws r = none) :
    resourceError j.run (j.kind == .sameType) (x r) (ws r).abs = none ∧
      (j.run.inPlace = false → (ws r).poisoned = false) ∧ j.structural r = none := by
  unfold Job.pre at ok
  split at ok
  · cases ok
  · rename_i passed
    have h := runPreflightError_none_resource passed
    have s := (resource_none h).1
    rw [s] at h
    refine ⟨h, fun op => ?_, s⟩
    simpa [op] using ok

theorem invoke_contract [NeZero n] (j : Job n α) (x : Fin n → Member α) (ws : Fin n → Ws)
    (structural : ∀ r, j.structural r = none ∨ j.structural r = some .otherPreflight)
    (usable : ∀ r, (ws r).poisoned = false) : Contract j x ws (j.invoke x ws) := by
  have st (r : Fin n) := Ws.abs_usable (usable r)
  unfold Job.invoke
  split_ifs with unready ok
  · exact fun r => ⟨st r, .inr (resource_unready unready.1), rfl⟩
  · have facts (r : Fin n) := resource_none (pre_passed j (ok r)).1
    have err (r : Fin n) : runPreflightError j.run (j.kind == .sameType) (x r) (ws r).abs
        none true .cpu serialEngine = none := by
      simpa only [runPreflightError_serial] using (pre_passed j (ok r)).1
    generalize hp : j.ipPanic = po
    cases po with
    | some o =>
      have ip : j.run.inPlace = true := by
        cases h : j.run.inPlace
        · simp [Job.ipPanic, h] at hp
        · rfl
      exact ⟨st o, err o, rfl, rfl, rfl, rfl, ip, rfl⟩
    | none =>
      generalize hh : j.halt = h
      cases h with
      | success =>
        refine ⟨by simp, fun r => ⟨st r, err r, rfl, rfl, rfl, rfl, fun hk => ?_, rfl, st r⟩,
          by simp⟩
        have rej := walk_success hh (check_mem_route j ⟨false, hk⟩)
        simp [hk] at rej
      | invalidSpectrum =>
        have rej : decide (j.kind = .complexToReal false) = true := walk_invalid hh
        refine ⟨by simp, fun r => ⟨st r, err r, rfl, rfl, rfl, rfl, by simpa using rej, rfl, st r⟩,
          by simp⟩
      | failed codes written | desync written =>
        have each (r : Fin n) : RunContract j.run j.kind (j.expected r) j.failedOutcome (x r)
            (failedMember j.run (x r) (j.faults.leftover r) (written r)) (ws r).abs (ws r).abs := by
          unfold Job.failedOutcome
          cases ip : j.run.inPlace
          · exact ⟨st r, err r, rfl, rfl, rfl, rfl, ip, by simp [failedMember, ip], st r⟩
          · exact ⟨st r, err r, rfl, rfl, rfl, rfl, ip, by simp [failedMember, ip], st r⟩
        refine ⟨by unfold Job.failedOutcome; split <;> simp, each, fun agreed => ⟨each, ?_⟩⟩
        unfold Job.failedOutcome at agreed ⊢
        cases ip : j.run.inPlace <;> simp [ip] at agreed ⊢
      | overlapPanic o site written =>
        have ov : j.run.overlap = true := walk_panic hh
        have op : j.run.inPlace = false := (facts o).2.2.1 ov
        have each (r : Fin n) : RunContract j.run j.kind (j.expected r) .oopOverlapPanic (x r)
            (failedMember j.run (x r) (j.faults.leftover r) (written r)) (ws r).abs
            ((ws r).poison site).abs := by
          refine ⟨st r, err r, rfl, rfl, by cases site <;> rfl, ?_, op, ov,
            by simp [failedMember, op], by simp [Ws.abs, Ws.poison_poisoned]⟩
          cases site
          · simpa [Ws.poison, Ws.abs] using ((facts r).2.2.2 op).symm
          · rfl
        refine ⟨by simp, each, fun _ => ⟨each, ⟨o, by simp⟩, fun r => ?_⟩⟩
        by_cases h : r = o <;> simp [h]
  · intro r
    refine ⟨st r, ?_, rfl⟩
    simp only [pre_usable j x (usable r)]
    rcases structural r with hs | hs <;> rw [hs]
    · cases hr : runPreflightError j.run (j.kind == .sameType) (x r) (ws r).abs none true
          (j.backends r) (j.engines r) with
      | none => exact .inr (resource_unready (resource_static (runPreflightError_none_resource hr)))
      | some _ => exact .inl rfl
    · unfold runPreflightError
      cases hr : resourceError j.run (j.kind == .sameType) (x r) (ws r).abs (some .otherPreflight) with
      | none => exact (resource_some _ hr).elim
      | some e =>
        rcases resource_structural_subsumed hr with h | h
        · exact .inl (by rw [h]; rfl)
        · exact .inr h

/-- Reusing an `unusable` workspace in place is a caller obligation: the in-place preflight
(`same_type.rs:747-775`) never reads either intermediate. -/
def Obliged (j : Job n α) (ws : Fin n → Ws) : Prop :=
  j.run.inPlace = true → ∀ r, (ws r).poisoned = false

theorem passed_usable {j : Job n α} {x : Fin n → Member α} {ws : Fin n → Ws}
    (ok : ∀ r, j.pre x ws r = none) (obliged : Obliged j ws) (r : Fin n) : (ws r).poisoned = false := by
  cases ip : j.run.inPlace
  · exact (pre_passed j (ok r)).2.1 ip
  · exact obliged ip r

theorem invoke_passed {j : Job n α} {x : Fin n → Member α} {ws : Fin n → Ws}
    (h : ∀ errors, j.invoke x ws ≠ .rejected errors) : ∀ r, j.pre x ws r = none := by
  intro r
  by_contra bad
  unfold Job.invoke at h
  split_ifs at h with unready all
  · exact h _ rfl
  · exact bad (all r)
  · exact h _ rfl

/-- Any call that passes its agreed preflight meets the contract. -/
theorem passed_contract [NeZero n] {j : Job n α} {x : Fin n → Member α} {ws : Fin n → Ws}
    (h : ∀ errors, j.invoke x ws ≠ .rejected errors) (obliged : Obliged j ws) :
    Contract j x ws (j.invoke x ws) := by
  have ok := invoke_passed h
  exact invoke_contract j x ws (fun r => .inl (pre_passed j (ok r)).2.2) (passed_usable ok obliged)

/-- Out of place, a poisoned intermediate (either one) is rejected before any payload moves, and a
rejected call changes nothing. -/
theorem invoke_rejects_poisoned (j : Job n α) (x : Fin n → Member α) (ws : Fin n → Ws)
    (op : j.run.inPlace = false) {r : Fin n} (poisoned : (ws r).poisoned = true) :
    ∃ errors, j.invoke x ws = .rejected errors := by
  have bad : j.pre x ws r ≠ none := by
    unfold Job.pre; split <;> simp [op, poisoned]
  unfold Job.invoke
  split_ifs with unready all
  · exact ⟨_, rfl⟩
  · exact absurd (all r) bad
  · exact ⟨_, rfl⟩

/-- A descriptor mismatch rejects the run on every rank with `otherPreflight`, whatever the
members, workspaces and structural checks. -/
theorem invoke_descriptor_mismatch (j : Job n α) (x : Fin n → Member α) (ws : Fin n → Ws)
    (static : j.static = false) (bad : j.descriptorAgreed = false) :
    j.invoke x ws = .rejected fun _ => .otherPreflight := by
  unfold Job.invoke
  simp [static, bad]

/-- The specification accepts that rejection ahead of every resource error. -/
theorem invoke_descriptor_mismatch_contract (j : Job n α) (x : Fin n → Member α)
    (ws : Fin n → Ws) (static : j.static = false) (bad : j.descriptorAgreed = false)
    (usable : ∀ r, (ws r).poisoned = false) :
    ∃ errors, j.invoke x ws = .rejected errors ∧ ∀ r, errors r = .otherPreflight ∧
      RunContract j.run j.kind (j.expected r) (.preflightErr (errors r)) (x r) (x r) (ws r).abs
        (ws r).abs :=
  ⟨_, invoke_descriptor_mismatch j x ws static bad, fun r =>
    ⟨rfl, Ws.abs_usable (usable r), .inr (resource_unready static), rfl⟩⟩

/-- With matching descriptors, a rejected run reports each rank's own preflight error, not
`otherPreflight`. -/
theorem invoke_agreed_rejection (j : Job n α) (x : Fin n → Member α) (ws : Fin n → Ws)
    (agreed : j.descriptorAgreed = true) (bad : ¬ ∀ r, j.pre x ws r = none) :
    j.invoke x ws = .rejected fun r => (j.pre x ws r).getD .otherPreflight := by
  unfold Job.invoke
  simp [agreed, bad]

private theorem compatible_runContract {j : Job n α} {x : Fin n → Member α} {ws : Fin n → Ws}
    {r : Fin n} (usable : (ws r).poisoned = false) (ok : j.pre x ws r = none)
    {out : RunOutcome} {y : Member α} {next : Workspace}
    (h : RunContract j.run j.kind (j.expected r) out (x r) y (ws r).abs next) :
    RunContract j.run j.kind (j.expected r) out (x r) y (ws r).abs next (j.backends r) (j.engines r) := by
  have passed := (pre_usable j x usable).symm.trans ok
  have hp := pre_passed j ok
  rw [hp.2.2] at passed
  simpa only [RunContract, runPreflightError_serial, hp.1, passed] using h

theorem invoke_checkedStandaloneRun [NeZero n] (j : Job n α) (x : Fin n → Member α)
    (ws : Fin n → Ws)
    (structural : ∀ r, j.structural r = none ∨ j.structural r = some .otherPreflight)
    (usable : ∀ r, (ws r).poisoned = false) :
    CheckedStandaloneRun j.run j.kind j.expected j.structural
      j.descriptorAgreed (j.invoke x ws).toStandalone x
      ((j.invoke x ws).postStates x ws).1 (fun r => (ws r).abs)
      ((j.invoke x ws).postStates x ws).2 j.backends j.engines := by
  have usableWorkspace (r : Fin n) : (ws r).abs.state = .usable := Ws.abs_usable (usable r)
  have hContract := invoke_contract j x ws structural usable
  have hPassed : (∀ errors, j.invoke x ws ≠ Reply.rejected errors) →
      (∀ r, j.pre x ws r = none) ∧ j.static = false ∧ j.descriptorAgreed = true ∧
      standalonePreflightErrors j.run j.kind x (fun r => (ws r).abs) j.structural
        j.descriptorAgreed j.backends j.engines = none := by
    intro hNoRej
    have hpass := invoke_passed hNoRej
    have hstatic : j.static = false := by
      simpa [Job.static] using resource_static (pre_passed j (hpass 0)).1
    have hagreed : j.descriptorAgreed = true := by
      cases h : j.descriptorAgreed
      · exact absurd (invoke_descriptor_mismatch j x ws hstatic h) (hNoRej _)
      · rfl
    have hnone r := (pre_usable j x (usable r)).symm.trans (hpass r)
    exact ⟨hpass, hstatic, hagreed, by simp [standalonePreflightErrors, hagreed, hnone]⟩
  refine ⟨usableWorkspace, structural, ?_⟩
  cases hrun : j.invoke x ws with
  | rejected errors =>
    suffices standalonePreflightErrors j.run j.kind x (fun r => (ws r).abs) j.structural
        j.descriptorAgreed j.backends j.engines = some errors by
      simp [Reply.toStandalone, Reply.postStates,
        PencilSpec.Spec.Array.Transpose.PreflightFailurePreservesState, this]
    cases hstatic : j.static with
    | false =>
      have hstaticBool : (j.run.inPlace && !(j.kind == .sameType)) = false := hstatic
      cases hagreed : j.descriptorAgreed with
      | true =>
        have hbad : ¬ ∀ r, j.pre x ws r = none := fun hpass => by
          cases hp : j.ipPanic <;> cases hh : j.halt <;>
            simp [Job.invoke, Job.publish, hstatic, hagreed, hpass, hp, hh] at hrun
        have hEq : errors = fun r => (j.pre x ws r).getD .otherPreflight :=
          Reply.rejected.inj (hrun.symm.trans (invoke_agreed_rejection j x ws hagreed hbad))
        have hpre r := (pre_usable j x (usable r)).symm
        simp [standalonePreflightErrors, hpre, hbad, hEq]
      | false =>
        obtain rfl : errors = fun _ => Error.otherPreflight :=
          Reply.rejected.inj (hrun.symm.trans (invoke_descriptor_mismatch j x ws hstatic hagreed))
        simp [standalonePreflightErrors, runPreflightError, resourceError, hstaticBool]
    | true =>
      have hstaticBool : (j.run.inPlace && !(j.kind == .sameType)) = true := hstatic
      obtain rfl : errors = fun _ => Error.unsupported :=
        Reply.rejected.inj (hrun.symm.trans (by simp [Job.invoke, Job.pre, runPreflightError, resourceError, hstatic, hstaticBool]))
      simp [standalonePreflightErrors, runPreflightError, resourceError, hstaticBool]
  | unwound origin =>
    obtain ⟨hpass, _, _, hErrors⟩ := hPassed (fun _ h => by rw [hrun] at h; cases h)
    simp [Reply.toStandalone, Reply.postStates, hErrors]
    apply compatible_runContract (usable origin) (hpass origin)
    simpa [hrun, Contract] using hContract
  | done out failure y next =>
    obtain ⟨hpass, hstatic, hagreed, hErrors⟩ := hPassed (fun _ h => by rw [hrun] at h; cases h)
    have hContractDone := by simpa [Contract, hrun] using hContract
    have hPanicNone : j.ipPanic = none := by
      cases hp : j.ipPanic <;> [rfl; simp [Job.invoke, hstatic, hagreed, hpass, hp] at hrun]
    have hPublish : j.publish x ws j.halt = .done out failure y next := by
      simpa [Job.invoke, hstatic, hagreed, hpass, hPanicNone] using hrun
    have hNotPreflight : ∀ e, out ≠ .preflightErr e := fun e he => by
      cases hhalt : j.halt <;> cases hip : j.run.inPlace <;> simp_all [Job.publish, Job.failedOutcome]
    simp [Reply.toStandalone, Reply.postStates, hErrors, hNotPreflight, hContractDone.1]
    exact fun r => compatible_runContract (usable r) (hpass r) (hContractDone.2.1 r)

theorem invoke_withEntry_checkedStandaloneCall [NeZero n] (j : Job n α)
    (calls : Fin n → RankCall) (x : Fin n → Member α) (ws : Fin n → Ws)
    (single : (calls 0).collection = false)
    (bounded : ∀ r, (calls r).desc.shape.length < 2 ^ 64 ∧
      (calls r).desc.grid.length < 2 ^ 64 ∧ (calls r).desc.words.length < 2 ^ 64)
    (wellFormed : ∀ r, (calls r).WellFormed)
    (structural : ∀ r, j.structural r = none ∨ j.structural r = some .otherPreflight)
    (usable : ∀ r, (ws r).poisoned = false) :
    let job := Job.withEntry j calls
    let reply := job.invoke x ws
    let states := reply.postStates x ws
    CheckedStandaloneCall standaloneWireEncode (fun r => (calls r).standaloneHeader)
      (specDescriptor calls) job.run job.kind job.expected job.structural reply.toStandalone x states.1
      (fun r => (ws r).abs) states.2 job.backends job.engines ∧
      (standaloneEntryAt calls = none →
        ∀ r, (calls r).run j.run.plan = job.run) := by
  intro job reply states
  have descriptorAgreedEq : job.descriptorAgreed =
      decide (standaloneEntryError (fun r => (calls r).standaloneHeader) (specDescriptor calls) = none) := by
    simp [job, Job.withEntry, standaloneEntryAt_eq_standaloneEntryError calls single bounded]
  have headerRun : StandaloneHeaderConsistent standaloneWireEncode (calls 0).standaloneHeader job.run :=
    ⟨by simp [RankCall.standaloneHeader, RankCall.header, single], (calls 0).timing,
      by simp [RankCall.standaloneHeader, RankCall.opWord, standaloneWireEncode, opcode, single,
        job, Job.withEntry, RankCall.run]⟩
  refine ⟨⟨standaloneWireEncode_injective, fun _ => headerRun, ?_⟩,
    fun entered r => standaloneEntryAt_fixes_run calls j.run.plan single bounded wellFormed entered r⟩
  simpa only [reply, states, descriptorAgreedEq] using
    invoke_checkedStandaloneRun job x ws structural usable

/-- Direct bridge from `fusedDescriptorAndPreflight` over the actual `RankCall.desc.words` to
`(Job.withEntry j calls).invoke`, proving `validateAgreed` from `planWords` + descriptor
agreement and showing exact equivalence of preflight acceptance and per-rank rejection
outcomes. -/
theorem fusedDescriptorAndPreflight_eq_withEntry_invoke [NeZero n]
    (j : Job n α) (calls : Fin n → RankCall) (x : Fin n → Member α) (ws : Fin n → Ws)
    (single : (calls 0).collection = false)
    (bounded : ∀ r, (calls r).desc.shape.length < 2 ^ 64 ∧
      (calls r).desc.grid.length < 2 ^ 64 ∧ (calls r).desc.words.length < 2 ^ 64)
    (wellFormed : ∀ r, (calls r).WellFormed)
    (plan : Agreed fun r => (calls r).planWords)
    (hnonempty : 0 < (calls 0).desc.words.length)
    (hwordBound : ∀ q (i : Fin (calls 0).desc.words.length),
      (calls q).desc.words[i.val]'(by
        have hEq : (calls q).desc.words.length = (calls 0).desc.words.length :=
          congrArg StandaloneHeader.descriptorLen
            (standalonePlanWords_agree_headers calls bounded plan q)
        rw [hEq]; exact i.isLt) < 2 ^ 64)
    (hstatic : (Job.withEntry j calls).static = false) :
    let j' := Job.withEntry j calls
    let word : Fin n → Fin (calls 0).desc.words.length → ℕ := fun q i =>
      (calls q).desc.words[i.val]'(by
        have hEq : (calls q).desc.words.length = (calls 0).desc.words.length :=
          congrArg StandaloneHeader.descriptorLen
            (standalonePlanWords_agree_headers calls bounded plan q)
        rw [hEq]; exact i.isLt)
    let out := fusedDescriptorAndPreflight hnonempty word
      (fun q => (calls q).validateErr) (fun q => j'.pre x ws q)
    (∀ r, out r = none ↔ ∀ errs, j'.invoke x ws ≠ .rejected errs) ∧
    (∀ r e, out r = some e ↔ ∃ errs, j'.invoke x ws = .rejected errs ∧ errs r = e) := by
  intro j' word out
  have hlen : ∀ q, (calls q).desc.words.length = (calls 0).desc.words.length := fun q =>
    congrArg StandaloneHeader.descriptorLen (standalonePlanWords_agree_headers calls bounded plan q)
  have hwordEq_iff : (∀ q, word q = word 0) ↔ DescriptorAgrees calls :=
    word_eq_zero_iff_descriptorAgrees calls hlen
  have hvalAgreed : (∀ q, word q = word 0) →
      ∀ q, (calls q).validateErr = (calls 0).validateErr := fun hw q => by
    have hentered : standaloneEntryAt calls = none := by
      simp [standaloneEntryAt, single, plan, hwordEq_iff.mp hw]
    have hrun := standaloneEntryAt_fixes_run calls j.run.plan single bounded wellFormed hentered q
    have hip : (calls q).inPlace = (calls 0).inPlace := congrArg Run.inPlace hrun
    have hov : (calls q).overlap = (calls 0).overlap := congrArg Run.overlap hrun
    have hmeth : (calls q).desc.method = (calls 0).desc.method := congrArg Run.method hrun
    simp [RankCall.validateErr, hip, hov, hmeth]
  have hspec (r : Fin n) : out r =
      if ¬ ∀ q, word q = word 0 then some .otherPreflight
      else match (calls r).validateErr with
        | some e => some e
        | none => if ∀ q, j'.pre x ws q = none then none else some ((j'.pre x ws r).getD .otherPreflight) :=
    fusedDescriptorAndPreflight_spec hnonempty word hwordBound
      (fun q => (calls q).validateErr) hvalAgreed (fun q => j'.pre x ws q) r
  have hrejIff (errs : Fin n → Error) (hout : ∀ r, out r = some (errs r))
      (hinv : j'.invoke x ws = .rejected errs) :
      (∀ r, out r = none ↔ ∀ errs, j'.invoke x ws ≠ .rejected errs) ∧
      (∀ r e, out r = some e ↔ ∃ errs, j'.invoke x ws = .rejected errs ∧ errs r = e) :=
    ⟨fun r => by simp [hout r, hinv], fun r e => by simp [hout r, hinv, eq_comm]⟩
  by_cases hdesc : DescriptorAgrees calls
  · have hw : ∀ q, word q = word 0 := hwordEq_iff.mpr hdesc
    have hagr : j'.descriptorAgreed = true := by
      simp [j', Job.withEntry, standaloneEntryAt, single, plan, hdesc]
    cases hov : overlapUnsupported (calls 0).inPlace (calls 0).overlap (calls 0).desc.method with
    | true =>
      have hpreUnsup (q : Fin n) : j'.pre x ws q = some .unsupported := by
        have hst : (j'.run.inPlace && !(j'.kind == .sameType)) = false := hstatic
        have hov' : overlapUnsupported j'.run.inPlace j'.run.overlap j'.run.method = true := hov
        simp [Job.pre, runPreflightError, resourceError, hst, hov']
      exact hrejIff (fun _ => .unsupported)
        (fun r => by rw [hspec r, ite_eq_right (not_not.mpr hw), hvalAgreed hw r]; simp [RankCall.validateErr, hov])
        (by unfold Job.invoke; simp [hagr, hpreUnsup])
    | false =>
      have hvalNone (r : Fin n) : (calls r).validateErr = none := by
        rw [hvalAgreed hw r]; simp [RankCall.validateErr, hov]
      by_cases hpre : ∀ q, j'.pre x ws q = none
      · have hout (r : Fin n) : out r = none := by
          rw [hspec r, ite_eq_right (not_not.mpr hw), hvalNone r, ite_eq_left hpre]
        have hnotRej : ∀ errs, j'.invoke x ws ≠ .rejected errs := fun errs => by
          unfold Job.invoke; simp only [hagr, hpre, Bool.true_eq_false, and_false, ↓reduceIte]
          cases j'.ipPanic with
          | some _ => simp
          | none => generalize j'.halt = h; cases h <;> simp [Job.publish]
        exact ⟨fun r => by simp [hout r, hnotRej], fun r e => by simp [hout r, hnotRej]⟩
      · exact hrejIff (fun q => (j'.pre x ws q).getD .otherPreflight)
          (fun r => by rw [hspec r, ite_eq_right (not_not.mpr hw), hvalNone r, ite_eq_right hpre])
          (by unfold Job.invoke; simp [hagr, hpre])
  · have hnw : ¬ ∀ q, word q = word 0 := mt hwordEq_iff.mp hdesc
    have hagr : j'.descriptorAgreed = false := by
      simp [j', Job.withEntry, standaloneEntryAt, single, plan, hdesc]
    exact hrejIff (fun _ => .otherPreflight) (fun r => by rw [hspec r, ite_eq_left hnw])
      (by unfold Job.invoke; simp [show j'.static = false from hstatic, hagr])

/-! ## The standalone call sequence -/

/-- A busy call has passed its agreed preflight, so its reply is fixed. -/
inductive Runner (n : ℕ) (α : Type) where
  | idle (x : Fin n → Member α) (ws : Fin n → Ws)
  | busy (x : Fin n → Member α) (ws : Fin n → Ws) (job : Job n α) (left : ℕ)
  | unwound (x : Fin n → Member α) (job : Job n α) (origin : Fin n)

/-- A busy call walks one milestone per route gate before it returns. -/
inductive RunMove : Runner n α → Runner n α → Prop where
  | reject {x ws} {j : Job n α} {errors} (h : j.invoke x ws = .rejected errors) :
      RunMove (.idle x ws) (.idle x ws)
  | start {x ws} {j : Job n α} {out failure y next} (obliged : Obliged j ws)
      (h : j.invoke x ws = .done out failure y next) :
      RunMove (.idle x ws) (.busy x ws j j.route.length)
  | unwind {x ws} {j : Job n α} {o} (obliged : Obliged j ws) (h : j.invoke x ws = .unwound o) :
      RunMove (.idle x ws) (.unwound x j o)
  | advance {x ws} {j : Job n α} {l} : RunMove (.busy x ws j (l + 1)) (.busy x ws j l)
  | finish {x ws} {j : Job n α} {out failure y next} (obliged : Obliged j ws)
      (h : j.invoke x ws = .done out failure y next) : RunMove (.busy x ws j 0) (.idle y next)

def runner : System (Runner n α) where
  init s := ∃ x ws, s = .idle x ws ∧ ∀ r, (x r).carrier = .active .forward ∧ (ws r).poisoned = false
  next := RunMove

/-- The carrier state a caller may rely on: the snapshot of an in-flight call. Only the panicking
rank's unwind publishes `poisoned` early. -/
def inFlightCarrier : Runner n α → Fin n → CarrierState
  | .idle x _, r | .busy x _ _ _, r => (x r).carrier
  | .unwound x _ o, r => if r = o then .poisoned else (x r).carrier

/-- Rust's `carrier.state`, `Poisoned` from the poison transaction to the commit. -/
def physicalCarrier : Runner n α → Fin n → CarrierState
  | .idle x _, r => (x r).carrier
  | .busy x _ j _, r | .unwound x j _, r => if j.run.inPlace then .poisoned else (x r).carrier

end PencilSpec.Algorithm.Fft.FftCollectionProtocol.SingleRun
