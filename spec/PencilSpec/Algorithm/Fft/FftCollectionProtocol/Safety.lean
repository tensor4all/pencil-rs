import PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry
import PencilSpec.Algorithm.Fft.FftCollectionProtocol.RouteWalk
import PencilSpec.Algorithm.Fft.FftCollectionProtocol.SingleRun
import PencilSpec.Algorithm.Fft.FftCollectionProtocol.Collection

/-! The concrete protocol refines `Spec.Fft.DistributedFftExecution`: every single call meets `RunContract`, an
in-flight carrier stutters on its snapshot, and the collection machine refines
`collectionSystem` with the exact per-rank error labels. -/
namespace PencilSpec.Algorithm.Fft.FftCollectionProtocol.Safety

open PencilSpec.Spec.Fft.DistributedFft PencilSpec.Spec.Fft.DistributedFftExecution PencilSpec.Spec.Protocol
open FftCollectionProtocol.WireEntry FftCollectionProtocol.RouteWalk FftCollectionProtocol.SingleRun
  FftCollectionProtocol.Collection

variable {n m : ℕ} {α : Type}

/-- `run.validate` reads `in_place`, `overlap` and the transport method, all fixed by the agreed
headers and descriptor, so it accepts or rejects on every rank. -/
theorem runValidate_uniform_after_begin [NeZero n] {calls : Fin n → RankCall}
    (coll : (calls 0).collection = true) (bounded : ∀ r, (calls r).Bounded)
    (wf : ∀ r, (calls r).WellFormed) (header : Agreed fun s => (calls s).headerWords)
    (plan : Agreed fun s => (calls s).planWords) (descriptor : DescriptorAgrees calls) (r : Fin n) :
    overlapUnsupported (calls r).inPlace (calls r).overlap (calls r).desc.method =
      overlapUnsupported (calls 0).inPlace (calls 0).overlap (calls 0).desc.method := by
  obtain ⟨ip, ov, method⟩ := validate_inputs_agree coll bounded wf header plan descriptor r
  rw [ip, ov, method]

/-! ## Single calls -/

theorem done_shape {j : Job n α} {x : Fin n → Member α} {ws : Fin n → Ws} {out failure y next}
    (h : j.invoke x ws = .done out failure y next) :
    (next = ws ∧ (out = .success ∨ out = .invalidSpectrum ∨ out = j.failedOutcome)) ∨
      out = .oopOverlapPanic := by
  unfold Job.invoke at h; split_ifs at h; split at h
  · cases h
  · generalize j.halt = halt at h
    cases halt <;> simp only [Job.publish, Reply.done.injEq] at h <;>
      obtain ⟨rfl, -, -, rfl⟩ := h <;> simp

theorem contract_carrier {run : Run} {kind : Execution} {expected : α} {out : RunOutcome}
    {x y : Member α} {ws next : Workspace} (h : RunContract run kind expected out x y ws next) :
    carrierSystem.Allowed x.carrier y.carrier := by
  obtain ⟨-, h⟩ := h
  have active (err : runPreflightError run (kind == .sameType) x ws none true .cpu serialEngine = none)
      (ip : run.inPlace = true) : x.carrier = .active run.dir :=
    ((resource_none (runPreflightError_none_resource err)).2.1 ip).2
  cases out with
  | preflightErr => exact .inr (congrArg Member.carrier (Prod.mk.inj h.2).1).symm
  | success =>
    obtain ⟨err, -, -, -, -, -, rfl, -⟩ := h
    cases ip : run.inPlace
    · exact .inr (by simp [Completed, ip])
    · exact .inl ⟨run.dir, active err ip, .inl (by simp [Completed, ip])⟩
  | invalidSpectrum => obtain ⟨-, -, -, -, -, -, rfl, -⟩ := h; exact .inr rfl
  | oopStageErr => obtain ⟨-, -, -, -, -, -, kept, -⟩ := h; exact .inr kept.symm
  | oopOverlapPanic => obtain ⟨-, -, -, -, -, -, -, kept, -⟩ := h; exact .inr kept.symm
  | ipExecErr =>
    obtain ⟨err, -, -, -, -, ip, poisoned, -⟩ := h
    exact .inl ⟨run.dir, active err ip, .inr poisoned⟩
  | ipPanic =>
    obtain ⟨err, -, -, -, -, ip, poisoned⟩ := h
    exact .inl ⟨run.dir, active err ip, .inr poisoned⟩

theorem unwound_carrier [NeZero n] {j : Job n α} {x : Fin n → Member α} {ws : Fin n → Ws} {o : Fin n}
    (h : j.invoke x ws = .unwound o) (obliged : Obliged j ws) :
    carrierSystem.Allowed (x o).carrier .poisoned := by
  have c := passed_contract (fun e eq => by rw [h] at eq; cases eq) obliged
  rw [h] at c
  simp only [Contract] at c
  exact contract_carrier c

theorem done_carrier [NeZero n] {j : Job n α} {x : Fin n → Member α} {ws : Fin n → Ws}
    {out failure y next} (h : j.invoke x ws = .done out failure y next) (obliged : Obliged j ws)
    (r : Fin n) : carrierSystem.Allowed (x r).carrier (y r).carrier := by
  have c := passed_contract (fun e eq => by rw [h] at eq; cases eq) obliged
  rw [h] at c
  exact contract_carrier (c.2.1 r)

/-! ## The standalone call sequence -/

/-- The caller-visible carrier refines the abstract carrier: it stutters while a call is in
flight, though Rust's carrier is `Poisoned`, and publishes once. -/
theorem runner_refines_carrier [NeZero n] (r : Fin n) :
    (runner (n := n) (α := α)).Refines carrierSystem fun s => inFlightCarrier s r where
  initial := by
    rintro _ ⟨x, ws, rfl, h⟩
    exact (h r).1
  simulate := by
    intro a b _ step
    cases step with
    | reject | start | advance => exact .inr rfl
    | @unwind x ws j o obliged h =>
      simp only [inFlightCarrier]
      by_cases hr : r = o
      · subst hr; simpa using unwound_carrier h obliged
      · simp only [hr, ↓reduceIte]; exact .inr rfl
    | finish obliged h => exact done_carrier h obliged r

theorem runner_poisoned_never_reopens [NeZero n] {a b : Runner n α} (reach : runner.Reachable a)
    (step : runner.Allowed a b) {r : Fin n} (poisoned : inFlightCarrier a r = .poisoned)
    (d : ApiDir) : inFlightCarrier b r ≠ .active d := by
  intro opened
  apply poisoned_never_recovers d
  rw [← poisoned, ← opened]
  exact step.elim ((runner_refines_carrier r).simulate a b reach)
    (fun same => .inr (congrArg (inFlightCarrier · r) same))

def BusyInv : Runner n α → Prop
  | .busy x ws j _ => Obliged j ws ∧ ∃ out failure y next, j.invoke x ws = .done out failure y next
  | _ => True

theorem runner_busy {a : Runner n α} (h : runner.Reachable a) : BusyInv a := by
  refine runner.invariant (I := BusyInv) ?_ ?_ h
  · rintro _ ⟨x, ws, rfl, -⟩; trivial
  · intro a b inv step
    cases step with
    | start obliged h => exact ⟨obliged, _, _, _, _, h⟩
    | advance => exact inv
    | _ => trivial

/-- In every reachable in-place call in flight, Rust's carrier is `Poisoned` while the
caller-visible snapshot stutters on `.active dir`: the agreed preflight let the call start
only from that state. -/
theorem inFlight_hides_poison {x : Fin n → Member α} {ws : Fin n → Ws} {j : Job n α} {l : ℕ}
    (reach : runner.Reachable (.busy x ws j l)) (ip : j.run.inPlace = true) (r : Fin n) :
    physicalCarrier (.busy x ws j l) r = .poisoned ∧
      inFlightCarrier (.busy x ws j l) r = .active j.run.dir := by
  obtain ⟨-, _, _, _, _, h⟩ := runner_busy reach
  have ok := invoke_passed (fun e eq => by rw [h] at eq; cases eq) r
  exact ⟨by simp [physicalCarrier, ip],
    ((resource_none (pre_passed j ok).1).2.1 ip).2⟩

theorem busy_enabled {x : Fin n → Member α} {ws : Fin n → Ws} {j : Job n α} {l : ℕ}
    (inv : BusyInv (.busy x ws j l)) : runner.Enabled (.busy x ws j l) := by
  cases l with
  | zero =>
    obtain ⟨obliged, _, _, _, _, h⟩ := inv
    exact ⟨_, .finish obliged h, fun eq => by cases eq⟩
  | succ l =>
    refine ⟨_, .advance, fun eq => ?_⟩
    have := congrArg (fun | Runner.busy _ _ _ k => k | _ => 0) eq
    simp at this

private theorem runner_leaves_state {x : ℕ → Runner n α} (trace : runner.Trace x)
    (fair : runner.Fair x) {i : ℕ} {s : Runner n α} (atState : x i = s)
    (en : ∀ k ≥ i, x k = s → runner.Enabled s) :
    ∃ k ≥ i, ∃ t, runner.next s t ∧ x (k + 1) = t := by
  by_contra hstay
  have fixed : ∀ k ≥ i, x k = s := fun k hk => by
    induction k, hk using Nat.le_induction with
    | base => exact atState
    | succ k hk ih =>
      rcases trace.2 k with step | same
      · exact (hstay ⟨k, hk, _, ih ▸ step, rfl⟩).elim
      · exact same.symm.trans ih
  obtain ⟨k, hk, disabled | moved⟩ := fair i
  · exact disabled (fixed k hk ▸ en k hk (fixed k hk))
  · exact moved.2 ((fixed k hk).trans (fixed (k + 1) (by omega)).symm)

/-- Weak fairness of the active call alone returns it, whatever the caller does next. -/
theorem runner_active_returns {x : ℕ → Runner n α} (trace : runner.Trace x) (fair : runner.Fair x)
    (i : ℕ) {xs : Fin n → Member α} {ws : Fin n → Ws} {j : Job n α} {l : ℕ}
    (atCall : x i = .busy xs ws j l) : ∃ k ≥ i, ∃ y next, x k = .idle y next := by
  induction l generalizing i with
  | zero =>
    obtain ⟨k, hk, t, step, eq⟩ := runner_leaves_state trace fair atCall fun k _ h =>
      busy_enabled (h ▸ runner_busy (runner.reachable_at trace k))
    cases step; exact ⟨k + 1, by omega, _, _, eq⟩
  | succ l ih =>
    obtain ⟨k, hk, t, step, eq⟩ := runner_leaves_state trace fair atCall fun k _ h =>
      busy_enabled (h ▸ runner_busy (runner.reachable_at trace k))
    cases step; obtain ⟨k', hk', done⟩ := ih (k + 1) eq
    exact ⟨k', by omega, done⟩

theorem unwound_stuck (x : Fin n → Member α) (j : Job n α) (o : Fin n) (t : Runner n α) :
    ¬ runner.next (.unwound x j o) t := by
  intro h; cases h

/-! ## The collection -/

theorem memberResult_none {i : ℕ} {p : Bool} {results : Fin n → Option Error} :
    memberResult i p results = none ↔ ∀ r, results r = none := by
  unfold memberResult; split_ifs with h <;> simp [h]

theorem memberResult_some {i : ℕ} {p : Bool} {results : Fin n → Option Error}
    {errors : Fin n → CollectionError} (h : memberResult i p results = some errors) :
    (∃ r, results r ≠ none) ∧ errors = fun r => match results r with
      | some e => .member i e
      | none => if p then .peerPreflight i else .peerExecution i := by
  unfold memberResult at h
  by_cases all : ∀ r, results r = none
  · simp [all] at h
  · simp only [all, ↓reduceIte, Option.some.injEq] at h
    subst h
    push Not at all
    exact ⟨all, rfl⟩

theorem results_none {out : RunOutcome} {failure : Fin n → RankFailure} {y : Fin n → Member α}
    {next : Fin n → Ws} (ok : ∀ r, Reply.results (.done out failure y next) r = none) [NeZero n] :
    out = .success := by
  have h := ok 0
  cases out <;> simp_all [Reply.results]

theorem results_some {out : RunOutcome} {failure : Fin n → RankFailure} {y : Fin n → Member α}
    {next : Fin n → Ws} (bad : out ≠ .success) :
    Reply.results (.done out failure y next) = fun _ => some (outcomeError out) := by
  cases out <;> simp_all [Reply.results]

section Collection
variable [NeZero n] (s : Setup n m α)

theorem entry_spec (r : Fin n) :
    entryAt s.calls r = entryErrorAt s.spec.headers s.spec.descriptor s.spec.run
      s.spec.backends s.spec.engines r :=
  entryAt_eq_entryError s.collection s.bounded s.wellFormed s.plan r

theorem pre_spec {b : CBatch n m α} (usable : ∀ r, (b.work r).poisoned = false) (r : Fin n)
    (i : Fin m) : s.pre b r i = preflight s.spec b.abs r i :=
  pre_usable (s.job i) (b.column i) (usable r)

/-- Members before `k` are committed, later ones are untouched, and the shared workspace is
unchanged, so member `k` meets its own agreed preflight again. -/
def Inv : Machine n m α → Prop
  | .ready b => ∀ r, (b.work r).poisoned = false
  | .checking b i => entryError s.spec.headers s.spec.descriptor s.spec.run
      s.spec.backends s.spec.engines = none ∧ (∀ r, (b.work r).poisoned = false) ∧
      i ≤ m ∧ ∀ j : Fin m, j.val < i → ∀ r, s.pre b r j = none
  | .executing b0 b k => Prepared s.spec b0.abs ∧ (∀ r, (b0.work r).poisoned = false) ∧ k ≤ m ∧
      b.work = b0.work ∧
      (∀ r (j : Fin m), j.val < k →
        b.member r j = Completed s.run (b0.member r j) (s.expected r j) ∧
          s.kind j ≠ .complexToReal false) ∧
      ∀ r (j : Fin m), k ≤ j.val → b.member r j = b0.member r j
  | .returned _ (.rejected errors) => ∀ r i, errors r ≠ .peerExecution i
  | .returned .. | .aborted => True

theorem entryAt_not_peer (r : Fin n) (e : CollectionError) (h : entryAt s.calls r = some e) (i : ℕ) :
    e ≠ .peerExecution i := by
  revert h
  simp only [entryAt]
  split_ifs <;> intro h <;> cases h <;> simp

theorem column_eq {b0 b : CBatch n m α} {k : ℕ} (h : k < m)
    (inv : Inv s (.executing b0 b k)) : b.column ⟨k, h⟩ = b0.column ⟨k, h⟩ := by
  obtain ⟨-, -, -, -, -, after⟩ := inv
  exact funext fun r => after r ⟨k, h⟩ le_rfl

theorem executing_passed {b0 b : CBatch n m α} {k : ℕ} (h : k < m)
    (inv : Inv s (.executing b0 b k)) : ∀ r, s.pre b r ⟨k, h⟩ = none := by
  intro r
  obtain ⟨prep, usable, -, work, -, after⟩ := inv
  rw [pre_spec s (work ▸ usable)]
  simpa only [preflight, CBatch.abs, work, after r ⟨k, h⟩ le_rfl] using prep.2.2 r ⟨k, h⟩

theorem executing_obliged {b0 b : CBatch n m α} {k : ℕ} (inv : Inv s (.executing b0 b k))
    (h : k < m) : Obliged (s.job ⟨k, h⟩) b.work := by
  obtain ⟨-, usable, -, work, -⟩ := inv
  exact fun _ => work ▸ usable

theorem checking_prepared {b : CBatch n m α} (inv : Inv s (.checking b m)) :
    Prepared s.spec b.abs := by
  obtain ⟨e, usable, -, prior⟩ := inv
  refine ⟨e, fun r => Ws.abs_usable (usable r), fun r i => ?_⟩
  rw [← pre_spec s usable]
  exact prior i i.isLt r

theorem prepared_err {b : CBatch n m α} (prep : Prepared s.spec b.abs) (r : Fin n) (i : Fin m) :
    resourceError s.run (s.kind i == .sameType) (b.member r i) (b.work r).abs = none := by
  have h := runPreflightError_none_resource (prep.2.2 r i)
  have structural := (resource_none h).1
  simp only [Setup.spec, CBatch.abs] at h structural
  rwa [structural] at h

omit [NeZero n] in
private theorem out_ne_success_of_memberResult_some {k : ℕ} {out : RunOutcome}
    {failure : Fin n → RankFailure} {y : Fin n → Member α} {next : Fin n → Ws}
    {errors : Fin n → CollectionError}
    (bad : memberResult k false (Reply.results (.done out failure y next)) = some errors) :
    out ≠ .success ∧ errors = fun _ => .member k (outcomeError out) := by
  have ne : out ≠ .success := by rintro rfl; simp [memberResult, Reply.results] at bad
  obtain ⟨-, eq⟩ := memberResult_some bad
  rw [results_some ne] at eq
  exact ⟨ne, eq⟩

private theorem executing_done_contract {b0 b : CBatch n m α} {k : ℕ} (h : k < m)
    {out : RunOutcome} {failure : Fin n → RankFailure} {y : Fin n → Member α} {next : Fin n → Ws}
    (inv : Inv s (.executing b0 b k))
    (ran : (s.job ⟨k, h⟩).invoke (b.column ⟨k, h⟩) b.work = .done out failure y next) :
    Contract (s.job ⟨k, h⟩) (b.column ⟨k, h⟩) b.work (.done out failure y next) := by
  have c := passed_contract (fun e eq => by rw [ran] at eq; cases eq) (executing_obliged s inv h)
  rwa [ran] at c

theorem reachable_inv {a : Machine n m α} (h : (system s).Reachable a) : Inv s a := by
  refine (system s).invariant (I := Inv s) ?_ ?_ h
  · rintro _ ⟨b, rfl, usable⟩; exact usable
  rintro a b inv ⟨l, step⟩
  cases step with
  | @refuse b errors bad => intro r i; exact entryAt_not_peer s r _ (bad r) i
  | agree ok =>
    have accepted := (entry_spec s 0).symm.trans (ok 0)
    simp only [entryErrorAt, Option.map_eq_none_iff] at accepted
    exact ⟨accepted, inv, Nat.zero_le _, fun j hj => absurd hj (Nat.not_lt_zero _)⟩
  | @pass b i h ok =>
    obtain ⟨e, usable, -, prior⟩ := inv
    refine ⟨e, usable, h, fun j hj r => ?_⟩
    rcases Nat.lt_succ_iff_lt_or_eq.mp hj with lt | eq
    · exact prior j lt r
    · rw [show j = ⟨i, h⟩ from Fin.ext eq]; exact memberResult_none.mp ok r
  | @reject b i errors h bad =>
    obtain ⟨-, eq⟩ := memberResult_some bad
    intro r k; rw [eq]; dsimp only; split <;> simp
  | begin =>
    exact ⟨checking_prepared s inv, inv.2.1, Nat.zero_le _, rfl,
      fun r j hj => absurd hj (Nat.not_lt_zero _), fun r j _ => rfl⟩
  | @member b0 b k out failure y next h ran ok =>
    have c := executing_done_contract s h inv ran
    obtain ⟨prep, usable, -, work, before, after⟩ := inv
    obtain rfl := results_none (memberResult_none.mp ok)
    have nextEq : next = b.work := (done_shape ran).elim And.left (by simp)
    refine ⟨prep, usable, h, by simp [CBatch.update, nextEq, work], fun r j hj => ?_,
      fun r j hj => ?_⟩
    · by_cases eq : j = ⟨k, h⟩
      · subst eq; obtain ⟨-, -, -, -, -, -, kindOk, yEq, -⟩ := c.2.1 r
        simpa [CBatch.update, yEq, Setup.job, CBatch.column, after r ⟨k, h⟩ le_rfl] using kindOk
      · simpa [CBatch.update, eq] using before r j (Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp hj) (Fin.val_ne_of_ne eq))
    · have ne : j ≠ ⟨k, h⟩ := fun e => by subst e; simp at hj
      simpa [CBatch.update, ne] using after r j (by omega)
  | @fail _ _ _ out _ _ _ _ h ran calm bad =>
    obtain ⟨-, eq⟩ := out_ne_success_of_memberResult_some bad
    intro r i; rw [eq]; simp
  | panic | finish => trivial

omit [NeZero n] in
theorem invoke_not_rejected {j : Job n α} {x : Fin n → Member α} {ws : Fin n → Ws}
    (agreed : j.descriptorAgreed = true) (ok : ∀ r, j.pre x ws r = none)
    (errors : Fin n → Error) : j.invoke x ws ≠ .rejected errors := by
  have gate : ¬ (j.static = false ∧ j.descriptorAgreed = false) := by simp [agreed]
  unfold Job.invoke
  simp only [gate, ok, implies_true, ↓reduceIte]
  split
  · simp
  · generalize j.halt = halt
    cases halt <;> simp [Job.publish]

/-- Collection entry acceptance (`entryError = none`) implies `specDescriptor s.calls = .agreed`,
so every member job's `descriptorAgreed` flag is derived as `true` (not assumed). -/
theorem executing_descriptorAgreed {b0 b : CBatch n m α} {k : ℕ}
    (inv : Inv s (.executing b0 b k)) (i : Fin m) :
    (s.job i).descriptorAgreed = true := by
  have he := inv.1.1
  cases hdesc : specDescriptor s.calls with
  | agreed => simp [Setup.job, hdesc]
  | mismatch =>
    simp only [entryError, Setup.spec, hdesc] at he
    split_ifs at he
  | preparationError =>
    simp only [entryError, Setup.spec, hdesc] at he
    split_ifs at he

/-- In a reachable execution step every member passed preflight and the collection already agreed
the plan descriptor (`executing_descriptorAgreed`), while `begin_run` performs no heap
allocation; therefore member `k`'s inner checked call never rejects. -/
theorem executing_invoke_not_rejected {b0 b : CBatch n m α} {k : ℕ} (h : k < m)
    (reach : (system s).Reachable (.executing b0 b k)) (errors : Fin n → Error) :
    (s.job ⟨k, h⟩).invoke (b.column ⟨k, h⟩) b.work ≠ .rejected errors :=
  invoke_not_rejected (executing_descriptorAgreed s (reachable_inv s reach) ⟨k, h⟩)
    (executing_passed s h (reachable_inv s reach)) errors

/-- An internal step stutters; a labelled step is that specification step. -/
def Simulates : Label n m → CollectionState n m α → CollectionState n m α → Prop
  | .internal, x, y => x = y
  | .step op out, x, y => CollectionStep s.spec op out x y

/-- Each concrete step is one labelled specification step, or a stutter. Engine-entry failures
report member 0's local error or `otherPreflight` on peers; member preflight keeps `PeerPreflight`. -/
theorem fftCollection_perRank_labelled_refines {l : Label n m} {a b : Machine n m α}
    (reach : (system s).Reachable a) (step : Move s l a b) :
    Simulates s l (view a) (view b) := by
  have inv := reachable_inv s reach
  cases step with
  | @refuse b errors bad =>
    cases hEntry : entryError s.spec.headers s.spec.descriptor s.spec.run
        s.spec.backends s.spec.engines with
    | none =>
      have impossible := (bad 0).symm.trans (entry_spec s 0)
      simp [entryErrorAt, hEntry] at impossible
    | some expected =>
      have same : errors = expected := funext fun r => by
        have atRank := (bad r).symm.trans (entry_spec s r)
        simp [entryErrorAt, hEntry] at atRank
        exact atRank
      rw [same]
      exact .entryFailure hEntry
  | agree | pass | member => rfl
  | @reject b i errors h bad =>
    obtain ⟨e, usable, -, prior⟩ := inv
    obtain ⟨⟨r, hr⟩, eq⟩ := memberResult_some bad
    rw [show errors = memberError s.spec b.abs ⟨i, h⟩ by
      rw [eq]; funext q; simp only [memberError, ← pre_spec s usable, ite_true]; rfl]
    exact .memberFailure e ⟨fun j hj q => pre_spec s usable q j ▸ prior j hj q,
      r, by rwa [← pre_spec s usable]⟩
  | begin => exact .begin (checking_prepared s inv)
  | @fail b0 b k out failure y next errors h ran calm bad =>
    have c := executing_done_contract s h inv ran
    have column := column_eq s h inv
    obtain ⟨prep, usable, -, work, before, after⟩ := inv
    obtain ⟨ne, eq⟩ := out_ne_success_of_memberResult_some bad
    refine CollectionStep.fail (k := ⟨k, h⟩) (errors := errors) prep
      ⟨⟨0, outcomeError out, by rw [eq]⟩, fun r => ⟨fun i hi => ?_, fun i hi => ?_⟩, .inr fun r => ?_⟩
    · have ne : i ≠ ⟨k, h⟩ := Fin.ne_of_lt hi
      simp only [CBatch.abs, CBatch.update, ne, ite_false]; exact before r i hi
    · have ne : i ≠ ⟨k, h⟩ := (Fin.ne_of_lt hi).symm
      simp only [CBatch.abs, CBatch.update, ne, ite_false]; exact after r i hi.le
    · have rc := c.2.1 r
      rw [column, work] at rc; simp only [CBatch.abs, CBatch.update, ite_true, eq]
      rcases done_shape ran with ⟨-, o | o | o⟩ | o
      · exact absurd o ne
      · subst o
        have kind := rc.2.2.2.2.2.2.1
        have op : s.run.inPlace = false := by
          cases ip : s.run.inPlace <;> [rfl; (have := ((resource_none (runPreflightError_none_resource rc.2.1)).2.1 ip).1; simp_all [Setup.job])]
        exact .inr ⟨op, .inl ⟨rfl, rc⟩⟩
      · subst o; unfold Job.failedOutcome at rc ⊢
        cases ip : s.run.inPlace <;> simp only [Setup.job, ip] at rc ⊢
        · exact .inr ⟨ip, .inr (.inl ⟨rfl, rc⟩)⟩
        · exact .inl ⟨ip, ⟨_, rfl⟩, rc⟩
      · exact absurd o calm
  | panic h ran =>
    obtain ⟨prep, -, -, -, before, -⟩ := inv
    exact CollectionStep.panic (k := ⟨_, h⟩) prep fun r i hi => (before r i hi).2
  | finish =>
    obtain ⟨prep, usable, -, work, before, -⟩ := inv
    refine .success prep fun r i => ?_
    obtain ⟨eq, kind⟩ := before r i i.isLt
    simp only [CBatch.abs, work, eq]
    refine ⟨Ws.abs_usable (usable r), ?_, rfl, rfl, rfl, rfl, kind, rfl, Ws.abs_usable (usable r)⟩
    rw [runPreflightError_serial]
    exact prepared_err s prep r i

theorem fftCollection_refines_spec : (system s).Refines (collectionSystem s.spec) view where
  initial := by
    rintro _ ⟨b, rfl, usable⟩
    exact ⟨b.abs, rfl, fun r => Ws.abs_usable (usable r)⟩
  simulate := by
    rintro a b reach ⟨l, step⟩
    have h := fftCollection_perRank_labelled_refines s reach step
    cases l with
    | internal => exact .inr h
    | step op out => exact .inl ⟨op, out, h⟩

/-! ## Progress -/

/-- Entry, then `m` preflight steps, then `m` member executions. -/
def measure : Machine n m α → ℕ
  | .ready _ => 2 * m + 3
  | .checking _ i => 2 * m + 2 - i
  | .executing _ _ k => m + 1 - k
  | _ => 0

private theorem enabled_of_move {l : Label n m} {a b : Machine n m α} (step : Move s l a b)
    (hne : measure a ≠ measure b) : (system s).Enabled a :=
  ⟨b, ⟨l, step⟩, fun eq => hne (eq ▸ rfl)⟩

theorem collection_enabled {a : Machine n m α} (reach : (system s).Reachable a) (busy : ¬ done a) :
    (system s).Enabled a := by
  have inv := reachable_inv s reach
  cases a with
  | ready b =>
    cases he : entryError s.spec.headers s.spec.descriptor s.spec.run
        s.spec.backends s.spec.engines with
    | none => exact enabled_of_move s (.agree fun r => by rw [entry_spec]; simp [entryErrorAt, he]) (by simp [measure])
    | some errors => exact enabled_of_move s (.refuse (errors := errors) fun r => by
        rw [entry_spec]; simp [entryErrorAt, he]) (by simp [measure])
  | checking b i =>
    by_cases h : i < m
    · cases hr : memberResult i true (fun r => s.pre b r ⟨i, h⟩) with
      | none => exact enabled_of_move s (.pass h hr) (by simp [measure]; omega)
      | some _ => exact enabled_of_move s (.reject h hr) (by simp [measure]; omega)
    · obtain rfl : i = m := by have := inv.2.2.1; omega
      exact enabled_of_move s .begin (by simp [measure]; omega)
  | executing b0 b k =>
    by_cases h : k < m
    · cases hr : (s.job ⟨k, h⟩).invoke (b.column ⟨k, h⟩) b.work with
      | rejected e => exact absurd hr (executing_invoke_not_rejected s h reach e)
      | unwound o => exact enabled_of_move s (.panic h (.inl ⟨o, hr⟩)) (by simp [measure]; omega)
      | done out failure y next =>
        by_cases ov : out = .oopOverlapPanic
        · subst ov; exact enabled_of_move s (.panic h (.inr ⟨_, _, _, hr⟩)) (by simp [measure]; omega)
        · cases mr : memberResult k false (Reply.results (.done out failure y next)) with
          | none => exact enabled_of_move s (.member h hr mr) (by simp [measure]; omega)
          | some _ => exact enabled_of_move s (.fail h hr ov mr) (by simp [measure]; omega)
    · obtain rfl : k = m := by have := inv.2.2.1; omega
      exact enabled_of_move s .finish (by simp [measure])
  | returned | aborted => exact absurd trivial busy

theorem collection_terminates : (system s).Terminates done measure Nat.lt := by
  refine ⟨Nat.lt_wfRel.wf, fun a reach busy => collection_enabled s reach busy, ?_, ?_⟩
  · rintro a b - ⟨⟨l, step⟩, -⟩
    cases step <;> simp only [measure, Nat.lt_eq] <;> omega
  · rintro a b - isDone ⟨l, step⟩
    cases step <;> simp [done] at isDone

/-- Deadlock freedom and weak-fair completion or abort of a collection, with its fail-stop and
suffix guarantees; weak-fair return of an active standalone call (the standalone in-place
panic is `unwound` and excluded); and the poison rules. -/
theorem fftCollection_safety_and_progress :
    (∀ a, (system s).Reachable a → ¬ done a → (system s).Enabled a) ∧
    (∀ x : ℕ → Machine n m α, (system s).Trace x → (system s).Fair x →
      ∃ i, ∀ j ≥ i, done (x j)) ∧
    (∀ t, ¬ (system s).next .aborted t) ∧
    (∀ {b0 b : CBatch n m α} {k : ℕ} (h : k < m) {errors t},
      (system s).Reachable (.executing b0 b k) →
      Move s (.step (.fail ⟨k, h⟩) (.rejected errors)) (.executing b0 b k) t →
      ∃ b', t = .returned b' (.rejected errors) ∧ ∀ r (i : Fin m), k < i.val →
        b'.member r i = b0.member r i) ∧
    (∀ {b : CBatch n m α} {errors}, (system s).Reachable (.returned b (.rejected errors)) →
      ∀ r i, errors r ≠ .peerExecution i) ∧
    (∀ x : ℕ → Runner n α, runner.Trace x → runner.Fair x →
      ∀ i xs ws j l, x i = .busy xs ws j l → ∃ k ≥ i, ∃ y next, x k = .idle y next) ∧
    (∀ (xs : Fin n → Member α) (j : Job n α) (o : Fin n) t, ¬ runner.next (.unwound xs j o) t) ∧
    (∀ {a b : Runner n α} (r : Fin n) (d : ApiDir), runner.Reachable a → runner.Allowed a b →
      inFlightCarrier a r = .poisoned → inFlightCarrier b r ≠ .active d) ∧
    (∀ (j : Job n α) (x : Fin n → Member α) (ws : Fin n → Ws) (site : Site) (r : Fin n),
      j.run.inPlace = false →
      ∃ errors, j.invoke x (Function.update ws r ((ws r).poison site)) = .rejected errors) := by
  refine ⟨fun a reach busy => collection_enabled s reach busy,
    fun x trace fair => (system s).eventually_done (collection_terminates s) trace fair,
    fun t next => (by obtain ⟨_, step⟩ := next; cases step), ?_, fun reach => reachable_inv s reach,
    fun x trace fair i _ _ _ _ atCall => runner_active_returns trace fair i atCall,
    unwound_stuck, fun r d reach step poisoned => runner_poisoned_never_reopens reach step poisoned d,
    fun j x ws site r op => invoke_rejects_poisoned j x _ op (r := r) (by simp [Ws.poison_poisoned])⟩
  intro b0 b k h errors t reach step
  have inv := reachable_inv s reach
  cases step with
  | fail _ ran calm bad =>
    refine ⟨_, rfl, fun r i hi => ?_⟩
    have ne : i ≠ ⟨k, h⟩ := fun e => by subst e; simp at hi
    simp only [CBatch.update, ne, ite_false]
    exact inv.2.2.2.2.2 r i hi.le

end Collection

end PencilSpec.Algorithm.Fft.FftCollectionProtocol.Safety
