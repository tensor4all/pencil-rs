import PencilSpec.Algorithm.FftCollectionProtocol.Model

/-! The concrete protocol refines `Spec.DistributedFft`: every single call meets
`RunContract`, an in-flight carrier stutters on its snapshot, and the collection
machine refines `collectionSystem` with the exact per-rank error labels. -/
namespace PencilSpec.Algorithm.FftCollectionProtocol.Safety

open PencilSpec.Spec.DistributedFft PencilSpec.Spec.Protocol
open PencilSpec.Algorithm.FftCollectionProtocol.Model

variable {n m : ℕ} {α : Type}

/-- `run.validate` reads `in_place`, `overlap` and the transport method, all fixed
by the agreed headers and descriptor, so it accepts or rejects on every rank. -/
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
  unfold Job.invoke at h
  split_ifs at h
  split at h
  · cases h
  · generalize j.halt = halt at h
    cases halt <;> simp only [Job.publish, Reply.done.injEq] at h
    · obtain ⟨rfl, -, -, rfl⟩ := h; simp
    · obtain ⟨rfl, -, -, rfl⟩ := h; simp
    · obtain ⟨rfl, -, -, rfl⟩ := h; simp
    · obtain ⟨rfl, -, -, rfl⟩ := h; simp
    · exact .inr h.1.symm

theorem contract_carrier {run : Run} {kind : Execution} {expected : α} {out : RunOutcome}
    {x y : Member α} {ws next : Workspace} (h : RunContract run kind expected out x y ws next) :
    carrierSystem.Allowed x.carrier y.carrier := by
  obtain ⟨-, h⟩ := h
  have active (err : resourceError run (kind == .sameType) x ws = none) (ip : run.inPlace = true) :
      x.carrier = .active run.dir := ((resource_none err).2.1 ip).2
  cases out with
  | preflightErr => exact .inr (congrArg Member.carrier (Prod.mk.inj h.2).1).symm
  | success =>
    obtain ⟨err, -, -, -, -, -, rfl, -⟩ := h
    cases ip : run.inPlace
    · exact .inr (by simp [Completed, ip])
    · exact .inl ⟨run.dir, active err ip, .inl (by simp [Completed, ip])⟩
  | invalidSpectrum => obtain ⟨-, -, -, -, -, -, rfl, -⟩ := h; exact .inr rfl
  | oopStageErr => exact .inr h.2.2.2.2.2.2.1.symm
  | oopOverlapPanic => exact .inr h.2.2.2.2.2.2.2.1.symm
  | ipExecErr => exact .inl ⟨run.dir, active h.1 h.2.2.2.2.2.1, .inr h.2.2.2.2.2.2.1⟩
  | ipPanic => exact .inl ⟨run.dir, active h.1 h.2.2.2.2.2.1, .inr h.2.2.2.2.2.2⟩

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

/-- The caller-visible carrier refines the abstract carrier: it stutters while a
call is in flight, though Rust's carrier is `Poisoned`, and publishes once. -/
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

/-- In every reachable in-place call in flight, Rust's carrier is `Poisoned` while
the caller-visible snapshot stutters on `.active dir`: the agreed preflight let
the call start only from that state. The `Poisoned` half holds by the definition
of `physicalCarrier`; the `.active` half rests on the preflight. -/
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

/-- Weak fairness of the active call alone returns it, whatever the caller does
next. The standalone in-place panic is `unwound`, which has no successor. This
holds by construction: a busy call is a countdown over its route gates with a
reply fixed at `start`, so it shows only that no gate blocks in the model, not
that MPI delivers. -/
theorem runner_active_returns {x : ℕ → Runner n α} (trace : runner.Trace x) (fair : runner.Fair x)
    (i : ℕ) {xs : Fin n → Member α} {ws : Fin n → Ws} {j : Job n α} {l : ℕ}
    (atCall : x i = .busy xs ws j l) : ∃ k ≥ i, ∃ y next, x k = .idle y next := by
  induction l generalizing i with
  | zero =>
    by_contra no
    have fixed : ∀ k ≥ i, x k = .busy xs ws j 0 := by
      intro k hk
      induction k, hk using Nat.le_induction with
      | base => exact atCall
      | succ k hk ih =>
        rcases trace.2 k with step | same
        · rw [ih] at step
          generalize eq : x (k + 1) = t at step
          cases step
          exact (no ⟨k + 1, by omega, _, _, eq⟩).elim
        · exact same.symm.trans ih
    obtain ⟨k, hk, disabled | moved⟩ := fair i
    · rw [fixed k hk] at disabled
      exact disabled (busy_enabled (fixed k hk ▸ runner_busy (runner.reachable_at trace k)))
    · exact moved.2 ((fixed k hk).trans (fixed (k + 1) (by omega)).symm)
  | succ l ih =>
    by_cases advance : ∃ k ≥ i, x k = .busy xs ws j l
    · obtain ⟨k, hk, eq⟩ := advance
      obtain ⟨k', hk', done⟩ := ih k eq
      exact ⟨k', by omega, done⟩
    have fixed : ∀ k ≥ i, x k = .busy xs ws j (l + 1) := by
      intro k hk
      induction k, hk using Nat.le_induction with
      | base => exact atCall
      | succ k hk prior =>
        rcases trace.2 k with step | same
        · rw [prior] at step
          generalize eq : x (k + 1) = t at step
          cases step
          exact (advance ⟨k + 1, by omega, eq⟩).elim
        · exact same.symm.trans prior
    obtain ⟨k, hk, disabled | moved⟩ := fair i
    · rw [fixed k hk] at disabled
      exact (disabled ⟨_, .advance, fun eq => by
        have := congrArg (fun | Runner.busy _ _ _ k => k | _ => 0) eq
        simp at this⟩).elim
    · exact (moved.2 ((fixed k hk).trans (fixed (k + 1) (by omega)).symm)).elim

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
    entryAt s.calls r = entryError s.spec.headers s.spec.descriptor s.spec.run :=
  entryAt_eq_entryError s.collection s.bounded s.wellFormed s.plan r

theorem pre_spec {b : CBatch n m α} (usable : ∀ r, (b.work r).poisoned = false) (r : Fin n)
    (i : Fin m) : s.pre b r i = preflight s.spec b.abs r i :=
  pre_usable (s.job i) (b.column i) (usable r)

/-- Members before `k` are committed, later ones are untouched, and the shared
workspace is unchanged, so member `k` meets its own agreed preflight again. -/
def Inv : Machine n m α → Prop
  | .ready b => ∀ r, (b.work r).poisoned = false
  | .checking b i => entryError s.spec.headers s.spec.descriptor s.spec.run = none ∧
      (∀ r, (b.work r).poisoned = false) ∧ i ≤ m ∧ ∀ j : Fin m, j.val < i → ∀ r, s.pre b r j = none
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
  funext r; exact inv.2.2.2.2.2 r ⟨k, h⟩ le_rfl

theorem executing_passed {b0 b : CBatch n m α} {k : ℕ} (h : k < m)
    (inv : Inv s (.executing b0 b k)) : ∀ r, s.pre b r ⟨k, h⟩ = none := by
  intro r
  have usable : ∀ r, (b.work r).poisoned = false := by rw [inv.2.2.2.1]; exact inv.2.1
  rw [pre_spec s usable]
  have := inv.1.2.2 r ⟨k, h⟩
  simp only [preflight, CBatch.abs] at this ⊢
  rw [inv.2.2.2.1, show b.member r ⟨k, h⟩ = b0.member r ⟨k, h⟩ from inv.2.2.2.2.2 r _ le_rfl]
  exact this

theorem executing_obliged {b0 b : CBatch n m α} {k : ℕ} (inv : Inv s (.executing b0 b k))
    (h : k < m) : Obliged (s.job ⟨k, h⟩) b.work := fun _ r => by rw [inv.2.2.2.1]; exact inv.2.1 r

theorem checking_prepared {b : CBatch n m α} (inv : Inv s (.checking b m)) :
    Prepared s.spec b.abs := by
  obtain ⟨e, usable, -, prior⟩ := inv
  refine ⟨e, fun r => Ws.abs_usable (usable r), fun r i => ?_⟩
  rw [← pre_spec s usable]
  exact prior i i.isLt r

theorem prepared_err {b : CBatch n m α} (prep : Prepared s.spec b.abs) (r : Fin n) (i : Fin m) :
    resourceError s.run (s.kind i == .sameType) (b.member r i) (b.work r).abs = none := by
  have h := prep.2.2 r i
  unfold preflight at h
  have structural := (resource_none h).1
  simp only [Setup.spec, CBatch.abs] at h structural
  rwa [structural] at h

theorem reachable_inv {a : Machine n m α} (h : (system s).Reachable a) : Inv s a := by
  refine (system s).invariant (I := Inv s) ?_ ?_ h
  · rintro _ ⟨b, rfl, usable⟩; exact usable
  rintro a b inv ⟨l, step⟩
  cases step with
  | @refuse b errors bad => intro r i; exact entryAt_not_peer s r _ (bad r) i
  | agree ok =>
    exact ⟨(entry_spec s 0) ▸ ok 0, inv, Nat.zero_le _, fun j hj => absurd hj (Nat.not_lt_zero _)⟩
  | @pass b i h ok =>
    obtain ⟨e, usable, -, prior⟩ := inv
    refine ⟨e, usable, h, fun j hj r => ?_⟩
    rcases Nat.lt_succ_iff_lt_or_eq.mp hj with lt | eq
    · exact prior j lt r
    · rw [show j = ⟨i, h⟩ from Fin.ext eq]; exact memberResult_none.mp ok r
  | @reject b i errors h bad =>
    obtain ⟨-, eq⟩ := memberResult_some bad
    intro r k
    rw [eq]
    simp only
    split <;> simp
  | begin =>
    exact ⟨checking_prepared s inv, inv.2.1, Nat.zero_le _, rfl,
      fun r j hj => absurd hj (Nat.not_lt_zero _), fun r j _ => rfl⟩
  | @member b0 b k out failure y next h ran ok =>
    obtain ⟨prep, usable, -, work, before, after⟩ := inv
    have success := results_none (memberResult_none.mp ok)
    subst success
    have nextEq : next = b.work := by
      rcases done_shape ran with ⟨e, -⟩ | bad
      · exact e
      · cases bad
    have c := passed_contract (fun e eq => by rw [ran] at eq; cases eq)
      (executing_obliged s ⟨prep, usable, h.le, work, before, after⟩ h)
    rw [ran] at c
    refine ⟨prep, usable, h, by simp [CBatch.update, nextEq, work], fun r j hj => ?_,
      fun r j hj => ?_⟩
    · by_cases eq : j = ⟨k, h⟩
      · subst eq
        obtain ⟨-, -, -, -, -, -, kindOk, yEq, -⟩ := c.2.1 r
        simp only [CBatch.update, ite_true]
        refine ⟨?_, kindOk⟩
        rw [yEq]
        simp only [Setup.job, CBatch.column]
        rw [after r ⟨k, h⟩ le_rfl]
      · have lt : j.val < k := by
          have := Fin.val_ne_of_ne eq
          simp only at this
          omega
        simp only [CBatch.update, eq, ite_false]
        exact before r j lt
    · have ne : j ≠ ⟨k, h⟩ := fun e => by subst e; simp at hj
      simp only [CBatch.update, ne, ite_false]
      exact after r j (by omega)
  | @fail _ _ _ out _ _ _ _ h ran calm bad =>
    obtain ⟨-, eq⟩ := memberResult_some bad
    have ne : out ≠ .success := by
      rintro rfl
      simp [memberResult, Reply.results] at bad
    intro r i
    rw [eq, results_some ne]
    simp
  | unready h ran label =>
    obtain ⟨-, eq⟩ := memberResult_some label
    intro r i
    rw [eq]
    simp
  | panic | finish => trivial

omit [NeZero n] in
theorem invoke_not_rejected {j : Job n α} {x : Fin n → Member α} {ws : Fin n → Ws}
    (ready : ∀ r, j.descriptorReady r = true) (ok : ∀ r, j.pre x ws r = none)
    (errors : Fin n → Error) : j.invoke x ws ≠ .rejected errors := by
  have gate : ¬ (j.static = false ∧ ¬ ∀ r, j.descriptorReady r = true) := fun h => h.2 ready
  unfold Job.invoke
  simp only [gate, ok, implies_true, ↓reduceIte]
  split
  · simp
  · generalize j.halt = halt
    cases halt <;> simp [Job.publish]

/-- In a reachable execution step every member has passed its preflight, so the
checked call rejects exactly when some rank's descriptor re-agreement fails, and
then with `otherPreflight` on every rank. -/
theorem executing_invoke_rejected_iff {b0 b : CBatch n m α} {k : ℕ} (h : k < m)
    (reach : (system s).Reachable (.executing b0 b k)) (errors : Fin n → Error) :
    (s.job ⟨k, h⟩).invoke (b.column ⟨k, h⟩) b.work = .rejected errors ↔
      (¬ ∀ r, s.reagreed ⟨k, h⟩ r = true) ∧ errors = fun _ => .otherPreflight := by
  have pass := executing_passed s h (reachable_inv s reach)
  have static : (s.job ⟨k, h⟩).static = false :=
    resource_static (pre_passed (s.job ⟨k, h⟩) (pass 0)).1
  constructor
  · intro ran
    by_cases ready : ∀ r, s.reagreed ⟨k, h⟩ r = true
    · exact absurd ran (invoke_not_rejected ready pass errors)
    · rw [invoke_descriptor_unready _ _ _ static ready] at ran
      exact ⟨ready, (Reply.rejected.inj ran).symm⟩
  · rintro ⟨bad, rfl⟩
    exact invoke_descriptor_unready _ _ _ static bad

/-- From a reachable execution state, the step returns the unchanged batch with
`.member k .otherPreflight` on every rank exactly when some rank's re-agreement
fails: readiness is neither skipped nor reported spuriously. -/
theorem executing_readiness_pinned {b0 b : CBatch n m α} {k : ℕ} (h : k < m)
    (reach : (system s).Reachable (.executing b0 b k)) {l : Label n m} {t : Machine n m α}
    (step : Move s l (.executing b0 b k) t) :
    (¬ ∀ r, s.reagreed ⟨k, h⟩ r = true) ↔
      t = .returned b (.rejected fun _ => .member k .otherPreflight) := by
  have iff := executing_invoke_rejected_iff s h reach
  have ready (ne : (s.job ⟨k, h⟩).invoke (b.column ⟨k, h⟩) b.work ≠ .rejected fun _ => .otherPreflight) :
      ∀ r, s.reagreed ⟨k, h⟩ r = true := by
    by_contra bad
    exact ne ((iff _).2 ⟨bad, rfl⟩)
  cases step with
  | member _ ran _ =>
    simp only [reduceCtorEq, iff_false, not_not]
    exact ready (by rw [ran]; simp)
  | @fail _ _ _ out _ _ _ errors _ ran _ bad =>
    simp only [Machine.returned.injEq, CollectionOutcome.rejected.injEq]
    refine iff_of_false (not_not.2 (ready (by rw [ran]; simp))) ?_
    rintro ⟨-, rfl⟩
    have ne : out ≠ .success := by
      rintro rfl
      simp [memberResult, Reply.results] at bad
    obtain ⟨-, eq⟩ := memberResult_some bad
    rw [results_some ne] at eq
    have e0 := congrFun eq 0
    simp only [CollectionError.member.injEq, true_and] at e0
    rcases done_shape ran with ⟨-, o | o | o⟩ | o <;> subst o
    · exact ne rfl
    · cases e0
    · unfold Job.failedOutcome at e0; split at e0 <;> cases e0
    · cases e0
  | @unready _ _ _ e errors _ ran label =>
    obtain ⟨bad, rfl⟩ := (iff e).1 ran
    obtain ⟨-, eq⟩ := memberResult_some label
    exact iff_of_true bad (by rw [eq])
  | panic _ ran =>
    simp only [reduceCtorEq, iff_false, not_not]
    rcases ran with ⟨o, ran⟩ | ⟨_, _, _, ran⟩ <;>
      exact ready (by rw [ran]; simp)
  | finish => exact absurd h (lt_irrefl _)

/-- An internal step stutters; a labelled step is that specification step. -/
def Simulates : Label n m → CollectionState n m α → CollectionState n m α → Prop
  | .internal, x, y => x = y
  | .step op out, x, y => CollectionStep s.spec op out x y

/-- Each concrete step is one labelled specification step, or a stutter. Every
rank's label is its own error, with peers reporting `PeerPreflight`. -/
theorem fftCollection_perRank_labelled_refines {l : Label n m} {a b : Machine n m α}
    (reach : (system s).Reachable a) (step : Move s l a b) :
    Simulates s l (view a) (view b) := by
  have inv := reachable_inv s reach
  cases step with
  | @refuse b errors bad =>
    have same : errors = fun _ => errors 0 := funext fun r => Option.some.inj
      ((bad r).symm.trans ((entry_spec s r).trans ((entry_spec s 0).symm.trans (bad 0))))
    rw [same]
    exact .entryFailure ((entry_spec s 0).symm.trans (bad 0))
  | agree | pass | member => rfl
  | @reject b i errors h bad =>
    obtain ⟨e, usable, -, prior⟩ := inv
    obtain ⟨some, eq⟩ := memberResult_some bad
    have label : errors = memberError s.spec b.abs ⟨i, h⟩ := by
      rw [eq]
      funext r
      simp only [memberError, ← pre_spec s usable, ite_true]
      rfl
    rw [label]
    refine .memberFailure e ⟨fun j hj r => ?_, ?_⟩
    · rw [← pre_spec s usable]; exact prior j hj r
    · obtain ⟨r, hr⟩ := some
      exact ⟨r, by rwa [← pre_spec s usable]⟩
  | begin => exact .begin (checking_prepared s inv)
  | @fail b0 b k out failure y next errors h ran calm bad =>
    obtain ⟨prep, usable, -, work, before, after⟩ := inv
    have ne : out ≠ .success := by
      rintro rfl
      simp [memberResult, Reply.results] at bad
    obtain ⟨-, eq⟩ := memberResult_some bad
    rw [results_some ne] at eq
    simp only at eq
    have c := passed_contract (fun e eq => by rw [ran] at eq; cases eq)
      (executing_obliged s ⟨prep, usable, h.le, work, before, after⟩ h)
    rw [ran] at c
    have column : b.column ⟨k, h⟩ = b0.column ⟨k, h⟩ := column_eq s h
      ⟨prep, usable, h.le, work, before, after⟩
    refine CollectionStep.fail (k := ⟨k, h⟩) (errors := errors) prep
      ⟨⟨0, outcomeError out, by rw [eq]⟩, fun r => ⟨fun i hi => ?_, fun i hi => ?_⟩, .inr fun r => ?_⟩
    · have ne : i ≠ ⟨k, h⟩ := fun e => by subst e; exact lt_irrefl _ hi
      simp only [CBatch.abs, CBatch.update, ne, ite_false]
      exact before r i hi
    · have ne : i ≠ ⟨k, h⟩ := fun e => by subst e; exact lt_irrefl _ hi
      simp only [CBatch.abs, CBatch.update, ne, ite_false]
      exact after r i hi.le
    · have rc := c.2.1 r
      rw [column, work] at rc
      simp only [CBatch.abs, CBatch.update, ite_true]
      rw [eq]
      rcases done_shape ran with ⟨-, o | o | o⟩ | o
      · exact absurd o ne
      · subst o
        have kind := rc.2.2.2.2.2.2.1
        have op : s.run.inPlace = false := by
          cases ip : s.run.inPlace
          · rfl
          · have := ((resource_none rc.2.1).2.1 ip).1
            simp only [Setup.job] at kind this
            simp [kind] at this
        exact .inr ⟨op, .inl ⟨rfl, rc⟩⟩
      · subst o
        unfold Job.failedOutcome at rc ⊢
        cases ip : s.run.inPlace <;> simp only [Setup.job, ip] at rc ⊢
        · exact .inr ⟨ip, .inr (.inl ⟨rfl, rc⟩)⟩
        · exact .inl ⟨ip, ⟨_, rfl⟩, rc⟩
      · exact absurd o calm
  | @unready b0 b k e errors h ran label =>
    obtain ⟨-, rfl⟩ := (executing_invoke_rejected_iff s h reach e).1 ran
    obtain ⟨prep, usable, -, work, before, after⟩ := inv
    obtain ⟨-, eq⟩ := memberResult_some label
    refine CollectionStep.fail (k := ⟨k, h⟩) prep ⟨⟨0, .otherPreflight, by rw [eq]⟩,
      fun r => ⟨fun i hi => before r i hi, fun i hi => after r i hi.le⟩, .inl fun r => ?_⟩
    have same : b.member r ⟨k, h⟩ = b0.member r ⟨k, h⟩ := after r _ le_rfl
    simp only [CBatch.abs, same, work]
    rw [eq]
    exact ⟨_, rfl, Ws.abs_usable (usable r),
      .inr (resource_unready (resource_static (prepared_err s prep r ⟨k, h⟩))), rfl⟩
  | panic h ran =>
    exact CollectionStep.panic (k := ⟨_, h⟩) inv.1 fun r i hi => (inv.2.2.2.2.1 r i hi).2
  | finish =>
    obtain ⟨prep, usable, -, work, before, -⟩ := inv
    refine .success prep fun r i => ?_
    obtain ⟨eq, kind⟩ := before r i i.isLt
    simp only [CBatch.abs, work, eq]
    exact ⟨Ws.abs_usable (usable r), prepared_err s prep r i, rfl, rfl, rfl, rfl, kind, rfl,
      Ws.abs_usable (usable r)⟩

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

theorem collection_enabled {a : Machine n m α} (reach : (system s).Reachable a) (busy : ¬ done a) :
    (system s).Enabled a := by
  have inv := reachable_inv s reach
  cases a with
  | ready b =>
    cases he : entryError s.spec.headers s.spec.descriptor s.spec.run with
    | none =>
      exact ⟨_, ⟨_, .agree fun r => (entry_spec s r).trans he⟩, fun eq => by cases eq⟩
    | some e =>
      exact ⟨_, ⟨_, .refuse (errors := fun _ => e) fun r => (entry_spec s r).trans he⟩,
        fun eq => by cases eq⟩
  | checking b i =>
    by_cases h : i < m
    · cases hr : memberResult i true (fun r => s.pre b r ⟨i, h⟩) with
      | none => exact ⟨_, ⟨_, .pass h hr⟩, fun eq => by injection eq with _ hi; omega⟩
      | some errors => exact ⟨_, ⟨_, .reject h hr⟩, fun eq => by cases eq⟩
    · obtain rfl : i = m := by have := inv.2.2.1; omega
      exact ⟨_, ⟨_, .begin⟩, fun eq => by cases eq⟩
  | executing b0 b k =>
    by_cases h : k < m
    · cases hr : (s.job ⟨k, h⟩).invoke (b.column ⟨k, h⟩) b.work with
      | rejected e =>
        cases mr : memberResult k false (fun r => some (e r)) with
        | none => exact absurd (memberResult_none.mp mr 0) (by simp)
        | some errors => exact ⟨_, ⟨_, .unready h hr mr⟩, fun eq => by cases eq⟩
      | unwound o => exact ⟨_, ⟨_, .panic h (.inl ⟨o, hr⟩)⟩, fun eq => by cases eq⟩
      | done out failure y next =>
        by_cases ov : out = .oopOverlapPanic
        · subst ov
          exact ⟨_, ⟨_, .panic h (.inr ⟨_, _, _, hr⟩)⟩, fun eq => by cases eq⟩
        · cases mr : memberResult k false (Reply.results (.done out failure y next)) with
          | none => exact ⟨_, ⟨_, .member h hr mr⟩, fun eq => by injection eq with _ _ hk; omega⟩
          | some errors => exact ⟨_, ⟨_, .fail h hr ov mr⟩, fun eq => by cases eq⟩
    · obtain rfl : k = m := by have := inv.2.2.1; omega
      exact ⟨_, ⟨_, .finish⟩, fun eq => by cases eq⟩
  | returned | aborted => exact absurd trivial busy

theorem collection_terminates : (system s).Terminates done measure Nat.lt := by
  refine ⟨Nat.lt_wfRel.wf, fun a reach busy => collection_enabled s reach busy, ?_, ?_⟩
  · rintro a b - ⟨⟨l, step⟩, -⟩
    cases step <;> simp only [measure, Nat.lt_eq] <;> omega
  · rintro a b - isDone ⟨l, step⟩
    cases step <;> simp [done] at isDone

/-- Deadlock freedom and weak-fair completion or abort of a collection, with its
fail-stop and suffix guarantees; weak-fair return of an active standalone call
(the standalone in-place panic is `unwound` and excluded); and the poison rules.
The absence of `PeerExecution` holds by construction, since a concrete member
reply carries one outcome for every rank. -/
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
  | unready => exact ⟨_, rfl, fun r i hi => inv.2.2.2.2.2 r i hi.le⟩

end Collection

end PencilSpec.Algorithm.FftCollectionProtocol.Safety
