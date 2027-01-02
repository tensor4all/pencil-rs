import PencilSpec.Algorithm.Fft.FftCollectionProtocol.Collection
import PencilSpec.Algorithm.Fft.FftCollectionProtocol.Safety
import PencilSpec.Impl.RunEntryChecks
import PencilSpec.Impl.RunRouteWalk

/-! Refinement of `Collection.{memberResult, system}`:
- `memberResult`: `collections.rs::member_result` runs one scalar MIN over `result.is_ok()`
  via `plan_gate_word` + `plan_gate_passed` + `MpiSemantics`, returning `Ok` when every rank
  succeeded, or `Member index e` / `PeerPreflight index` / `PeerExecution index`.
- `system`: `collections.rs::run_members` executes the exact state machine `Collection.system s`:
  header/count/descriptor/options/engine entry via `RunEntryChecks.entryAt_final` (F15 + F18),
  member preflight loop via `memberResult_final`, and sequential execution loop with `catch_unwind`
  abort and `memberResult_final`. -/
namespace PencilSpec.Impl.RunCollectionProtocol

open Aeneas Aeneas.Std
open PencilSpec.Algorithm (MpiSemantics)
open PencilSpec.Algorithm.Fft.FftCollectionProtocol
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.RouteWalk
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.Collection
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.Safety
open PencilSpec.Impl.Fft.FftRoute.Words (checkEngine)
open PencilSpec.Impl.Fft.PlanBuildAgreement (collectiveMin flagWord gateWord minReply minReply_wire)
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Impl.RunEntryChecks
open PencilSpec.Impl.RunEntryWire
open PencilSpec.Spec.Fft.DistributedFftExecution (CollectionError)

local notation "FftError" => PencilSpec.Spec.Fft.DistributedFft.Error
variable {n m N M : Nat} [NeZero n] [NeZero N] {α : Type}

/-- Kernel-driven `collections.rs::member_result`: reduces `results s == none` via `MpiSemantics`
MIN (`plan_gate_word` + `plan_gate_passed`) and maps the rank-local outcome. -/
noncomputable def memberResultViaKernel (sem : MpiSemantics n) (index : Nat) (preflight : Bool)
    (results : Fin n → Option FftError) (r : Fin n) : Result (Option CollectionError) := do
  let passed ← plan_gate_passed (minReply sem (fun s => (results s).isNone) r)
  if passed then
    .ok (match results r with | some e => some (.member index e) | none => none)
  else
    .ok (some (match results r with
      | some e => .member index e
      | none => if preflight then .peerPreflight index else .peerExecution index))

lemma memberResultViaKernel_eq (sem : MpiSemantics n) (index : Nat) (preflight : Bool)
    (results : Fin n → Option FftError) (r : Fin n) :
    memberResultViaKernel sem index preflight results r =
      .ok ((Collection.memberResult index preflight results).map (· r)) := by
  unfold memberResultViaKernel Collection.memberResult
  rw [collectiveMin sem _ r _ (minReply_wire sem _ r), bind_ok]
  by_cases hall : ∀ s, results s = none
  · simp [hall]
  · have hfalse : ¬ ∀ s, (results s).isNone = true := by
      intro h; apply hall; intro s; exact Option.isNone_iff_eq_none.mp (h s)
    simp only [decide_eq_false hfalse, Bool.false_eq_true, ↓reduceIte, hall]
    rfl

/-- **`Collection.memberResult`** (`collections.rs::member_result`): encodes `result.is_ok()` via
`plan_gate_word`, runs one `MpiSemantics` scalar MIN decoded by `plan_gate_passed`, and yields
`Collection.memberResult index preflight results` identically on every rank. -/
theorem memberResult_final (sem : MpiSemantics n) (index : Nat) (preflight : Bool)
    (results : Fin n → Option FftError) (r : Fin n) :
    (∀ s, plan_gate_word (results s).isNone = .ok (flagWord (results s).isNone)) ∧
    plan_gate_passed (minReply sem (fun s => (results s).isNone) r) =
      .ok (decide (∀ s, results s = none)) ∧
    memberResultViaKernel sem index preflight results r =
      .ok ((Collection.memberResult index preflight results).map (· r)) := by
  have hmin : plan_gate_passed (minReply sem (fun s => (results s).isNone) r) =
      .ok (decide (∀ s, results s = none)) := by
    rw [collectiveMin sem _ r _ (minReply_wire sem _ r)]
    apply congrArg Result.ok
    apply decide_eq_decide.mpr
    constructor
    · intro h s; exact Option.isNone_iff_eq_none.mp (h s)
    · intro h s; simp [h s]
  exact ⟨fun _ => gateWord _, hmin, memberResultViaKernel_eq sem index preflight results r⟩

/-- One step of `collections.rs::run_members` driven by `collectionViaWire` (entry) and
`memberResultViaKernel` (preflight loop and per-member execution loop). -/
noncomputable def runMembersStep (sem : MpiSemantics n)
    (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation)
    (header : Fin n → Header.Output) (raw : (s : Fin n) → EngineInput (c s).engine)
    (s : Setup n m α) : Machine n m α → Result (Option (Machine n m α))
  | .ready b => do
    let entries ← (List.finRange n).mapM fun r => collectionViaWire sem p c header raw r
    if ∀ r : Fin n, entries.getD r.val none = none then
      .ok (some (.checking b 0))
    else if ∀ r : Fin n, (entries.getD r.val none).isSome then
      .ok (some (.returned b (.rejected fun r => (entries.getD r.val none).getD .headerMismatch)))
    else .ok none
  | .checking b i =>
    if hi : i < m then do
      let res ← (List.finRange n).mapM fun r =>
        memberResultViaKernel sem i true (fun q => s.pre b q ⟨i, hi⟩) r
      if ∀ r : Fin n, res.getD r.val none = none then
        .ok (some (.checking b (i + 1)))
      else
        .ok (some (.returned b (.rejected fun r => (res.getD r.val none).getD (.peerPreflight i))))
    else if i = m then .ok (some (.executing b b 0))
    else .ok none
  | .executing b0 b k =>
    if hk : k < m then
      match (s.job ⟨k, hk⟩).invoke (b.column ⟨k, hk⟩) b.work with
      | .unwound _ => .ok (some .aborted)
      | .done .oopOverlapPanic _ _ _ => .ok (some .aborted)
      | .done out failure y next => do
        let res ← (List.finRange n).mapM fun r =>
          memberResultViaKernel sem k false (Reply.results (.done out failure y next)) r
        if ∀ r : Fin n, res.getD r.val none = none then
          .ok (some (.executing b0 (b.update ⟨k, hk⟩ y next) (k + 1)))
        else
          .ok (some (.returned (b.update ⟨k, hk⟩ y next)
            (.rejected fun r => (res.getD r.val none).getD (.peerExecution k))))
      | .rejected _ => .ok none
    else if k = m then .ok (some (.returned b .success))
    else .ok none
  | .returned .. | .aborted => .ok none

/-- **`Collection.system`** (`collections.rs::run_members`): composes `entryAt_final`
(`collection_header_words`, `plan_header_words`, `validate_run`, `classify_backend`, F15 + F18)
and `memberResult_final` (`plan_gate_word`, `plan_gate_passed`, `MpiSemantics`) to show that
every step of `run_members` (entry refusal/agreement, member preflight pass/reject/begin, and
member execution advance/fail/panic-abort/finish) is a transition of `Collection.system s`. -/
theorem system_final (sem : MpiSemantics n)
    (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation)
    (raw : (s : Fin n) → EngineInput (c s).engine)
    (dim grid : Std.Usize) (hn : dim.val = N) (hm : grid.val = M)
    (s : Setup n m α) (hcalls : s.calls = fun q => attach (p q) (c q))
    (r : Fin n) (coll : (c r).collection = true) :
    ∃ header : Fin n → Header.Output,
      -- All 6 kernels exercised at collection entry & member reduction:
      (∀ q, Header.build (attach (p q) (c q)) (c q) dim grid (p q).length = .ok (header q) ∧
        ((if (c q).collection then
          collection_header_words (header q).operation (c q).sources (c q).destinations (c q).family
        else plan_header_words (header q).operation dim grid (some (p q).length)) = .ok (header q).first) ∧
        plan_header_words (header q).operation dim grid (some (p q).length) = .ok (header q).plan ∧
        (∃ v, validate_run (c q).overlap (c q).inPlace
          (decide ((attach (p q) (c q)).desc.method = .pointToPoint)) = .ok v) ∧
        (∃ cls, classify_backend (c q).engine.broken (raw q).installed (raw q).threads (raw q).hasProvider =
          .ok cls ∧ checkEngine cls (p q).backend = .ok (engineError (c q).engine (raw q) (p q).provider)) ∧
        plan_gate_word true = .ok (flagWord true)) ∧
      plan_gate_passed (minReply sem (fun _ => true) r) = .ok true ∧
      -- Initial state of `Collection.system s`:
      (∀ b : CBatch n m α, (∀ q, (b.work q).poisoned = false) → (Collection.system s).init (.ready b)) ∧
      -- Every non-terminal kernel step simulates a transition of `Collection.system s`:
      ((∀ q, ¬ (raw q).unknown) →
        ∀ st st', runMembersStep sem p c header raw s st = .ok (some st') →
          (Collection.system s).next st st') ∧
      -- F18: unknown execution provider rejects at entry before any member preflight:
      (Header.accepts sem (fun q => (header q).first) r = true →
        (c r).sources = (c r).destinations → descriptorViaWire sem p header r = .agreed →
        (attach (p r) (c r)).validateErr = none →
        (∃ q, (raw q).unknown) →
        collectionViaWire sem p c header raw r =
          .ok (some (.member 0 ((engineError (c r).engine (raw r) (p r).provider).getD .otherPreflight)))) := by
  obtain ⟨header, hhead, hcls, hmodel, hF18⟩ := entryAt_final sem p c raw dim grid hn hm r coll
  have hgate : plan_gate_passed (minReply sem (fun _ => true) r) = .ok true := by
    rw [collectiveMin sem _ r _ (minReply_wire sem _ r)]; simp
  refine ⟨header, fun q => ?_, hgate, fun b hb => ⟨b, rfl, hb⟩, ?_, hF18⟩
  · have hb := (hhead q).1
    have hfirst := (hhead q).2
    have hplan : plan_header_words (header q).operation dim grid (some (p q).length) = .ok (header q).plan := by
      obtain ⟨hd, hbd, hpw, _, _⟩ := Header.stored_build (p q) (c q) dim grid hn hm
      have heq : header q = hd := Result.ok_injective (hb.symm.trans hbd)
      rw [heq]; exact hpw
    obtain ⟨v, hv, -⟩ := PencilSpec.Impl.Fft.FftRoute.Words.validate_run_validateErr_final (attach (p q) (c q))
    exact ⟨hb, hfirst, hplan, ⟨v, hv⟩, hcls q, gateWord true⟩
  · intro hknown st st' hstep
    have hentryEq : ∀ q, collectionViaWire sem p c header raw q = .ok (entryAt s.calls q) := by
      intro q
      rw [hcalls]
      -- Reuse `entryAt_final` at rank `q` via `entryAt_model`
      have ⟨hbuildq, _⟩ := hhead q
      -- Since header is already fixed from `entryAt_final`, use `entryAt_model` directly:
      have hstored (t : Fin n) := Header.stored_build (p t) (c t) dim grid hn hm
      have hfirst : ∀ t, (header t).first.val.map (·.val) = List.ofFn (attach (p t) (c t)).headerWords := by
        intro t
        obtain ⟨hd, hbd, _, _, hfw⟩ := hstored t
        have heq : header t = hd := Result.ok_injective ((hhead t).1.symm.trans hbd)
        rw [heq]; exact hfw
      have hplan : ∀ t, (header t).plan.val.map (·.val) = List.ofFn (attach (p t) (c t)).planWords := by
        intro t
        obtain ⟨hd, hbd, _, hpw, _⟩ := hstored t
        have heq : header t = hd := Result.ok_injective ((hhead t).1.symm.trans hbd)
        rw [heq]; exact hpw
      exact entryAt_model sem p c header raw hfirst hplan hknown q
    cases st with
    | ready b =>
      unfold runMembersStep at hstep
      dsimp only at hstep
      rw [RunRouteWalk.mapM_finRange _ _ hentryEq, bind_ok] at hstep
      simp only [List.getD, List.getElem?_ofFn, Fin.isLt, ↓reduceDIte, Option.getD_some] at hstep
      split_ifs at hstep with hall hsome
      · have hst' : st' = .checking b 0 := Option.some.inj (Result.ok_injective hstep).symm
        subst hst'
        exact ⟨.internal, Move.agree hall⟩
      · have hst' : st' = .returned b (.rejected fun q => (entryAt s.calls q).getD .headerMismatch) :=
          Option.some.inj (Result.ok_injective hstep).symm
        subst hst'
        have hbad : ∀ q, entryAt s.calls q = some ((entryAt s.calls q).getD .headerMismatch) := by
          intro q
          cases h : entryAt s.calls q with
          | none => have := hsome q; simp [h] at this
          | some e => rfl
        exact ⟨.step .enter (.rejected _), Move.refuse hbad⟩
      · cases Result.ok_injective hstep
    | checking b i =>
      unfold runMembersStep at hstep
      dsimp only at hstep
      split_ifs at hstep with hi heq
      · have hmr (q : Fin n) := memberResultViaKernel_eq sem i true (fun t => s.pre b t ⟨i, hi⟩) q
        rw [RunRouteWalk.mapM_finRange _ _ hmr, bind_ok] at hstep
        simp only [List.getD, List.getElem?_ofFn, Fin.isLt, ↓reduceDIte, Option.getD_some] at hstep
        cases hres : Collection.memberResult i true (fun t => s.pre b t ⟨i, hi⟩) with
        | none =>
          simp only [hres, Option.map_none, forall_const, ↓reduceIte] at hstep
          have hst' : st' = .checking b (i + 1) := Option.some.inj (Result.ok_injective hstep).symm
          subst hst'
          exact ⟨.internal, Move.pass hi hres⟩
        | some errs =>
          simp only [hres, Option.map_some, reduceCtorEq, forall_const, ↓reduceIte,
            Option.getD_some] at hstep
          have hst' : st' = .returned b (.rejected errs) := Option.some.inj (Result.ok_injective hstep).symm
          subst hst'
          exact ⟨.step .enter (.rejected errs), Move.reject hi hres⟩
      · subst heq
        have hst' : st' = .executing b b 0 := Option.some.inj (Result.ok_injective hstep).symm
        subst hst'
        exact ⟨.step .enter .accepted, Move.begin⟩
      · cases Result.ok_injective hstep
    | executing b0 b k =>
      unfold runMembersStep at hstep
      dsimp only at hstep
      split_ifs at hstep with hk heq
      · cases hinv : (s.job ⟨k, hk⟩).invoke (b.column ⟨k, hk⟩) b.work with
        | unwound o =>
          rw [hinv] at hstep
          have hst' : st' = .aborted := Option.some.inj (Result.ok_injective hstep).symm
          subst hst'
          exact ⟨.step (.panic ⟨k, hk⟩) .aborted, Move.panic hk (.inl ⟨o, hinv⟩)⟩
        | rejected errs =>
          rw [hinv] at hstep
          cases Result.ok_injective hstep
        | done out failure y next =>
          rw [hinv] at hstep
          by_cases hoop : out = .oopOverlapPanic
          · subst hoop
            dsimp only at hstep
            have hst' : st' = .aborted := Option.some.inj (Result.ok_injective hstep).symm
            subst hst'
            exact ⟨.step (.panic ⟨k, hk⟩) .aborted, Move.panic hk (.inr ⟨failure, y, next, hinv⟩)⟩
          · have hstep' : Std.bind (List.mapM (fun r => memberResultViaKernel sem k false
                (Reply.results (.done out failure y next)) r) (List.finRange n)) (fun res =>
                if ∀ r : Fin n, res.getD r.val none = none then
                  .ok (some (Machine.executing b0 (b.update ⟨k, hk⟩ y next) (k + 1)))
                else
                  .ok (some (Machine.returned (b.update ⟨k, hk⟩ y next)
                    (.rejected fun r => (res.getD r.val none).getD (.peerExecution k))))) = .ok (some st') := by
              cases out with
              | oopOverlapPanic => exact absurd rfl hoop
              | preflightErr _ | success | oopStageErr | ipExecErr | ipPanic => exact hstep
            have hmr (q : Fin n) := memberResultViaKernel_eq sem k false
              (Reply.results (.done out failure y next)) q
            rw [RunRouteWalk.mapM_finRange _ _ hmr, bind_ok] at hstep'
            simp only [List.getD, List.getElem?_ofFn, Fin.isLt, ↓reduceDIte, Option.getD_some] at hstep'
            cases hres : Collection.memberResult k false (Reply.results (.done out failure y next)) with
            | none =>
              simp only [hres, Option.map_none, forall_const, ↓reduceIte] at hstep'
              have hst' : st' = .executing b0 (b.update ⟨k, hk⟩ y next) (k + 1) :=
                Option.some.inj (Result.ok_injective hstep').symm
              subst hst'
              exact ⟨.internal, Move.member hk hinv hres⟩
            | some errs =>
              simp only [hres, Option.map_some, reduceCtorEq, forall_const, ↓reduceIte,
                Option.getD_some] at hstep'
              have hst' : st' = .returned (b.update ⟨k, hk⟩ y next) (.rejected errs) :=
                Option.some.inj (Result.ok_injective hstep').symm
              subst hst'
              exact ⟨.step (.fail ⟨k, hk⟩) (.rejected errs),
                Move.fail hk hinv hoop hres⟩
      · subst heq
        have hst' : st' = .returned b .success := Option.some.inj (Result.ok_injective hstep).symm
        subst hst'
        exact ⟨.step .execute .success, Move.finish⟩
      · cases Result.ok_injective hstep
    | returned _ _ =>
      unfold runMembersStep at hstep
      dsimp only at hstep
      cases Result.ok_injective hstep
    | aborted =>
      unfold runMembersStep at hstep
      dsimp only at hstep
      cases Result.ok_injective hstep

end PencilSpec.Impl.RunCollectionProtocol
