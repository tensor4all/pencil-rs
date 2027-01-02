import PencilSpec.Impl.RunEntryFused
import PencilSpec.Algorithm.Fft.FftCollectionProtocol.RouteWalk

/-! The engine, options, and collection-entry checks that consume a built plan. -/
namespace PencilSpec.Impl.RunEntryChecks

open Aeneas Aeneas.Std
open PencilSpec.Algorithm (MpiSemantics)
open PencilSpec.Algorithm.Fft.PlanBuild (agreeFault agreeFault_ok agreeFault_error)
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry
open PencilSpec.Impl.Fft.PlanBuildAgreement
open PencilSpec.Impl.Fft.FftRoute.Words
open PencilSpec.Impl.RunEntryWire
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Spec.Fft.DistributedFft (Engine Provider executionEngineError)
open PencilSpec.Spec.Fft.DistributedFftExecution (CollectionError Descriptor)

local notation "FftError" => PencilSpec.Spec.Fft.DistributedFft.Error
variable {n N M : Nat} [NeZero n] [NeZero N]

/-- Raw inputs to the extracted engine classifier, retaining the F18 case
in which a healthy serial engine has a provider that is not FFTW. -/
structure EngineInput (e : Engine) where
  installed : Option BackendSpec
  threads : Std.Usize
  hasProvider : Bool
  installed_eq : match e.provider with
    | .cpu => installed = none
    | .fftw .. => ∃ s, installed = some s ∧ SpecOf s e.provider
  threads_eq : threads.val = e.cpuThreads
  positive : 0 < e.cpuThreads

def EngineInput.unknown {e : Engine} (i : EngineInput e) : Prop :=
  e.broken = false ∧ i.installed = none ∧ i.hasProvider = true

instance {e : Engine} (i : EngineInput e) : Decidable i.unknown := by
  unfold EngineInput.unknown; infer_instance

def checkedEngine (e : Engine) (raw : EngineInput e) (expected : BackendSpec) : Result (Option FftError) := do
  let classified ← classify_backend e.broken raw.installed raw.threads raw.hasProvider
  checkEngine classified expected

lemma checkedEngine_eq (e : Engine) (raw : EngineInput e) (expected : BackendSpec)
    (provider : Provider) (h : SpecOf expected provider) :
    checkedEngine e raw expected = .ok
      (if raw.unknown then some .unsupported else executionEngineError provider e) := by
  obtain ⟨classification, out, hr, hout, _, eq⟩ :=
    check_execution_engine_executionEngineError_final e raw.installed raw.threads raw.hasProvider
      expected provider raw.installed_eq raw.threads_eq raw.positive h
  unfold checkedEngine
  rw [hr, bind_ok, hout, eq]
  rfl

def validated (c : RankCall) : Result (Option FftError) := do
  let checked ← validate_run c.overlap c.inPlace (decide (c.desc.method = .pointToPoint))
  .ok (match checked with | .Ok () => none | .Err _ => some .unsupported)

lemma validated_eq (c : RankCall) : validated c = .ok c.validateErr := by
  obtain ⟨out, h, hn, _, _, he⟩ := validate_run_validateErr_final c
  rw [validated, h, bind_ok]
  cases out with
  | Ok x => cases x; rw [hn.mp rfl]
  | Err e => rw [he e rfl]

def resultFor (e : Option FftError) : Except FftError Unit :=
  match e with | some e => .error e | none => .ok ()

lemma engineViaMin_eq (sem : MpiSemantics n) (engineError : Fin n → Option FftError) (r : Fin n) :
    agreeViaMin sem (fun s => resultFor (engineError s)) r = .ok
      (if ∃ s, engineError s ≠ none then .error ((engineError r).getD .otherPreflight) else .ok ()) := by
  classical
  rw [agreeViaMin_eq]
  change Result.ok (agreeFault engineError r) = _
  by_cases bad : ∃ s, engineError s ≠ none
  · rw [ite_eq_left bad]
    obtain ⟨s, hs⟩ := bad
    obtain ⟨e, he⟩ := Option.ne_none_iff_exists'.mp hs
    rw [agreeFault_error ⟨s, e, he⟩ r]
    cases engineError r <;> rfl
  · have hnone : ∀ s, engineError s = none := fun s => by
      by_contra h; exact bad ⟨s, h⟩
    rw [(agreeFault_ok engineError r).mpr hnone, ite_eq_right bad]

noncomputable def collectionViaWire (sem : MpiSemantics n)
    (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation)
    (header : Fin n → Header.Output) (raw : (s : Fin n) → EngineInput (c s).engine)
    (r : Fin n) : Result (Option CollectionError) :=
  if !Header.accepts sem (fun s => (header s).first) r then .ok (some .headerMismatch)
  else if (c r).sources != (c r).destinations then .ok (some .countMismatch)
  else if descriptorViaWire sem p header r = .mismatch then .ok (some .headerMismatch)
  else do
    let validation ← validated (attach (p r) (c r))
    match validation with
    | some e => .ok (some (.member 0 e))
    | none =>
      let errors ← (List.finRange n).mapM fun s => checkedEngine (c s).engine (raw s) (p s).backend
      let engines ← agreeViaMin sem (fun s => resultFor (errors.getD s.val none)) r
      match engines with
      | .error e => .ok (some (.member 0 e))
      | .ok () => .ok (if (c r).sources = 0#usize then some .empty else none)

lemma mapMEq {α β : Type} (l : List α) (f : α → Result β) (g : α → β)
    (h : ∀ x ∈ l, f x = .ok (g x)) : l.mapM f = .ok (l.map g) := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    rw [List.mapM_cons, h a (List.mem_cons_self ..), ih (fun x hx => h x (List.mem_cons_of_mem _ hx))]
    change Aeneas.Std.bind (.ok (g a)) (fun x =>
      Aeneas.Std.bind (.ok (l.map g)) (fun xs => .ok (x :: xs))) = _
    rw [bind_ok, bind_ok]
    rfl

lemma entryAt_model (sem : MpiSemantics n)
    (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation)
    (header : Fin n → Header.Output) (raw : (s : Fin n) → EngineInput (c s).engine)
    (hfirst : ∀ s, (header s).first.val.map (·.val) = List.ofFn (attach (p s) (c s)).headerWords)
    (hplan : ∀ s, (header s).plan.val.map (·.val) = List.ofFn (attach (p s) (c s)).planWords)
    (known : ∀ s, ¬ (raw s).unknown) (r : Fin n) :
    collectionViaWire sem p c header raw r = .ok (entryAt (fun s => attach (p s) (c s)) r) := by
  classical
  have first := Header.accepts_iff sem _ _ hfirst (fun s => (attach (p s) (c s)).headerWords_lt) r
  have des := descriptorViaWire_eq sem p c header r hplan
  let engineError (s : Fin n) := executionEngineError (p s).provider (c s).engine
  have he : (List.finRange n).mapM (fun s => checkedEngine (c s).engine (raw s) (p s).backend) =
      .ok (List.ofFn engineError) := by
    rw [mapMEq _ _ engineError (fun s _ => by
      rw [checkedEngine_eq _ _ _ _ (p s).backend_eq, ite_eq_right (known s)]), List.finRange, List.map_ofFn]
    rfl
  have hget (s : Fin n) : (List.ofFn engineError).getD s.val none = engineError s := by
    simp [List.getD, s.isLt]
  simp only [collectionViaWire, entryAt]
  by_cases pass : Agreed fun s => (attach (p s) (c s)).headerWords
  · simp only [first.mpr pass, Bool.not_true, Bool.false_eq_true, pass, not_true_eq_false, ↓reduceIte]
    by_cases count : (c r).sources = (c r).destinations
    · have noCountMismatch : (attach (p r) (c r)).sources = (attach (p r) (c r)).destinations :=
        congrArg UScalar.val count
      simp only [noCountMismatch, count, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
      rw [des]
      by_cases ph : Agreed fun s => (attach (p s) (c s)).planWords
      · by_cases payload : DescriptorAgrees fun s => attach (p s) (c s)
        · have hdesc : specDescriptor (fun s => attach (p s) (c s)) = .agreed := by
            simp [specDescriptor, ph, payload]
          rw [hdesc]
          simp only [reduceCtorEq, validated_eq, ph, payload, not_true_eq_false, ↓reduceIte, bind_ok]
          cases hval : (attach (p r) (c r)).validateErr with
          | some e => simp
          | none =>
            simp only [he, bind_ok, hget]
            rw [engineViaMin_eq, bind_ok]
            have hzero : (c r).destinations = 0#usize ↔ (c r).destinations.val = 0 := by
              rw [UScalar.eq_equiv]; rfl
            by_cases bad : ∃ s, engineError s ≠ none <;>
              simp [attach, count, engineError] at bad ⊢ <;> simp [bad, hzero]
        · simp [specDescriptor, ph, payload]
      · simp [specDescriptor, ph]
    · have hc : (c r).sources.val ≠ (c r).destinations.val := fun e => count (UScalar.eq_of_val_eq e)
      simp [count, hc, attach]
  · have fail : Header.accepts sem (fun s => (header s).first) r = false := by simpa using mt first.mp pass
    simp [fail, pass]

def engineError (e : Engine) (raw : EngineInput e) (provider : Provider) : Option FftError :=
  if raw.unknown then some .unsupported else executionEngineError provider e

lemma collectionEngineExit (sem : MpiSemantics n)
    (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation)
    (header : Fin n → Header.Output) (raw : (s : Fin n) → EngineInput (c s).engine)
    (r : Fin n)
    (first : Header.accepts sem (fun s => (header s).first) r = true)
    (count : (c r).sources = (c r).destinations)
    (descriptor : descriptorViaWire sem p header r = .agreed)
    (options : (attach (p r) (c r)).validateErr = none) :
    collectionViaWire sem p c header raw r = .ok
      (if ∃ s, engineError (c s).engine (raw s) (p s).provider ≠ none then
        some (.member 0 ((engineError (c r).engine (raw r) (p r).provider).getD .otherPreflight))
       else if (c r).sources = 0#usize then some .empty else none) := by
  classical
  let errors (s : Fin n) := engineError (c s).engine (raw s) (p s).provider
  have he : (List.finRange n).mapM (fun s => checkedEngine (c s).engine (raw s) (p s).backend) =
      .ok (List.ofFn errors) := by
    rw [mapMEq _ _ errors (fun s _ => checkedEngine_eq _ _ _ _ (p s).backend_eq),
      List.finRange, List.map_ofFn]
    rfl
  have get (s : Fin n) : (List.ofFn errors).getD s.val none = errors s := by simp [List.getD, s.isLt]
  simp only [collectionViaWire, first, Bool.not_true, Bool.false_eq_true, ↓reduceIte, count,
    bne_self_eq_false, descriptor, reduceCtorEq, validated_eq, options, bind_ok, he, get]
  rw [engineViaMin_eq, bind_ok]
  change (match (if ∃ s, errors s ≠ none then Except.error ((errors r).getD .otherPreflight)
      else (.ok () : Except FftError Unit)) with
    | .error e => Result.ok (some (CollectionError.member 0 e))
    | .ok () => Result.ok (if (c r).destinations = 0#usize then some CollectionError.empty else none)) = _
  split_ifs <;> rfl

/-- Collection entry before the member preflights and the first destination
write. The known-provider premise is needed only for the Algorithm comparison.
The actual classifier result, including F18, feeds the signed MIN. -/
theorem entryAt_final (sem : MpiSemantics n)
    (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation)
    (raw : (s : Fin n) → EngineInput (c s).engine)
    (dim grid : Std.Usize) (hn : dim.val = N) (hm : grid.val = M)
    (r : Fin n) (_collection : (c r).collection = true) :
    ∃ header : Fin n → Header.Output,
      (∀ s, Header.build (attach (p s) (c s)) (c s) dim grid (p s).length = .ok (header s) ∧
        (if (c s).collection then
          collection_header_words (header s).operation (c s).sources (c s).destinations (c s).family
        else plan_header_words (header s).operation dim grid (some (p s).length)) = .ok (header s).first) ∧
      (∀ s, ∃ result,
        classify_backend (c s).engine.broken (raw s).installed (raw s).threads (raw s).hasProvider =
          .ok result ∧ checkEngine result (p s).backend = .ok (engineError (c s).engine (raw s) (p s).provider)) ∧
      ((∀ s, ¬ (raw s).unknown) →
        collectionViaWire sem p c header raw r = .ok (entryAt (fun s => attach (p s) (c s)) r)) ∧
      (Header.accepts sem (fun s => (header s).first) r = true →
        (c r).sources = (c r).destinations → descriptorViaWire sem p header r = .agreed →
        (attach (p r) (c r)).validateErr = none →
        (∃ s, (raw s).unknown) →
        collectionViaWire sem p c header raw r =
          .ok (some (.member 0 ((engineError (c r).engine (raw r) (p r).provider).getD .otherPreflight)))) := by
  choose header hbuild hplan planWords firstWords using fun s => Header.stored_build (p s) (c s) dim grid hn hm
  refine ⟨header, ?_, ?_, fun known => entryAt_model sem p c header raw firstWords planWords known r, ?_⟩
  · intro s
    refine ⟨hbuild s, ?_⟩
    have hs := hbuild s
    unfold Header.build at hs
    obtain ⟨op, word, hop, hw, _⟩ := opWord_final (attach (p s) (c s))
    obtain ⟨wirePlan, hp, _, _⟩ := plan_header_words_planWords_final word dim grid (some (p s).length)
    rw [hop, bind_ok, hw, bind_ok, hp, bind_ok] at hs
    rw [show (attach (p s) (c s)).collection = (c s).collection from rfl] at hs
    by_cases hcoll : (c s).collection = true
    · obtain ⟨first, hf, _, _⟩ := collection_header_words_headerWords_final word
        (c s).sources (c s).destinations (c s).family
      rw [ite_eq_left hcoll, hf, bind_ok] at hs
      rw [← Result.ok_injective hs, ite_eq_left hcoll]
      exact hf
    · rw [ite_eq_right hcoll, bind_ok] at hs
      rw [← Result.ok_injective hs, ite_eq_right hcoll]
      exact hp
  · intro s
    obtain ⟨b, _, hb, hcheck, _, hmodel⟩ := check_execution_engine_executionEngineError_final
      (c s).engine (raw s).installed (raw s).threads (raw s).hasProvider (p s).backend (p s).provider
      (raw s).installed_eq (raw s).threads_eq (raw s).positive (p s).backend_eq
    exact ⟨b, hb, by rw [hcheck, hmodel]; rfl⟩
  · intro first count desc options unknown
    have bad : ∃ s, engineError (c s).engine (raw s) (p s).provider ≠ none := by
      obtain ⟨s, hs⟩ := unknown
      exact ⟨s, by simp [engineError, hs]⟩
    rw [collectionEngineExit sem p c header raw r first count desc options, ite_eq_left bad]

end PencilSpec.Impl.RunEntryChecks
