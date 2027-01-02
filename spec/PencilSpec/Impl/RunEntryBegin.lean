import PencilSpec.Impl.RunEntrySingle
import PencilSpec.Impl.RunEntryPreflight

/-! The `begin_run` hand-off: the same wire reads the constructor descriptor,
run options, and the result of local preflight followed by the engine check. -/
namespace PencilSpec.Impl.RunEntryBegin

open Aeneas Aeneas.Std
open PencilSpec.Algorithm (MpiSemantics)
open PencilSpec.Algorithm.Fft
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.RouteWalk
open PencilSpec.Impl.RunEntryWire
open PencilSpec.Impl.RunEntrySingle
open PencilSpec.Impl.RunEntryChecks
open PencilSpec.Impl.RunEntryPreflight (Local localCheck localAndEngine localAndEngine_eq job)
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Impl.Fft.PlanBuildCore (descriptorPayload_length)
open PencilSpec.Impl.RefinementCommon (usize_lt_two_pow_64)
open PencilSpec.Spec.Fft.DistributedFft (overlapUnsupported)
open PencilSpec.Spec.Fft.DistributedFftExecution

local notation "FftError" => PencilSpec.Spec.Fft.DistributedFft.Error
variable {n N M : Nat} [NeZero n] [NeZero N] {α : Type}

lemma validateInputs (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation)
    (header : Agreed fun s => (attach (p s) (c s)).planWords)
    (desc : DescriptorAgrees (fun s => attach (p s) (c s))) (s : Fin n) :
    (attach (p s) (c s)).validateErr = (attach (p 0) (c 0)).validateErr := by
  let calls := fun s => attach (p s) (c s)
  have plan := (agreed_iff _ (fun s => (calls s).planWords_lt)).mp header s
  have op : (calls s).opWord = (calls 0).opWord := congrFun plan (1 : Fin 5)
  obtain ⟨_, hi, _, _, ho⟩ := RankCall.opWord_inj op
  have sh (q : Fin n) : (calls q).desc.shape.length = N := by
    simp [calls, attach, (p q).fromConstructor, PlanBuild.descriptor]
  have gr (q : Fin n) : (calls q).desc.grid.length = M := by
    simp [calls, attach, (p q).fromConstructor, PlanBuild.descriptor]
  have ax (q : Fin n) : (calls q).desc.axes.length = N := by
    simp [calls, attach, (p q).fromConstructor, PlanBuild.descriptor]
  have method := descriptor_fixes_transposeMethod ((sh s).trans (sh 0).symm)
    ((gr s).trans (gr 0).symm) ((ax s).trans (ax 0).symm) (desc s)
  change (calls s).validateErr = (calls 0).validateErr
  rw [RankCall.validateErr_eq, RankCall.validateErr_eq, hi, ho, method]

lemma localResult_exists (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation)
    (raw : (s : Fin n) → EngineInput (c s).engine) (j : Job n α) (x : Fin n → Member α)
    (owners scratch : Fin n → Nat) (fields : Fin n → Local) (s : Fin n) :
    ∃ err, localAndEngine ((attach (p s) (c s)).run j.run.plan) (x s) (owners s) (scratch s)
      (fields s) (c s).engine (raw s) (p s).backend = .ok err := by
  classical
  unfold localAndEngine localCheck
  split
  · exact ⟨_, by rw [bind_ok]⟩
  · split
    · exact ⟨_, by rw [bind_ok]⟩
    · rw [Local.rest_eq, bind_ok]
      cases (fields s).structural with
      | some e => exact ⟨_, rfl⟩
      | none => exact ⟨_, checkedEngine_eq _ _ _ _ (p s).backend_eq⟩

/-- The input passed to the later route uses the descriptor decision of the
same tail MAX as the outward result. No workspace or destination is written. -/
noncomputable def withEntryViaFused (sem : MpiSemantics n)
    (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation)
    (h : HeaderInputs p c) (validate preflight : Fin n → Option FftError) (j : Job n α)
    (r : Fin n) (single : (c r).collection = false) : Job n α :=
  { j with
    run := (attach (p 0) (c 0)).run j.run.plan
    descriptorAgreed := decide (descriptorViaFused sem p c h validate preflight r single = none)
    backends := fun s => (p s).provider
    engines := fun s => (c s).engine }

lemma withEntryViaFused_eq (sem : MpiSemantics n)
    (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation)
    (h : HeaderInputs p c) (validate preflight : Fin n → Option FftError) (j : Job n α)
    (r : Fin n) (single : (c r).collection = false) :
    withEntryViaFused sem p c h validate preflight j r single = j.withEntry (fun s => attach (p s) (c s)) := by
  simp only [withEntryViaFused, descriptorViaFused_eq sem p c h validate preflight r single, Job.withEntry]
  rfl

lemma built_bounded (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation) (s : Fin n)
    (dim grid : Std.Usize) (hn : dim.val = N) (hm : grid.val = M) :
    (attach (p s) (c s)).desc.shape.length < 2 ^ 64 ∧ (attach (p s) (c s)).desc.grid.length < 2 ^ 64 ∧
      (attach (p s) (c s)).desc.words.length < 2 ^ 64 := by
  have hlen : (p s).descriptor.words.length = (p s).length.val := by
    rw [← (p s).image, descriptorPayload_length, (p s).length_eq]
  exact ⟨by simpa [attach, (p s).fromConstructor, PlanBuild.descriptor, ← hn] using usize_lt_two_pow_64 dim,
    by simpa [attach, (p s).fromConstructor, PlanBuild.descriptor, ← hm] using usize_lt_two_pow_64 grid,
    by simpa only [attach, hlen] using usize_lt_two_pow_64 (p s).length⟩

/-- The standalone header, validated options, and rank-local checks are
executed on the built plan. The checked engine is invoked after local array
preflight. Unknown providers remain in this execution, even though the
Algorithm job has no such provider constructor. -/
theorem withEntry_final (sem : MpiSemantics n)
    (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation)
    (dim grid : Std.Usize) (hn : dim.val = N) (hm : grid.val = M)
    (raw : (s : Fin n) → EngineInput (c s).engine) (j : Job n α) (x : Fin n → Member α)
    (owners scratch : Fin n → Nat) (fields : Fin n → Local) (r : Fin n) (single : (c r).collection = false) :
    ∃ h : HeaderInputs p c, ∃ preflight : Fin n → Option FftError,
    let calls := fun s => attach (p s) (c s)
    let validate := fun s => (calls s).validateErr
    let result := runResultViaFused sem p c h validate preflight r single
    (∀ s, Header.build (calls s) (c s) dim grid (p s).length = .ok (h.output s) ∧
      plan_header_words (h.output s).operation dim grid (some (p s).length) = .ok (h.output s).plan ∧
      localAndEngine ((calls s).run j.run.plan) (x s) (owners s) (scratch s)
        (fields s) (c s).engine (raw s) (p s).backend = .ok (preflight s)) ∧
    withEntryViaFused sem p c h validate preflight j r single = j.withEntry calls ∧
    (result = if specDescriptor calls = .mismatch then some .otherPreflight
      else match validate r with
      | some e => some e
      | none => if ∀ s, preflight s = none then none else some ((preflight r).getD .otherPreflight)) ∧
    (specDescriptor calls = .agreed → validate r = none →
      ∀ s, (((calls 0).run j.run.plan).inPlace = true → j.kind = .sameType) →
        (fields s).inPlaceFlag = ((calls s).run j.run.plan).inPlace → ¬ (raw s).unknown →
        preflight s = (job (j.withEntry calls) fields).pre x (fun t => (fields t).workspace (owners t) (scratch t)) s) ∧
    (specDescriptor calls = .agreed → validate r = none →
      (∀ s, localCheck ((calls s).run j.run.plan) (x s) (owners s) (scratch s) (fields s) = .ok none) →
      (∃ s, (raw s).unknown) →
      result = some ((engineError (c r).engine (raw r) (p r).provider).getD .otherPreflight)) ∧
    (∀ e, result = some e →
      (Reply.rejected (fun _ => e) : Reply n α).postStates x
          (fun s => (fields s).workspace (owners s) (scratch s)) =
        (x, fun s => ((fields s).workspace (owners s) (scratch s)).abs)) := by
  classical
  choose header hbuild hk hwords hfirst using fun s => Header.stored_build (p s) (c s) dim grid hn hm
  choose preflight hpre using fun s => localResult_exists p c raw j x owners scratch fields s
  let h : HeaderInputs p c := ⟨header, hwords, hfirst⟩
  let calls := fun s => attach (p s) (c s)
  let validate := fun s => (calls s).validateErr
  have sr : (calls r).collection = false := single
  have resultEq := runResultViaFused_eq sem p c h validate preflight r single (validateInputs p c)
  refine ⟨h, preflight, fun s => ⟨hbuild s, hk s, hpre s⟩, withEntryViaFused_eq sem p c h _ _ _ r single,
    resultEq, ?_, ?_, fun _ _ => rfl⟩
  · intro descriptor ok s kind mode known
    change specDescriptor calls = .agreed at descriptor
    have plan : Agreed fun s => (calls s).planWords := by
      by_contra bad
      rw [specDescriptor, ite_eq_left bad] at descriptor
      contradiction
    have same : DescriptorAgrees calls := by
      by_contra bad
      simp [specDescriptor, plan, bad] at descriptor
    have single' := planAgrees_single sr plan 0
    have entry : standaloneEntryAt calls = none := by
      simp [standaloneEntryAt, single', plan, same]
    have wf : ∀ s, (calls s).WellFormed := fun s => by
      simp [RankCall.WellFormed, calls, attach, (p s).fromConstructor, PlanBuild.descriptor]
    have run := standaloneEntryAt_fixes_run calls j.run.plan single'
      (fun s => built_bounded p c s dim grid hn hm) wf entry s
    have valR := validateInputs p c plan same r
    have val0 : (calls 0).validateErr = none := valR.symm.trans ok
    have opts : overlapUnsupported ((calls 0).run j.run.plan).inPlace ((calls 0).run j.run.plan).overlap
        ((calls 0).run j.run.plan).method = false := by
      rw [RankCall.validateErr_eq] at val0
      simpa [RankCall.run] using val0
    have k := localAndEngine_eq (j.withEntry calls) x owners scratch fields s (raw s) (p s).backend
      (p s).backend_eq kind opts (mode.trans (congrArg Run.inPlace run)) known
    have left := hpre s
    rw [run] at left
    exact Result.ok_injective (left.symm.trans k)
  · intro descriptor ok good unknown
    have he (s : Fin n) : preflight s = engineError (c s).engine (raw s) (p s).provider := by
      have hh := hpre s
      rw [localAndEngine, good s, bind_ok, checkedEngine_eq _ _ _ _ (p s).backend_eq] at hh
      exact (Result.ok_injective hh).symm
    have bad : ∃ s, engineError (c s).engine (raw s) (p s).provider ≠ none := by
      obtain ⟨s, hs⟩ := unknown
      exact ⟨s, by simp [engineError, hs]⟩
    change runResultViaFused sem p c h validate preflight r single = _
    change validate r = none at ok
    rw [resultEq]
    simp [descriptor, ok, he, bad]

end PencilSpec.Impl.RunEntryBegin
