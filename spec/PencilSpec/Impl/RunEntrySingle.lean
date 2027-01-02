import PencilSpec.Impl.RunEntryChecks

/-! The descriptor and flag components of the single-call entry. -/
namespace PencilSpec.Impl.RunEntrySingle

open Aeneas Aeneas.Std
open PencilSpec.Algorithm (MpiSemantics)
open PencilSpec.Impl.Fft.PlanBuildCore (descriptorPayload descriptorPayload_length)
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.RouteWalk (Job Ws Reply)
open PencilSpec.Impl.RunEntryWire
open PencilSpec.Impl.RunEntryFused (descriptorAccepted descriptorAccepted_iff viaWire viaWire_eq)
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Spec.Fft.DistributedFftExecution (Member)

local notation "FftError" => PencilSpec.Spec.Fft.DistributedFft.Error
variable {n N M : Nat} [NeZero n] [NeZero N]

structure HeaderInputs (p : (s : Fin n) → StoredPlan (N := N) (M := M) s)
    (c : Fin n → Invocation) where
  output : Fin n → Header.Output
  words : ∀ s, (output s).plan.val.map (·.val) = List.ofFn (attach (p s) (c s)).planWords
  firstWords : ∀ s, (output s).first.val.map (·.val) = List.ofFn (attach (p s) (c s)).headerWords

lemma planAgrees_single {calls : Fin n → RankCall} {r : Fin n} (single : (calls r).collection = false)
    (plan : Agreed fun s => (calls s).planWords) (s : Fin n) : (calls s).collection = false := by
  have same := (agreed_iff _ fun t => (calls t).planWords_lt).mp plan
  have op : (calls s).opWord = (calls r).opWord := congrFun ((same s).trans (same r).symm) 1
  exact (RankCall.opWord_inj op).1.trans single

lemma HeaderInputs.agrees {p : (s : Fin n) → StoredPlan (N := N) (M := M) s} {c : Fin n → Invocation}
    (h : HeaderInputs p c) (sem : MpiSemantics n) (r : Fin n) (single : (c r).collection = false) :
    Header.accepts sem (fun s => (h.output s).first) r = true ↔ Agreed fun s => (attach (p s) (c s)).planWords := by
  let calls := fun s => attach (p s) (c s)
  rw [Header.accepts_iff sem _ _ h.firstWords (fun s => (calls s).headerWords_lt) r]
  have sr : (calls r).collection = false := single
  have heads (all : ∀ s, (calls s).collection = false) :
      (fun s => (calls s).headerWords) = fun s => (calls s).planWords := by
    funext s
    simp [RankCall.headerWords, all s]
  constructor
  · intro first
    have same := (agreed_iff _ fun s => (calls s).headerWords_lt).mp first
    have all (s : Fin n) : (calls s).collection = false := by
      have op := congrFun ((same s).trans (same r).symm) (1 : Fin 5)
      rw [RankCall.headerWords_one, RankCall.headerWords_one] at op
      exact (RankCall.opWord_inj op).1.trans sr
    rwa [heads all] at first
  · intro plan
    rwa [heads (planAgrees_single sr plan)]

def storedWords (p : (s : Fin n) → StoredPlan (N := N) (M := M) s)
    (r : Fin n) (same : ∀ s, (p s).length.val = (p r).length.val) : Fin n → Fin (p r).length.val → Nat :=
  fun s i => ((p s).words.val[i.val]'(i.isLt.trans_eq ((same s).symm.trans (p s).length_eq))).val

lemma storedWords_bound (p : (s : Fin n) → StoredPlan (N := N) (M := M) s)
    (r : Fin n) (same : ∀ s, (p s).length.val = (p r).length.val) (s : Fin n) (i : Fin (p r).length.val) :
    storedWords p r same s i < 2 ^ 64 := UScalar.hBounds _

lemma storedWords_agree (p : (s : Fin n) → StoredPlan (N := N) (M := M) s)
    (c : Fin n → Invocation) (r : Fin n) (same : ∀ s, (p s).length.val = (p r).length.val) :
    (∀ s, storedWords p r same s = storedWords p r same 0) ↔
      DescriptorAgrees (fun s => attach (p s) (c s)) := by
  have length (s : Fin n) : (attach (p s) (c s)).desc.words.length = (p r).length.val := by
    change (p s).descriptor.words.length = _
    rw [← (p s).image, descriptorPayload_length, ← (p s).length_eq, same s]
  have word (s : Fin n) (i : Fin (p r).length.val) : storedWords p r same s i =
      (attach (p s) (c s)).desc.words[i.val]'(by rw [length s]; exact i.isLt) := by
    simp [storedWords, attach, ← (p s).image, descriptorPayload]
  rw [← word_eq_zero_iff_descriptorAgrees _ length]
  simp_rw [funext_iff, word]

noncomputable def descriptorViaFused (sem : MpiSemantics n)
    (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation)
    (h : HeaderInputs p c) (validate preflight : Fin n → Option FftError) (r : Fin n)
    (single : (c r).collection = false) : Option FftError := by
  classical
  exact if passed : Header.accepts sem (fun s => (h.output s).first) r = true then
    let same := planHeaders_fix_length p c r ((h.agrees sem r single).mp passed)
    if descriptorAccepted sem (storedWords p r same) validate preflight r then none else some .otherPreflight
  else some .otherPreflight

lemma descriptorViaFused_eq (sem : MpiSemantics n)
    (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation)
    (h : HeaderInputs p c) (validate preflight : Fin n → Option FftError) (r : Fin n)
    (single : (c r).collection = false) :
    descriptorViaFused sem p c h validate preflight r single = standaloneEntryAt (fun s => attach (p s) (c s)) := by
  classical
  unfold descriptorViaFused
  split
  · rename_i passed
    have plan := (h.agrees sem r single).mp passed
    have agree := (descriptorAccepted_iff sem _ (storedWords_bound p r (planHeaders_fix_length p c r plan))
      validate preflight r).trans (storedWords_agree p c r (planHeaders_fix_length p c r plan))
    have hs := planAgrees_single (show (attach (p r) (c r)).collection = false from single) plan 0
    simp only [agree, standaloneEntryAt, hs, Bool.false_eq_true, plan, not_true_eq_false, ↓reduceIte]
    split_ifs <;> rfl
  · rename_i failed
    have hp := mt (h.agrees sem r single).mpr failed
    simp [standaloneEntryAt, hp]

/-- The descriptor observation of the fused wire. The validation and local
preflight results flow through the real tail wire even on descriptor mismatch. -/
theorem standaloneEntryAt_final (sem : MpiSemantics n)
    (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation)
    (dim grid : Std.Usize) (hn : dim.val = N) (hm : grid.val = M)
    (validate preflight : Fin n → Option FftError) (r : Fin n) (single : (c r).collection = false) :
    ∃ h : HeaderInputs p c,
      (∀ s, Header.build (attach (p s) (c s)) (c s) dim grid (p s).length = .ok (h.output s) ∧
        plan_header_words (h.output s).operation dim grid (some (p s).length) = .ok (h.output s).plan) ∧
      (∀ s, (p s).length.val = 2 * N + M + ((p s).calls s).extra.length + 13 ∧
        13 ≤ (p s).length.val ∧ 0 < (p s).length.val) ∧
      descriptorViaFused sem p c h validate preflight r single = standaloneEntryAt (fun s => attach (p s) (c s)) := by
  choose header hbuild hk hwords hfirst using fun s => Header.stored_build (p s) (c s) dim grid hn hm
  refine ⟨⟨header, hwords, hfirst⟩, fun s => ⟨hbuild s, hk s⟩, ?_, ?_⟩
  · intro s
    have hlen := (p s).descriptorLength
    exact ⟨hlen, by omega, by omega⟩
  · exact descriptorViaFused_eq sem p c _ validate preflight r single

noncomputable def runResultViaFused (sem : MpiSemantics n)
    (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation)
    (h : HeaderInputs p c) (validate preflight : Fin n → Option FftError) (r : Fin n)
    (single : (c r).collection = false) : Option FftError :=
  if passed : Header.accepts sem (fun s => (h.output s).first) r = true then
    let same := planHeaders_fix_length p c r ((h.agrees sem r single).mp passed)
    viaWire sem (storedWords p r same) validate preflight r
  else some .otherPreflight

lemma runResultViaFused_eq (sem : MpiSemantics n)
    (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation)
    (h : HeaderInputs p c) (validate preflight : Fin n → Option FftError) (r : Fin n)
    (single : (c r).collection = false)
    (options : Agreed (fun s => (attach (p s) (c s)).planWords) →
      DescriptorAgrees (fun s => attach (p s) (c s)) → ∀ s, validate s = validate 0) :
    runResultViaFused sem p c h validate preflight r single =
      if specDescriptor (fun s => attach (p s) (c s)) = .mismatch then some .otherPreflight
      else match validate r with
      | some e => some e
      | none => if ∀ s, preflight s = none then none else some ((preflight r).getD .otherPreflight) := by
  classical
  unfold runResultViaFused
  split
  · rename_i pass
    have plan := (h.agrees sem r single).mp pass
    let same := planHeaders_fix_length p c r plan
    let words := storedWords p r same
    have bound := storedWords_bound p r same
    have payload := storedWords_agree p c r same
    have hv (all : ∀ s, words s = words 0) := options plan (payload.mp all)
    have len := (p r).descriptorLength
    have pos : 0 < (p r).length.val := by omega
    rw [viaWire_eq sem pos words bound validate preflight hv r,
      fusedDescriptorAndPreflight_spec pos words bound validate hv preflight r]
    have pw : (∀ s, words s = words 0) ↔ DescriptorAgrees (fun s => attach (p s) (c s)) := payload
    simp only [not_congr pw]
    by_cases ok : DescriptorAgrees (fun s => attach (p s) (c s))
    · simp [specDescriptor, plan, ok]; rfl
    · simp [specDescriptor, plan, ok]
  · rename_i fail
    have hp := mt (h.agrees sem r single).mpr fail
    simp [specDescriptor, hp]

end PencilSpec.Impl.RunEntrySingle
