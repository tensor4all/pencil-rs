import PencilSpec.Impl.Fft.PlanBuildCore

/-! The matched MAX calls and stored plan data read by the FFT run entries. -/
namespace PencilSpec.Impl.RunEntryWire

open Aeneas Aeneas.Std Finset
open PencilSpec.Algorithm (MpiSemantics)
open PencilSpec.Algorithm.Array.Preflight (complement complement_eq_toNat_not)
open PencilSpec.Algorithm.Fft
open PencilSpec.Algorithm.Fft.PlanRequest (Request)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.UnifiedBuildRoute (RouteParts)
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry
open PencilSpec.Impl.Fft.PlanBuildAgreement (paired pairedAccepted pairedMax)
open PencilSpec.Impl.Fft.PlanBuildCore
open PencilSpec.Impl.Fft.FftRoute.Words
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Spec.Fft.DistributedFft

variable {n N M : Nat} [NeZero n]

lemma paired_word_agrees_eq (a b : Std.U64) :
    paired_word_agrees a b = .ok (decide (a.val = complement 64 b.val)) := by
  unfold paired_word_agrees
  simp only [lift, bind_ok, UScalar.eq_equiv]
  change Result.ok (decide (a.val = (~~~b.bv).toNat)) =
    Result.ok (decide (a.val = complement 64 b.bv.toNat))
  rw [complement_eq_toNat_not b.bv]

/-- A call to `agree_words` with the five header words fits in one chunk. The
receiver uses the extracted lane comparison on the two halves of this MAX. -/
theorem Agreed_final (sem : MpiSemantics n) (word : Fin n → Fin 5 → Nat) (r : Fin n)
    (bound : ∀ s i, word s i < 2 ^ 64) :
    let reduced := sem.allreduceMax (fun s => paired (word s)) r
    (∀ (i : Fin 5) (a b : Std.U64), (a.val : Int) = reduced.getD i.val 0 →
      (b.val : Int) = reduced.getD (5 + i.val) 0 →
      paired_word_agrees a b = .ok (decide (reduced.getD i.val 0 =
        (complement 64 (reduced.getD (5 + i.val) 0).toNat : Int)))) ∧
    (pairedAccepted 5 reduced = true ↔ Agreed word) ∧
    (pairedAccepted 5 reduced = true ↔ ∀ s, word s = word 0) := by
  dsimp only
  refine ⟨?_, ?_, ?_⟩
  · intro i a b ha hb
    rw [paired_word_agrees_eq, ← ha, ← hb]
    simp
  · rw [pairedMax sem word r _ rfl]
    simp only [decide_eq_true_eq, Agreed]
  · rw [pairedMax sem word r _ rfl, decide_eq_true_eq]
    exact agreed_iff word bound

/-- A selected plan is the local result of a successful constructor call.
Different ranks can select different plans. The slice is the stored word image
of that constructor, not a descriptor guessed by the execution caller. -/
structure StoredPlan [NeZero N] (r : Fin n) where
  calls : Fin n → PlanBuild.Call N M
  resources : PlanBuild.Resources n
  request : Request N
  parts : RouteParts N M
  descriptor : DescriptorFields
  provider : Provider
  built : PlanBuild.buildCore calls resources r = .ok (request, parts, descriptor, provider)
  words : Slice Std.U64
  image : descriptorPayload words = descriptor.words
  length : Std.Usize
  length_eq : length.val = words.length
  backend : BackendSpec
  backend_eq : SpecOf backend provider

namespace StoredPlan

variable [NeZero N] {r : Fin n}

lemma fromConstructor (p : StoredPlan (N := N) (M := M) r) :
    p.descriptor = PlanBuild.descriptor (p.calls r) p.request p.provider := by
  obtain ⟨_, _, _, b, _, hd, rfl⟩ := (PlanBuild.buildCore_ok_iff _ _ _ _ _ _ _).mp p.built
  exact hd

lemma descriptorLength (p : StoredPlan (N := N) (M := M) r) :
    p.length.val = 2 * N + M + (p.calls r).extra.length + 13 := by
  rw [p.length_eq, ← descriptorPayload_length, p.image, p.fromConstructor,
    PlanBuild.descriptor_words_length]

lemma descriptorNonempty (p : StoredPlan (N := N) (M := M) r) : 0 < p.descriptor.words.length := by
  rw [← p.image, descriptorPayload_length, ← p.length_eq, p.descriptorLength]
  omega

lemma backendMatches (p : StoredPlan (N := N) (M := M) r) :
    p.descriptor.backend = backendWords p.provider := by
  rw [p.fromConstructor]
  rfl

end StoredPlan

/-- Only invocation fields are supplied by the running caller. -/
structure Invocation where
  collection : Bool
  dir : ApiDir
  inPlace : Bool
  timing : Bool
  overlap : Bool
  family : Std.U64
  sources : Std.Usize
  destinations : Std.Usize
  engine : Engine

@[inline] def attach [NeZero N] {r : Fin n} (p : StoredPlan (N := N) (M := M) r)
    (c : Invocation) : RankCall :=
  ⟨c.collection, c.dir, c.inPlace, c.timing, c.overlap, c.family.bv, c.sources.val,
    c.destinations.val, p.descriptor, p.provider, p.backendMatches, c.engine⟩

/-- MAX exchange on the constructor payloads, after the header fixes their lengths. -/
noncomputable def payloadAccepts [NeZero N] (p : (s : Fin n) → StoredPlan (N := N) (M := M) s)
    (sem : MpiSemantics n) (r : Fin n) : Prop :=
  descriptorChunksAgree sem (fun s => descriptorPayload (p s).words) (p r).length.val r

lemma payloadAccepts_iff [NeZero N] (p : (s : Fin n) → StoredPlan (N := N) (M := M) s)
    (c : Fin n → Invocation) (sem : MpiSemantics n) (r : Fin n)
    (h : ∀ s, (p s).length.val = (p r).length.val) :
    payloadAccepts p sem r ↔ DescriptorAgrees (fun s => attach (p s) (c s)) := by
  unfold payloadAccepts
  rw [descriptorChunksAgree_iff sem _ _ r
    (fun s => descriptorPayload_wordBound (p s).words)
    (fun s => by rw [descriptorPayload_length, ← (p s).length_eq, h s])]
  simp only [DescriptorAgrees, attach, StoredPlan.image]

lemma planHeaders_fix_length [NeZero N] (p : (s : Fin n) → StoredPlan (N := N) (M := M) s)
    (c : Fin n → Invocation) (r : Fin n)
    (h : Agreed fun s => (attach (p s) (c s)).planWords) :
    ∀ s, (p s).length.val = (p r).length.val := by
  have hw := (agreed_iff _ fun s => (attach (p s) (c s)).planWords_lt).mp h
  intro s
  have e := congrFun ((hw s).trans (hw r).symm) (4 : Fin 5)
  change countWord (p s).descriptor.words.length = countWord (p r).descriptor.words.length at e
  rw [← (p s).image, ← (p r).image, descriptorPayload_length, descriptorPayload_length,
    ← (p s).length_eq, ← (p r).length_eq, countWord_usize, countWord_usize] at e
  exact e

namespace Header

/-- The operation and the two possible headers produced by the Rust kernels. -/
structure Output where
  op : Std.U32
  operation : Std.U64
  plan : Aeneas.Std.Array Std.U64 5#usize
  first : Aeneas.Std.Array Std.U64 5#usize

def build (a : RankCall) (c : Invocation) (dim grid len : Std.Usize) : Result Output := do
  let op ← operation_code a.collection a.inPlace (decide (a.dir = .inverse))
  let operation ← operation_word op a.timing a.overlap
  let plan ← plan_header_words operation dim grid (some len)
  let first ← if a.collection then
    collection_header_words operation c.sources c.destinations c.family
    else .ok plan
  .ok ⟨op, operation, plan, first⟩

lemma stored_build [NeZero N] {r : Fin n} (p : StoredPlan (N := N) (M := M) r)
    (c : Invocation) (dim grid : Std.Usize) (hn : dim.val = N) (hm : grid.val = M) :
    ∃ out, build (attach p c) c dim grid p.length = .ok out ∧
      plan_header_words out.operation dim grid (some p.length) = .ok out.plan ∧
      out.plan.val.map (·.val) = List.ofFn (attach p c).planWords ∧
      out.first.val.map (·.val) = List.ofFn (attach p c).headerWords := by
  let a := attach p c
  obtain ⟨opcode, operation, hop, hw, hv⟩ := opWord_final a
  obtain ⟨plan, hplan, _, planSpec⟩ := plan_header_words_planWords_final operation dim grid (some p.length)
  have planWords : plan.val.map (·.val) = List.ofFn a.planWords := by
    apply planSpec a hv
    · rw [hn]; simp [a, attach, p.fromConstructor, PlanBuild.descriptor]
    · rw [hm]; simp [a, attach, p.fromConstructor, PlanBuild.descriptor]
    · simp [a, attach, p.length_eq, ← p.image, descriptorPayload_length]
  unfold build
  simp only [show attach p c = a from rfl, hop, hw, hplan, bind_ok]
  by_cases hc : a.collection = true
  · obtain ⟨first, hf, _, firstSpec⟩ := collection_header_words_headerWords_final
      operation c.sources c.destinations c.family
    exact ⟨⟨opcode, operation, plan, first⟩, by simp [hc, hf], hplan, planWords,
      firstSpec a hc hv rfl rfl rfl⟩
  · exact ⟨⟨opcode, operation, plan, plan⟩, by simp [hc], hplan, planWords,
      by simpa [RankCall.headerWords, hc] using planWords⟩

/-- The receiver splits the kernel's five `u64` outputs into the two halves
of the MAX send buffer, just as `pair_complement` does. -/
def accepts (sem : MpiSemantics n) (output : Fin n → Aeneas.Std.Array Std.U64 5#usize)
    (r : Fin n) : Bool :=
  pairedAccepted 5 (sem.allreduceMax (fun s =>
    let data := (output s).val.map (·.val)
    data.map Int.ofNat ++ data.map (fun w => (complement 64 w : Int))) r)

lemma accepts_iff (sem : MpiSemantics n) (output : Fin n → Aeneas.Std.Array Std.U64 5#usize)
    (word : Fin n → Fin 5 → Nat) (h : ∀ s, (output s).val.map (·.val) = List.ofFn (word s))
    (bound : ∀ s i, word s i < 2 ^ 64) (r : Fin n) : accepts sem output r = true ↔ Agreed word := by
  have send : (fun s => let data := (output s).val.map (·.val)
      data.map Int.ofNat ++ data.map (fun w => (complement 64 w : Int))) =
      fun s => paired (word s) := by
    funext s
    simp [h s, paired]
  unfold accepts
  rw [send]
  exact (Agreed_final sem word r bound).2.1

end Header

/-- The header is checked before the variable-size descriptor is sent. -/
noncomputable def descriptorViaWire (sem : MpiSemantics n) [NeZero N]
    (p : (s : Fin n) → StoredPlan (N := N) (M := M) s)
    (header : Fin n → Header.Output) (r : Fin n) :
    PencilSpec.Spec.Fft.DistributedFftExecution.Descriptor := by
  classical
  exact if Header.accepts sem (fun s => (header s).plan) r && decide (payloadAccepts p sem r)
    then .agreed else .mismatch

/-- The descriptor MAX uses the payload carried by the successful build. -/
theorem DescriptorAgrees_final (sem : MpiSemantics n) [NeZero N]
    (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation)
    (dim grid : Std.Usize) (hn : dim.val = N) (hm : grid.val = M) (r : Fin n)
    (gate : Agreed fun s => (attach (p s) (c s)).planWords) :
    ∃ header : Fin n → Header.Output,
      (∀ s, Header.build (attach (p s) (c s)) (c s) dim grid (p s).length = .ok (header s) ∧
        plan_header_words (header s).operation dim grid (some (p s).length) = .ok (header s).plan) ∧
      Header.accepts sem (fun s => (header s).plan) r = true ∧
      (payloadAccepts p sem r ↔ DescriptorAgrees (fun s => attach (p s) (c s))) := by
  choose header hbuild hk hwords _ using fun s => Header.stored_build (p s) (c s) dim grid hn hm
  refine ⟨header, fun s => ⟨hbuild s, hk s⟩, ?_, ?_⟩
  · exact (Header.accepts_iff sem _ _ hwords (fun s => (attach (p s) (c s)).planWords_lt) r).mpr gate
  · exact payloadAccepts_iff p c sem r (planHeaders_fix_length p c r gate)

lemma descriptorViaWire_eq (sem : MpiSemantics n) [NeZero N]
    (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation)
    (header : Fin n → Header.Output) (r : Fin n)
    (hwords : ∀ s, (header s).plan.val.map (·.val) = List.ofFn (attach (p s) (c s)).planWords) :
    descriptorViaWire sem p header r = specDescriptor (fun s => attach (p s) (c s)) := by
  classical
  have hh := Header.accepts_iff sem _ _ hwords (fun s => (attach (p s) (c s)).planWords_lt) r
  by_cases good : Agreed fun s => (attach (p s) (c s)).planWords
  · simp only [descriptorViaWire, hh.mpr good, Bool.true_and, decide_eq_true_eq, specDescriptor,
      good, not_true_eq_false, ↓reduceIte]
    rw [payloadAccepts_iff p c sem r (planHeaders_fix_length p c r good)]
    split_ifs <;> rfl
  · have bad : Header.accepts sem (fun s => (header s).plan) r = false := by
      simpa using mt hh.mp good
    simp [descriptorViaWire, specDescriptor, good, bad]

/-- `agree_execution_descriptor_ref`: its result includes both the extracted
plan header and the subsequent MAX loop over the stored descriptor. -/
theorem specDescriptor_final (sem : MpiSemantics n) [NeZero N]
    (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation)
    (dim grid : Std.Usize) (hn : dim.val = N) (hm : grid.val = M) (r : Fin n) :
    ∃ header : Fin n → Header.Output,
      (∀ s, Header.build (attach (p s) (c s)) (c s) dim grid (p s).length = .ok (header s) ∧
        plan_header_words (header s).operation dim grid (some (p s).length) = .ok (header s).plan) ∧
      descriptorViaWire sem p header r = specDescriptor (fun s => attach (p s) (c s)) := by
  choose header hbuild hk hwords _ using fun s => Header.stored_build (p s) (c s) dim grid hn hm
  exact ⟨header, fun s => ⟨hbuild s, hk s⟩, descriptorViaWire_eq sem p c header r hwords⟩

end PencilSpec.Impl.RunEntryWire
