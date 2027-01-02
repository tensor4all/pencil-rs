import PencilSpec.Algorithm.Array.TransposePreflight
import PencilSpec.Impl.Fft.FftRoute.Descriptor
import PencilSpec.Impl.Fft.PlanBuildAgreement
import PencilSpec.Impl.Fft.PlanBuildGates

/-! `build_core` is composed in source order. The constructor's descriptor is
not abstracted to a success bit: its payload below is the `fill_descriptor`
word image. Native allocation, `Count::try_from`, and nested transpose
construction remain named local observations; MPI reductions use
`MpiSemantics`. -/
namespace PencilSpec.Impl.Fft.PlanBuildCore

open Aeneas Aeneas.Std Result Finset
open PencilSpec.Algorithm (MpiSemantics)
open PencilSpec.Algorithm.Array.TransposePreflight (wordEqual_iff)
open PencilSpec.Algorithm.Fft.PlanBuild
open PencilSpec.Algorithm.Fft.PlanRequest (Request)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.UnifiedBuildRoute (RouteParts)
open PencilSpec.Impl.Fft.PlanBuildAgreement
open PencilSpec.Impl.Fft.PlanBuildGates (checkGatesViaWire checkGatesViaWire_eq)
open PencilSpec.Impl.Fft.FftRoute.Descriptor
  (descriptor_len_fit descriptor_len_storage_fit)
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Spec.Fft.DistributedFft (Provider)
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry (countWord countWord_inj)

local notation "FftError" => PencilSpec.Spec.Fft.DistributedFft.Error

variable {n N M : Nat} [NeZero n] [NeZero N]

local instance (calls : Fin n → Call N M) (operation : Nat) :
    Decidable (HeaderAgreesOp calls operation) := by
  unfold HeaderAgreesOp
  infer_instance

/-- The `u64` words produced by `fill_descriptor`, in the order consumed by
`collective_descriptor`/`agree_words`. -/
def descriptorPayload (words : Slice Std.U64) : List Nat :=
  words.val.map (·.val)

/-- One lane of `agree_words`: MAX of the word must equal the complement of
MAX of its complements. The source performs this check chunk by chunk with a
64-word cap; this predicate records the exact per-lane decision. -/
abbrev descriptorLaneAgrees (payload : Fin n → List Nat) (i : Nat) : Prop :=
  PencilSpec.Algorithm.Array.TransposePreflight.wordEqual (k := n) payload i

/-- Once `collective_descriptor`'s readiness gate has admitted every rank,
`agree_words` accepts exactly a single common descriptor payload. -/
theorem descriptorWords_agree_iff (payload : Fin n → List Nat)
    (bounded : ∀ s, ∀ w ∈ payload s, w < 2 ^ 64)
    (sameLength : ∀ s, (payload s).length = (payload 0).length) :
    (∀ i < (payload 0).length, descriptorLaneAgrees payload i) ↔
      ∀ s, payload s = payload 0 := by
  constructor
  · intro lanes s
    apply List.ext_getElem (sameLength s)
    intro i hi hs
    have lane := (wordEqual_iff payload bounded i).mp (lanes i hs) s 0
    simpa [List.getD, List.getElem?_eq_getElem hi,
      List.getElem?_eq_getElem hs] using lane
  · intro same i hi
    exact (wordEqual_iff payload bounded i).mpr fun s t => by
      rw [same s, same t]

/-- The readiness predicate checked by `collective_descriptor`: the descriptor
exists, its length equals the checked expected length, and that length converts
to MPI `Count`. `countFits` is the named result of `Count::try_from`. -/
def descriptorReady (built : Option (List Nat)) (expected : Option Nat)
    (countFits : Bool) : Bool :=
  match built, expected with
  | some words, some len => decide (words.length = len) && countFits
  | _, _ => false

/-- A successful descriptor gate leaves the exact payload length available for
all later MAX chunks. -/
lemma descriptorReady_payload_length {built : Option (List Nat)} {expected : Option Nat}
    {countFits : Bool} {len : Nat} {words : List Nat}
    (ready : descriptorReady built expected countFits = true)
    (hbuilt : built = some words) (hexpected : expected = some len) :
    words.length = len ∧ countFits = true := by
  rw [hbuilt, hexpected] at ready
  simp only [descriptorReady, Bool.and_eq_true, decide_eq_true_eq] at ready
  exact ready

/-- Number of nonempty `agree_words` chunks (`WORD_CHUNK = 64`). -/
def descriptorChunkCount (len : Nat) : Nat := (len + 63) / 64

/-- The final chunk is shorter; every earlier chunk has 64 words. -/
def descriptorChunkSize (len chunk : Nat) : Nat := min 64 (len - 64 * chunk)

/-- One actual `agree_words` MAX: the chunk's words followed by their 64-bit
complements, reduced lane-wise by `MpiSemantics.allreduceMax`. -/
noncomputable def descriptorChunkWire (sem : MpiSemantics n) (payload : Fin n → List Nat)
    (len chunk : Nat) (r : Fin n) : Bool := by
  classical
  let lanes := descriptorChunkSize len chunk
  let words : Fin n → Fin lanes → Nat := fun s i => (payload s).getD (64 * chunk + i.val) 0
  exact pairedAccepted lanes (sem.allreduceMax (fun s => paired (words s)) r)

/-- Every chunk's checked lanes are exactly its interval in the descriptor. -/
def descriptorChunksAgree (sem : MpiSemantics n) (payload : Fin n → List Nat)
    (len : Nat) (r : Fin n) : Prop :=
  ∀ chunk < descriptorChunkCount len, descriptorChunkWire sem payload len chunk r = true

private lemma descriptorChunkCover (len : Nat) (P : Nat → Prop) :
    (∀ chunk < descriptorChunkCount len,
      ∀ i : Fin (descriptorChunkSize len chunk), P (64 * chunk + i.val)) ↔
    ∀ i < len, P i := by
  constructor
  · intro chunks i hi
    let chunk := i / 64
    let lane := i % 64
    have hchunk : chunk < descriptorChunkCount len := by
      dsimp [chunk, descriptorChunkCount]
      omega
    have hlane : lane < descriptorChunkSize len chunk := by
      dsimp [chunk, lane, descriptorChunkSize]
      omega
    have hindex : 64 * chunk + lane = i := by
      dsimp [chunk, lane]
      omega
    rw [← hindex]
    exact chunks chunk hchunk ⟨lane, hlane⟩
  · intro words chunk hchunk i
    apply words
    have hi : i.val < descriptorChunkSize len chunk := i.isLt
    dsimp [descriptorChunkSize] at hi
    omega

/-- One chunk's reduced MAX buffer is accepted exactly when each lane is
`wordEqual`; this is the actual paired/complemented MAX buffer shape. -/
private theorem descriptorChunkWire_eq (sem : MpiSemantics n) (payload : Fin n → List Nat)
    (len chunk : Nat) (r : Fin n) :
    descriptorChunkWire sem payload len chunk r = decide
      (∀ i : Fin (descriptorChunkSize len chunk),
        descriptorLaneAgrees payload (64 * chunk + i.val)) := by
  let lanes := descriptorChunkSize len chunk
  let words : Fin n → Fin lanes → Nat := fun s i =>
    (payload s).getD (64 * chunk + i.val) 0
  change pairedAccepted lanes (sem.allreduceMax (fun s => paired (words s)) r) = decide
    (∀ i : Fin (descriptorChunkSize len chunk),
      descriptorLaneAgrees payload (64 * chunk + i.val))
  rw [pairedMax sem words r _ rfl]
  apply decide_eq_decide.mpr
  apply forall_congr'
  intro i
  change (univ.sup' univ_nonempty (fun s => words s i) =
      PencilSpec.Algorithm.Array.Preflight.complement 64
        (univ.sup' univ_nonempty (fun s =>
          PencilSpec.Algorithm.Array.Preflight.complement 64 (words s i))) ↔
    PencilSpec.Algorithm.Array.TransposePreflight.wordEqual payload (64 * chunk + i.val))
  exact eq_comm

/-- The chunked MAX protocol accepts exactly when all rank payloads match.
`wordEqual_iff` discharges each lane; `descriptorChunkCover` joins the 64-word
chunks without assuming a successful descriptor on an earlier rejection path. -/
theorem descriptorChunksAgree_iff (sem : MpiSemantics n) (payload : Fin n → List Nat)
    (len : Nat) (r : Fin n)
    (bounded : ∀ s, ∀ w ∈ payload s, w < 2 ^ 64)
    (sameLength : ∀ s, (payload s).length = len) :
    descriptorChunksAgree sem payload len r ↔ ∀ s, payload s = payload 0 := by
  have chunks : descriptorChunksAgree sem payload len r ↔
      ∀ chunk < descriptorChunkCount len,
        ∀ i : Fin (descriptorChunkSize len chunk),
          descriptorLaneAgrees payload (64 * chunk + i.val) := by
    unfold descriptorChunksAgree
    constructor
    · intro h chunk hc i
      have wire := h chunk hc
      rw [descriptorChunkWire_eq sem payload len chunk r] at wire
      exact (decide_eq_true_eq.mp wire) i
    · intro h chunk hc
      rw [descriptorChunkWire_eq]
      exact decide_eq_true_eq.mpr (h chunk hc)
  have sameLength' : ∀ s, (payload s).length = (payload 0).length := by
    intro s
    rw [sameLength s, sameLength 0]
  constructor
  · intro h
    have lanes : ∀ i < len, descriptorLaneAgrees payload i :=
      (descriptorChunkCover len _).mp (chunks.mp h)
    have lanes' : ∀ i < (payload 0).length, descriptorLaneAgrees payload i := by
      intro i hi
      exact lanes i ((sameLength 0) ▸ hi)
    exact (descriptorWords_agree_iff payload bounded sameLength').mp lanes'
  · intro same
    have lanes' : ∀ i < (payload 0).length, descriptorLaneAgrees payload i :=
      (descriptorWords_agree_iff payload bounded sameLength').mpr same
    have lanes : ∀ i < len, descriptorLaneAgrees payload i := by
      intro i hi
      exact lanes' i ((sameLength 0).symm ▸ hi)
    exact chunks.mpr ((descriptorChunkCover len _).mpr lanes)

/-- The actual five-word plan/preparation header MAX. `paired` constructs the
word/complement lanes passed by `agree_words`; the returned error is the
model's shared descriptor mismatch. -/
def planHeaderViaMax (sem : MpiSemantics n)
    (op : Std.U64) (dim grid : Std.Usize) (len : Fin n → Option Std.Usize)
    (r : Fin n) : Result (Except FftError Unit) :=
  ok (if pairedAccepted 5
      (sem.allreduceMax (fun s => paired (headerWords op dim grid (len s))) r) then
    .ok () else .error .otherPreflight)

omit [NeZero N] in
lemma planHeaderViaMax_eq (sem : MpiSemantics n) (calls : Fin n → Call N M)
    (op : Std.U64) (dim grid : Std.Usize) (len : Fin n → Option Std.Usize)
    (hdim : dim.val = N) (hgrid : grid.val = M)
    (hlen : ∀ s, ((len s).map fun v => countWord v.val).getD (2 ^ 64 - 1) =
      countWord (2 * N + M + (calls s).extra.length + 13)) (r : Fin n) :
    (∃ header : Fin n → Aeneas.Std.Array Std.U64 5#usize,
      ∀ s, plan_header_words op dim grid (len s) = ok (header s) ∧
        (header s).val.map (·.val) = List.ofFn (headerWords op dim grid (len s))) ∧
    planHeaderViaMax sem op dim grid len r =
      ok (if HeaderAgreesOp calls op.val then (.ok () : Except FftError Unit)
        else .error .otherPreflight) := by
  classical
  obtain ⟨header, hw, hmax⟩ := HeaderAgreesOp_final sem calls op dim grid len hdim hgrid hlen r
  refine ⟨⟨header, hw⟩, ?_⟩
  unfold planHeaderViaMax
  apply congrArg ok
  exact hmax _ rfl

/-- The local readiness bit sent by `collective_descriptor`: a successful
`build_descriptor`, exact expected length, and `Count::try_from(len).is_ok()`. -/
def descriptorReadyResult (built : Fin n → Option (List Nat))
    (expected : Fin n → Option Nat) (countFits : Fin n → Bool) (s : Fin n) :
    Except FftError Unit :=
  if descriptorReady (built s) (expected s) (countFits s) then .ok ()
  else .error .otherPreflight

/-- `collective_descriptor` after its local results exist. The payload MAX loop
is entered only after the readiness MIN has passed, preserving early returns. -/
noncomputable def descriptorStageViaWire (sem : MpiSemantics n)
    (built : Fin n → Option (List Nat)) (expected : Fin n → Option Nat)
    (countFits : Fin n → Bool) (r : Fin n) : Result (Except FftError Unit) := by
  classical
  exact do
    let ready ← agreeViaMin sem (descriptorReadyResult built expected countFits) r
    match ready with
    | .error e => ok (.error e)
    | .ok () =>
      let payload := fun s => (built s).getD []
      let len := (payload r).length
      ok (if descriptorChunksAgree sem payload len r then .ok () else .error .otherPreflight)

private lemma descriptorReadyAgreeViaMin (sem : MpiSemantics n)
    (built : Fin n → Option (List Nat)) (expected : Fin n → Option Nat)
    (countFits : Fin n → Bool) (r : Fin n) :
    agreeViaMin sem (descriptorReadyResult built expected countFits) r =
      ok (if ∀ s, descriptorReady (built s) (expected s) (countFits s) = true then
        (.ok () : Except FftError Unit) else .error .otherPreflight) := by
  rw [agreeViaMin_eq]
  by_cases all : ∀ s, descriptorReady (built s) (expected s) (countFits s) = true
  · have good : ∀ s, ∃ u, descriptorReadyResult built expected countFits s = .ok u := by
      intro s
      refine ⟨(), ?_⟩
      simp [descriptorReadyResult, all s]
    rw [agreeResult_all good]
    simp [all, descriptorReadyResult]
  · have bad : ∃ s e, descriptorReadyResult built expected countFits s = .error e := by
      by_contra noBad
      apply all
      intro s
      cases h : descriptorReady (built s) (expected s) (countFits s) with
      | false => exact False.elim (noBad ⟨s, .otherPreflight, by simp [descriptorReadyResult, h]⟩)
      | true => rfl
    rw [agreeResult_error bad r]
    cases h : descriptorReady (built r) (expected r) (countFits r) <;>
      simp [descriptorReadyResult, h, all]

omit [NeZero N] in
/-- `collective_descriptor`'s readiness MIN and then its chunked MAX, in source
order. Header agreement plus successful `Count` checks pin the descriptor
lengths before the payload comparison. -/
lemma descriptorStageViaWire_eq (sem : MpiSemantics n) (calls : Fin n → Call N M)
    (built : Fin n → Option (List Nat)) (expected : Fin n → Option Nat)
    (countFits : Fin n → Bool) (r : Fin n)
    (header : HeaderAgrees calls)
    (expectedWords : ∀ s, ∃ len, expected s = some len ∧
      len = 2 * N + M + (calls s).extra.length + 13)
    (builtLength : ∀ s words len, built s = some words → expected s = some len →
      words.length = len)
    (countBound : ∀ s len, expected s = some len → countFits s = true → len < 2 ^ 31)
    (payloadBound : ∀ s (w : Nat), w ∈ (built s).getD [] → w < 2 ^ 64) :
    descriptorStageViaWire sem built expected countFits r =
      ok (if ∀ s, descriptorReady (built s) (expected s) (countFits s) = true then
        if ∀ s, (built s).getD [] = (built 0).getD [] then
          (.ok () : Except FftError Unit)
        else .error .otherPreflight
      else .error .otherPreflight) := by
  classical
  unfold descriptorStageViaWire
  rw [descriptorReadyAgreeViaMin]
  by_cases ready : ∀ s, descriptorReady (built s) (expected s) (countFits s) = true
  · let payload := fun s => (built s).getD []
    have facts (s : Fin n) : ∃ words l, built s = some words ∧ expected s = some l ∧
        words.length = l ∧ countFits s = true := by
      cases hb : built s with
      | none =>
        have hr := ready s
        simp [descriptorReady, hb] at hr
      | some words =>
        cases he : expected s with
        | none =>
          have hr := ready s
          simp [descriptorReady, hb, he] at hr
        | some l =>
          have hr := ready s
          simp only [descriptorReady, hb, he, Bool.and_eq_true, decide_eq_true_eq] at hr
          exact ⟨words, l, rfl, rfl, builtLength s words l hb he, hr.2⟩
    have sameFormula (s : Fin n) :
        2 * N + M + (calls s).extra.length + 13 =
          2 * N + M + (calls 0).extra.length + 13 := by
      obtain ⟨ls, hls, hfs⟩ := expectedWords s
      obtain ⟨l0, hl0, hf0⟩ := expectedWords 0
      obtain ⟨_, _, _, _, _, hcountS⟩ := facts s
      obtain ⟨_, _, _, _, _, hcount0⟩ := facts 0
      have hword := (headerAgrees_iff calls).mp header s
      have hslt := countBound s ls hls hcountS
      have h0lt := countBound 0 l0 hl0 hcount0
      exact countWord_inj (by omega) (by omega) hword
    have payloadLength (s : Fin n) : (payload s).length =
        2 * N + M + (calls 0).extra.length + 13 := by
      obtain ⟨words, l, hb, he, _, _⟩ := facts s
      obtain ⟨l', he', hf⟩ := expectedWords s
      have hl : l = l' := Option.some.inj (he.symm.trans he')
      rw [show payload s = words by simp [payload, hb]]
      rw [builtLength s words l hb he, hl, hf, sameFormula s]
    have chunks : descriptorChunksAgree sem payload (payload r).length r ↔
        ∀ s, payload s = payload 0 := by
      rw [payloadLength r]
      exact descriptorChunksAgree_iff sem payload
        (2 * N + M + (calls 0).extra.length + 13) r payloadBound payloadLength
    simp [ready, payload, chunks, Aeneas.Std.bind_ok]
  · simp [ready, Aeneas.Std.bind_ok]

/-- The optional words actually built for each request. Before the resolve MIN
passes these values are never read by `buildCoreViaWire`. -/
def builtPayloads (built : Fin n → Option (Slice Std.U64)) : Fin n → Option (List Nat) :=
  fun s => (built s).map descriptorPayload

/-- `build_core` as a staged Aeneas result. Every continuation is entered only
when the preceding source operation returns successfully. -/
noncomputable def buildCoreViaWire (sem : MpiSemantics n) (calls : Fin n → Call N M)
    (res : Resources n) (dim grid : Std.Usize) (expected : Fin n → Option Std.Usize)
    (built : Fin n → Option (Slice Std.U64)) (countFits : Fin n → Bool) (r : Fin n) :
    Result (Except FftError (Request N × RouteParts N M × List Nat × Provider)) := by
  classical
  exact do
    let firstHeader ← planHeaderViaMax sem 138#u64 dim grid expected r
    match firstHeader with
    | .error e => ok (.error e)
    | .ok () =>
      let resolved ← agreeViaMin sem (fun s => (calls s).resolve) r
      match resolved with
      | .error e => ok (.error e)
      | .ok q =>
        let descriptorCheck ← descriptorStageViaWire sem (builtPayloads built)
          (fun s => (expected s).map (·.val)) countFits r
        match descriptorCheck with
        | .error e => ok (.error e)
        | .ok () =>
          let route ← agreeViaMin sem (fun s => rankRoute calls res s) r
          match route with
          | .error e => ok (.error e)
          | .ok parts =>
            let prepareHeader ← planHeaderViaMax sem 139#u64 dim grid expected r
            match prepareHeader with
            | .error e => ok (.error e)
            | .ok () =>
              let prepared ← agreeViaMin sem (fun s =>
                rankPrepare calls { res with usizeMax := Usize.max } s) r
              match prepared with
              | .error e => ok (.error e)
              | .ok _ =>
                let initialLayouts ← agreeViaMin sem (fun s =>
                  match res.initialLayouts s with
                  | some e => (Except.error e : Except FftError Unit)
                  | none => .ok ()) r
                match initialLayouts with
                | .error e => ok (.error e)
                | .ok _ =>
                  let initialVec ← agreeViaMin sem (fun s =>
                    match res.initialVec s with
                    | some e => (Except.error e : Except FftError Unit)
                    | none => .ok ()) r
                  match initialVec with
                  | .error e => ok (.error e)
                  | .ok _ =>
                    let initialGates ← checkGatesViaWire sem calls res r
                      (transitionEvents 0 1)
                    match initialGates with
                    | .error e => ok (.error e)
                    | .ok _ =>
                      let transitionLayouts ← agreeViaMin sem (fun s =>
                        match res.transitionLayouts s with
                        | some e => (Except.error e : Except FftError Unit)
                        | none => .ok ()) r
                      match transitionLayouts with
                      | .error e => ok (.error e)
                      | .ok _ =>
                        let routeVec ← agreeViaMin sem (fun s =>
                          match res.routeVec s with
                          | some e => (Except.error e : Except FftError Unit)
                          | none => .ok ()) r
                        match routeVec with
                        | .error e => ok (.error e)
                        | .ok _ =>
                          let laterGates ← checkGatesViaWire sem calls res r
                            (transitionEvents 1 (maxTransitionSlots calls res - 1))
                          match laterGates with
                          | .error e => ok (.error e)
                          | .ok _ =>
                            ok (.ok (q.1, parts, (builtPayloads built r).getD [], q.2))

lemma descriptorPayload_length (words : Slice Std.U64) :
    (descriptorPayload words).length = words.length := by
  simp [descriptorPayload, Slice.length]

lemma descriptorPayload_wordBound (words : Slice Std.U64) :
    ∀ w ∈ descriptorPayload words, w < 2 ^ 64 := by
  intro w hw
  obtain ⟨word, hword, rfl⟩ := List.mem_map.mp hw
  exact word.hBounds

omit [NeZero N] in
/-- The descriptor phase in `buildCoreViaWire` is the model's descriptor
branch. `filled` is rank-local evidence from `fill_descriptor_descriptor_final`;
it is demanded only after every rank's resolve result is successful. -/
lemma descriptorStage_model_eq (sem : MpiSemantics n) (calls : Fin n → Call N M)
    (res : Resources n) (expected : Fin n → Option Std.Usize)
    (built : Fin n → Option (Slice Std.U64)) (countFits : Fin n → Bool) (r : Fin n)
    (header : HeaderAgrees calls)
    (allResolved : ∀ s, ∃ qb, (calls s).resolve = .ok qb)
    (expectedWords : ∀ s, ∃ len, expected s = some len ∧
      len.val = 2 * N + M + (calls s).extra.length + 13)
    (countBound : ∀ s len, expected s = some len → countFits s = true → len.val < 2 ^ 31)
    (countResource : ∀ s, countFits s = res.descriptor s)
    (filled : ∀ s q b, (calls s).resolve = .ok (q, b) →
      ∃ words, built s = some words ∧
        descriptorPayload words = (descriptor (calls s) q b).words) :
    descriptorStageViaWire sem (builtPayloads built)
      (fun s => (expected s).map (·.val)) countFits r =
      ok (if ∀ s, res.descriptor s then
        if ∀ s, ((calls s).resolve.map fun q => (descriptor (calls s) q.1 q.2).words) =
            (calls 0).resolve.map fun q => (descriptor (calls 0) q.1 q.2).words then
          (.ok () : Except FftError Unit)
        else .error .otherPreflight
      else .error .otherPreflight) := by
  classical
  have expectedWords' (s : Fin n) : ∃ len,
      ((expected s).map (·.val)) = some len ∧
        len = 2 * N + M + (calls s).extra.length + 13 := by
    obtain ⟨len, hlen, hformula⟩ := expectedWords s
    exact ⟨len.val, by simp [hlen], hformula⟩
  have payloadBound (s : Fin n) (w : Nat) (hw : w ∈ (builtPayloads built s).getD []) :
      w < 2 ^ 64 := by
    cases hb : built s with
    | none => simp [builtPayloads, hb] at hw
    | some words =>
      have hb' : builtPayloads built s = some (descriptorPayload words) := by
        simp [builtPayloads, hb]
      have hw' : w ∈ descriptorPayload words := by
        simpa [hb'] using hw
      exact descriptorPayload_wordBound words w hw'
  have builtLength : ∀ s words len, builtPayloads built s = some words →
      (expected s).map (·.val) = some len → words.length = len := by
    intro s words len hb he
    obtain ⟨qb, hresolve⟩ := allResolved s
    obtain ⟨q, b⟩ := qb
    obtain ⟨actual, hactual, hwords⟩ := filled s q b hresolve
    cases hbuilt : built s with
    | none => simp [builtPayloads, hbuilt] at hb
    | some slice =>
      have hslice : slice = actual := by
        rw [hbuilt] at hactual
        exact Option.some.inj hactual
      subst actual
      have hwordsEq : words = descriptorPayload slice := by
        simpa [builtPayloads, hbuilt] using hb.symm
      have hdescLen := congrArg List.length hwords
      rw [descriptor_words_length] at hdescLen
      obtain ⟨want, hExpected, hFormula⟩ := expectedWords s
      have hVal : want.val = len := by
        have h := he
        simp only [hExpected, Option.map_some] at h
        exact Option.some.inj h
      have hmodelLen : ((descriptor (calls s) q b).words).length =
          2 * N + M + (calls s).extra.length + 13 := by
        rw [← hwords]
        exact hdescLen
      have hsliceLen : (descriptor (calls s) q b).words.length = len := by
        have hFormulaVal :
            2 * N + M + (calls s).extra.length + 13 = len := hFormula.symm.trans hVal
        rw [hmodelLen, hFormulaVal]
      exact (congrArg List.length (hwordsEq.trans hwords)).trans hsliceLen
  have readyEq (s : Fin n) :
      descriptorReady (builtPayloads built s) ((expected s).map (·.val)) (countFits s) =
        res.descriptor s := by
    obtain ⟨qb, hresolve⟩ := allResolved s
    obtain ⟨q, b⟩ := qb
    obtain ⟨actual, hactual, hwords⟩ := filled s q b hresolve
    obtain ⟨len, hExpected, hFormula⟩ := expectedWords s
    have hBuilt : builtPayloads built s = some (descriptor (calls s) q b).words := by
      simp [builtPayloads, hactual, hwords]
    have hLen : ((descriptor (calls s) q b).words).length = len.val := by
      rw [descriptor_words_length, hFormula]
    simp [descriptorReady, hBuilt, hExpected, countResource s, hLen]
  have wordsEq :
      (∀ s, (builtPayloads built s).getD [] = (builtPayloads built 0).getD []) ↔
      ∀ s, ((calls s).resolve.map fun q => (descriptor (calls s) q.1 q.2).words) =
        (calls 0).resolve.map fun q => (descriptor (calls 0) q.1 q.2).words := by
    constructor
    · intro same s
      obtain ⟨qb, hresolve⟩ := allResolved s
      obtain ⟨q, b⟩ := qb
      obtain ⟨q0b, hresolve0⟩ := allResolved 0
      obtain ⟨q0, b0⟩ := q0b
      have hs := same s
      obtain ⟨actual, hactual, hwords⟩ := filled s q b hresolve
      obtain ⟨actual0, hactual0, hwords0⟩ := filled 0 q0 b0 hresolve0
      have hactuals : (builtPayloads built s).getD [] = (descriptor (calls s) q b).words := by
        simp [builtPayloads, hactual, hwords]
      have hactual0s : (builtPayloads built 0).getD [] =
          (descriptor (calls 0) q0 b0).words := by simp [builtPayloads, hactual0, hwords0]
      rw [hactuals, hactual0s] at hs
      rw [hresolve, hresolve0]
      change Except.ok ((descriptor (calls s) q b).words) =
        Except.ok ((descriptor (calls 0) q0 b0).words)
      exact congrArg (Except.ok : List Nat → Except FftError (List Nat)) hs
    · intro same s
      obtain ⟨qb, hresolve⟩ := allResolved s
      obtain ⟨q, b⟩ := qb
      obtain ⟨q0b, hresolve0⟩ := allResolved 0
      obtain ⟨q0, b0⟩ := q0b
      have hs := same s
      have hmodel : (descriptor (calls s) q b).words =
          (descriptor (calls 0) q0 b0).words := by
        rw [hresolve, hresolve0] at hs
        change Except.ok ((descriptor (calls s) q b).words) =
          Except.ok ((descriptor (calls 0) q0 b0).words) at hs
        exact Except.ok.inj hs
      obtain ⟨actual, hactual, hwords⟩ := filled s q b hresolve
      obtain ⟨actual0, hactual0, hwords0⟩ := filled 0 q0 b0 hresolve0
      have hactuals : (builtPayloads built s).getD [] = (descriptor (calls s) q b).words := by
        simp [builtPayloads, hactual, hwords]
      have hactual0s : (builtPayloads built 0).getD [] =
          (descriptor (calls 0) q0 b0).words := by simp [builtPayloads, hactual0, hwords0]
      rw [hactuals, hactual0s, hmodel]
  have finalDescriptor := descriptorStageViaWire_eq sem calls (builtPayloads built)
    (fun s => (expected s).map (·.val)) countFits r header expectedWords' builtLength
    (fun s len he hc => by
      cases hExpected : expected s with
      | none => simp [hExpected] at he
      | some want =>
        have hVal : want.val = len := by
          simpa [hExpected] using he
        have hcount := countBound s want hExpected hc
        omega)
    payloadBound
  rw [finalDescriptor]
  simp only [readyEq, wordsEq]

omit [NeZero n] in
/-- The descriptor length is known before the first collective. It fits on
both supported pointer widths from the storage bounds of the fixed `Pencil`
shape/decomposition arrays and the rank-local `ExtraShape` array. -/
lemma descriptorLength_from_storage (dim grid : Std.Usize)
    (extraRank : Fin n → Std.Usize) (expected : Fin n → Option Std.Usize)
    (pencilStorage : (dim.val + grid.val) * (System.Platform.numBits / 8) ≤ Isize.max.toNat)
    (extraStorage : ∀ s, (extraRank s).val * (System.Platform.numBits / 8) ≤ Isize.max.toNat)
    (run : ∀ s, descriptor_len dim grid (extraRank s) = ok (expected s)) :
    ∀ s, ∃ len, expected s = some len ∧
      len.val = 2 * dim.val + grid.val + (extraRank s).val + 13 := by
  intro s
  have fit := descriptor_len_storage_fit dim.val grid.val (extraRank s).val
    pencilStorage (extraStorage s)
  obtain ⟨len, hlen, hval⟩ := descriptor_len_fit dim grid (extraRank s) fit
  have same : ok (expected s) = ok (some len) := (run s).symm.trans hlen
  rw [Aeneas.Std.Result.ok.injEq] at same
  exact ⟨len, same, hval⟩

/-- Full `build_core` result refinement. `filled` is the local continuation
obtained from `fill_descriptor_descriptor_final`; no descriptor buffer fact is
required unless the fixed header and every rank's resolve MIN have passed.
`countFits` is the named `Count::try_from` observation, with its exact `i32`
range supplied at that local boundary. The fixed type parameters `N` and `M`
are shared by all calls (F18); unknown providers stay outside `Provider` and
are rejected by `build_core_resolve_final`. -/
theorem buildCore_final (sem : MpiSemantics n) (calls : Fin n → Call N M)
    (res : Resources n) (r : Fin n)
    (dim grid : Std.Usize) (extraRank : Fin n → Std.Usize)
    (expected : Fin n → Option Std.Usize) (built : Fin n → Option (Slice Std.U64))
    (countFits : Fin n → Bool)
    (hdim : dim.val = N) (hgrid : grid.val = M)
    (hextra : ∀ s, (extraRank s).val = (calls s).extra.length)
    (pencilStorage : (dim.val + grid.val) * (System.Platform.numBits / 8) ≤ Isize.max.toNat)
    (extraStorage : ∀ s, (extraRank s).val * (System.Platform.numBits / 8) ≤ Isize.max.toNat)
    (descriptorLenRun : ∀ s, descriptor_len dim grid (extraRank s) = ok (expected s))
    (countFitsExact : HeaderAgrees calls →
      (∀ s, ∃ qb, (calls s).resolve = .ok qb) →
      ∀ s len, expected s = some len →
        (countFits s = true ↔ len.val < 2 ^ 31))
    (countResource : HeaderAgrees calls →
      (∀ s, ∃ qb, (calls s).resolve = .ok qb) →
      ∀ s, countFits s = res.descriptor s)
    (filled : HeaderAgrees calls → ∀ s q b, (calls s).resolve = .ok (q, b) →
      ∃ words, built s = some words ∧
        descriptorPayload words = (descriptor (calls s) q b).words)
    (hwidth : res.usizeMax = Usize.max) :
    buildCoreViaWire sem calls res dim grid expected built countFits r =
      ok ((buildCore calls res r).map fun (q, parts, d, b) => (q, parts, d.words, b)) := by
  have expectedModel (s : Fin n) : ∃ len, expected s = some len ∧
      len.val = 2 * N + M + (calls s).extra.length + 13 := by
    obtain ⟨len, hlen, hvalue⟩ := descriptorLength_from_storage dim grid extraRank expected
      pencilStorage extraStorage descriptorLenRun s
    exact ⟨len, hlen, by simpa [hdim, hgrid, hextra s] using hvalue⟩
  have headerLength (s : Fin n) :
      ((expected s).map fun len => countWord len.val).getD (2 ^ 64 - 1) =
        countWord (2 * N + M + (calls s).extra.length + 13) := by
    obtain ⟨len, hlen, hvalue⟩ := expectedModel s
    rw [hlen]
    simp only [Option.map_some, Option.getD_some]
    exact congrArg countWord hvalue
  have firstHeaderRaw := (planHeaderViaMax_eq sem calls 138#u64 dim grid expected
      hdim hgrid headerLength r).2
  have op138val : (138#u64).val = 138 := by norm_num
  have firstHeaderAt := firstHeaderRaw
  rw [op138val] at firstHeaderAt
  have secondHeaderRaw := (planHeaderViaMax_eq sem calls 139#u64 dim grid expected
      hdim hgrid headerLength r).2
  have op139val : (139#u64).val = 139 := by norm_num
  have secondHeaderAt := secondHeaderRaw
  rw [op139val] at secondHeaderAt
  have h139 : HeaderAgreesOp calls 139 ↔ HeaderAgrees calls := by
    simpa [HeaderAgrees] using
      (headerAgreesOp_congr calls (by norm_num) (by norm_num))
  by_cases header : HeaderAgrees calls
  · have h138 : HeaderAgreesOp calls 138 := by
      simpa [HeaderAgrees] using header
    have h139True : HeaderAgreesOp calls 139 := h139.mpr header
    have firstHeaderOk : planHeaderViaMax sem 138#u64 dim grid expected r =
        ok (.ok ()) := by
      rw [firstHeaderAt]
      simp [h138]
    have secondHeaderOk : planHeaderViaMax sem 139#u64 dim grid expected r =
        ok (.ok ()) := by
      rw [secondHeaderAt]
      simp [h139True]
    have resolveWire := agreeViaMin_eq sem (fun s => (calls s).resolve) r
    have routeWire := agreeViaMin_eq sem (fun s => rankRoute calls res s) r
    have resourcesAtTargetWidth : { res with usizeMax := Usize.max } = res := by
      cases res
      simp_all
    have prepareWire : agreeViaMin sem
        (fun s => rankPrepare calls { res with usizeMax := Usize.max } s) r =
        ok (agreeResult (fun s => rankPrepare calls res s) r) := by
      rw [agreeViaMin_eq, resourcesAtTargetWidth]
    have initialLayoutsWire : agreeViaMin sem (fun s =>
        match res.initialLayouts s with
        | some e => (Except.error e : Except FftError Unit)
        | none => .ok ()) r = ok (agreeFault res.initialLayouts r) := by
      rw [agreeViaMin_eq]
      rfl
    have initialVecWire : agreeViaMin sem (fun s =>
        match res.initialVec s with
        | some e => (Except.error e : Except FftError Unit)
        | none => .ok ()) r = ok (agreeFault res.initialVec r) := by
      rw [agreeViaMin_eq]
      rfl
    have transitionLayoutsWire : agreeViaMin sem (fun s =>
        match res.transitionLayouts s with
        | some e => (Except.error e : Except FftError Unit)
        | none => .ok ()) r = ok (agreeFault res.transitionLayouts r) := by
      rw [agreeViaMin_eq]
      rfl
    have routeVecWire : agreeViaMin sem (fun s =>
        match res.routeVec s with
        | some e => (Except.error e : Except FftError Unit)
        | none => .ok ()) r = ok (agreeFault res.routeVec r) := by
      rw [agreeViaMin_eq]
      rfl
    have initialGatesWire := checkGatesViaWire_eq sem calls res r (transitionEvents 0 1)
    have laterGatesWire := checkGatesViaWire_eq sem calls res r
      (transitionEvents 1 (maxTransitionSlots calls res - 1))
    cases resolveHere : agreeResult (fun s => (calls s).resolve) r with
    | error e =>
      simp [buildCoreViaWire, buildCore, firstHeaderOk, resolveWire, resolveHere,
        header, Except.bind, Except.map]
    | ok qb =>
      obtain ⟨q, b⟩ := qb
      have resolveAll :=
        (agreeResult_ok (fun s => (calls s).resolve) r (q, b)).mp resolveHere
      have allResolved := resolveAll.1
      have resolveOwn := resolveAll.2
      have countBound : ∀ s len, expected s = some len → countFits s = true →
          len.val < 2 ^ 31 := fun s len he hc =>
        (countFitsExact header allResolved s len he).mp hc
      have descCheck := descriptorStage_model_eq sem calls res expected built countFits r
        header allResolved expectedModel countBound (countResource header allResolved)
        (filled header)
      have outputWords : (builtPayloads built r).getD [] =
          (descriptor (calls r) q b).words := by
        obtain ⟨words, hbuilt, hwords⟩ := filled header r q b resolveOwn
        simp [builtPayloads, hbuilt, hwords]
      simp only [buildCoreViaWire, buildCore, firstHeaderOk, secondHeaderOk, resolveWire,
        resolveHere, descCheck, routeWire, prepareWire, initialLayoutsWire, initialVecWire,
        transitionLayoutsWire, routeVecWire, initialGatesWire, laterGatesWire, outputWords,
        ite_eq_right (not_not.mpr header), ite_eq_right (not_not.mpr h139True),
        Aeneas.Std.bind_ok, Except.bind]
      by_cases ready : ∀ s, res.descriptor s = true
      · rw [ite_eq_left ready, ite_eq_right (not_not.mpr ready)]
        by_cases words : ∀ s, ((calls s).resolve.map fun q =>
            (descriptor (calls s) q.1 q.2).words) =
          (calls 0).resolve.map fun q => (descriptor (calls 0) q.1 q.2).words
        · rw [ite_eq_left words, ite_eq_right (not_not.mpr words)]
          simp only [rankRoute, rankPrepare, Except.bind, Except.map]
          repeat' (split <;> simp_all only)
        · rw [ite_eq_right words, ite_eq_left words]
          rfl
      · rw [ite_eq_right ready, ite_eq_left ready]
        rfl
  · have h138False : ¬ HeaderAgreesOp calls 138 := by
      intro h
      apply header
      simpa [HeaderAgrees] using h
    have firstHeaderErr : planHeaderViaMax sem 138#u64 dim grid expected r =
        ok (.error .otherPreflight) := by
      rw [firstHeaderAt]
      simp [h138False]
    simp [buildCoreViaWire, buildCore, firstHeaderErr, header, Except.map]

end PencilSpec.Impl.Fft.PlanBuildCore
