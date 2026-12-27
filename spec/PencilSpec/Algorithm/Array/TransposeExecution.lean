import PencilSpec.Algorithm.Array.TransposePreflight
import PencilSpec.Algorithm.Array.TransposeExchange
import PencilSpec.Algorithm.Array.P2pOverlap.Model

/-! A transpose call after its preflight: what a rejection leaves, what the timed calls report, and
which values the unpacking and the overlap callback see. -/
namespace PencilSpec.Algorithm.Array.TransposeExecution

open Finset
open PencilSpec.Spec.Array.Collectives PencilSpec.Spec.Array.Transpose
open PencilSpec.Algorithm.Array.Preflight PencilSpec.Algorithm.Array.LayoutPreflight
open PencilSpec.Algorithm.Array.TransposePreflight
open PencilSpec.Algorithm.Array.TransposeDistributed PencilSpec.Algorithm.Array.TransposeBuffer
open PencilSpec.Algorithm.Array.TransposeExchange

variable {k : ℕ} {γ σ : Type}

/-! ## One call -/

/-- The agreement of a call; only point-to-point reserves request vectors. -/
def agreement [NeZero k] (mode : TransportMode) (calls : Fin k → ExecCall)
    (localRes : Fin k → Except TransposePreflightError γ) (reserved : Fin k → Bool) (r : Fin k) :
    Except TransposePreflightError γ :=
  match mode with
  | .allToAllv => allToAllPreflight calls localRes r
  | .pointToPoint => pointToPointPreflight calls localRes reserved r

/-- `execute_views_impl` and `execute_in_place_impl`: an error returns before the first write;
otherwise the payload steps run. The count cache of the plan is not part of the state. -/
def execute (agreed : Except TransposePreflightError γ) (payload : γ → σ → σ) (before : σ) :
    Except TransposePreflightError Unit × σ :=
  match agreed with
  | .error e => (.error e, before)
  | .ok v => (.ok (), payload v before)

/-- **`PreflightPreservesStateOnError`.** A rejected call changes no rank's data. -/
theorem execute_preserves_on_error [NeZero k] (mode : TransportMode) (calls : Fin k → ExecCall)
    (localRes : Fin k → Except TransposePreflightError γ) (reserved : Fin k → Bool)
    (payload : Fin k → γ → σ → σ) (before : Fin k → σ) :
    PreflightPreservesStateOnError (agreement mode calls localRes reserved) before
      fun r => (execute (agreement mode calls localRes reserved r) (payload r) (before r)).2 := by
  intro r bad
  dsimp only [execute]
  cases h : agreement mode calls localRes reserved r with
  | error => rfl
  | ok => rw [h] at bad; cases bad

/-! ## Timing -/

inductive Step where
  | pack | postReceive | receiveWait | collectiveWait | unpack | sendWait
  deriving DecidableEq

/-- The timed steps of each transport, in program order. -/
def steps : TransportMode → List Step
  | .allToAllv => [.pack, .collectiveWait, .unpack]
  | .pointToPoint => [.pack, .postReceive, .receiveWait, .sendWait, .unpack]

/-- `timed`: a step writes its own field. -/
def record (clock : Step → ℕ) (t : TransposeTimingFields) : Step → TransposeTimingFields
  | .pack => { t with pack := clock .pack }
  | .postReceive => { t with postReceive := clock .postReceive }
  | .receiveWait => { t with receiveWait := clock .receiveWait }
  | .collectiveWait => { t with collectiveWait := clock .collectiveWait }
  | .unpack => { t with unpack := clock .unpack }
  | .sendWait => { t with sendWait := clock .sendWait }

/-- One rank's call of a pair of timed and untimed entry points. -/
structure TimedCall where
  timed : Bool
  /-- The call apart from its operation word. -/
  call : ExecCall
  clock : Step → ℕ
  total : ℕ

/-- The operation words of `CommunicationMode`: untimed, then timed. -/
def operations (mode : TransportMode) (inPlace : Bool) : ℕ × ℕ :=
  match mode, inPlace with
  | .allToAllv, false => (2, 0x10004)
  | .allToAllv, true => (3, 0x10005)
  | .pointToPoint, false => (5, 0x10002)
  | .pointToPoint, true => (6, 0x10003)

def TimedCall.exec (c : TimedCall) (mode : TransportMode) (inPlace : Bool) : ExecCall :=
  { c.call with operation :=
      if c.timed then (operations mode inPlace).2 else (operations mode inPlace).1 }

/-- Whether a rank passes its own checks. -/
def valid (mode : TransportMode) (localRes : Except TransposePreflightError γ) (reserved : Bool) :
    Bool :=
  localRes.isOk && (decide (mode = .allToAllv) || reserved)

/-- `timed_total`: all fields start at zero, the steps of the body write theirs, and the total
covers the call. -/
def measured (mode : TransportMode) (clock : Step → ℕ) (total : ℕ) : TransposeTimingFields :=
  { (steps mode).foldl (record clock) ⟨0, 0, 0, 0, 0, 0, 0⟩ with total := total }

/-- What one rank observes. The fields are returned only after a successful body, and
the untimed entry has none. `encode` is any observation of the state. -/
def observe [NeZero k] (mode : TransportMode) (inPlace : Bool) (calls : Fin k → TimedCall)
    (localRes : Fin k → Except TransposePreflightError γ) (reserved : Fin k → Bool)
    (payload : Fin k → γ → σ → σ) (before : Fin k → σ) (encode : σ → ℕ) (r : Fin k) :
    TransposeTimingObs :=
  let agreed := agreement mode (fun s => (calls s).exec mode inPlace) localRes reserved r
  let run := execute agreed (payload r) (before r)
  { timedCall := (calls r).timed
    operationWord := ((calls r).exec mode inPlace).operation
    execValid := valid mode (localRes r) (reserved r)
    preflightRejected := !agreed.isOk
    result := run.1
    stateBefore := encode (before r)
    stateAfter := encode run.2
    timing := match (calls r).timed, run.1 with
      | true, .ok _ => some (measured mode (calls r).clock (calls r).total)
      | _, _ => none }

section Facts
variable [NeZero k] (mode : TransportMode) (calls : Fin k → ExecCall)
  (bounded : ∀ r, (calls r).Bounded) (localRes : Fin k → Except TransposePreflightError γ)
  (reserved : Fin k → Bool)

lemma agreement_mismatch (mixed : ¬ CollectiveAgree univ (fun s => (calls s).header) true)
    (bounded : ∀ r, (calls r).Bounded) (r : Fin k) :
    agreement mode calls localRes reserved r = .error .collectiveDescriptorMismatch := by
  cases mode with
  | allToAllv => exact (allToAllPreflight_contract calls bounded localRes).1 mixed r
  | pointToPoint =>
    exact (pointToPointPreflight_contract calls bounded localRes reserved).1 mixed r

include bounded in
/-- With equal calls, the agreement succeeds exactly when every rank passes its checks. -/
lemma agreement_isOk (same : ∀ r s, calls r = calls s) (r : Fin k) :
    (agreement mode calls localRes reserved r).isOk = true ↔
      ∀ s, valid mode (localRes s) (reserved s) = true := by
  have header : CollectiveAgree univ (fun s => (calls s).header) true :=
    ⟨fun _ r _ s _ => by simp only [same r s], fun _ => rfl⟩
  have words : CollectiveAgree univ (fun s => (calls s).words) true :=
    ⟨fun _ r _ s _ => by simp only [same r s], fun _ => rfl⟩
  have ready : CollectiveAllValid univ (fun _ : Fin k => true) true :=
      ⟨fun _ _ _ => rfl, fun _ => rfl⟩
  have asym {x a : Fin k → Except TransposePreflightError γ} {peer}
      (h : AsymmetricPreflightContract peer x a) : (a r).isOk = true ↔ ∀ s, (x s).isOk = true := by
    by_cases all : ∀ s, (x s).isOk = true
    · rw [h.1 ⟨fun _ s _ => all s, fun _ => rfl⟩ r]; exact ⟨fun _ => all, fun h => h r⟩
    · rw [h.2 ⟨fun h => (by cases h), fun h => absurd (fun s => h s (mem_univ s)) all⟩ r]
      refine ⟨fun h => ?_, fun h => absurd h all⟩
      cases hx : x r <;> rw [hx] at h <;> cases h
  cases mode with
  | allToAllv =>
    have h := (allToAllPreflight_contract calls bounded localRes).2.2.2 header ready words
    simpa [agreement, valid] using asym h
  | pointToPoint =>
    have h := pointToPointPreflight_result calls bounded localRes reserved header words
    have eq : agreement .pointToPoint calls localRes reserved r =
        p2pExecutionPreflightResult localRes reserved r := congrFun h r
    rw [eq]
    unfold p2pExecutionPreflightResult
    have stage (s : Fin k) : (p2pStage4Result localRes reserved s).isOk =
        ((localRes s).isOk && reserved s) := by
      unfold p2pStage4Result
      cases localRes s <;> cases reserved s <;> rfl
    by_cases all : ∀ s, (localRes s).isOk = true
    · rw [ite_eq_left all]
      refine (asym (agreePreflightWithPeer_satisfies_contract _ _)).trans ?_
      simp only [stage, valid]; simp
    · rw [ite_eq_right all]
      refine (asym (agreePreflightWithPeer_satisfies_contract _ _)).trans ?_
      exact ⟨fun h => absurd h all, fun h => absurd (fun s => by
        have := h s; simp only [valid, Bool.and_eq_true] at this; exact this.1) all⟩

end Facts

/-- **`TransposeTimingContract`.** The calls may differ only in whether they are timed. -/
theorem observe_timingContract [NeZero k] (mode : TransportMode) (inPlace : Bool)
    (calls : Fin k → TimedCall) (alike : ∀ r s, (calls r).call = (calls s).call)
    (bounded : ∀ r, ((calls r).exec mode inPlace).Bounded)
    (localRes : Fin k → Except TransposePreflightError γ) (reserved : Fin k → Bool)
    (payload : Fin k → γ → σ → σ) (before : Fin k → σ) (encode : σ → ℕ) :
    TransposeTimingContract mode (operations mode inPlace).1 (operations mode inPlace).2
      (observe mode inPlace calls localRes reserved payload before encode) := by
  have words : (operations mode inPlace).1 ≠ (operations mode inPlace).2 := by
    cases mode <;> cases inPlace <;> decide
  have equal (same : ∀ r s, (calls r).timed = (calls s).timed) (r s : Fin k) :
      (calls r).exec mode inPlace = (calls s).exec mode inPlace := by
    unfold TimedCall.exec; rw [alike r s, same r s]
  have mismatch (r s : Fin k) (mixed : (calls r).timed ≠ (calls s).timed) (t : Fin k) :
      agreement mode (fun s => (calls s).exec mode inPlace) localRes reserved t =
        .error .collectiveDescriptorMismatch := by
    refine agreement_mismatch mode _ localRes reserved (fun h => ?_) bounded t
    have := congrFun (h.mp rfl r (mem_univ r) s (mem_univ s)) 1
    change ((calls r).exec mode inPlace).operation = ((calls s).exec mode inPlace).operation at this
    unfold TimedCall.exec at this
    cases hr : (calls r).timed <;> cases hs : (calls s).timed <;> simp_all
  have ok (r : Fin k)
      (h : (agreement mode (fun s => (calls s).exec mode inPlace) localRes reserved r).isOk = true)
      (s : Fin k) : valid mode (localRes s) (reserved s) = true := by
    by_cases same : ∀ r s, (calls r).timed = (calls s).timed
    · exact (agreement_isOk mode _ bounded localRes reserved (equal same) r).mp h s
    · simp only [not_forall] at same
      obtain ⟨a, b, mixed⟩ := same
      rw [mismatch a b mixed r] at h; cases h
  have fields (r : Fin k) (obs : TransposeTimingObs)
      (h : obs.timing = some (measured mode (calls r).clock (calls r).total)) :
      obs.validForMode mode := by
    unfold TransposeTimingObs.validForMode
    rw [h]
    cases mode <;> simp [measured, steps, record]
  have all_ok (same : ∀ r s, (calls r).timed = (calls s).timed)
      (all : ∀ r, valid mode (localRes r) (reserved r) = true) (r : Fin k) :
      ∃ v, agreement mode (fun s => (calls s).exec mode inPlace) localRes reserved r = .ok v := by
    have h := (agreement_isOk mode _ bounded localRes reserved (equal same) r).mpr all
    cases eq : agreement mode (fun s => (calls s).exec mode inPlace) localRes reserved r with
    | error => rw [eq] at h; cases h
    | ok v => exact ⟨v, rfl⟩
  have failed (r : Fin k) (e : TransposePreflightError)
      (h : agreement mode (fun s => (calls s).exec mode inPlace) localRes reserved r = .error e) :
      (observe mode inPlace calls localRes reserved payload before encode r).result = .error e ∧
      (observe mode inPlace calls localRes reserved payload before encode r).stateAfter =
        (observe mode inPlace calls localRes reserved payload before encode r).stateBefore ∧
      (observe mode inPlace calls localRes reserved payload before encode r).timing = none := by
    unfold observe execute
    dsimp only
    rw [h]
    refine ⟨rfl, rfl, ?_⟩
    cases (calls r).timed <;> rfl
  have passed (r : Fin k) (v : γ)
      (h : agreement mode (fun s => (calls s).exec mode inPlace) localRes reserved r = .ok v) :
      (observe mode inPlace calls localRes reserved payload before encode r).result = .ok () ∧
      (observe mode inPlace calls localRes reserved payload before encode r).timing =
        if (calls r).timed then some (measured mode (calls r).clock (calls r).total) else none := by
    unfold observe execute
    dsimp only
    rw [h]
    refine ⟨rfl, ?_⟩
    cases (calls r).timed <;> rfl
  have cases (r : Fin k) : (∃ e, agreement mode (fun s => (calls s).exec mode inPlace) localRes
      reserved r = .error e) ∨ ∃ v, agreement mode (fun s => (calls s).exec mode inPlace) localRes
        reserved r = .ok v := by
    cases agreement mode (fun s => (calls s).exec mode inPlace) localRes reserved r <;> simp
  refine ⟨words, fun r => rfl, fun r h => ?_, fun r h => ?_, fun r h => ?_, fun r h => ?_,
    fun r h => ?_, fun timed all r => ?_, fun untimed all r => ?_, fun ⟨a, b, mixed⟩ r => ?_⟩
  · rcases cases r with ⟨e, he⟩ | ⟨v, hv⟩
    · rw [(failed r e he).1] at h; cases h
    · exact ok r (by rw [hv]; rfl) r
  · rcases cases r with ⟨e, he⟩ | ⟨v, hv⟩
    · exact (failed r e he).2.2
    · rw [(passed r v hv).1] at h; cases h
  · rcases cases r with ⟨e, he⟩ | ⟨v, hv⟩
    · obtain ⟨h1, h2, h3⟩ := failed r e he
      exact ⟨by rw [h1]; rfl, h2, h3⟩
    · simp only [observe, hv] at h; cases h
  · rcases cases r with ⟨e, he⟩ | ⟨v, hv⟩
    · exact (failed r e he).2.2
    · exact (passed r v hv).2.trans (ite_eq_right (by
        change (calls r).timed = false at h; rw [h]; exact Bool.false_ne_true))
  · rcases cases r with ⟨e, he⟩ | ⟨v, hv⟩
    · rw [(failed r e he).2.2] at h; cases h
    · refine ⟨ok r (by rw [hv]; rfl) r, ?_⟩
      have ht := (passed r v hv).2
      by_cases timed : (calls r).timed = true
      · exact fields r _ (ht.trans (ite_eq_left timed))
      · rw [ht, ite_eq_right timed] at h; cases h
  · obtain ⟨v, hv⟩ := all_ok (fun r s => (timed r).trans (timed s).symm) all r
    exact ⟨(passed r v hv).1, by
      rw [(passed r v hv).2]; exact congrArg Option.isSome (ite_eq_left (timed r))⟩
  · obtain ⟨v, hv⟩ := all_ok (fun r s => (untimed r).trans (untimed s).symm) all r
    exact ⟨(passed r v hv).1, (passed r v hv).2.trans (ite_eq_right (by
      have := untimed r; change (calls r).timed = false at this; rw [this]
      exact Bool.false_ne_true))⟩
  · exact failed r _ (mismatch a b mixed r)

/-! ## Values

One transpose of a pencil `PS` to `PD` that changes the decomposition of topology axis `t`. Rank `c`
stands for its process coordinates, and `src` for the storage of every rank before the call. -/

section Values
variable {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M) (h : DecompChange PS PD t)
  (extra : ℕ) (src : (Fin M → ℕ) → ℕ → α)

/-- The value that the specification puts in a destination slot. -/
def Expected (c : Fin M → ℕ) (expected : ℕ → α) : Prop :=
  ∀ g, (∀ a, g a < PS.globalShape a) → ∀ cS, PS.Owns g cS → PD.Owns g c → ∀ e < extra,
    expected (dstSlot PD c e g) = src cS (e * (PS.layout cS).localLen + (PS.layout cS).off g)

lemma box_hi_le (P : Pencil N M) (c : Fin M → ℕ) (hc : P.Valid c) (a : Fin N) :
    (P.box c).hi a ≤ P.globalShape a := by
  by_cases h : ∃ t, P.dec t = a
  · obtain ⟨t, rfl⟩ := h
    rw [Pencil.box_hi_dec]
    exact ArrayLayout.partEnd_le_length _ _ _ (P.parts_pos t) (hc t)
  · rw [Pencil.box_hi_of_notMem P c a (not_exists.mp h)]

/-- The point-to-point plan of the ranks along axis `t`: an edge for each nonzero count to another
rank. -/
def plan (c : Fin M → ℕ) (preflight reserved : Fin (PS.parts t) → Bool) :
    P2pOverlap.Model.Plan (PS.parts t) where
  edge s d := decide (s ≠ d) &&
    decide (sendSize PS PD t (Function.update c t s.val) d.val * extra ≠ 0)
  preflight := preflight
  reserved := reserved

/-- The receive buffer when the receives from `done` have completed. The rest is stale. -/
noncomputable def received (c : Fin M → ℕ) (hct : c t < PS.parts t)
    (done : Finset (Fin (PS.parts t))) (stale : Fin (recvLen PS PD t c extra) → α) :
    Fin (recvLen PS PD t c extra) → α := fun i =>
  if ((PeerSlot.peerEquiv (PS.parts t) extra (recvSize PS PD t c)).symm i).1 ∈ done then
    exchangedBuffer PS PD t c hct extra src i
  else stale i

/-- What the unpacking writes in one slot: the self region comes from local data, the others from
the receive buffer. -/
noncomputable def unpackFrom (c : Fin M → ℕ) (hc : PD.Valid c) (self : ℕ → (Fin N → ℕ) → α)
    (buffer : Fin (recvLen PS PD t c extra) → α) (before : ℕ → α) (slot : ℕ) : α := by
  classical exact
  if hlt : slot < (PD.layout c).localLen * extra then
    let w := unpackWriter PS PD t h c hc extra slot hlt
    if w.1.val = c t then self w.2.1.val w.2.2
    else buffer (unpackIndex PS PD t c extra w.1 w.2.1 w.2.2
      (unpackWriter_spec PS PD t h c hc extra slot hlt).1)
  else before slot

/-- `copy_self_region_regions`: out of place, the self region is copied from the source. -/
def selfCopy (c : Fin M → ℕ) (e : ℕ) (g : Fin N → ℕ) : α := selfCopyValue PS c src e g

/-- `unpack_in_place`: in place, the self region is read back from the send buffer, because the
storage is overwritten. -/
noncomputable def selfPacked (c : Fin M → ℕ) (hct : c t < PS.parts t) (e : ℕ)
    (g : Fin N → ℕ) : α := by
  classical exact
  if hg : e < extra ∧ g ∈ (sendRegion PS PD t c (c t)).toSet then
    sendBuffer PS PD t c extra src (PeerSlot.peerEquiv (PS.parts t) extra (sendSize PS PD t c)
      ⟨⟨c t, hct⟩, ⟨e, hg.1⟩, ⟨_, Region.payload_lt _ g hg.2⟩⟩)
  else (src c 0)

lemma sendRegion_self (c : Fin M → ℕ) :
    sendRegion PS PD t c (c t) = recvRegion PS PD t c (c t) := by
  have := sendRegion_of_recv PS PD t c (c t)
  rwa [Function.update_eq_self] at this

lemma selfPacked_eq (c : Fin M → ℕ) (hct : c t < PS.parts t) (e : ℕ) (g : Fin N → ℕ)
    (he : e < extra) (hg : g ∈ (recvRegion PS PD t c (c t)).toSet) :
    selfPacked PS PD t extra src c hct e g = selfCopy PS src c e g := by
  rw [← sendRegion_self] at hg
  unfold selfPacked
  rw [dite_eq_left ⟨he, hg⟩, sendBuffer_peerEquiv]
  simp only [packValue, Region.payloadCoord_payload _ g hg]
  rfl

/-- The unpacked storage holds the specification's value in every active slot, if the receives of
all peers with a nonzero count have completed, and nothing beyond the active slots changes. -/
theorem unpackFrom_values (c : Fin M → ℕ) (hc : PD.Valid c) {expected : ℕ → α}
    (spec : Expected PS PD extra src c expected) (self : ℕ → (Fin N → ℕ) → α)
    (selfValue : ∀ e < extra, ∀ g ∈ (recvRegion PS PD t c (c t)).toSet,
      self e g = selfCopy PS src c e g)
    (done : Finset (Fin (PS.parts t)))
    (complete : ∀ j : Fin (PS.parts t), j.val ≠ c t → recvSize PS PD t c j.val * extra ≠ 0 →
      j ∈ done)
    (stale : Fin (recvLen PS PD t c extra) → α) (before : ℕ → α) (cap : ℕ) :
    InPlaceSuccessPreservesTail ((PD.layout c).localLen * extra) cap before
      (unpackFrom PS PD t h extra c hc self
        (received PS PD t extra src c (valid_of_change h hc t) done stale) before) expected := by
  constructor
  · intro slot hlt
    have hw := unpackWriter_spec PS PD t h c hc extra slot hlt
    unfold unpackFrom
    rw [dite_eq_left hlt]
    dsimp only
    suffices key : ∀ (j : Fin (PS.parts t)) (e : Fin extra) (g : Fin N → ℕ)
        (hg : g ∈ (recvRegion PS PD t c j).toSet), slot = dstSlot PD c e g →
        (if j.val = c t then self e.val g
          else received PS PD t extra src c (valid_of_change h hc t) done stale
            (unpackIndex PS PD t c extra j e g hg)) = expected slot from key _ _ _ hw.1 hw.2
    clear hw
    intro j e g hg hs
    have box := (Region.mem_inter_iff _ _ _).mp hg
    have source : PS.Owns g (Function.update c t j.val) := by
      refine ⟨fun t' => ?_, box.1⟩
      by_cases ht : t' = t
      · subst ht; rw [Function.update_self]; exact j.isLt
      · rw [Function.update_of_ne ht]; exact valid_of_change h hc t'
    have inside (a) : g a < PS.globalShape a :=
      lt_of_lt_of_le (box.1 a).2 (box_hi_le PS _ source.1 a)
    rw [hs, spec g inside _ source ⟨hc, box.2⟩ e.val e.isLt]
    split_ifs with mine
    · rw [mine] at hg
      rw [mine, selfValue e.val e.isLt g hg, Function.update_eq_self]; rfl
    · have size : recvSize PS PD t c j.val * extra ≠ 0 :=
        Nat.mul_ne_zero (Nat.ne_of_gt (Nat.zero_lt_of_lt (Region.payload_lt _ g hg)))
          (Nat.ne_of_gt (Nat.zero_lt_of_lt e.isLt))
      have peer : ((PeerSlot.peerEquiv (PS.parts t) extra (recvSize PS PD t c)).symm
          (unpackIndex PS PD t c extra j e g hg)).1 = j := by
        rw [unpackIndex_eq]
        exact congrArg Sigma.fst (PeerSlot.peerEquiv_symm_index (size := recvSize PS PD t c) _)
      unfold received
      rw [peer, ite_eq_left (complete j mine size)]
      exact unpackSlot_value PS PD t c (valid_of_change h hc t) extra src j e g hg
  · intro slot beyond _
    unfold unpackFrom
    exact dite_eq_right (not_lt.mpr beyond)

/-- **`InPlaceSuccessPreservesTail`** for a successful in-place call of either transport. -/
theorem inPlace_preservesTail (c : Fin M → ℕ) (hc : PD.Valid c) {expected : ℕ → α}
    (spec : Expected PS PD extra src c expected) (stale : Fin (recvLen PS PD t c extra) → α)
    (before : ℕ → α) (cap : ℕ) :
    InPlaceSuccessPreservesTail ((PD.layout c).localLen * extra) cap before
      (unpackFrom PS PD t h extra c hc
        (selfPacked PS PD t extra src c (valid_of_change h hc t))
        (received PS PD t extra src c (valid_of_change h hc t) univ stale) before) expected :=
  unpackFrom_values PS PD t h extra src c hc spec _
    (fun e he g hg => selfPacked_eq PS PD t extra src c _ e g he hg) univ
    (fun _ _ _ => mem_univ _) stale before cap

/-- **`PreCallbackValueBoundary`.** When rank `c` is about to run its callback, its completed
receives are all that the unpacking reads, so the callback sees the transposed values. `inPlace`
selects where the self region comes from. -/
theorem callback_boundary (c : Fin M → ℕ) (hc : PD.Valid c) {expected : ℕ → α}
    (spec : Expected PS PD extra src c expected) (preflight reserved : Fin (PS.parts t) → Bool)
    (ranks : P2pOverlap.Model.Ranks (PS.parts t)) (inPlace : Bool)
    (running : ranks ⟨c t, valid_of_change h hc t⟩ = .run)
    (stale : Fin (recvLen PS PD t c extra) → α) (before : ℕ → α) :
    PreCallbackValueBoundary ((PD.layout c).localLen * extra)
      (unpackFrom PS PD t h extra c hc
        (if inPlace then selfPacked PS PD t extra src c (valid_of_change h hc t)
          else selfCopy PS src c)
        (received PS PD t extra src c (valid_of_change h hc t)
          (P2pOverlap.Model.requests (plan PS PD t extra c preflight reserved)
            ⟨c t, valid_of_change h hc t⟩ (ranks ⟨c t, valid_of_change h hc t⟩)).completedRecv
          stale)
        before) expected := by
  refine (unpackFrom_values PS PD t h extra src c hc spec _ (fun e he g hg => ?_) _
    (fun j other size => ?_) stale before 0).1
  · cases inPlace
    · rfl
    · exact selfPacked_eq PS PD t extra src c _ e g he hg
  · rw [running]
    simp only [P2pOverlap.Model.requests, P2pOverlap.Model.incoming, plan, mem_filter, mem_univ,
      true_and, Bool.and_eq_true, decide_eq_true_eq]
    refine ⟨fun eq => other (congrArg Fin.val eq), ?_⟩
    show (sendRegion PS PD t (Function.update c t j.val) (c t)).size * extra ≠ 0
    rw [sendRegion_of_recv]; exact size

include t h in
/-- The expected values exist: the transpose itself has them. -/
theorem expected_exists (c : Fin M → ℕ) (default : α) :
    ∃ expected, Expected PS PD extra src c expected := by
  refine ⟨skipSelfDstBuf PS PD t h extra src default c, fun g inside cS source own e he => ?_⟩
  exact (skipSelf_refines_spec PS PD t h extra src default).2 g inside cS c
    ((Pencil.toPencilDist_owns_iff PS cS g).mpr source)
    ((Pencil.toPencilDist_owns_iff PD c g).mpr own) e he

end Values

end PencilSpec.Algorithm.Array.TransposeExecution
