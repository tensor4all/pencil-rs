import Mathlib.Algebra.BigOperators.Ring.List
import Mathlib.Data.Finset.Card
import Mathlib.Tactic.IntervalCases
import Lean.Elab.Tactic.Omega
import PencilSpec.Spec.Array.Distribution
import PencilSpec.Spec.Array.Collectives
import PencilSpec.Spec.Array.P2pTransposeContract

/-! First-principles local and distributed transpose contracts. Defines what any valid local or
distributed transpose must satisfy independently of packed peer buffers (`PeerSlot`),
`skip_self` shortcuts, or strided loop cursors (`RegionWalk`): -/

namespace PencilSpec.Spec.Array.Transpose

open PencilSpec.Spec.Array.Distribution

/-- Logical value preservation for a local transpose (same owned spatial box, changed local memory
layout). -/
def LocalTransposePreservesValues {Point α : Type}
    (srcSlot dstSlot : Point → ℕ) (srcBuf dstBuf : ℕ → α) : Prop :=
  ∀ p, dstBuf (dstSlot p) = srcBuf (srcSlot p)

/-- Logical value preservation for a distributed transpose between two distributions over the same
global spatial shape (explicitly requiring `PS.globalShape = PD.globalShape` so dropping
trailing elements is rejected). -/
def DistributedTransposePreservesValues {N M : ℕ} {α : Type}
    (PS PD : PencilDist N M)
    (srcSlot dstSlot : (Fin M → ℕ) → (Fin N → ℕ) → ℕ → ℕ)
    (srcBuf dstBuf : (Fin M → ℕ) → ℕ → α)
    (extra : ℕ) : Prop :=
  PS.globalShape = PD.globalShape ∧
  ∀ g, PS.ValidGlobal g →
    ∀ cs cd, PS.Owns cs g → PD.Owns cd g →
      ∀ e < extra, dstBuf cd (dstSlot cd g e) = srcBuf cs (srcSlot cs g e)

/-- Every occupied destination slot corresponds to at most one `(g, e)` pair (unique value
origin). -/
def UniqueValueOrigin {N M : ℕ}
    (PD : PencilDist N M) (cd : Fin M → ℕ) (extra : ℕ)
    (dstSlot : (Fin N → ℕ) → ℕ → ℕ) : Prop :=
  ∀ g₁ g₂, PD.Owns cd g₁ → PD.Owns cd g₂ →
    ∀ e₁ < extra, ∀ e₂ < extra,
      dstSlot g₁ e₁ = dstSlot g₂ e₂ → g₁ = g₂ ∧ e₁ = e₂

/-- Ordinary preflight failure leaves destination storage and active state unchanged. -/
def PreflightFailurePreservesState {State : Type}
    (before after : State) : Prop :=
  after = before

/-- Successful in-place execution writes the active region `0 ..< activeLen` and preserves any
excess registered tail `activeLen ≤ i < cap`. -/
def InPlaceSuccessPreservesTail {α : Type}
    (activeLen cap : ℕ) (before after expected : ℕ → α) : Prop :=
  (∀ i < activeLen, after i = expected i) ∧
  (∀ i, activeLen ≤ i → i < cap → after i = before i)

/-- Pre-callback boundary: the destination buffer visible at callback entry holds the transposed
values; post-callback mutations or poisoned state after a callback error are governed by the
callback protocol rather than this predicate. -/
def PreCallbackValueBoundary {α : Type}
    (activeLen : ℕ) (preCallbackBuf expected : ℕ → α) : Prop :=
  ∀ i < activeLen, preCallbackBuf i = expected i

inductive TransportMode where
  | allToAllv | pointToPoint
  deriving DecidableEq

structure PeerSpatialSegment where
  sendSpatialLen : Nat
  recvSpatialLen : Nat
  sendSpatialDisp : Nat
  recvSpatialDisp : Nat
  deriving DecidableEq

def scaledSegmentValid (usizeMax countMax : Nat) (mode : TransportMode)
    (spatialLen spatialDisp batch : Nat) : Bool :=
  let count := spatialLen * batch
  let disp := spatialDisp * batch
  decide (count <= usizeMax /\ disp <= usizeMax /\ count + disp <= usizeMax /\
    count <= countMax /\ (mode = .allToAllv -> disp <= countMax))

def workspaceRequirementsStep (usizeMax countMax : Nat) (mode : TransportMode)
    (batch : Nat) (acc : Nat × Nat) (seg : PeerSpatialSegment) : Option (Nat × Nat) :=
  if scaledSegmentValid usizeMax countMax mode seg.sendSpatialLen seg.sendSpatialDisp batch &&
     scaledSegmentValid usizeMax countMax mode seg.recvSpatialLen seg.recvSpatialDisp batch &&
     decide (acc.1 + seg.sendSpatialLen * batch <= usizeMax /\
             acc.2 + seg.recvSpatialLen * batch <= usizeMax)
  then some (acc.1 + seg.sendSpatialLen * batch, acc.2 + seg.recvSpatialLen * batch)
  else none

def workspaceRequirementsSpec (usizeMax countMax : Nat) (mode : TransportMode)
    (peers : List PeerSpatialSegment) (batch : Nat) : Option (Nat × Nat) :=
  peers.foldlM (workspaceRequirementsStep usizeMax countMax mode batch) (0, 0)

def PrefixConsistentPeers (peers : List PeerSpatialSegment) : Prop :=
  ∀ i (hi : i < peers.length),
    (peers[i]'hi).sendSpatialDisp =
      ((peers.take i).map PeerSpatialSegment.sendSpatialLen).sum /\
    (peers[i]'hi).recvSpatialDisp =
      ((peers.take i).map PeerSpatialSegment.recvSpatialLen).sum

private theorem list_sum_take_getElem_le {α : Type} (f : α → Nat) (xs : List α)
    (i : Nat) (hi : i < xs.length) :
    ((xs.take i).map f).sum + f xs[i] ≤ (xs.map f).sum := by
  induction xs generalizing i with
  | nil => simp at hi
  | cons x xs ih =>
    cases i with
    | zero => simp
    | succ i =>
      have hi' : i < xs.length := by simp only [List.length_cons] at hi; omega
      have h := ih i hi'
      simp only [List.take_succ_cons, List.map_cons, List.sum_cons,
        List.getElem_cons_succ] at h ⊢
      omega

theorem prefixConsistent_implies_partition_bounds {peers : List PeerSpatialSegment}
    (h : PrefixConsistentPeers peers) :
    (∀ i (hi : i < peers.length),
      (peers[i]'hi).sendSpatialDisp + (peers[i]'hi).sendSpatialLen ≤
        (peers.map PeerSpatialSegment.sendSpatialLen).sum) ∧
    (∀ i (hi : i < peers.length),
      (peers[i]'hi).recvSpatialDisp + (peers[i]'hi).recvSpatialLen ≤
        (peers.map PeerSpatialSegment.recvSpatialLen).sum) := by
  constructor
  · intro i hi
    rw [(h i hi).1]
    exact list_sum_take_getElem_le PeerSpatialSegment.sendSpatialLen peers i hi
  · intro i hi
    rw [(h i hi).2]
    exact list_sum_take_getElem_le PeerSpatialSegment.recvSpatialLen peers i hi

private theorem workspaceRequirementsStep_some (usizeMax countMax : Nat)
    (mode : TransportMode) (batch : Nat) (acc next : Nat × Nat)
    (seg : PeerSpatialSegment)
    (h : workspaceRequirementsStep usizeMax countMax mode batch acc seg = some next) :
    scaledSegmentValid usizeMax countMax mode seg.sendSpatialLen seg.sendSpatialDisp batch = true /\
    scaledSegmentValid usizeMax countMax mode seg.recvSpatialLen seg.recvSpatialDisp batch = true /\
    acc.1 + seg.sendSpatialLen * batch ≤ usizeMax /\
    acc.2 + seg.recvSpatialLen * batch ≤ usizeMax /\
    next.1 = acc.1 + seg.sendSpatialLen * batch /\
    next.2 = acc.2 + seg.recvSpatialLen * batch := by
  simp [workspaceRequirementsStep] at h
  rcases h with ⟨⟨⟨hsend, hrecv⟩, hsum, hrecvSum⟩, hnext⟩
  exact ⟨hsend, hrecv, hsum, hrecvSum,
    (congrArg Prod.fst hnext).symm, (congrArg Prod.snd hnext).symm⟩

private theorem workspaceRequirementsFold_some (usizeMax countMax : Nat)
    (mode : TransportMode) (batch : Nat) (acc : Nat × Nat)
    (peers : List PeerSpatialSegment) (out : Nat × Nat)
    (h : peers.foldlM (workspaceRequirementsStep usizeMax countMax mode batch) acc = some out) :
    (∀ seg ∈ peers,
      scaledSegmentValid usizeMax countMax mode seg.sendSpatialLen seg.sendSpatialDisp batch = true /\
      scaledSegmentValid usizeMax countMax mode seg.recvSpatialLen seg.recvSpatialDisp batch = true) /\
    out.1 = acc.1 + (peers.map (fun seg => seg.sendSpatialLen * batch)).sum /\
    out.2 = acc.2 + (peers.map (fun seg => seg.recvSpatialLen * batch)).sum := by
  induction peers generalizing acc out with
  | nil =>
    simp only [List.foldlM_nil, pure, Option.some.injEq] at h
    subst out
    simp
  | cons seg peers ih =>
    rw [List.foldlM_cons] at h
    cases hstep : workspaceRequirementsStep usizeMax countMax mode batch acc seg with
    | none => simp [hstep] at h
    | some next =>
      simp only [hstep] at h
      have htail := ih next out h
      have hcurrent := workspaceRequirementsStep_some usizeMax countMax mode batch acc next seg hstep
      rcases htail with ⟨hall, hsend, hrecv⟩
      rcases hcurrent with ⟨hsendValid, hrecvValid, -, -, hnextSend, hnextRecv⟩
      refine ⟨?_, ?_, ?_⟩
      · intro p hp
        rcases List.mem_cons.mp hp with rfl | hp
        · exact ⟨hsendValid, hrecvValid⟩
        · exact hall p hp
      · simp only [List.map_cons, List.sum_cons] at hsend ⊢
        rw [hnextSend] at hsend
        omega
      · simp only [List.map_cons, List.sum_cons] at hrecv ⊢
        rw [hnextRecv] at hrecv
        omega

inductive TransposePreflightError where
  | collectiveDescriptorMismatch
  | preparationFailed
  | collectivePreconditionFailed
  /-- Models `TransposeError::Array(ArrayError::Poisoned)`. -/
  | poisoned
  | sourceLayoutMismatch
  | destinationLayoutMismatch
  | extraShapeMismatch
  | countOverflow
  | workspaceTooSmall (sendReq sendLen recvReq recvLen : Nat)
  deriving DecidableEq

structure WorkspaceLengths where
  sendLen : Nat
  sendCap : Nat
  recvLen : Nat
  recvCap : Nat
  deriving DecidableEq

def WorkspaceSufficient (req : Nat × Nat) (ws : WorkspaceLengths) : Prop :=
  req.1 ≤ ws.sendLen /\ req.2 ≤ ws.recvLen

instance (req : Nat × Nat) (ws : WorkspaceLengths) : Decidable (WorkspaceSufficient req ws) := by
  unfold WorkspaceSufficient
  infer_instance

structure PlanPeerDescriptor where
  peerRank : Nat
  peerCoord : Nat
  seg : PeerSpatialSegment
  regionBoundsOk : Bool
  deriving DecidableEq

def WellFormedPlanPeers (axisExtent sourceSpatialLen destinationSpatialLen localCoord : Nat)
    (peers : List PlanPeerDescriptor) : Prop :=
  peers.length = axisExtent /\
  localCoord < axisExtent /\
  PrefixConsistentPeers (peers.map PlanPeerDescriptor.seg) /\
  (peers.map PlanPeerDescriptor.peerRank).Nodup /\
  (∀ p ∈ peers, p.peerRank < peers.length) /\
  (peers.map PlanPeerDescriptor.peerCoord).Nodup /\
  (∀ p ∈ peers, p.peerCoord < axisExtent) /\
  (peers.map (·.seg.sendSpatialLen)).sum = sourceSpatialLen /\
  (peers.map (·.seg.recvSpatialLen)).sum = destinationSpatialLen /\
  (∀ p ∈ peers, p.regionBoundsOk = true)

/-- A successful requirements fold discharges every post-count bound when its peer metadata
satisfies the constructor invariants. -/
theorem wellFormedPlanPeers_discharges_postCountsChecks
    (usizeMax countMax axisExtent sourceSpatialLen destinationSpatialLen
     localCoord batch sourceLen destinationLen reqSend reqRecv : Nat)
    (mode : TransportMode) (peers : List PlanPeerDescriptor)
    (hWF : WellFormedPlanPeers axisExtent sourceSpatialLen destinationSpatialLen
      localCoord peers)
    (hSrcLen : sourceLen = sourceSpatialLen * batch)
    (hDstLen : destinationLen = destinationSpatialLen * batch)
    (hReq : workspaceRequirementsSpec usizeMax countMax mode
      (peers.map PlanPeerDescriptor.seg) batch = some (reqSend, reqRecv)) :
    (∀ p ∈ peers, p.peerRank < peers.length /\ p.peerCoord < axisExtent) /\
    (∃ p ∈ peers, p.peerCoord = localCoord) /\
    (∀ p ∈ peers,
      scaledSegmentValid usizeMax countMax mode
        p.seg.sendSpatialLen p.seg.sendSpatialDisp batch = true /\
      scaledSegmentValid usizeMax countMax mode
        p.seg.recvSpatialLen p.seg.recvSpatialDisp batch = true /\
      p.seg.sendSpatialLen * batch + p.seg.sendSpatialDisp * batch ≤ reqSend /\
      p.seg.recvSpatialLen * batch + p.seg.recvSpatialDisp * batch ≤ reqRecv) /\
    reqSend = sourceLen /\ reqRecv = destinationLen /\
    (peers.map (fun p => p.seg.sendSpatialLen * batch)).sum = sourceLen /\
    (peers.map (fun p => p.seg.recvSpatialLen * batch)).sum = destinationLen /\
    (∀ p ∈ peers, p.regionBoundsOk = true) := by
  rcases hWF with ⟨hLen, hLocal, hPrefix, _, hRanksBound,
    hCoordsNodup, hCoordsBound, hSendTotal, hRecvTotal, hRegions⟩
  obtain ⟨hValid, hReqSend, hReqRecv⟩ := workspaceRequirementsFold_some _ _ _ _ _ _ _ hReq
  obtain ⟨hSendEnd, hRecvEnd⟩ := prefixConsistent_implies_partition_bounds hPrefix
  simp only [List.map_map, Function.comp_def, List.forall_mem_map, List.sum_map_mul_right,
    hSendTotal, hRecvTotal, ← hSrcLen, ← hDstLen, Nat.zero_add, List.length_map,
    List.getElem_map] at hValid hReqSend hReqRecv hSendEnd hRecvEnd ⊢
  have hLocalPeer := mem_of_nodup_of_bounded (by simpa using hLen) hCoordsNodup
    (by simpa using hCoordsBound) hLocal
  refine ⟨fun p hp => ⟨hRanksBound p hp, hCoordsBound p hp⟩, by simpa using hLocalPeer,
    fun p hp => ⟨(hValid p hp).1, (hValid p hp).2, ?_, ?_⟩,
    hReqSend, hReqRecv, trivial, trivial, hRegions⟩
  all_goals
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hp
    rw [← Nat.add_mul, Nat.add_comm]
  · rw [hReqSend, hSrcLen]; exact Nat.mul_le_mul_right batch (hSendEnd i hi)
  · rw [hReqRecv, hDstLen]; exact Nat.mul_le_mul_right batch (hRecvEnd i hi)

/-- Counts and displacements use different limits: only Alltoallv passes its MPI displacement to
the transport. -/
theorem pointToPoint_admits_displacement_above_countMax
    (usizeMax countMax c1 c2 : Nat) (hCount : 0 < countMax)
    (h1 : 0 < c1) (h1max : c1 ≤ countMax) (h2 : 0 < c2) (h2max : c2 ≤ countMax)
    (htotal : countMax + c1 + c2 ≤ usizeMax) :
    let peers : List PeerSpatialSegment :=
      [⟨countMax, countMax, 0, 0⟩, ⟨c1, c1, countMax, countMax⟩,
        ⟨c2, c2, countMax + c1, countMax + c1⟩]
    0 < countMax /\ PrefixConsistentPeers peers /\
    workspaceRequirementsSpec usizeMax countMax .pointToPoint peers 1 =
      some (countMax + c1 + c2, countMax + c1 + c2) /\
    workspaceRequirementsSpec usizeMax countMax .allToAllv peers 1 = none := by
  dsimp
  have hUsize : countMax ≤ usizeMax := by omega
  have hC1Usize : c1 ≤ usizeMax := le_trans h1max hUsize
  have hC2Usize : c2 ≤ usizeMax := le_trans h2max hUsize
  have hPrefix : countMax + c1 ≤ usizeMax := by omega
  have hPrefixComm : c1 + countMax ≤ usizeMax := by omega
  have hTotalComm : c2 + (countMax + c1) ≤ usizeMax := by omega
  have hDisplacement : ¬ countMax + c1 ≤ countMax := by omega
  constructor
  · exact hCount
  constructor
  · intro i hi
    have hi3 : i < 3 := by simpa using hi
    interval_cases i <;> simp
  constructor
  · simp [workspaceRequirementsSpec, List.foldlM_cons, workspaceRequirementsStep,
      scaledSegmentValid, hUsize, hC1Usize, hC2Usize, hPrefix, hPrefixComm,
      hTotalComm, htotal, h1max, h2max]
  · simp [workspaceRequirementsSpec, List.foldlM_cons, workspaceRequirementsStep,
      scaledSegmentValid, hUsize, hC1Usize, hC2Usize, hPrefix, hPrefixComm,
      hTotalComm, h1max, h2max, hDisplacement]

theorem workspaceRequirements_totals_above_countMax (usizeMax countMax : Nat)
    (hCount : 0 < countMax) (hTotal : 2 * countMax ≤ usizeMax) :
    ∃ peers : List PeerSpatialSegment,
      countMax < 2 * countMax /\
      workspaceRequirementsSpec usizeMax countMax .pointToPoint peers 1 =
        some (2 * countMax, 2 * countMax) /\
      workspaceRequirementsSpec usizeMax countMax .allToAllv peers 1 =
        some (2 * countMax, 2 * countMax) := by
  have hUsize : countMax ≤ usizeMax := by omega
  have hDouble : countMax + countMax ≤ usizeMax := by
    simpa [two_mul] using hTotal
  refine ⟨[⟨countMax, countMax, 0, 0⟩, ⟨countMax, countMax, countMax, countMax⟩], ?_, ?_, ?_⟩
  · omega
  · simp [workspaceRequirementsSpec, List.foldlM_cons, workspaceRequirementsStep,
      scaledSegmentValid, hUsize, hDouble, two_mul]
  · simp [workspaceRequirementsSpec, List.foldlM_cons, workspaceRequirementsStep,
      scaledSegmentValid, hUsize, hDouble, two_mul]

/-- The workspace and count-buffer checks that end both local preflights. -/
def workspaceAndCountsPreflight (usizeMax countMax : Nat) (mode : TransportMode)
    (peers : List PlanPeerDescriptor) (batch : Nat) (ws : WorkspaceLengths)
    (countsAllocOk : Bool) : Except TransposePreflightError (Nat × Nat) :=
  match workspaceRequirementsSpec usizeMax countMax mode (peers.map (·.seg)) batch with
    | none => .error .countOverflow
    | some req =>
        if ¬ WorkspaceSufficient req ws then
          .error (.workspaceTooSmall req.1 ws.sendLen req.2 ws.recvLen)
        else if !countsAllocOk then .error .preparationFailed
        else .ok req

/-- Models the local preflight for a constructed plan satisfying `WellFormedPlanPeers`. -/
def transposeViewsLocalPreflight (usizeMax countMax : Nat) (mode : TransportMode)
    (peers : List PlanPeerDescriptor)
    (planSourceId planDestId srcLayoutId dstLayoutId : Nat)
    (srcExtra dstExtra : List Nat) (batch : Nat)
    (ws : WorkspaceLengths) (countsAllocOk : Bool := true) :
    Except TransposePreflightError (Nat × Nat) :=
  if srcLayoutId != planSourceId then .error .sourceLayoutMismatch
  else if dstLayoutId != planDestId then .error .destinationLayoutMismatch
  else if srcExtra != dstExtra then .error .extraShapeMismatch
  else workspaceAndCountsPreflight usizeMax countMax mode peers batch ws countsAllocOk

/-- The registration check precedes workspace checks in `prepare_in_place`. -/
def transposeInPlaceLocalPreflight (usizeMax countMax : Nat) (mode : TransportMode)
    (peers : List PlanPeerDescriptor)
    (planSourceId activeLayoutId : Nat)
    (isPoisoned destinationRegistered : Bool) (batch : Nat)
    (ws : WorkspaceLengths) (countsAllocOk : Bool := true) :
    Except TransposePreflightError (Nat × Nat) :=
  if isPoisoned then .error .poisoned
  else if activeLayoutId != planSourceId then .error .sourceLayoutMismatch
  else if !destinationRegistered then .error .destinationLayoutMismatch
  else workspaceAndCountsPreflight usizeMax countMax mode peers batch ws countsAllocOk

def AllToAllvExecutionPreflightContract {k : Nat} {Hdr Desc alpha : Type}
    (header : Fin k → Hdr) (desc : Fin k → Desc)
    (localRes agreed : Fin k → Except TransposePreflightError alpha) : Prop :=
  PencilSpec.Spec.Array.Collectives.CollectivePreflightContract
    .collectiveDescriptorMismatch .preparationFailed .collectivePreconditionFailed
    header (fun _ => true) desc localRes agreed

def PointToPointExecutionPreflightContract {k : Nat} {Hdr Desc alpha : Type}
    (header : Fin k → Hdr) (desc : Fin k → Desc)
    (localRes : Fin k → Except TransposePreflightError alpha)
    (reserved : Fin k → Bool) (agreed : Fin k → Except TransposePreflightError alpha) : Prop :=
  PencilSpec.Spec.Array.Collectives.P2pExecutionPreflightContract
    .collectiveDescriptorMismatch .preparationFailed .preparationFailed
    .collectivePreconditionFailed header (fun _ => true) desc localRes reserved agreed

def p2pOutcomeToError (localError : TransposePreflightError)
    (outcome : PencilSpec.Spec.Array.P2pTransposeContract.Outcome) : Option TransposePreflightError :=
  match outcome with
  | .localPreflightErr => some localError
  | .peerPreflightErr => some .collectivePreconditionFailed
  | .localReserveErr => some .preparationFailed
  | .peerReserveErr => some .collectivePreconditionFailed
  | _ => none

private def preflightErrorOf {α : Type} : Except TransposePreflightError α →
    Option TransposePreflightError
  | .error error => some error
  | .ok _ => none

def p2pStage4Result {k : Nat} {alpha : Type}
    (localRes : Fin k → Except TransposePreflightError alpha)
    (reserved : Fin k → Bool) (rank : Fin k) : Except TransposePreflightError alpha :=
  match localRes rank with
  | .error error => .error error
  | .ok value => if reserved rank then .ok value else .error .preparationFailed

def p2pExecutionPreflightResult {k : Nat} {alpha : Type}
    (localRes : Fin k → Except TransposePreflightError alpha)
    (reserved : Fin k → Bool) (rank : Fin k) : Except TransposePreflightError alpha :=
  if ∀ r, (localRes r).isOk = true then
    PencilSpec.Spec.Array.Collectives.agreePreflightWithPeer Finset.univ
      .collectivePreconditionFailed (p2pStage4Result localRes reserved) rank
  else
    PencilSpec.Spec.Array.Collectives.agreePreflightWithPeer Finset.univ
      .collectivePreconditionFailed localRes rank

private theorem isOk_ok {ε α : Type} (a : α) : (Except.ok a : Except ε α).isOk = true := rfl

private theorem isOk_error {ε α : Type} (e : ε) : (Except.error e : Except ε α).isOk = false := rfl

theorem p2pExecutionPreflight_projects_to_p2pFailure
    {k : Nat} {alpha : Type}
    (localRes : Fin k → Except TransposePreflightError alpha)
    (reserved : Fin k → Bool)
    (c : PencilSpec.Spec.Array.P2pTransposeContract.Input k)
    (hPre : ∀ r, c.preflight r = (localRes r).isOk)
    (hRes : ∀ r, c.reserve r = ((localRes r).isOk && reserved r))
    (hBad : ¬ PencilSpec.Spec.Array.P2pTransposeContract.Admitted c) :
    (∀ r, c.preflight r = false → c.reserve r = false) /\
    (∀ r, preflightErrorOf (p2pExecutionPreflightResult localRes reserved r) =
      p2pOutcomeToError
        (match localRes r with | .error e => e | .ok _ => .preparationFailed)
        (PencilSpec.Spec.Array.P2pTransposeContract.failure c r)) := by
  refine ⟨fun r hfalse => by rw [hRes, ← hPre r, hfalse]; rfl, fun r => ?_⟩
  by_cases hAll : ∀ s, (localRes s).isOk = true
  · obtain ⟨s, hs⟩ : ∃ s, reserved s = false := by
      by_contra hnone
      exact hBad fun s => by simp_all
    have hInvalid : Collectives.CollectiveAllValid Finset.univ
        (fun s => (p2pStage4Result localRes reserved s).isOk) false :=
      Collectives.collectiveAllValid_false_iff.mpr ⟨s, Finset.mem_univ s, by
        cases hl : localRes s <;> simp [p2pStage4Result, hl, hs, Except.isOk, Except.toBool]⟩
    rw [p2pExecutionPreflightResult, ite_eq_left hAll,
      Collectives.agreePreflightWithPeer_at_failure _ _ _ _ _ _ r (Finset.mem_univ r) hInvalid]
    have hr := hAll r
    cases hl : localRes r <;> cases hres : reserved r <;>
      simp [preflightErrorOf, p2pOutcomeToError, p2pStage4Result, P2pTransposeContract.failure,
        hPre, hRes, hAll, hl, hres, isOk_ok, isOk_error] at hr ⊢
  · obtain ⟨s, hs⟩ : ∃ s, (localRes s).isOk = false := by simpa using hAll
    rw [p2pExecutionPreflightResult, ite_eq_right hAll,
      Collectives.agreePreflightWithPeer_at_failure _ _ _ _ _ _ r (Finset.mem_univ r)
        (Collectives.collectiveAllValid_false_iff.mpr ⟨s, Finset.mem_univ s, hs⟩)]
    cases hl : localRes r <;>
      simp [preflightErrorOf, p2pOutcomeToError, P2pTransposeContract.failure, hPre, hAll, hl,
        isOk_ok, isOk_error]

structure TransposeTimingFields where
  pack : Nat
  postReceive : Nat
  receiveWait : Nat
  collectiveWait : Nat
  unpack : Nat
  sendWait : Nat
  total : Nat
  deriving DecidableEq

structure TransposeTimingObs where
  timedCall : Bool
  operationWord : Nat
  execValid : Bool
  preflightRejected : Bool
  result : Except TransposePreflightError Unit
  stateBefore : Nat
  stateAfter : Nat
  timing : Option TransposeTimingFields
  deriving DecidableEq

namespace TransposeTimingObs

def validForMode (obs : TransposeTimingObs) (mode : TransportMode) : Prop :=
  match obs.timing with
  | none => True
  | some fields =>
      match mode with
      | .allToAllv => fields.postReceive = 0 /\ fields.receiveWait = 0 /\ fields.sendWait = 0
      | .pointToPoint => fields.collectiveWait = 0

instance (obs : TransposeTimingObs) (mode : TransportMode) :
    Decidable (obs.validForMode mode) := by
  unfold validForMode
  cases obs.timing <;> cases mode <;> infer_instance

end TransposeTimingObs

def TransposeTimingContract {k : Nat} (mode : TransportMode)
    (untimedOpWord timedOpWord : Nat) (observations : Fin k → TransposeTimingObs) : Prop :=
  untimedOpWord ≠ timedOpWord /\
  (∀ r, (observations r).operationWord =
    if (observations r).timedCall then timedOpWord else untimedOpWord) /\
  (∀ r, (observations r).result = .ok () → (observations r).execValid = true) /\
  (∀ r, (observations r).result.isOk = false → (observations r).timing = none) /\
  (∀ r, (observations r).preflightRejected = true →
    (observations r).result.isOk = false /\
    (observations r).stateAfter = (observations r).stateBefore /\
    (observations r).timing = none) /\
  (∀ r, (observations r).timedCall = false → (observations r).timing = none) /\
  (∀ r, (observations r).timing.isSome = true →
    (observations r).execValid = true /\ (observations r).validForMode mode) /\
  ((∀ r, (observations r).timedCall = true) →
    (∀ r, (observations r).execValid = true) →
      (∀ r, (observations r).result = .ok () /\ (observations r).timing.isSome = true)) /\
  ((∀ r, (observations r).timedCall = false) →
    (∀ r, (observations r).execValid = true) →
      (∀ r, (observations r).result = .ok () /\ (observations r).timing = none)) /\
  ((∃ r s, (observations r).timedCall ≠ (observations s).timedCall) →
    (∀ r, (observations r).result = .error .collectiveDescriptorMismatch /\
      (observations r).stateAfter = (observations r).stateBefore /\
      (observations r).timing = none))

end PencilSpec.Spec.Array.Transpose
