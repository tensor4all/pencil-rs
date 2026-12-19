import Mathlib.Data.Finset.Card
import Mathlib.Tactic.IntervalCases
import Lean.Elab.Tactic.Omega
import PencilSpec.Spec.Distribution
import PencilSpec.Spec.Collectives
import PencilSpec.Spec.P2pTransposeContract

/-!
# First-principles local and distributed transpose contracts

Defines what any valid local or distributed transpose must satisfy
independently of packed peer buffers (`PeerSlot`), `skip_self` shortcuts, or
strided loop cursors (`RegionWalk`):

- `LocalTransposePreservesValues`: every owned logical point `(g, e)` keeps its
  value across a change of local storage layout on the same box.
- `DistributedTransposePreservesValues`: every global `(g, e)` owned by source
  rank `cs` and destination rank `cd` lands at `cd`'s slot for `(g, e)` with
  `cs`'s source value, and every destination slot originates from a unique
  `(g, e)` (`UniqueValueOrigin`).
- API state-preservation boundaries: ordinary preflight rejection leaves
  caller buffers unchanged (`PreflightFailurePreservesState`), successful
  in-place execution preserves the excess registered tail
  (`InPlaceSuccessPreservesTail`), and callback value guarantees hold at the
  pre-callback boundary (`PreCallbackValueBoundary`); MPI failure and
  arbitrary panic rollback are explicitly outside this contract.

Transport limits, workspace requirements, execution preflight, and timing
contracts are modeled below without importing algorithm or implementation layers.
-/

namespace PencilSpec.Spec.Transpose

open PencilSpec.Spec.Distribution

/-- Logical value preservation for a local transpose (same owned spatial box,
changed local memory layout). -/
def LocalTransposePreservesValues {Point α : Type}
    (srcSlot dstSlot : Point → ℕ) (srcBuf dstBuf : ℕ → α) : Prop :=
  ∀ p, dstBuf (dstSlot p) = srcBuf (srcSlot p)

/-- Logical value preservation for a distributed transpose between two
distributions over the same global spatial shape (explicitly requiring
`PS.globalShape = PD.globalShape` so dropping trailing elements is rejected). -/
def DistributedTransposePreservesValues {N M : ℕ} {α : Type}
    (PS PD : PencilDist N M)
    (srcSlot dstSlot : (Fin M → ℕ) → (Fin N → ℕ) → ℕ → ℕ)
    (srcBuf dstBuf : (Fin M → ℕ) → ℕ → α)
    (extra : ℕ) : Prop :=
  PS.globalShape = PD.globalShape ∧
  ∀ g, PS.ValidGlobal g →
    ∀ cs cd, PS.Owns cs g → PD.Owns cd g →
      ∀ e < extra, dstBuf cd (dstSlot cd g e) = srcBuf cs (srcSlot cs g e)

/-- Every occupied destination slot corresponds to at most one `(g, e)` pair
(unique value origin). -/
def UniqueValueOrigin {N M : ℕ}
    (PD : PencilDist N M) (cd : Fin M → ℕ) (extra : ℕ)
    (dstSlot : (Fin N → ℕ) → ℕ → ℕ) : Prop :=
  ∀ g₁ g₂, PD.Owns cd g₁ → PD.Owns cd g₂ →
    ∀ e₁ < extra, ∀ e₂ < extra,
      dstSlot g₁ e₁ = dstSlot g₂ e₂ → g₁ = g₂ ∧ e₁ = e₂

/-- Ordinary preflight failure leaves destination storage and active state
unchanged. -/
def PreflightFailurePreservesState {State : Type}
    (before after : State) : Prop :=
  after = before

/-- Successful in-place execution writes the active region `0 ..< activeLen`
and preserves any excess registered tail `activeLen ≤ i < cap`. -/
def InPlaceSuccessPreservesTail {α : Type}
    (activeLen cap : ℕ) (before after expected : ℕ → α) : Prop :=
  (∀ i < activeLen, after i = expected i) ∧
  (∀ i, activeLen ≤ i → i < cap → after i = before i)

/-- Pre-callback boundary: the destination buffer visible at callback entry
holds the transposed values; post-callback mutations or poisoned state after
a callback error are governed by the callback protocol rather than this
predicate. -/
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

private theorem sum_map_mul_right (xs : List Nat) (batch : Nat) :
    (xs.map (· * batch)).sum = xs.sum * batch := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp [ih, Nat.add_mul]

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

private theorem nodup_bounded_list_covers (extent coord : Nat) (coords : List Nat)
    (hlen : coords.length = extent) (hnodup : coords.Nodup)
    (hbound : ∀ c ∈ coords, c < extent) (hcoord : coord < extent) : coord ∈ coords := by
  have hsubset : coords.toFinset ⊆ Finset.range extent := by
    intro c hc
    exact Finset.mem_range.mpr (hbound c (List.mem_toFinset.mp hc))
  have hcard : coords.toFinset.card = extent := by
    rw [List.toFinset_card_of_nodup hnodup, hlen]
  have heq : coords.toFinset = Finset.range extent :=
    Finset.eq_of_subset_of_card_le hsubset (by rw [hcard, Finset.card_range])
  have hmem : coord ∈ coords.toFinset := by
    rw [heq]
    exact Finset.mem_range.mpr hcoord
  exact List.mem_toFinset.mp hmem

/-- A successful requirements fold discharges every post-count bound when its
peer metadata satisfies the constructor invariants. -/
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
  rcases hWF with ⟨hLen, hLocal, hPrefix, hRanksNodup, hRanksBound,
    hCoordsNodup, hCoordsBound, hSendTotal, hRecvTotal, hRegions⟩
  let segments := peers.map PlanPeerDescriptor.seg
  have hFold := workspaceRequirementsFold_some usizeMax countMax mode batch (0, 0)
    segments (reqSend, reqRecv) hReq
  rcases hFold with ⟨hSegmentsValid, hReqSendSum, hReqRecvSum⟩
  have hSendScaled : reqSend =
      ((segments.map fun seg => seg.sendSpatialLen * batch).sum) := by
    simpa [segments, List.map_map, Function.comp_def] using hReqSendSum
  have hRecvScaled : reqRecv =
      ((segments.map fun seg => seg.recvSpatialLen * batch).sum) := by
    simpa [segments, List.map_map, Function.comp_def] using hReqRecvSum
  have hSendScale :
      (segments.map fun seg => seg.sendSpatialLen * batch).sum =
        (segments.map PeerSpatialSegment.sendSpatialLen).sum * batch := by
    simpa only [List.map_map, Function.comp_def] using
      sum_map_mul_right (segments.map PeerSpatialSegment.sendSpatialLen) batch
  have hRecvScale :
      (segments.map fun seg => seg.recvSpatialLen * batch).sum =
        (segments.map PeerSpatialSegment.recvSpatialLen).sum * batch := by
    simpa only [List.map_map, Function.comp_def] using
      sum_map_mul_right (segments.map PeerSpatialSegment.recvSpatialLen) batch
  have hSendTotalSegments : (segments.map PeerSpatialSegment.sendSpatialLen).sum =
      sourceSpatialLen := by
    simpa [segments, List.map_map, Function.comp_def] using hSendTotal
  have hRecvTotalSegments : (segments.map PeerSpatialSegment.recvSpatialLen).sum =
      destinationSpatialLen := by
    simpa [segments, List.map_map, Function.comp_def] using hRecvTotal
  have hReqSendTotal : reqSend = (segments.map PeerSpatialSegment.sendSpatialLen).sum * batch :=
    hSendScaled.trans hSendScale
  have hReqRecvTotal : reqRecv = (segments.map PeerSpatialSegment.recvSpatialLen).sum * batch :=
    hRecvScaled.trans hRecvScale
  have hReqSource : reqSend = sourceLen := by
    calc
      reqSend = (segments.map PeerSpatialSegment.sendSpatialLen).sum * batch := hReqSendTotal
      _ = sourceSpatialLen * batch := by rw [hSendTotalSegments]
      _ = sourceLen := hSrcLen.symm
  have hReqDestination : reqRecv = destinationLen := by
    calc
      reqRecv = (segments.map PeerSpatialSegment.recvSpatialLen).sum * batch := hReqRecvTotal
      _ = destinationSpatialLen * batch := by rw [hRecvTotalSegments]
      _ = destinationLen := hDstLen.symm
  have hPartitionBounds := prefixConsistent_implies_partition_bounds hPrefix
  have hCoordsBound' : ∀ c ∈ peers.map PlanPeerDescriptor.peerCoord, c < axisExtent := by
    intro coord hcoord
    rcases List.mem_map.mp hcoord with ⟨peer, hpeer, rfl⟩
    exact hCoordsBound peer hpeer
  have hLocalPeer : ∃ p ∈ peers, p.peerCoord = localCoord := by
    have hcoordMem := nodup_bounded_list_covers axisExtent localCoord
      (peers.map PlanPeerDescriptor.peerCoord) (by simpa using hLen)
      hCoordsNodup hCoordsBound' hLocal
    obtain ⟨i, hi, hcoord⟩ := List.mem_iff_getElem.mp hcoordMem
    have hiPeers : i < peers.length := by simpa using hi
    refine ⟨peers[i], List.getElem_mem hiPeers, ?_⟩
    simpa using hcoord
  refine ⟨?_, hLocalPeer, ?_, hReqSource, hReqDestination, ?_, ?_, ?_⟩
  · intro p hp
    exact ⟨hRanksBound p hp, hCoordsBound p hp⟩
  · intro p hp
    have hvalid := hSegmentsValid p.seg (List.mem_map.mpr ⟨p, hp, rfl⟩)
    have hindex := List.mem_iff_getElem.mp hp
    rcases hindex with ⟨i, hi, rfl⟩
    have hiSegments : i < segments.length := by simpa [segments] using hi
    have hsendBound : peers[i].seg.sendSpatialDisp + peers[i].seg.sendSpatialLen ≤
        (segments.map PeerSpatialSegment.sendSpatialLen).sum := by
      simpa [segments] using hPartitionBounds.1 i hiSegments
    have hrecvBound : peers[i].seg.recvSpatialDisp + peers[i].seg.recvSpatialLen ≤
        (segments.map PeerSpatialSegment.recvSpatialLen).sum := by
      simpa [segments] using hPartitionBounds.2 i hiSegments
    have hsendEnd :
        (peers[i].seg.sendSpatialDisp + peers[i].seg.sendSpatialLen) * batch ≤
          (segments.map PeerSpatialSegment.sendSpatialLen).sum * batch :=
      Nat.mul_le_mul_right batch hsendBound
    have hrecvEnd :
        (peers[i].seg.recvSpatialDisp + peers[i].seg.recvSpatialLen) * batch ≤
          (segments.map PeerSpatialSegment.recvSpatialLen).sum * batch :=
      Nat.mul_le_mul_right batch hrecvBound
    refine ⟨hvalid.1, hvalid.2, ?_, ?_⟩
    · rw [Nat.add_mul] at hsendEnd
      rw [← hReqSendTotal] at hsendEnd
      omega
    · rw [Nat.add_mul] at hrecvEnd
      rw [← hReqRecvTotal] at hrecvEnd
      omega
  · calc
      (peers.map (fun p => p.seg.sendSpatialLen * batch)).sum =
          (segments.map (fun seg => seg.sendSpatialLen * batch)).sum := by
            simp [segments, List.map_map, Function.comp_def]
      _ = (segments.map PeerSpatialSegment.sendSpatialLen).sum * batch := hSendScale
      _ = sourceSpatialLen * batch := by rw [hSendTotalSegments]
      _ = sourceLen := hSrcLen.symm
  · calc
      (peers.map (fun p => p.seg.recvSpatialLen * batch)).sum =
          (segments.map (fun seg => seg.recvSpatialLen * batch)).sum := by
            simp [segments, List.map_map, Function.comp_def]
      _ = (segments.map PeerSpatialSegment.recvSpatialLen).sum * batch := hRecvScale
      _ = destinationSpatialLen * batch := by rw [hRecvTotalSegments]
      _ = destinationLen := hDstLen.symm
  · intro p hp
    exact hRegions p hp

/-- Counts and displacements use different limits: only Alltoallv passes its
MPI displacement to the transport. -/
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

/-- Models the local preflight for a constructed plan satisfying
`WellFormedPlanPeers`. The caller derives `batch = srcExtra.prod ≤ usizeMax`
from `ExtraShape`. Array construction and its storage-length checks are outside
this model. -/
def transposeViewsLocalPreflight (usizeMax countMax : Nat) (mode : TransportMode)
    (peers : List PlanPeerDescriptor)
    (planSourceId planDestId srcLayoutId dstLayoutId : Nat)
    (srcExtra dstExtra : List Nat) (batch : Nat)
    (ws : WorkspaceLengths) (countsAllocOk : Bool := true) :
    Except TransposePreflightError (Nat × Nat) :=
  if srcLayoutId != planSourceId then .error .sourceLayoutMismatch
  else if dstLayoutId != planDestId then .error .destinationLayoutMismatch
  else if srcExtra != dstExtra then .error .extraShapeMismatch
  else match workspaceRequirementsSpec usizeMax countMax mode (peers.map (·.seg)) batch with
    | none => .error .countOverflow
    | some req =>
        if ¬ WorkspaceSufficient req ws then
          .error (.workspaceTooSmall req.1 ws.sendLen req.2 ws.recvLen)
        else if !countsAllocOk then .error .preparationFailed
        else .ok req

/-- The registration check precedes workspace checks in `prepare_in_place`.
Models this preflight for a constructed plan satisfying `WellFormedPlanPeers`.
`ManyPencilArray::from_vec` and `from_elem` establish a non-poisoned state,
`active_index < pencils.len()`, and registered storage lengths with checked
`local_len * batch ≤ usizeMax`. The `.poisoned` result represents
`TransposeError::Array(ArrayError::Poisoned)`. Errors from `local_storage_len`
projected through `TransposeError::Array` are not modeled. -/
def transposeInPlaceLocalPreflight (usizeMax countMax : Nat) (mode : TransportMode)
    (peers : List PlanPeerDescriptor)
    (planSourceId activeLayoutId : Nat)
    (isPoisoned destinationRegistered : Bool) (batch : Nat)
    (ws : WorkspaceLengths) (countsAllocOk : Bool := true) :
    Except TransposePreflightError (Nat × Nat) :=
  if isPoisoned then .error .poisoned
  else if activeLayoutId != planSourceId then .error .sourceLayoutMismatch
  else if !destinationRegistered then .error .destinationLayoutMismatch
  else match workspaceRequirementsSpec usizeMax countMax mode (peers.map (·.seg)) batch with
    | none => .error .countOverflow
    | some req =>
        if ¬ WorkspaceSufficient req ws then
          .error (.workspaceTooSmall req.1 ws.sendLen req.2 ws.recvLen)
        else if !countsAllocOk then .error .preparationFailed
        else .ok req

def AllToAllvExecutionPreflightContract {k : Nat} {Hdr Desc alpha : Type}
    (header : Fin k → Hdr) (desc : Fin k → Desc)
    (localRes agreed : Fin k → Except TransposePreflightError alpha) : Prop :=
  PencilSpec.Spec.Collectives.CollectivePreflightContract
    .collectiveDescriptorMismatch .preparationFailed .collectivePreconditionFailed
    header (fun _ => true) desc localRes agreed

def PointToPointExecutionPreflightContract {k : Nat} {Hdr Desc alpha : Type}
    (header : Fin k → Hdr) (desc : Fin k → Desc)
    (localRes : Fin k → Except TransposePreflightError alpha)
    (reserved : Fin k → Bool) (agreed : Fin k → Except TransposePreflightError alpha) : Prop :=
  PencilSpec.Spec.Collectives.P2pExecutionPreflightContract
    .collectiveDescriptorMismatch .preparationFailed .preparationFailed
    .collectivePreconditionFailed header (fun _ => true) desc localRes reserved agreed

def p2pOutcomeToError (localError : TransposePreflightError)
    (outcome : PencilSpec.Spec.P2pTransposeContract.Outcome) : Option TransposePreflightError :=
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
    PencilSpec.Spec.Collectives.agreePreflightWithPeer Finset.univ
      .collectivePreconditionFailed (p2pStage4Result localRes reserved) rank
  else
    PencilSpec.Spec.Collectives.agreePreflightWithPeer Finset.univ
      .collectivePreconditionFailed localRes rank

theorem p2pExecutionPreflight_projects_to_p2pFailure
    {k : Nat} {alpha : Type}
    (localRes : Fin k → Except TransposePreflightError alpha)
    (reserved : Fin k → Bool)
    (c : PencilSpec.Spec.P2pTransposeContract.Input k)
    (hPre : ∀ r, c.preflight r = (localRes r).isOk)
    (hRes : ∀ r, c.reserve r = ((localRes r).isOk && reserved r))
    (hBad : ¬ PencilSpec.Spec.P2pTransposeContract.Admitted c) :
    (∀ r, c.preflight r = false → c.reserve r = false) /\
    (∀ r, preflightErrorOf (p2pExecutionPreflightResult localRes reserved r) =
      p2pOutcomeToError
        (match localRes r with | .error e => e | .ok _ => .preparationFailed)
        (PencilSpec.Spec.P2pTransposeContract.failure c r)) := by
  constructor
  · intro r hfalse
    have hlocal : (localRes r).isOk = false := by rw [← hPre r]; exact hfalse
    rw [hRes, hlocal]
    rfl
  · intro r
    by_cases hAll : ∀ s, (localRes s).isOk = true
    · let stage4Res := p2pStage4Result localRes reserved
      have hReservedNot : ¬ ∀ s, reserved s = true := by
        intro hall
        apply hBad
        intro s
        refine ⟨by rw [hPre s]; exact hAll s, ?_⟩
        rw [hRes]
        simp [hAll s, hall s]
      have hNotAllStage : ¬ ∀ s, (stage4Res s).isOk = true := by
        intro hall
        apply hReservedNot
        intro s
        have hs := hall s
        cases hlocal : localRes s with
        | error error =>
          change (p2pStage4Result localRes reserved s).isOk = true at hs
          simp only [p2pStage4Result, hlocal] at hs
          change false = true at hs
          cases hs
        | ok value =>
          cases hr : reserved s with
          | false =>
            change (p2pStage4Result localRes reserved s).isOk = true at hs
            simp only [p2pStage4Result, hlocal, hr] at hs
            change false = true at hs
            cases hs
          | true => rfl
      have hStageInvalid : PencilSpec.Spec.Collectives.CollectiveAllValid Finset.univ
          (fun s => (stage4Res s).isOk) false := by
        unfold PencilSpec.Spec.Collectives.CollectiveAllValid
        constructor
        · intro hfalse
          cases hfalse
        · intro hall
          exact False.elim (hNotAllStage (fun s => hall s (Finset.mem_univ s)))
      have hAgreement := PencilSpec.Spec.Collectives.agreePreflightWithPeer_at_failure
        (Fin k) TransposePreflightError alpha Finset.univ
        .collectivePreconditionFailed stage4Res r (Finset.mem_univ r) hStageInvalid
      have hPreAll : ∀ s, c.preflight s = true := by
        intro s
        rw [hPre s]
        exact hAll s
      have hFailure :
          PencilSpec.Spec.P2pTransposeContract.failure c r =
            if reserved r then .peerReserveErr else .localReserveErr := by
        unfold PencilSpec.Spec.P2pTransposeContract.failure
        simp [hPreAll, hRes, hAll]
      cases hr : reserved r with
      | false =>
        cases hlocal : localRes r with
        | error error =>
          have hrall := hAll r
          rw [hlocal] at hrall
          change false = true at hrall
          cases hrall
        | ok value =>
          unfold p2pExecutionPreflightResult
          rw [ite_eq_left hAll, hAgreement, hFailure]
          simp [preflightErrorOf, p2pOutcomeToError, stage4Res, p2pStage4Result,
            hlocal, hr]
      | true =>
        cases hlocal : localRes r with
        | error error =>
          have hrall := hAll r
          rw [hlocal] at hrall
          change false = true at hrall
          cases hrall
        | ok value =>
          unfold p2pExecutionPreflightResult
          rw [ite_eq_left hAll, hAgreement, hFailure]
          simp [preflightErrorOf, p2pOutcomeToError, stage4Res, p2pStage4Result,
            hlocal, hr]
    · have hStageInvalid : PencilSpec.Spec.Collectives.CollectiveAllValid Finset.univ
          (fun s => (localRes s).isOk) false := by
        unfold PencilSpec.Spec.Collectives.CollectiveAllValid
        constructor
        · intro hfalse
          cases hfalse
        · intro hall
          have hLocalAll : ∀ s, (localRes s).isOk = true := by
            intro s
            exact hall s (Finset.mem_univ s)
          exact False.elim (hAll hLocalAll)
      have hAgreement := PencilSpec.Spec.Collectives.agreePreflightWithPeer_at_failure
        (Fin k) TransposePreflightError alpha Finset.univ
        .collectivePreconditionFailed localRes r (Finset.mem_univ r) hStageInvalid
      have hPreNot : ¬ ∀ s, c.preflight s = true := by
        intro hall
        apply hAll
        intro s
        rw [← hPre s]
        exact hall s
      have hFailure :
          PencilSpec.Spec.P2pTransposeContract.failure c r =
            if c.preflight r then .peerPreflightErr else .localPreflightErr := by
        unfold PencilSpec.Spec.P2pTransposeContract.failure
        simp [hPreNot]
      cases hr : localRes r with
      | error error =>
        have hp : c.preflight r = false := by rw [hPre r, hr]; rfl
        unfold p2pExecutionPreflightResult
        rw [ite_eq_right hAll, hAgreement, hFailure]
        simp [preflightErrorOf, p2pOutcomeToError, hp, hr]
      | ok value =>
        have hp : c.preflight r = true := by rw [hPre r, hr]; rfl
        unfold p2pExecutionPreflightResult
        rw [ite_eq_right hAll, hAgreement, hFailure]
        simp [preflightErrorOf, p2pOutcomeToError, hp, hr]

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

end PencilSpec.Spec.Transpose
