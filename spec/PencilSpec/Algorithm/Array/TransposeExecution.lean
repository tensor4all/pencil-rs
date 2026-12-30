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

variable {k : ℕ} {γ : Type}

/-! ## Agreement -/

/-- The agreement of a call; only point-to-point reserves request vectors. -/
def agreement [NeZero k] (mode : TransportMode) (calls : Fin k → ExecCall)
    (localRes : Fin k → Except TransposePreflightError γ) (reserved : Fin k → Bool) (r : Fin k) :
    Except TransposePreflightError γ :=
  match mode with
  | .allToAllv => allToAllPreflight calls localRes r
  | .pointToPoint => pointToPointPreflight calls localRes reserved r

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

/-! ### The peer table -/

/-- The points of a region. -/
def points (r : Region N) : Finset (Fin N → ℕ) := Fintype.piFinset fun a => Ico (r.lo a) (r.hi a)

lemma mem_points (r : Region N) (g : Fin N → ℕ) : g ∈ points r ↔ g ∈ r.toSet := by
  simp only [points, Fintype.mem_piFinset, mem_Ico]; rfl

lemma card_points (r : Region N) : (points r).card = r.size := by
  simp [points, Fintype.card_piFinset, Region.size, Region.ext]

include h in
/-- The receive regions partition the destination box. -/
lemma sum_recvSize (c : Fin M → ℕ) (hc : PD.Valid c) :
    ∑ j : Fin (PS.parts t), recvSize PS PD t c j.val = (PD.layout c).localLen := by
  have box : points (PD.box c) = univ.biUnion fun j : Fin (PS.parts t) =>
      points (recvRegion PS PD t c j.val) := by
    ext g
    simp only [mem_biUnion, mem_univ, true_and, mem_points]
    refine ⟨fun hg => ?_, fun ⟨j, hj⟩ => recvRegion_subset PS PD t c j hj⟩
    exact ((recvRegion_existsUnique PS PD t h c hc g).mp hg).exists
  have disjoint : (↑(univ : Finset (Fin (PS.parts t))) : Set (Fin (PS.parts t))).PairwiseDisjoint
      fun j => points (recvRegion PS PD t c j.val) := by
    intro i _ j _ ne
    refine disjoint_left.mpr fun g hi hj => ne ?_
    rw [mem_points] at hi hj
    exact ((recvRegion_existsUnique PS PD t h c hc g).mp
      (recvRegion_subset PS PD t c i hi)).unique hi hj
  have card := congrArg Finset.card box
  rw [card_biUnion fun i hi j hj ne => disjoint hi hj ne, card_points] at card
  simp only [card_points] at card
  exact card.symm.trans (Region.size_eq_localLen _)

include h in
/-- The send regions partition the source box. -/
lemma sum_sendSize (c : Fin M → ℕ) (hc : PD.Valid c) :
    ∑ j : Fin (PS.parts t), sendSize PS PD t c j.val = (PS.layout c).localLen := by
  have back : DecompChange PD PS t :=
    ⟨h.shape.symm, h.parts.symm, fun t' ht => (h.off t' ht).symm, h.changed.symm⟩
  have swap (j : ℕ) : sendSize PS PD t c j = recvSize PD PS t c j := by
    unfold sendSize recvSize
    rw [← card_points, ← card_points]
    congr 1
    ext g
    simp only [mem_points, sendRegion, recvRegion, Region.mem_inter_iff, and_comm]
  simp only [swap]
  have := sum_recvSize PD PS t back c (valid_of_change h hc)
  rw [← h.parts] at this
  exact this

/-- **F4 premise.** A rank of a 1-D sub-communicator of the Cartesian communicator is its one
coordinate, the value that `rank_to_coordinates_into` returns for it (MPI 4.1 §9.2 and §9.5.7;
`topology.rs` keeps one axis in `MPI_Cart_sub`). PR 10a states it in `MpiSemantics`. -/
def RankIsCoord {m : ℕ} (lookup : Fin m → ℕ) : Prop := ∀ j, lookup j = j.val

/-- `build_peer_metadata`: one entry for each rank `j` of the sub-communicator along the changed
axis, in rank order, with the coordinate `lookup j` that `rank_to_coordinates_into` returns for it.
Sizes and displacements are those of that coordinate, in coordinate order, which is the order of
Rust's running sums under `RankIsCoord`. -/
def planPeers (c : Fin M → ℕ) (lookup : Fin (PS.parts t) → ℕ) : List PlanPeerDescriptor :=
  List.ofFn fun j : Fin (PS.parts t) => ⟨j.val, lookup j,
    ⟨sendSize PS PD t c (lookup j), recvSize PS PD t c (lookup j), sendDisp PS PD t c (lookup j),
      recvDisp PS PD t c (lookup j)⟩, true⟩

lemma take_sum (size : ℕ → ℕ) (n i : ℕ) (hi : i ≤ n) :
    ((List.ofFn fun j : Fin n => size j.val).take i).sum = PeerSlot.disp size i := by
  induction i with
  | zero => simp [PeerSlot.disp]
  | succ i ih =>
    rw [List.sum_take_succ _ i (by rw [List.length_ofFn]; exact hi), ih (by omega),
        PeerSlot.disp_succ]
    simp

include h in
theorem planPeers_wellFormed (c : Fin M → ℕ) (hc : PD.Valid c) (lookup : Fin (PS.parts t) → ℕ)
    (rankIsCoord : RankIsCoord lookup) :
    WellFormedPlanPeers (PS.parts t) (PS.layout c).localLen (PD.layout c).localLen (c t)
      (planPeers PS PD t c lookup) := by
  obtain rfl : lookup = fun j => j.val := funext rankIsCoord
  refine ⟨by simp [planPeers], valid_of_change h hc t, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro i hi
    simp only [planPeers, List.map_ofFn, List.length_ofFn, Function.comp_def] at hi ⊢
    simp only [List.getElem_ofFn, List.map_take, List.map_ofFn, Function.comp_def]
    exact ⟨(take_sum _ _ i hi.le).symm, (take_sum _ _ i hi.le).symm⟩
  · simp only [planPeers, List.map_ofFn, Function.comp_def]
    exact List.nodup_ofFn.mpr Fin.val_injective
  · simp [planPeers]
  · simp only [planPeers, List.map_ofFn, Function.comp_def]
    exact List.nodup_ofFn.mpr Fin.val_injective
  · simp [planPeers]
  · simp only [planPeers, List.map_ofFn, Function.comp_def]
    rw [Fin.sum_ofFn]; exact sum_sendSize PS PD t h c hc
  · simp only [planPeers, List.map_ofFn, Function.comp_def]
    rw [Fin.sum_ofFn]; exact sum_recvSize PS PD t h c hc
  · simp [planPeers]

/-- The point-to-point plan of a transpose on a Cartesian communicator of `k` ranks with coordinates
`coords`, whose sub-communicators along `t` embed by `F`: rank `r` sends to rank `j` of its
sub-communicator when `j` has another coordinate `lookup j` and the count is nonzero. The
agreements run on all `k` ranks. -/
def plan (F : P2pOverlap.Model.Fibres k (PS.parts t)) (coords : Fin k → Fin M → ℕ)
    (lookup : Fin (PS.parts t) → ℕ) (preflight reserved : Fin k → Bool) :
    P2pOverlap.Model.Plan k (PS.parts t) :=
  { F with
    edge := fun r j => decide (lookup j ≠ coords r t) &&
      decide (sendSize PS PD t (coords r) (lookup j) * extra ≠ 0)
    preflight := preflight
    reserved := reserved }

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

/-- **`PreCallbackValueBoundary`.** When rank `r` is about to run its callback, its completed
receives are all that the unpacking reads, so the callback sees the transposed values. `embeds`
says that rank `j` of the sub-communicator of `r` has the coordinates of `r` with `lookup j` on
axis `t`; with `RankIsCoord` the completed ranks are coordinates. `inPlace` selects where the self
region comes from. -/
theorem callback_boundary (F : P2pOverlap.Model.Fibres k (PS.parts t))
    (coords : Fin k → Fin M → ℕ) (lookup : Fin (PS.parts t) → ℕ) (rankIsCoord : RankIsCoord lookup)
    (r : Fin k) (hc : PD.Valid (coords r))
    (embeds : ∀ j, coords (F.peer r j) = Function.update (coords r) t (lookup j))
    {expected : ℕ → α} (spec : Expected PS PD extra src (coords r) expected)
    (preflight reserved : Fin k → Bool) (ranks : P2pOverlap.Model.Ranks k (PS.parts t))
    (inPlace : Bool) (running : ranks r = .run)
    (stale : Fin (recvLen PS PD t (coords r) extra) → α) (before : ℕ → α) :
    PreCallbackValueBoundary ((PD.layout (coords r)).localLen * extra)
      (unpackFrom PS PD t h extra (coords r) hc
        (if inPlace then selfPacked PS PD t extra src (coords r) (valid_of_change h hc t)
          else selfCopy PS src (coords r))
        (received PS PD t extra src (coords r) (valid_of_change h hc t)
          (P2pOverlap.Model.requests (plan PS PD t extra F coords lookup preflight reserved) r
            (ranks r)).completedRecv
          stale)
        before) expected := by
  refine (unpackFrom_values PS PD t h extra src (coords r) hc spec _ (fun e he g hg => ?_) _
    (fun j other size => ?_) stale before 0).1
  · cases inPlace
    · rfl
    · exact selfPacked_eq PS PD t extra src (coords r) _ e g he hg
  · have self : lookup (F.index r) = coords r t := by
      have := congrFun (embeds (F.index r)) t
      rwa [F.peer_index, Function.update_self, eq_comm] at this
    have peer : coords (F.peer r j) = Function.update (coords r) t j.val := by
      rw [embeds, rankIsCoord]
    rw [running]
    simp only [P2pOverlap.Model.requests, P2pOverlap.Model.incoming, plan, mem_filter, mem_univ,
      true_and, Bool.and_eq_true, decide_eq_true_eq, self, peer, Function.update_self]
    refine ⟨fun eq => other eq.symm, ?_⟩
    show (sendRegion PS PD t (Function.update (coords r) t j.val) (coords r t)).size * extra ≠ 0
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

/-! ## One call -/

/-- The buffers of one rank that a call can write, and the layout of its in-place array (`None` is
poisoned). `source` is the separate source of an out-of-place call. -/
structure Buffers (α : Type) where
  source : ℕ → α
  storage : ℕ → α
  active : Option ℕ
  send : ℕ → α
  receive : ℕ → α

/-- The caller's data and the key that the plan caches. -/
structure RankState (α : Type) where
  data : Buffers α
  cache : Option (ℕ × ℕ × ℕ)

/-- What one rank brings to a call besides its state and the plan. -/
structure Local where
  usizeMax : ℕ
  countMax : ℕ
  workspace : WorkspaceLengths
  /-- Whether the count vectors can be allocated. -/
  allocates : Bool
  planSource : ℕ
  planDestination : ℕ
  /-- The layouts and extra shapes of the two views of an out-of-place call. -/
  views : ℕ × ℕ
  extras : List ℕ × List ℕ
  /-- Whether the in-place array registers the destination layout. -/
  registered : Bool
  /-- Whether the request vectors can be allocated; the agreement reads it, not the preflight. -/
  reserved : Bool

/-- A transpose of `source` to `destination` on `k` ranks. -/
structure Setting (N M k : ℕ) where
  source : Pencil N M
  destination : Pencil N M
  axis : Fin M
  change : DecompChange source destination axis
  extra : ℕ
  coords : Fin k → Fin M → ℕ
  valid : ∀ r, destination.Valid (coords r)
  rankAt : (Fin M → ℕ) → Fin k
  own : ∀ r, rankAt (coords r) = r
  /-- The coordinate that `rank_to_coordinates_into` returns for each rank of a sub-communicator
  along `axis`. -/
  lookup : Fin (source.parts axis) → ℕ
  mode : TransportMode
  inPlace : Bool
  locals : Fin k → Local

namespace Setting

variable {N M : ℕ} {α : Type} (T : Setting N M k)

/-- `build_peer_metadata`: the ranks of the sub-communicator along the changed axis, with the sizes
and prefix sums of the regions of their coordinates. The regions lie in the local boxes by
construction. -/
def peers (r : Fin k) : List PlanPeerDescriptor :=
  planPeers T.source T.destination T.axis (T.coords r) T.lookup

/-- The input of `prepare_common`: the plan, the storage lengths and the key cached in this
state. -/
def common (r : Fin k) (s : RankState α) : Common where
  usizeMax := (T.locals r).usizeMax
  countMax := (T.locals r).countMax
  mode := T.mode
  peers := T.peers r
  extent := T.source.parts T.axis
  batch := T.extra
  sourceLen := (T.source.layout (T.coords r)).localLen * T.extra
  destinationLen := (T.destination.layout (T.coords r)).localLen * T.extra
  cached := s.cache
  workspace := (T.locals r).workspace
  allocates := (T.locals r).allocates

/-- `prepare_execution` or `prepare_in_place` on the state of a rank. -/
def check (r : Fin k) (s : RankState α) : Except TransposePreflightError (ℕ × ℕ) :=
  let l := T.locals r
  if T.inPlace then prepareInPlace (T.common r s) l.planSource s.data.active l.registered
  else prepareViews (T.common r s) l.planSource l.planDestination l.views.1 l.views.2 l.extras.1
    l.extras.2

/-- Whether the layout checks pass, so that `prepare_common` runs. -/
def reaches (r : Fin k) (s : RankState α) : Bool :=
  let l := T.locals r
  if T.inPlace then s.data.active == some l.planSource && l.registered
  else l.views.1 == l.planSource && l.views.2 == l.planDestination && l.extras.1 == l.extras.2

/-- The storage that a call reads. -/
def input (d : Buffers α) : ℕ → α := if T.inPlace then d.storage else d.source

/-- The input of every rank, by process coordinates. -/
def sources (before : Fin k → RankState α) (c : Fin M → ℕ) : ℕ → α :=
  T.input (before (T.rankAt c)).data

lemma onGrid (r : Fin k) : T.coords r T.axis < T.source.parts T.axis :=
  valid_of_change T.change (T.valid r) T.axis

/-- The invariant of the cached key: its requirements passed for this plan. -/
def CacheOk (r : Fin k) (cache : Option (ℕ × ℕ × ℕ)) : Prop :=
  ∀ key, cache = some key → ∃ req, requirements (T.locals r).usizeMax (T.locals r).countMax T.mode
    ((T.peers r).map (·.seg)) key.1 = some req

/-- The plan and storage of a call are well formed, so `prepareViews_eq_spec` and
`prepareInPlace_eq_spec` apply to `check`. -/
theorem common_wellFormed (r : Fin k) (s : RankState α) (cache : T.CacheOk r s.cache)
    (rankIsCoord : RankIsCoord T.lookup) : (T.common r s).WellFormed where
  peers := ⟨_, _, _, planPeers_wellFormed T.source T.destination T.axis T.change (T.coords r)
    (T.valid r) T.lookup rankIsCoord, rfl, rfl⟩
  cached := cache

/-! ### The payload steps -/

/-- `pack_source`: the send buffer up to its required length. Out of place the self send segment
is skipped and stays stale (`skip_self = true`); in place it is packed because the self copy reads
the packed bytes (`AllToAllvTransposePlan::execute_in_place_impl`,
`PointToPointTransposePlan::execute_in_place_with_callback`). -/
noncomputable def pack (before : Fin k → RankState α) (r : Fin k) (d : Buffers α) : Buffers α :=
  { d with send := fun i =>
      if hi : i < sendLen T.source T.destination T.axis (T.coords r) T.extra then
        if T.inPlace = false ∧
            ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
              (sendSize T.source T.destination T.axis (T.coords r))).symm ⟨i, hi⟩).1.val =
              T.coords r T.axis then
          d.send i
        else
          sendBuffer T.source T.destination T.axis (T.coords r) T.extra (T.sources before) ⟨i, hi⟩
      else d.send i }

/-- The exchange: the receive buffer up to its required length. The self receive segment stays
unchanged in both modes: Alltoallv zeroes the self counts and point-to-point has no self edge. -/
noncomputable def exchange (before : Fin k → RankState α) (r : Fin k) (d : Buffers α) :
    Buffers α :=
  { d with receive := fun i =>
      if hi : i < recvLen T.source T.destination T.axis (T.coords r) T.extra then
        if ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
            (recvSize T.source T.destination T.axis (T.coords r))).symm ⟨i, hi⟩).1.val =
            T.coords r T.axis then
          d.receive i
        else
          exchangedBuffer T.source T.destination T.axis (T.coords r) (T.onGrid r) T.extra
            (T.sources before) ⟨i, hi⟩
      else d.receive i }

/-- In place, every send segment is packed, the self segment included. -/
theorem pack_in_place (before : Fin k → RankState α) (r : Fin k) (d : Buffers α)
    (h : T.inPlace = true)
    (w : PeerSlot (T.source.parts T.axis) T.extra
      (sendSize T.source T.destination T.axis (T.coords r))) :
    (T.pack before r d).send (PeerSlot.index w) =
      sendBuffer T.source T.destination T.axis (T.coords r) T.extra (T.sources before)
        (PeerSlot.peerEquiv _ _ _ w) := by
  simp only [pack, h]
  exact dite_eq_left (PeerSlot.index_lt_len w)

/-- Out of place, the self send segment keeps its stale words. -/
theorem pack_self_out_of_place (before : Fin k → RankState α) (r : Fin k) (d : Buffers α)
    (h : T.inPlace = false)
    (w : PeerSlot (T.source.parts T.axis) T.extra
      (sendSize T.source T.destination T.axis (T.coords r)))
    (self : w.1.val = T.coords r T.axis) :
    (T.pack before r d).send (PeerSlot.index w) = d.send (PeerSlot.index w) := by
  have hi : PeerSlot.index w < sendLen T.source T.destination T.axis (T.coords r) T.extra :=
    PeerSlot.index_lt_len w
  simp only [pack, h]
  rw [dite_eq_left hi]
  simp [PeerSlot.peerEquiv_symm_index, self]

/-- In both modes, every peer send segment but the self one is packed. -/
theorem pack_peer (before : Fin k → RankState α) (r : Fin k) (d : Buffers α)
    (w : PeerSlot (T.source.parts T.axis) T.extra
      (sendSize T.source T.destination T.axis (T.coords r)))
    (peer : w.1.val ≠ T.coords r T.axis) :
    (T.pack before r d).send (PeerSlot.index w) =
      sendBuffer T.source T.destination T.axis (T.coords r) T.extra (T.sources before)
        (PeerSlot.peerEquiv _ _ _ w) := by
  have hi : PeerSlot.index w < sendLen T.source T.destination T.axis (T.coords r) T.extra :=
    PeerSlot.index_lt_len w
  simp only [pack]
  rw [dite_eq_left hi]
  simp [PeerSlot.peerEquiv_symm_index, peer]
  rfl

theorem exchange_receive_self (before : Fin k → RankState α) (r : Fin k) (d : Buffers α)
    (i : ℕ) (hi : i < recvLen T.source T.destination T.axis (T.coords r) T.extra)
    (self : ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
        (recvSize T.source T.destination T.axis (T.coords r))).symm ⟨i, hi⟩).1.val =
        T.coords r T.axis) :
    (T.exchange before r d).receive i = d.receive i := by
  simp [exchange, hi, self]

theorem exchange_receive_peer (before : Fin k → RankState α) (r : Fin k) (d : Buffers α)
    (i : ℕ) (hi : i < recvLen T.source T.destination T.axis (T.coords r) T.extra)
    (peer : ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
        (recvSize T.source T.destination T.axis (T.coords r))).symm ⟨i, hi⟩).1.val ≠
        T.coords r T.axis) :
    (T.exchange before r d).receive i =
      exchangedBuffer T.source T.destination T.axis (T.coords r) (T.onGrid r) T.extra
        (T.sources before) ⟨i, hi⟩ := by
  simp [exchange, hi, peer]

/-- The self region: from the source out of place, from the send buffer in place. -/
noncomputable def self (r : Fin k) (d : Buffers α) (e : ℕ) (g : Fin N → ℕ) : α := by
  classical exact
  if T.inPlace then
    if hg : e < T.extra ∧
        g ∈ (sendRegion T.source T.destination T.axis (T.coords r) (T.coords r T.axis)).toSet then
      d.send (PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
        (sendSize T.source T.destination T.axis (T.coords r))
        ⟨⟨T.coords r T.axis, T.onGrid r⟩, ⟨e, hg.1⟩, ⟨_, Region.payload_lt _ g hg.2⟩⟩).val
    else d.send 0
  else d.source (e * (T.source.layout (T.coords r)).localLen +
    (T.source.layout (T.coords r)).off g)

/-- `begin_in_place_write` poisons an in-place array; then the unpacking writes the storage. -/
noncomputable def unpack (r : Fin k) (d : Buffers α) : Buffers α :=
  { d with
    active := if T.inPlace then none else d.active
    storage := unpackFrom T.source T.destination T.axis T.change T.extra (T.coords r) (T.valid r)
      (T.self r d) (fun i => d.receive i.val) d.storage }

/-- `commit`: the in-place array now has the destination layout. -/
def commit (r : Fin k) (d : Buffers α) : Buffers α :=
  { d with active := if T.inPlace then some (T.locals r).planDestination else d.active }

/-! ### The call -/

/-- `execute_views_impl` and `execute_in_place_impl` on rank `r`, as a program over the rank's
state. A header mismatch ends it before the local preflight. That preflight may change the cached key,
also when the agreement after it rejects the call. A rejected call ends before the first write. -/
noncomputable def program [NeZero k] (calls : Fin k → ExecCall) (before : Fin k → RankState α)
    (r : Fin k) : ExceptT TransposePreflightError (StateM (RankState α)) Unit := do
  if ¬ headersEqual (fun s => (calls s).header) then
    throw .collectiveDescriptorMismatch
  modify fun s => { s with
    cache := if T.reaches r s then cacheAfter (T.common r s) else s.cache }
  let _ ← (agreement T.mode calls (fun s => T.check s (before s))
    (fun s => (T.locals s).reserved) r : Except TransposePreflightError (ℕ × ℕ))
  modify fun s => { s with data := T.pack before r s.data }
  modify fun s => { s with data := T.exchange before r s.data }
  modify fun s => { s with data := T.unpack r s.data }
  modify fun s => { s with data := T.commit r s.data }

/-- The result and the state of rank `r` after the call. -/
noncomputable def run [NeZero k] (calls : Fin k → ExecCall) (before : Fin k → RankState α)
    (r : Fin k) : Except TransposePreflightError Unit × RankState α :=
  (T.program calls before r).run (before r)

/-- The agreement that the call reaches. -/
def agreed [NeZero k] (calls : Fin k → ExecCall) (before : Fin k → RankState α) :
    Fin k → Except TransposePreflightError (ℕ × ℕ) :=
  agreement T.mode calls (fun s => T.check s (before s)) fun s => (T.locals s).reserved

/-- The cached key after the call. -/
def cached [NeZero k] (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k) :
    Option (ℕ × ℕ × ℕ) :=
  if ¬ headersEqual (fun s => (calls s).header) then (before r).cache
  else if T.reaches r (before r) then cacheAfter (T.common r (before r)) else (before r).cache

lemma run_error [NeZero k] (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    {e : TransposePreflightError} (h : T.agreed calls before r = .error e) :
    T.run calls before r = (.error e, ⟨(before r).data, T.cached calls before r⟩) := by
  unfold agreed at h
  unfold run program cached
  by_cases header : headersEqual fun s => (calls s).header
  · simp only [header, not_true, ite_false]
    rw [h]
    rfl
  · have mismatch : agreement T.mode calls (fun s => T.check s (before s))
        (fun s => (T.locals s).reserved) r = .error .collectiveDescriptorMismatch := by
      cases T.mode <;> exact ite_eq_left header
    obtain rfl := Except.error.inj (h.symm.trans mismatch)
    simp only [header, not_false_eq_true, ite_true]
    rfl

lemma run_ok [NeZero k] (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    {v : ℕ × ℕ} (h : T.agreed calls before r = .ok v) :
    T.run calls before r = (.ok (), ⟨T.commit r (T.unpack r (T.exchange before r
      (T.pack before r (before r).data))), T.cached calls before r⟩) := by
  unfold agreed at h
  unfold run program cached
  have header : headersEqual fun s => (calls s).header := by
    by_contra bad
    have : agreement T.mode calls (fun s => T.check s (before s))
        (fun s => (T.locals s).reserved) r = .error .collectiveDescriptorMismatch := by
      cases T.mode <;> exact ite_eq_left bad
    rw [this] at h; cases h
  simp only [header, not_true, ite_false]
  rw [h]
  rfl

/-- A call keeps the invariant of the cached key, also when it is rejected. -/
theorem cached_ok [NeZero k] (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (ok : T.CacheOk r (before r).cache) : T.CacheOk r (T.cached calls before r) := by
  unfold cached
  split
  · exact ok
  split
  · exact cacheAfter_wellFormed (T.common r (before r)) ok
  · exact ok

/-- **`PreflightPreservesStateOnError`.** A rejected call has written no buffer and no layout of any
rank. The plan's cached key may have changed. -/
theorem run_preserves_on_error [NeZero k] (calls : Fin k → ExecCall)
    (before : Fin k → RankState α) :
    PreflightPreservesStateOnError (T.agreed calls before) (fun r => (before r).data)
      fun r => (T.run calls before r).2.data := by
  intro r bad
  cases h : T.agreed calls before r with
  | error e => simp only [T.run_error calls before r h]
  | ok => rw [h] at bad; cases bad

/-- **`InPlaceSuccessPreservesTail`**, and the rest of a successful call: the active slots hold the
specified values, no slot beyond them changes, the source is kept, and an in-place array ends in the
destination layout. -/
theorem run_values [NeZero k] (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (ok : (T.run calls before r).1 = .ok ()) {expected : ℕ → α}
    (spec : Expected T.source T.destination T.extra (T.sources before) (T.coords r) expected)
    (cap : ℕ) :
    let after := (T.run calls before r).2.data
    InPlaceSuccessPreservesTail ((T.destination.layout (T.coords r)).localLen * T.extra) cap
      (before r).data.storage after.storage expected ∧
    after.source = (before r).data.source ∧
    after.active = if T.inPlace then some (T.locals r).planDestination
      else (before r).data.active := by
  cases h : T.agreed calls before r with
  | error e => rw [T.run_error calls before r h] at ok; cases ok
  | ok v =>
    rw [T.run_ok calls before r h]
    refine ⟨?_, rfl, ?_⟩
    swap
    · cases hp : T.inPlace <;> simp [commit, unpack, exchange, pack, hp]
    have mine : T.sources before (T.coords r) = T.input (before r).data := by
      unfold sources; rw [T.own r]
    let peers := univ.filter fun j : Fin (T.source.parts T.axis) => j.val ≠ T.coords r T.axis
    have buffer : (fun i : Fin (recvLen T.source T.destination T.axis (T.coords r) T.extra) =>
        (T.exchange before r (T.pack before r (before r).data)).receive i.val) =
        received T.source T.destination T.axis T.extra (T.sources before) (T.coords r)
          (valid_of_change T.change (T.valid r) T.axis) peers fun i =>
            (before r).data.receive i.val := by
      funext i
      by_cases hs : ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
          (recvSize T.source T.destination T.axis (T.coords r))).symm i).1.val = T.coords r T.axis
      · rw [T.exchange_receive_self before r _ i.val i.isLt hs]
        simp [received, peers, hs, pack]
      · rw [T.exchange_receive_peer before r _ i.val i.isLt hs]
        simp [received, peers, hs]
    have values := unpackFrom_values T.source T.destination T.axis T.change T.extra
      (T.sources before) (T.coords r) (T.valid r) spec
      (T.self r (T.exchange before r (T.pack before r (before r).data))) (fun e he g hg => ?_) peers
      (fun _ hj _ => by simp [peers, hj]) (fun i => (before r).data.receive i.val)
      (before r).data.storage cap
    · rw [← buffer] at values; exact values
    · unfold self
      cases hp : T.inPlace with
      | false =>
        simp only [Bool.false_eq_true, ite_false, selfCopy, selfCopyValue, mine, input, hp]; rfl
      | true =>
        have hg' := hg
        rw [← sendRegion_self] at hg'
        simp only [ite_true]
        rw [dite_eq_left ⟨he, hg'⟩, ← selfPacked_eq T.source T.destination T.axis T.extra
          (T.sources before) (T.coords r) (T.onGrid r) e g he hg]
        unfold selfPacked
        rw [dite_eq_left ⟨he, hg'⟩]
        simp only [exchange]
        exact T.pack_in_place before r (before r).data hp _

end Setting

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

/-- What one rank observes of a call. The fields are returned only after a successful body, and the
untimed entry has none. `encode` is any observation of the caller's data. -/
noncomputable def observe [NeZero k] {N M : ℕ} {α : Type} (T : Setting N M k)
    (calls : Fin k → TimedCall) (before : Fin k → RankState α) (encode : Buffers α → ℕ)
    (r : Fin k) : TransposeTimingObs :=
  let exec := fun s => (calls s).exec T.mode T.inPlace
  let run := T.run exec before r
  { timedCall := (calls r).timed
    operationWord := (exec r).operation
    execValid := valid T.mode (T.check r (before r)) (T.locals r).reserved
    preflightRejected := !(T.agreed exec before r).isOk
    result := run.1
    stateBefore := encode (before r).data
    stateAfter := encode run.2.data
    timing := match (calls r).timed, run.1 with
      | true, .ok _ => some (measured T.mode (calls r).clock (calls r).total)
      | _, _ => none }

/-- A successful timed call returns its fields. -/
lemma observe_timing [NeZero k] {N M : ℕ} {α : Type} (T : Setting N M k) (calls : Fin k → TimedCall)
    (before : Fin k → RankState α) (encode : Buffers α → ℕ) (r : Fin k) {v : ℕ × ℕ}
    (ok : T.agreed (fun s => (calls s).exec T.mode T.inPlace) before r = .ok v) :
    (observe T calls before encode r).timing = if (calls r).timed then
      some (measured T.mode (calls r).clock (calls r).total) else none := by
  unfold observe
  dsimp only
  rw [T.run_ok _ before r ok]
  cases (calls r).timed <;> rfl

/-- A rejected call returns none. -/
lemma observe_timing_error [NeZero k] {N M : ℕ} {α : Type} (T : Setting N M k)
    (calls : Fin k → TimedCall) (before : Fin k → RankState α) (encode : Buffers α → ℕ) (r : Fin k)
    {e : TransposePreflightError}
    (bad : T.agreed (fun s => (calls s).exec T.mode T.inPlace) before r = .error e) :
    (observe T calls before encode r).timing = none := by
  unfold observe
  dsimp only
  rw [T.run_error _ before r bad]
  cases (calls r).timed <;> rfl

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
theorem observe_timingContract [NeZero k] {N M : ℕ} {α : Type} (T : Setting N M k)
    (calls : Fin k → TimedCall) (alike : ∀ r s, (calls r).call = (calls s).call)
    (bounded : ∀ r, ((calls r).exec T.mode T.inPlace).Bounded) (before : Fin k → RankState α)
    (encode : Buffers α → ℕ) :
    TransposeTimingContract T.mode (operations T.mode T.inPlace).1 (operations T.mode T.inPlace).2
      (observe T calls before encode) := by
  generalize hl : (fun s => T.check s (before s)) = localRes
  generalize hv : (fun s => (T.locals s).reserved) = reserved
  have agree : T.agreed (fun s => (calls s).exec T.mode T.inPlace) before =
      agreement T.mode (fun s => (calls s).exec T.mode T.inPlace) localRes reserved := by
    unfold Setting.agreed; rw [hl, hv]
  have hexec (r : Fin k) : (observe T calls before encode r).execValid =
      valid T.mode (localRes r) (reserved r) := by rw [← hl, ← hv]; rfl
  have hrej (r : Fin k) : (observe T calls before encode r).preflightRejected =
      !(agreement T.mode (fun s => (calls s).exec T.mode T.inPlace) localRes reserved r).isOk := by
    rw [← agree]; rfl
  have words : (operations T.mode T.inPlace).1 ≠ (operations T.mode T.inPlace).2 := by
    cases T.mode <;> cases T.inPlace <;> decide
  have equal (same : ∀ r s, (calls r).timed = (calls s).timed) (r s : Fin k) :
      (calls r).exec T.mode T.inPlace = (calls s).exec T.mode T.inPlace := by
    unfold TimedCall.exec; rw [alike r s, same r s]
  have mismatch (r s : Fin k) (mixed : (calls r).timed ≠ (calls s).timed) (t : Fin k) :
      agreement T.mode (fun s => (calls s).exec T.mode T.inPlace) localRes reserved t =
        .error .collectiveDescriptorMismatch := by
    refine agreement_mismatch T.mode _ localRes reserved (fun h => ?_) bounded t
    have := congrFun (h.mp rfl r (mem_univ r) s (mem_univ s)) 1
    change ((calls r).exec T.mode T.inPlace).operation =
        ((calls s).exec T.mode T.inPlace).operation at this
    unfold TimedCall.exec at this
    cases hr : (calls r).timed <;> cases hs : (calls s).timed <;> simp_all
  have ok (r : Fin k)
      (h : (agreement T.mode (fun s => (calls s).exec T.mode T.inPlace) localRes reserved
        r).isOk = true)
      (s : Fin k) : valid T.mode (localRes s) (reserved s) = true := by
    by_cases same : ∀ r s, (calls r).timed = (calls s).timed
    · exact (agreement_isOk T.mode _ bounded localRes reserved (equal same) r).mp h s
    · simp only [not_forall] at same
      obtain ⟨a, b, mixed⟩ := same
      rw [mismatch a b mixed r] at h; cases h
  have fields (r : Fin k) (obs : TransposeTimingObs)
      (h : obs.timing = some (measured T.mode (calls r).clock (calls r).total)) :
      obs.validForMode T.mode := by
    unfold TransposeTimingObs.validForMode
    rw [h]
    cases T.mode <;> simp [measured, steps, record]
  have all_ok (same : ∀ r s, (calls r).timed = (calls s).timed)
      (all : ∀ r, valid T.mode (localRes r) (reserved r) = true) (r : Fin k) :
      ∃ v, agreement T.mode (fun s => (calls s).exec T.mode T.inPlace) localRes reserved r =
          .ok v := by
    have h := (agreement_isOk T.mode _ bounded localRes reserved (equal same) r).mpr all
    cases eq : agreement T.mode (fun s => (calls s).exec T.mode T.inPlace) localRes reserved r with
    | error => rw [eq] at h; cases h
    | ok v => exact ⟨v, rfl⟩
  have failed (r : Fin k) (e : TransposePreflightError)
      (h : agreement T.mode (fun s => (calls s).exec T.mode T.inPlace) localRes reserved r =
          .error e) :
      (observe T calls before encode r).result = .error e ∧
      (observe T calls before encode r).stateAfter = (observe T calls before encode r).stateBefore ∧
      (observe T calls before encode r).timing = none := by
    have hrun := T.run_error (fun s => (calls s).exec T.mode T.inPlace) before r (e := e)
      (by rw [agree]; exact h)
    unfold observe
    dsimp only
    rw [hrun]
    refine ⟨rfl, rfl, ?_⟩
    cases (calls r).timed <;> rfl
  have passed (r : Fin k) (v : ℕ × ℕ)
      (h : agreement T.mode (fun s => (calls s).exec T.mode T.inPlace) localRes reserved r =
          .ok v) :
      (observe T calls before encode r).result = .ok () ∧ (observe T calls before encode r).timing =
        if (calls r).timed then some (measured T.mode (calls r).clock (calls r).total)
          else none := by
    have hrun := T.run_ok (fun s => (calls s).exec T.mode T.inPlace) before r (v := v)
      (by rw [agree]; exact h)
    unfold observe
    dsimp only
    rw [hrun]
    refine ⟨rfl, ?_⟩
    cases (calls r).timed <;> rfl
  have cases (r : Fin k) : (∃ e, agreement T.mode (fun s => (calls s).exec T.mode T.inPlace)
        localRes reserved r = .error e) ∨
      ∃ v, agreement T.mode (fun s => (calls s).exec T.mode T.inPlace) localRes reserved r =
        .ok v := by
    cases agreement T.mode (fun s => (calls s).exec T.mode T.inPlace) localRes reserved r <;> simp
  refine ⟨words, fun r => rfl, fun r h => ?_, fun r h => ?_, fun r h => ?_, fun r h => ?_,
    fun r h => ?_, fun timed all r => ?_, fun untimed all r => ?_, fun ⟨a, b, mixed⟩ r => ?_⟩
  · rcases cases r with ⟨e, he⟩ | ⟨v, hv⟩
    · rw [(failed r e he).1] at h; cases h
    · rw [hexec]; exact ok r (by rw [hv]; rfl) r
  · rcases cases r with ⟨e, he⟩ | ⟨v, hv⟩
    · exact (failed r e he).2.2
    · rw [(passed r v hv).1] at h; cases h
  · rcases cases r with ⟨e, he⟩ | ⟨v, hv⟩
    · obtain ⟨h1, h2, h3⟩ := failed r e he
      exact ⟨by rw [h1]; rfl, h2, h3⟩
    · rw [hrej, hv] at h; cases h
  · rcases cases r with ⟨e, he⟩ | ⟨v, hv⟩
    · exact (failed r e he).2.2
    · exact (passed r v hv).2.trans (ite_eq_right (by
        change (calls r).timed = false at h; rw [h]; exact Bool.false_ne_true))
  · rcases cases r with ⟨e, he⟩ | ⟨v, hv⟩
    · rw [(failed r e he).2.2] at h; cases h
    · refine ⟨by rw [hexec]; exact ok r (by rw [hv]; rfl) r, ?_⟩
      have ht := (passed r v hv).2
      by_cases timed : (calls r).timed = true
      · exact fields r _ (ht.trans (ite_eq_left timed))
      · rw [ht, ite_eq_right timed] at h; cases h
  · obtain ⟨v, hv⟩ := all_ok (fun r s => (timed r).trans (timed s).symm)
      (fun r => by rw [← hexec]; exact all r) r
    exact ⟨(passed r v hv).1, by
      rw [(passed r v hv).2]; exact congrArg Option.isSome (ite_eq_left (timed r))⟩
  · obtain ⟨v, hv⟩ := all_ok (fun r s => (untimed r).trans (untimed s).symm)
      (fun r => by rw [← hexec]; exact all r) r
    exact ⟨(passed r v hv).1, (passed r v hv).2.trans (ite_eq_right (by
      have := untimed r; change (calls r).timed = false at this; rw [this]
      exact Bool.false_ne_true))⟩
  · exact failed r _ (mismatch a b mixed r)

end PencilSpec.Algorithm.Array.TransposeExecution
