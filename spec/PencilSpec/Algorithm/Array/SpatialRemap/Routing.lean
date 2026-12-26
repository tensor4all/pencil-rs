import Mathlib.Data.Finset.Sort
import PencilSpec.Spec.Array.Remap
import PencilSpec.Algorithm.Array.SpatialRemap.AffineAndOwner

/-! Spatial remap routing: the request and value exchanges deliver every remapped value once. -/
namespace PencilSpec.Algorithm.Array.SpatialRemap.Routing

open ArrayLayout Transpose.LayoutAndLocal TransposeBuffer TransposeDistributed
open SpatialRemap.AffineAndOwner

/-! ## Request and value exchange -/

open Finset

/-- The running displacement from `validate_partition_layout`, with one sentinel for the checked
logical length. Empty segments can start at the end. -/
structure ValidPartition (ranks : ℕ) (count disp : ℕ → ℕ) (len : ℕ) : Prop where
  first : disp 0 = 0
  next : ∀ p < ranks, disp (p + 1) = disp p + count p
  last : disp ranks = len

theorem ValidPartition.prefix {ranks count disp len}
    (h : ValidPartition ranks count disp len) (p : ℕ) (hp : p ≤ ranks) :
    disp p = PeerSlot.disp count p := by
  induction p with
  | zero => simpa [PeerSlot.disp] using h.first
  | succ p ih => rw [h.next p (by omega), PeerSlot.disp_succ, ih (by omega)]

theorem ValidPartition.length_eq {ranks count disp len}
    (h : ValidPartition ranks count disp len) : PeerSlot.disp count ranks = len :=
  (h.prefix ranks le_rfl).symm.trans h.last

/-- For both request and payload buffers, checked peer metadata gives a bijection between peer
slots and the entire logical buffer. -/
noncomputable def ValidPartition.flat {ranks count disp len}
    (h : ValidPartition ranks count disp len) (extra : ℕ) :
    PeerSlot ranks extra count ≃ Fin (len * extra) :=
  (PeerSlot.peerEquiv ranks extra count).trans
    (finCongr (congrArg (· * extra) h.length_eq))

theorem ValidPartition.flat_index {ranks count disp len}
    (h : ValidPartition ranks count disp len) (extra : ℕ) (w : PeerSlot ranks extra count) :
    (h.flat extra w).val = disp w.1 * extra + w.2.1 * count w.1 + w.2.2 := by
  change (PeerSlot.peerEquiv ranks extra count w).val = _
  simp only [PeerSlot.peerEquiv_apply, h.prefix w.1 (Nat.le_of_lt w.1.isLt)]
  rfl

theorem ValidPartition.flat_in_physical_buffer {ranks count disp len}
    (h : ValidPartition ranks count disp len) (extra : ℕ) (w : PeerSlot ranks extra count) :
    disp w.1 * extra + w.2.1 * count w.1 + w.2.2 < max (len * extra) 1 := by
  rw [← h.flat_index extra w]
  exact (h.flat extra w).isLt.trans_le (le_max_left _ _)

theorem ValidPartition.no_slot_when_empty {ranks count disp len extra}
    (h : ValidPartition ranks count disp len) (hempty : len * extra = 0) :
    IsEmpty (PeerSlot ranks extra count) :=
  ⟨fun w => by have hp := (h.flat extra w).isLt; omega⟩

/-- The validated view length bounds every batch access at an in-range physical offset. The batch
stride is the local length of that pencil. -/
theorem view_index_lt {localLen extra length : ℕ} (h : length = localLen * extra)
    (e : Fin extra) (i : Fin localLen) : e.val * localLen + i.val < length := by
  have hi := (finProdFinEquiv (e, i)).isLt
  simpa [h, finProdFinEquiv_apply_val, Nat.mul_comm, Nat.add_comm] using hi

/-- Cartesian rank order is not assumed to be coordinate order. The equivalence models `rank_at`
and its inverse, the local coordinates reported to each rank. -/
abbrev RankOrder {N M : ℕ} (p : Pencil N M) (ranks : ℕ) :=
  Fin ranks ≃ {c : Fin M → ℕ // p.Valid c}

abbrev Global {N M : ℕ} (p : Pencil N M) :=
  {g : Fin N → ℕ // ∀ a, g a < p.globalShape a}

abbrev Local {N M ranks : ℕ} (p : Pencil N M) (order : RankOrder p ranks) (r : Fin ranks) :=
  {g : Global p // p.Owns g.val (order r).val}

abbrev localLen {N M ranks : ℕ} (p : Pencil N M) (order : RankOrder p ranks) (r : Fin ranks) :=
  (p.layout (order r).val).localLen

private theorem valid_box_global {N M : ℕ} (p : Pencil N M) {c : Fin M → ℕ}
    (hc : p.Valid c) {g : Fin N → ℕ} (hg : (p.layout c).inBox g) :
    ∀ a, g a < p.globalShape a := by
  intro a
  have ha : g a < (p.box c).hi a := (hg a).2
  by_cases h : ∃ t, p.dec t = a
  · obtain ⟨t, rfl⟩ := h
    rw [Pencil.box_hi_dec] at ha
    exact ha.trans_le (partEnd_le_length _ _ _ (p.parts_pos t) (hc t))
  · rw [Pencil.box_hi_of_notMem p c a (fun t ht => h ⟨t, ht⟩)] at ha
    exact ha

/-- `local_source_offset` is the bijection from in-box coordinates to physical column-major slots.
When a box is empty, both sides are empty. -/
noncomputable def localSlot {N M ranks : ℕ} (p : Pencil N M)
    (order : RankOrder p ranks) (r : Fin ranks) : Local p order r ≃ Fin (localLen p order r) :=
  Equiv.ofBijective
    (fun g => ⟨(p.layout (order r).val).off g.val.val, Layout.off_lt_localLen _ _ g.prop.2⟩) <| by
    constructor
    · intro g g' heq
      apply Subtype.ext
      apply Subtype.ext
      exact Layout.off_injOn (p.layout (order r).val) g.prop.2 g'.prop.2 (congrArg Fin.val heq)
    · intro k
      have hpos : 0 < localLen p order r := Nat.zero_lt_of_lt k.isLt
      obtain ⟨g, hg, hoff⟩ := Layout.off_exists _ (Layout.ext_pos _ hpos) k.val k.isLt
      exact ⟨⟨⟨g, valid_box_global p (order r).prop hg⟩, ⟨(order r).prop, hg⟩⟩, Fin.ext hoff⟩

theorem localSlot_index {N M ranks : ℕ} (p : Pencil N M) (order : RankOrder p ranks)
    (r : Fin ranks) (g : Local p order r) :
    (localSlot p order r g).val = (p.layout (order r).val).off g.val.val := rfl

/-- The unique rank whose pencil box contains the global point. -/
noncomputable def owner {N M ranks : ℕ} (p : Pencil N M)
    (order : RankOrder p ranks) (g : Global p) : Fin ranks :=
  let h := (p.owns_existsUnique g.val g.prop).exists
  order.symm ⟨h.choose, h.choose_spec.1⟩

private theorem owner_owns {N M ranks : ℕ} (p : Pencil N M)
    (order : RankOrder p ranks) (g : Global p) : p.Owns g.val (order (owner p order g)).val := by
  unfold owner
  rw [Equiv.apply_symm_apply]
  exact (p.owns_existsUnique g.val g.prop).exists.choose_spec

private theorem owner_eq {N M ranks : ℕ} (p : Pencil N M) (order : RankOrder p ranks)
    (r : Fin ranks) (g : Local p order r) : owner p order g.val = r := by
  apply order.injective
  apply Subtype.ext
  exact (p.owns_existsUnique g.val.val g.val.prop).unique (owner_owns p order g.val) g.prop

private noncomputable def coordinateOwner {N M ranks : ℕ} (p : Pencil N M)
    (order : RankOrder p ranks) : Global p ≃ (Σ r, Local p order r) where
  toFun g := ⟨owner p order g, ⟨g, owner_owns p order g⟩⟩
  invFun r := r.2.val
  left_inv _ := rfl
  right_inv := by
    rintro ⟨r, g⟩
    have h := owner_eq p order r g
    apply Sigma.ext h
    let g' : Local p order (owner p order g.val) := ⟨g.val, owner_owns p order g.val⟩
    change HEq g' g
    exact (Subtype.heq_iff_coe_eq (a1 := g') (a2 := g) (fun x => by rw [h])).2 rfl

/-- The unique owning rank and physical offset of each global coordinate. -/
noncomputable def pencilSlots {N M ranks : ℕ} (p : Pencil N M)
    (order : RankOrder p ranks) : Global p ≃ (Σ r, Fin (localLen p order r)) :=
  (coordinateOwner p order).trans (Equiv.sigmaCongrRight (localSlot p order))

theorem pencilSlots_owned {N M ranks : ℕ} (p : Pencil N M) (order : RankOrder p ranks)
    (r : Fin ranks) (g : Local p order r) :
    pencilSlots p order g.val = ⟨r, localSlot p order r g⟩ := by
  change (Equiv.sigmaCongrRight (localSlot p order)) (coordinateOwner p order g.val) = _
  have h : coordinateOwner p order g.val = ⟨r, g⟩ :=
    (coordinateOwner p order).apply_symm_apply ⟨r, g⟩
  rw [h]
  rfl

/-- Column-major encoding in the request buffer uses the global logical shape, not either pencil's
memory permutation. -/
def requestIndex {N M : ℕ} (p : Pencil N M) (g : Global p) : ℕ :=
  finColOff N p.globalShape g.val

theorem decode_request {N M : ℕ} (p : Pencil N M) (g : Global p) :
    finColDecode N p.globalShape (requestIndex p g) = g.val :=
  finColDecode_finColOff N p.globalShape g.val g.prop

theorem requestIndex_lt {N M : ℕ} (p : Pencil N M) (g : Global p) :
    requestIndex p g < ∏ a, p.globalShape a :=
  finColOff_lt N p.globalShape g.val g.prop

/-- Both pencils share the rank coordinates of one Cartesian communicator. -/
def sameRankOrder {N M ranks : ℕ} {ps pd : Pencil N M} (order : RankOrder ps ranks)
    (grid : ps.parts = pd.parts) : RankOrder pd ranks :=
  order.trans
    { toFun := fun c => ⟨c.val, fun t => by rw [← grid]; exact c.prop t⟩
      invFun := fun c => ⟨c.val, fun t => by rw [grid]; exact c.prop t⟩
      left_inv := fun _ => Subtype.ext rfl
      right_inv := fun _ => Subtype.ext rfl }

theorem sameRankOrder_coords {N M ranks : ℕ} {ps pd : Pencil N M}
    (order : RankOrder ps ranks) (grid : ps.parts = pd.parts) (r : Fin ranks) :
    (sameRankOrder order grid r).val = (order r).val := rfl

/-- A prepared route maps a destination slot to a source slot. -/
abbrev Addresses (ranks : ℕ) (srcLen dstLen : Fin ranks → ℕ) :=
  (Σ d, Fin (dstLen d)) ≃ (Σ s, Fin (srcLen s))

/-- One segment of the sorted request list. -/
structure Routes {ranks : ℕ} {srcLen dstLen : Fin ranks → ℕ}
    (address : Addresses ranks srcLen dstLen) where
  count : Fin ranks → Fin ranks → ℕ
  order : ∀ d s, Fin (count d s) ≃ {i : Fin (dstLen d) // (address ⟨d, i⟩).1 = s}

namespace Routes

variable {ranks : ℕ} {srcLen dstLen : Fin ranks → ℕ}
variable {address : Addresses ranks srcLen dstLen}

/-- Occurrences of one source owner in a permutation of destination routes. -/
def positions (permutation : ∀ d, Equiv.Perm (Fin (dstLen d))) (d s : Fin ranks) :
    Finset (Fin (dstLen d)) :=
  univ.filter (fun k => (address ⟨d, permutation d k⟩).1 = s)

/-- Sorting by owner makes each owner's occurrences contiguous, including when some peers have no
requests. No within-peer sort key is needed by the proof. -/
theorem positions_between (permutation : ∀ d, Equiv.Perm (Fin (dstLen d))) (d s : Fin ranks)
    (sorted : Monotone (fun k => (address ⟨d, permutation d k⟩).1))
    {i j k : Fin (dstLen d)} (hij : i ≤ j) (hjk : j ≤ k)
    (hi : i ∈ positions (address := address) permutation d s)
    (hk : k ∈ positions (address := address) permutation d s) :
    j ∈ positions (address := address) permutation d s := by
  simp only [positions, mem_filter, mem_univ, true_and] at hi hk ⊢
  exact le_antisymm ((sorted hjk).trans (le_of_eq hk)) ((le_of_eq hi.symm).trans (sorted hij))

/-- `build_owner_routes` starts with one entry per destination slot and sorts that list without
changing its entries. -/
noncomputable def ofPermutation (permutation : ∀ d, Equiv.Perm (Fin (dstLen d))) : Routes address where
  count d s := (positions (address := address) permutation d s).card
  order d s := ((positions (address := address) permutation d s).orderIsoOfFin rfl).toEquiv.trans
    ((permutation d).subtypeEquiv (by intro k; simp [positions]))

variable (routes : Routes address)

/-- `incoming_source_offsets` after the requests have been decoded: the source offset at the same
ordinal in the destination peer's request segment. -/
def sourceOffset (d s : Fin ranks) (k : Fin (routes.count d s)) : Fin (srcLen s) :=
  let q := routes.order d s k
  Fin.cast (congrArg srcLen q.prop) (address ⟨d, q.val⟩).2

private theorem sigma_cast (a b : Fin ranks) (h : a = b) (i : Fin (srcLen a)) :
    (⟨a, i⟩ : Σ s, Fin (srcLen s)) = ⟨b, Fin.cast (congrArg srcLen h) i⟩ := by
  cases h
  rfl

theorem sourceOffset_spec (d s : Fin ranks) (k : Fin (routes.count d s)) :
    address ⟨d, (routes.order d s k).val⟩ = ⟨s, routes.sourceOffset d s k⟩ :=
  (Sigma.eta _).symm.trans (sigma_cast _ _ (routes.order d s k).prop _)

/-- A destination's request segments enumerate its local spatial slots once. -/
noncomputable def requestSlots (d : Fin ranks) :
    (Σ s, Fin (routes.count d s)) ≃ Fin (dstLen d) :=
  (Equiv.sigmaCongrRight (routes.order d)).trans
    (Equiv.sigmaFiberEquiv (fun i => (address ⟨d, i⟩).1))

/-- At a source, the received request segments enumerate the source slots once. This uses the
global bijection, not just the checked request count. -/
noncomputable def sourceSlots (s : Fin ranks) : (Σ d, Fin (routes.count d s)) ≃ Fin (srcLen s) :=
  Equiv.ofBijective (fun k => routes.sourceOffset k.1 s k.2) <| by
    refine ⟨fun ⟨d, i⟩ ⟨d', j⟩ hij => ?_, fun i => ?_⟩
    · have h := address.injective ((routes.sourceOffset_spec d s i).trans
        ((congrArg (Sigma.mk s) hij).trans (routes.sourceOffset_spec d' s j).symm))
      cases congrArg Sigma.fst h
      exact congrArg (Sigma.mk d) ((routes.order d s).injective (Subtype.ext (by simpa using h)))
    · obtain ⟨⟨d, j⟩, hj⟩ := address.surjective ⟨s, i⟩
      refine ⟨⟨d, (routes.order d s).symm ⟨j, congrArg Sigma.fst hj⟩⟩, ?_⟩
      have h := routes.sourceOffset_spec d s ((routes.order d s).symm ⟨j, congrArg Sigma.fst hj⟩)
      rw [Equiv.apply_symm_apply] at h
      simpa using h.symm.trans hj

theorem received_request_total (s : Fin ranks) :
    ∑ d : Fin ranks, routes.count d s = srcLen s := by
  simpa [Fintype.card_sigma] using Fintype.card_congr (routes.sourceSlots s)

abbrev reqCount (d : Fin ranks) (s : ℕ) : ℕ := if h : s < ranks then routes.count d ⟨s, h⟩ else 0
abbrev replyCount (s : Fin ranks) (d : ℕ) : ℕ := if h : d < ranks then routes.count ⟨d, h⟩ s else 0

@[simp] theorem reqCount_at (d s : Fin ranks) : routes.reqCount d s = routes.count d s := by
  simp [reqCount, s.isLt]

@[simp] theorem replyCount_at (s d : Fin ranks) : routes.replyCount s d = routes.count d s := by
  simp [replyCount, d.isLt]

private def requestValue (word : ∀ d, Fin (dstLen d) → ℕ) (d : Fin ranks)
    (w : PeerSlot ranks 1 (routes.reqCount d)) : ℕ :=
  word d (routes.order d w.1 (Fin.cast (routes.reqCount_at d w.1) w.2.2)).val

/-- `send_indices` in `allocate_request_buffers`, in grouped destination route order. The extra
index is fixed at one batch for the requests. -/
noncomputable def requestBuffer (word : ∀ d, Fin (dstLen d) → ℕ) (d : Fin ranks) :
    Fin (PeerSlot.len ranks 1 (routes.reqCount d)) → ℕ := fun i =>
  routes.requestValue word d ((PeerSlot.peerEquiv ranks 1 (routes.reqCount d)).symm i)

private def originalRequest (s : Fin ranks) (w : PeerSlot ranks 1 (routes.replyCount s)) :
    PeerSlot ranks 1 (routes.reqCount w.1) := ⟨s, 0, Fin.cast (by simp) w.2.2⟩

/-- Request-count Alltoall transposes the count matrix. -/
noncomputable def receivedRequests (word : ∀ d, Fin (dstLen d) → ℕ) (s : Fin ranks) :
    Fin (PeerSlot.len ranks 1 (routes.replyCount s)) → ℕ := fun i =>
  let w := (PeerSlot.peerEquiv ranks 1 (routes.replyCount s)).symm i
  routes.requestBuffer word w.1
    (PeerSlot.peerEquiv ranks 1 (routes.reqCount w.1) (routes.originalRequest s w))

theorem receivedRequests_value (word : ∀ d, Fin (dstLen d) → ℕ) (s d : Fin ranks)
    (k : Fin (routes.count d s)) :
    routes.receivedRequests word s
        (PeerSlot.peerEquiv ranks 1 (routes.replyCount s)
          ⟨d, 0, Fin.cast (routes.replyCount_at s d).symm k⟩) =
      word d (routes.order d s k).val := by
  unfold receivedRequests; rw [Equiv.symm_apply_apply]
  unfold requestBuffer; dsimp only; rw [Equiv.symm_apply_apply]
  exact congrArg (fun x => word d (routes.order d s x).val) (Fin.ext rfl)

/-- The flat send/receive offset is determined by the same ordered segment in both exchanges, even
though each side uses its own peer displacement. -/
def replySlot {extra : ℕ} (d : Fin ranks) (req : PeerSlot ranks extra (routes.reqCount d)) :
    PeerSlot ranks extra (routes.replyCount req.1) :=
  ⟨d, req.2.1, Fin.cast (by simp) req.2.2⟩

def sendValue {α : Type} {extra : ℕ} (src : ∀ s, Fin (extra * srcLen s) → α)
    (s : Fin ranks) (w : PeerSlot ranks extra (routes.replyCount s)) : α :=
  let requestOrdinal := Fin.cast (routes.replyCount_at s w.1) w.2.2
  src s (finProdFinEquiv (w.2.1, routes.sourceOffset w.1 s requestOrdinal))

noncomputable def sendBuffer {α : Type} {extra : ℕ}
    (src : ∀ s, Fin (extra * srcLen s) → α) (s : Fin ranks) :
    Fin (PeerSlot.len ranks extra (routes.replyCount s)) → α := fun i =>
  routes.sendValue src s ((PeerSlot.peerEquiv ranks extra (routes.replyCount s)).symm i)

/-- The MPI payload exchange copies sender slices in order. The receive ordinal is the send
ordinal with the peer and rank interchanged. -/
noncomputable def exchangedBuffer {α : Type} {extra : ℕ}
    (src : ∀ s, Fin (extra * srcLen s) → α) (d : Fin ranks) :
    Fin (PeerSlot.len ranks extra (routes.reqCount d)) → α := fun i =>
  let w := (PeerSlot.peerEquiv ranks extra (routes.reqCount d)).symm i
  routes.sendBuffer src w.1
    (PeerSlot.peerEquiv ranks extra (routes.replyCount w.1) (routes.replySlot d w))

noncomputable def destinationSlot {extra : ℕ} (d : Fin ranks) :
    PeerSlot ranks extra (routes.reqCount d) ≃ Fin (extra * dstLen d) :=
  Equiv.ofBijective (fun w => finProdFinEquiv (w.2.1,
    routes.requestSlots d ⟨w.1, Fin.cast (routes.reqCount_at d w.1) w.2.2⟩)) <| by
    let reorder : PeerSlot ranks extra (routes.reqCount d) ≃
        Fin extra × (Σ s, Fin (routes.count d s)) :=
      { toFun := fun w => (w.2.1, ⟨w.1, Fin.cast (routes.reqCount_at d w.1) w.2.2⟩)
        invFun := fun x => ⟨x.2.1, x.1, Fin.cast (routes.reqCount_at d x.2.1).symm x.2.2⟩
        left_inv := by rintro ⟨s, e, k⟩; simp
        right_inv := by rintro ⟨e, s, k⟩; simp }
    exact ((reorder.trans ((Equiv.refl _).prodCongr (routes.requestSlots d))).trans
      finProdFinEquiv).bijective

/-- `unpack_payload` writes to the recorded destination offsets. The inverse is a specification of
the unique writer, not an extra runtime lookup. -/
noncomputable def unpack {α : Type} {extra : ℕ}
    (src : ∀ s, Fin (extra * srcLen s) → α) (d : Fin ranks) (i : Fin (extra * dstLen d)) : α :=
  routes.exchangedBuffer src d
    (PeerSlot.peerEquiv ranks extra (routes.reqCount d) ((routes.destinationSlot d).symm i))

theorem unpack_once {extra : ℕ} (d : Fin ranks) (i : Fin (extra * dstLen d)) :
    ∃! w : PeerSlot ranks extra (routes.reqCount d), routes.destinationSlot d w = i :=
  (routes.destinationSlot d).bijective.existsUnique i

/-- Every request is answered from the exact source spatial offset and the same extra index, not
just from the correct peer or a matching-sized slice. -/
theorem unpack_value {α : Type} {extra : ℕ} (src : ∀ s, Fin (extra * srcLen s) → α)
    (d : Fin ranks) (e : Fin extra) (i : Fin (dstLen d)) :
    routes.unpack src d (finProdFinEquiv (e, i)) =
      src (address ⟨d, i⟩).1 (finProdFinEquiv (e, (address ⟨d, i⟩).2)) := by
  let s := (address ⟨d, i⟩).1
  let k := (routes.order d s).symm ⟨i, rfl⟩
  let w : PeerSlot ranks extra (routes.reqCount d) := ⟨s, e, Fin.cast (routes.reqCount_at d s).symm k⟩
  have hk : routes.order d s k = ⟨i, rfl⟩ := Equiv.apply_symm_apply _ _
  have hw : routes.destinationSlot d w = finProdFinEquiv (e, i) := by
    change finProdFinEquiv (e, (routes.order d s (Fin.cast (routes.reqCount_at d s)
      (Fin.cast (routes.reqCount_at d s).symm k))).val) = _
    rw [show Fin.cast (routes.reqCount_at d s) (Fin.cast (routes.reqCount_at d s).symm k) = k from
      Fin.ext rfl, hk]
  have hs : routes.sourceOffset d s k = (address ⟨d, i⟩).2 := by
    have hsrc := routes.sourceOffset_spec d s k; rw [hk] at hsrc
    have eq : (⟨s, routes.sourceOffset d s k⟩ : Σ s, Fin (srcLen s)) = ⟨s, (address ⟨d, i⟩).2⟩ :=
      hsrc.symm.trans (Sigma.eta _).symm
    simpa using eq
  rw [← hw]; unfold unpack; rw [Equiv.symm_apply_apply]
  unfold exchangedBuffer; rw [Equiv.symm_apply_apply]
  unfold sendBuffer; dsimp only; rw [Equiv.symm_apply_apply, ← hs]
  exact congrArg (fun x => src s (finProdFinEquiv (e, routes.sourceOffset d s x))) (Fin.ext rfl)

end Routes

/-- Instantiate the arithmetic bijection at two pencils with equal global shape. Only storage and
ownership differ between the pencils. -/
def affineBetween {N M : ℕ} {ps pd : Pencil N M} (shape : pd.globalShape = ps.globalShape)
    (sign offset : Fin N → ℤ) (hpos : ∀ a, 0 < ps.globalShape a)
    (hSign : ∀ a, sign a * sign a = 1) : Global pd ≃ Global ps :=
  let sameBox : Global pd ≃ Global ps :=
    { toFun := fun g => ⟨g.val, fun a => by rw [← shape]; exact g.prop a⟩
      invFun := fun g => ⟨g.val, fun a => by rw [shape]; exact g.prop a⟩
      left_inv := fun _ => Subtype.ext rfl
      right_inv := fun _ => Subtype.ext rfl }
  sameBox.trans (affineCoordSetEquiv ps.globalShape sign offset hpos hSign)

theorem affineBetween_coordinate {N M : ℕ} {ps pd : Pencil N M}
    (shape : pd.globalShape = ps.globalShape) (sign offset : Fin N → ℤ)
    (hpos : ∀ a, 0 < ps.globalShape a) (hSign : ∀ a, sign a * sign a = 1)
    (g : Global pd) (a : Fin N) :
    (affineBetween shape sign offset hpos hSign g).val a =
      affineAxis (g.val a) (ps.globalShape a) (sign a) (offset a) := rfl

/-- Each coordinate of the source owner is the result of the Rust binary search on the
corresponding decomposed axis. -/
theorem owner_search {N M ranks : ℕ} (p : Pencil N M) (rank : RankOrder p ranks)
    (g : Global p) (t : Fin M) :
    partitionOwner (g.val (p.dec t)) (p.globalShape (p.dec t)) (p.parts t) =
      some ((rank (owner p rank g)).val t) := by
  have ho := owner_owns p rank g
  have ha := ho.2 (p.dec t)
  rw [Pencil.box_lo_dec, Pencil.box_hi_dec] at ha
  exact (partitionOwner_eq_some_iff _ _ _ _ (p.parts_pos t) (g.prop (p.dec t))).2
    ⟨ho.1 t, ha⟩

/-- The address in the source pencil at which a destination slot's value is stored, allowing `ps`
and `pd` to differ on any decomposition or memory axis. -/
noncomputable def pencilAddresses {N M ranks : ℕ} (ps pd : Pencil N M)
    (rank : RankOrder ps ranks) (grid : ps.parts = pd.parts) (affine : Global pd ≃ Global ps) :
    Addresses ranks (localLen ps rank) (localLen pd (sameRankOrder rank grid)) :=
  (pencilSlots pd (sameRankOrder rank grid)).symm.trans (affine.trans (pencilSlots ps rank))

section PencilExchange

variable {N M ranks : ℕ} {ps pd : Pencil N M} {rank : RankOrder ps ranks}
variable {grid : ps.parts = pd.parts} {affine : Global pd ≃ Global ps}

/-- The request is a flattened source global coordinate, not a physical source offset. The latter
is computed only at the receiving rank. -/
noncomputable def pencilRequestWord (d : Fin ranks)
    (i : Fin (localLen pd (sameRankOrder rank grid) d)) : ℕ :=
  requestIndex ps (affine ((pencilSlots pd (sameRankOrder rank grid)).symm ⟨d, i⟩))

/-- The received request passes the ownership check and decodes to the exact physical offset used
in the reply. -/
theorem received_request_offset (routes : Routes (pencilAddresses ps pd rank grid affine))
    (d s : Fin ranks) (k : Fin (routes.count d s)) :
    let slot : PeerSlot ranks 1 (routes.replyCount s) :=
      ⟨d, 0, Fin.cast (routes.replyCount_at s d).symm k⟩
    let word := routes.receivedRequests (pencilRequestWord (rank := rank) (grid := grid)
      (affine := affine)) s (PeerSlot.peerEquiv _ _ _ slot)
    let g := finColDecode N ps.globalShape word
    ps.Owns g (rank s).val ∧
      (ps.layout (rank s).val).off g = (routes.sourceOffset d s k).val := by
  dsimp only
  rw [routes.receivedRequests_value]
  unfold pencilRequestWord
  rw [decode_request]
  let g := affine ((pencilSlots pd (sameRankOrder rank grid)).symm ⟨d, (routes.order d s k).val⟩)
  have haddr : pencilSlots ps rank g = ⟨s, routes.sourceOffset d s k⟩ :=
    routes.sourceOffset_spec d s k
  have hs : owner ps rank g = s := congrArg Sigma.fst haddr
  have hg := owner_owns ps rank g
  rw [hs] at hg
  refine ⟨hg, ?_⟩
  exact congrArg (fun x : Σ s, Fin (localLen ps rank s) => x.2.val)
    ((pencilSlots_owned ps rank s ⟨g, hg⟩).symm.trans haddr)

/-- Value preservation in pencil coordinates. -/
theorem unpack_pencil_value {α : Type} {extra : ℕ}
    (routes : Routes (pencilAddresses ps pd rank grid affine))
    (src : ∀ s, Fin (extra * localLen ps rank s) → α)
    (d s : Fin ranks) (e : Fin extra) (g : Global pd)
    (hd : pd.Owns g.val (sameRankOrder rank grid d).val)
    (hs : ps.Owns (affine g).val (rank s).val) :
    routes.unpack src d (finProdFinEquiv (e, localSlot pd (sameRankOrder rank grid) d ⟨g, hd⟩)) =
      src s (finProdFinEquiv (e, localSlot ps rank s ⟨affine g, hs⟩)) := by
  have haddr : pencilAddresses ps pd rank grid affine
      ⟨d, localSlot pd (sameRankOrder rank grid) d ⟨g, hd⟩⟩ =
      ⟨s, localSlot ps rank s ⟨affine g, hs⟩⟩ := by
    unfold pencilAddresses
    rw [← pencilSlots_owned pd (sameRankOrder rank grid) d ⟨g, hd⟩]
    simp only [Equiv.trans_apply, Equiv.symm_apply_apply]
    exact pencilSlots_owned ps rank s ⟨affine g, hs⟩
  have h := routes.unpack_value src d e (localSlot pd (sameRankOrder rank grid) d ⟨g, hd⟩)
  exact h.trans (congrArg (fun x : Σ s, Fin (localLen ps rank s) =>
    src x.1 (finProdFinEquiv (e, x.2))) haddr)

end PencilExchange

/-- In a one-peer segment of length two, reversing the response swaps the value at the first
request. The counts have not changed. -/
example : (10 + ((Equiv.swap (0 : Fin 2) 1) 0).val) ≠ 10 := by decide

/-- Zero extra elements remove every payload slot, not the spatial requests. -/
example : Nonempty (PeerSlot 1 1 (fun _ => 2)) ∧ IsEmpty (PeerSlot 1 0 (fun _ => 2)) :=
  ⟨⟨⟨0, 0, 0⟩⟩, ⟨fun w => Fin.elim0 w.2.1⟩⟩

/-- `Algorithm.Array.SpatialRemap.AffineAndOwner.affineAxis` coincides with `Spec.Array.Remap.affineAxis`. -/
theorem affineAxis_eq_spec : affineAxis = PencilSpec.Spec.Array.Remap.affineAxis := rfl

/-- `Algorithm.Array.SpatialRemap.AffineAndOwner.affineAxisInv` coincides with `Spec.Array.Remap.affineAxisInv`. -/
theorem affineAxisInv_eq_spec : affineAxisInv = PencilSpec.Spec.Array.Remap.affineAxisInv := rfl

/-- Build the global coordinate equivalence between `Global pd` and `Global ps` induced by the
requested per-axis `sign` and `offset` parameters when both pencils share the same global
shape. -/
def requestedAffineEquiv {N M : ℕ} (ps pd : Pencil N M)
    (hshape : pd.globalShape = ps.globalShape)
    (sign offset : Fin N → ℤ)
    (he : ∀ a, 0 < ps.globalShape a)
    (hs : ∀ a, sign a = 1 ∨ sign a = -1) : Global pd ≃ Global ps :=
  affineBetween hshape sign offset he fun a => by rcases hs a with h | h <;> simp [h]

/-- The routed pencil exchange for the requested `(sign, offset)` affine map refines
`Spec.Array.Remap.RemapPreservesValues` against the **untransformed** source array and
`Spec.Array.Remap.affineGlobalMap`. -/
theorem unpack_pencil_refines_spec {N M ranks : ℕ} {ps pd : Pencil N M}
    {rank : RankOrder ps ranks} {grid : ps.parts = pd.parts}
    (hshape : pd.globalShape = ps.globalShape)
    (sign offset : Fin N → ℤ)
    (he : ∀ a, 0 < ps.globalShape a)
    (hs : ∀ a, sign a = 1 ∨ sign a = -1)
    {α : Type} {extra : ℕ}
    (routes : Routes (pencilAddresses ps pd rank grid
      (requestedAffineEquiv ps pd hshape sign offset he hs)))
    (src : ∀ s, Fin (extra * localLen ps rank s) → α) :
    PencilSpec.Spec.Array.Remap.RemapPreservesValues
      (DstCoord := Global pd × Fin extra)
      (SrcCoord := Global ps × Fin extra)
      (fun p =>
        (PencilSpec.Spec.Array.Remap.affineGlobalMap ps.globalShape sign offset he
          ⟨p.1.val, fun a => hshape ▸ p.1.prop a⟩, p.2))
      (fun q =>
        let s := owner ps rank q.1
        src s (finProdFinEquiv (q.2, localSlot ps rank s ⟨q.1, owner_owns ps rank q.1⟩)))
      (fun p =>
        let d := owner pd (sameRankOrder rank grid) p.1
        routes.unpack src d
          (finProdFinEquiv (p.2, localSlot pd (sameRankOrder rank grid) d
            ⟨p.1, owner_owns pd (sameRankOrder rank grid) p.1⟩))) := by
  rintro ⟨g, e⟩
  let affine := requestedAffineEquiv ps pd hshape sign offset he hs
  have hmap : affine g =
      PencilSpec.Spec.Array.Remap.affineGlobalMap ps.globalShape sign offset he
        ⟨g.val, fun a => hshape ▸ g.prop a⟩ := by
    apply Subtype.ext
    funext a
    rfl
  dsimp only
  rw [← hmap]
  exact unpack_pencil_value (affine := affine) routes src
    (owner pd (sameRankOrder rank grid) g)
    (owner ps rank (affine g))
    e g
    (owner_owns pd (sameRankOrder rank grid) g)
    (owner_owns ps rank (affine g))

end PencilSpec.Algorithm.Array.SpatialRemap.Routing
