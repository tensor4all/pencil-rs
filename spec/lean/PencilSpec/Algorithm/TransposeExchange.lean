import PencilSpec.Algorithm.TransposeBuffer
import PencilSpec.Algorithm.TransposeDistributed
import PencilSpec.Spec.Transpose

/-!
# Value-level transpose correctness: the exchange buffers and the `skip_self` path

`crates/pencil-array` moves a distributed transpose through real payload buffers, and this
module proves the value theorem through them instead of from region to region.

- `sendBuffer` is `pack_source_regions`' flat send buffer of rank `cS`, indexed by
  `PeerSlot.index`: peer `k`'s payload slot `s` for trailing index `e` sits at
  `displacement k * extra + e * spatial_len k + s`, and holds the sender's own storage of the
  coordinate that slot decodes to.
- `exchangedBuffer` is the flat receive buffer of rank `c` after `exchange_payloads`. Its
  slice for peer `j` is the sender `c[t := j]`'s slice for its peer `c t`, so the copy is
  index arithmetic on the two flat buffers, and the slice lengths agree because the send and
  receive regions are the same rectangle (theorem 2).
- `unpackSlot` is `unpack_destination`, which reads the receive buffer at
  `receive displacement j * extra + e * spatial_len j + payload`, spelled on `recvDisp`
  (`unpackIndex`) rather than on the shared `PeerSlot` formula, and `unpackIndex_eq` says
  that index is the one the exchange wrote.
- `selfCopyValue` is `copy_self_region`, the direct copy that `skip_self` runs for the rank's
  own peer, and `skipSelfAt` is the whole path: the direct copy for the self region and
  `unpack_destination_except_self` for the rest.

The end-to-end results are `distributedTranspose_owner_value` (every peer included) and
`skipSelf_slot_value` (the same claim on the `skip_self` path). `unpack_write_unique`,
`unpackSlot_writer` and `selfCopySlot_not_unpacked` give the exactly-once half.

This module knows nothing about any Rust crate, MPI, or FFT backend.
-/

namespace PencilSpec.Algorithm.TransposeExchange

open PencilSpec.Algorithm.ArrayLayout PencilSpec.Algorithm.Transpose PencilSpec.Algorithm.TransposeBuffer PencilSpec.Algorithm.TransposeDistributed

open Finset

/-! ## The flat send buffer of one rank -/

/-- Logical-order reference model of `pack_source_regions`: the value the sender `cS`
writes into its flat send buffer at the slot of peer `k`, trailing index `e` and
logical payload slot `s`. Production `pack_source` (`pack_source_regions_skipping`)
uses an agreed wire axis permutation `w` (preserving slice lengths and round-trip
indices via `RegionWalk.permuted_pack_unpack_exchange_loop` and
`permuted_packed_self_loop`), while the `#[cfg(test)]` `pack_source_regions`
helper uses identity wire order. -/
def packValue {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M) (cS : Fin M → ℕ)
    (extra : ℕ) (k : Fin (PS.parts t)) (e : Fin extra)
    (s : Fin (sendSize PS PD t cS k)) (src : (Fin M → ℕ) → ℕ → α) : α :=
  src cS (e.val * (PS.layout cS).localLen +
    (PS.layout cS).off (Region.payloadCoord (sendRegion PS PD t cS k.val) s.val))

/-- `pack_source_regions`, as a flat array of `sendLen` values: the flat index is
`PeerSlot.index`, so the buffer's shape and the sender's payloads are the same object. -/
noncomputable def sendBuffer {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M)
    (cS : Fin M → ℕ) (extra : ℕ) (src : (Fin M → ℕ) → ℕ → α) :
    Fin (sendLen PS PD t cS extra) → α :=
  fun i =>
    let w := (PeerSlot.peerEquiv (PS.parts t) extra (sendSize PS PD t cS)).symm i
    packValue PS PD t cS extra w.1 w.2.1 w.2.2 src

/-- Reading the flat send buffer at a slot's own flat index returns that slot's payload. -/
theorem sendBuffer_index {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M)
    (cS : Fin M → ℕ) (extra : ℕ) (src : (Fin M → ℕ) → ℕ → α)
    (w : PeerSlot (PS.parts t) extra (sendSize PS PD t cS)) :
    sendBuffer PS PD t cS extra src ⟨PeerSlot.index w, PeerSlot.index_lt_len w⟩ =
      packValue PS PD t cS extra w.1 w.2.1 w.2.2 src := by
  simp only [sendBuffer]
  exact congrArg
    (fun x : PeerSlot (PS.parts t) extra (sendSize PS PD t cS) =>
      packValue PS PD t cS extra x.1 x.2.1 x.2.2 src)
    (PeerSlot.peerEquiv_symm_index w)

/-- Reading the flat send buffer at the index the equivalence gives a slot returns that
slot's payload, which is the form the exchange uses. -/
theorem sendBuffer_peerEquiv {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M)
    (cS : Fin M → ℕ) (extra : ℕ) (src : (Fin M → ℕ) → ℕ → α)
    (w : PeerSlot (PS.parts t) extra (sendSize PS PD t cS)) :
    sendBuffer PS PD t cS extra src
        (PeerSlot.peerEquiv (PS.parts t) extra (sendSize PS PD t cS) w) =
      packValue PS PD t cS extra w.1 w.2.1 w.2.2 src := by
  simp only [sendBuffer]
  exact congrArg
    (fun x : PeerSlot (PS.parts t) extra (sendSize PS PD t cS) =>
      packValue PS PD t cS extra x.1 x.2.1 x.2.2 src)
    (Equiv.symm_apply_apply (PeerSlot.peerEquiv (PS.parts t) extra (sendSize PS PD t cS)) w)

/-- The flat index of peer `k`'s slot is the segment start plus the payload slot, which is
where `transfer_region_regions` puts it. -/
theorem sendIndex_seg {N M : ℕ} (PS PD : Pencil N M) (t : Fin M) (c : Fin M → ℕ) (extra : ℕ)
    (k : Fin (PS.parts t)) (e : Fin extra) (s : Fin (sendSize PS PD t c k)) :
    PeerSlot.index (⟨k, e, s⟩ : PeerSlot (PS.parts t) extra (sendSize PS PD t c)) =
      sendSegStart PS PD t c extra k.val e.val + s.val :=
  by simp only [PeerSlot.index_mk, sendSegStart, sendDisp]

/-- The slots of the send buffer are exactly its indices: no index below `sendLen` is left
unwritten by the pack, and no slot lies outside the buffer. -/
theorem sendSlot_card {N M : ℕ} (PS PD : Pencil N M) (t : Fin M) (cS : Fin M → ℕ)
    (extra : ℕ) :
    Fintype.card (PeerSlot (PS.parts t) extra (sendSize PS PD t cS)) =
      sendLen PS PD t cS extra :=
  PeerSlot.card_peerSlot _ _ _

/-! ## The exchange -/

/-- **Theorem 2's slice lengths.** The sender's slice for receiver `c t` and the receiver's
slice for sender `j` have the same length, because the two regions are the same rectangle.
That is what makes the exchange a copy and not a re-pack. -/
theorem recvSend_size {N M : ℕ} (PS PD : Pencil N M) (t : Fin M) (c : Fin M → ℕ) (j : ℕ) :
    (recvRegion PS PD t c j).size =
      (sendRegion PS PD t (Function.update c t j) (c t)).size := by
  rw [sendRegion_of_recv]

/-- The sender's payload slot that fills a receiver slot: the same trailing index and the
same payload slot, moved across the equal slice lengths of `recvSend_size`. -/
def exchangeSlot {N M : ℕ} (PS PD : Pencil N M) (t : Fin M) (c : Fin M → ℕ)
    (j : Fin (PS.parts t)) (s : Fin (recvSize PS PD t c j)) :
    Fin (sendSize PS PD t (Function.update c t j.val) (c t)) :=
  ⟨s.val, by
    show s.val < (sendRegion PS PD t (Function.update c t j.val) (c t)).size
    rw [← recvSend_size PS PD t c j.val]
    exact s.isLt⟩

/-- `exchange_payloads`, as a flat array of `recvLen` values: the receive buffer of rank `c`
after the exchange. Flat index `i` of the receiver's buffer holds the sender's slot `c t` of
the sender's own buffer, so the whole copy is index arithmetic on the two flat buffers. -/
noncomputable def exchangedBuffer {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M)
    (c : Fin M → ℕ) (hct : c t < PS.parts t) (extra : ℕ)
    (src : (Fin M → ℕ) → ℕ → α) : Fin (recvLen PS PD t c extra) → α :=
  fun i =>
    let w := (PeerSlot.peerEquiv (PS.parts t) extra (recvSize PS PD t c)).symm i
    let send : PeerSlot (PS.parts t) extra
        (sendSize PS PD t (Function.update c t w.1.val)) :=
      ⟨⟨c t, hct⟩, w.2.1, exchangeSlot PS PD t c w.1 w.2.2⟩
    sendBuffer PS PD t (Function.update c t w.1.val) extra src
      (PeerSlot.peerEquiv (PS.parts t) extra
        (sendSize PS PD t (Function.update c t w.1.val)) send)

/-- **The exchange is a slice copy.** The receiver's flat index of a peer slot holds the
sender's flat index for its peer `c t`: same trailing index, same payload slot, and the
sender's segment instead of the receiver's. `recvIndex_seg` and `sendIndex_seg` spell the two
sides as `displacement * extra + e * spatial_len + payload`, which is where
`transfer_region_regions` reads and writes, and `recvSend_size` says the two slices have the
same length. -/
theorem exchangedBuffer_index {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M)
    (c : Fin M → ℕ) (hct : c t < PS.parts t) (extra : ℕ)
    (src : (Fin M → ℕ) → ℕ → α)
    (w : PeerSlot (PS.parts t) extra (recvSize PS PD t c)) :
    exchangedBuffer PS PD t c hct extra src ⟨PeerSlot.index w, PeerSlot.index_lt_len w⟩ =
      sendBuffer PS PD t (Function.update c t w.1.val) extra src
        (PeerSlot.peerEquiv (PS.parts t) extra
          (sendSize PS PD t (Function.update c t w.1.val))
          ⟨⟨c t, hct⟩, w.2.1, exchangeSlot PS PD t c w.1 w.2.2⟩) := by
  simp only [exchangedBuffer]
  exact congrArg
    (fun x : PeerSlot (PS.parts t) extra (recvSize PS PD t c) =>
      sendBuffer PS PD t (Function.update c t x.1.val) extra src
        (PeerSlot.peerEquiv (PS.parts t) extra
          (sendSize PS PD t (Function.update c t x.1.val))
          ⟨⟨c t, hct⟩, x.2.1, exchangeSlot PS PD t c x.1 x.2.2⟩))
    (PeerSlot.peerEquiv_symm_index w)

/-- The receiver's flat index of peer `k`'s slot is that segment's start plus the payload
slot, where the start is `recvDisp`'s, so this is the bridge between the displacement
`unpack_destination` counts with and the flat index the exchange writes. -/
theorem recvIndex_seg {N M : ℕ} (PS PD : Pencil N M) (t : Fin M) (c : Fin M → ℕ) (extra : ℕ)
    (k : Fin (PS.parts t)) (e : Fin extra) (s : Fin (recvSize PS PD t c k)) :
    PeerSlot.index (⟨k, e, s⟩ : PeerSlot (PS.parts t) extra (recvSize PS PD t c)) =
      recvSegStart PS PD t c extra k.val e.val + s.val :=
  by simp only [PeerSlot.index_mk, recvSegStart, recvDisp]

/-- The slots of the receive buffer are exactly its indices: the exchange fills every index
below `recvLen`, which is what `recvSeg_disjoint` and `recvSeg_lt_recvLen` say segment by
segment. -/
theorem recvSlot_card {N M : ℕ} (PS PD : Pencil N M) (t : Fin M) (c : Fin M → ℕ) (extra : ℕ) :
    Fintype.card (PeerSlot (PS.parts t) extra (recvSize PS PD t c)) =
      recvLen PS PD t c extra :=
  PeerSlot.card_peerSlot _ _ _

/-! ## Unpacking the receive buffer -/

/-- Logical-order reference model of `unpack_destination`'s read index: rank `c`
reads its receive buffer for peer `j` at `receive displacement j * extra + e *
spatial_len j + payload` (`recvSegStart`, which is `recvDisp` written out), where
`payload` is the logical column-major slot of `g` inside the receive region.
Production `unpack_destination` uses the agreed wire-permuted slot bridged in
`RegionWalk.permuted_pack_unpack_exchange_loop`. -/
noncomputable def unpackIndex {N M : ℕ} (PS PD : Pencil N M) (t : Fin M) (c : Fin M → ℕ)
    (extra : ℕ) (j : Fin (PS.parts t)) (e : Fin extra) (g : Fin N → ℕ)
    (hg : g ∈ (recvRegion PS PD t c j.val).toSet) : Fin (recvLen PS PD t c extra) :=
  ⟨recvSegStart PS PD t c extra j.val e.val + (recvRegion PS PD t c j.val).payload g, by
    have hblock : recvSegStart PS PD t c extra j.val e.val + recvSize PS PD t c j.val ≤
        recvLen PS PD t c extra := recvSeg_lt_recvLen PS PD t c extra j.isLt e.val e.isLt
    have hpay : (recvRegion PS PD t c j.val).payload g < recvSize PS PD t c j.val := by
      simpa only [recvSize] using Region.payload_lt (recvRegion PS PD t c j.val) g hg
    omega⟩

/-- **The unpack reads the slot the exchange wrote.** `unpackIndex` is the flat index the
exchange fills for that sender's slice, so the receive displacement `unpack_destination`
counts with and the index the exchange writes are the same number. -/
theorem unpackIndex_eq {N M : ℕ} (PS PD : Pencil N M) (t : Fin M) (c : Fin M → ℕ) (extra : ℕ)
    (j : Fin (PS.parts t)) (e : Fin extra) (g : Fin N → ℕ)
    (hg : g ∈ (recvRegion PS PD t c j.val).toSet) :
    unpackIndex PS PD t c extra j e g hg =
      ⟨PeerSlot.index (⟨j, e, ⟨(recvRegion PS PD t c j.val).payload g, by
          simpa only [recvSize] using Region.payload_lt (recvRegion PS PD t c j.val) g hg⟩⟩ :
          PeerSlot (PS.parts t) extra (recvSize PS PD t c)),
        PeerSlot.index_lt_len _⟩ :=
  Fin.ext (recvIndex_seg PS PD t c extra j e
    ⟨(recvRegion PS PD t c j.val).payload g, by
      simpa only [recvSize] using Region.payload_lt (recvRegion PS PD t c j.val) g hg⟩).symm

/-- `unpack_destination`: rank `c` reads its receive buffer at `unpackIndex`. -/
noncomputable def unpackSlot {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M)
    (c : Fin M → ℕ) (hct : c t < PS.parts t) (extra : ℕ) (src : (Fin M → ℕ) → ℕ → α)
    (j : Fin (PS.parts t)) (e : Fin extra) (g : Fin N → ℕ)
    (hg : g ∈ (recvRegion PS PD t c j.val).toSet) : α :=
  exchangedBuffer PS PD t c hct extra src (unpackIndex PS PD t c extra j e g hg)

/-- **The value a receive slot holds.** For a coordinate of the receive region of peer `j`
and a trailing index `e`, the receive buffer after the exchange holds, at the receiver's flat
index, the sender's own storage of that coordinate at the sender's slot
`e * localLen + off layoutS g`. The chain is `pack_source_regions` (`sendBuffer_index`),
`exchange_payloads` (`exchangedBuffer_index`), `unpackIndex_eq` for the read index, and
`unpack_destination`, with theorem 2 identifying the send and receive regions. -/
theorem unpackSlot_value {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M)
    (c : Fin M → ℕ) (hct : c t < PS.parts t) (extra : ℕ) (src : (Fin M → ℕ) → ℕ → α)
    (j : Fin (PS.parts t)) (e : Fin extra) (g : Fin N → ℕ)
    (hg : g ∈ (recvRegion PS PD t c j.val).toSet) :
    unpackSlot PS PD t c hct extra src j e g hg =
      src (Function.update c t j.val)
        (e.val * (PS.layout (Function.update c t j.val)).localLen +
          (PS.layout (Function.update c t j.val)).off g) := by
  unfold unpackSlot
  rw [unpackIndex_eq]
  simp only [exchangedBuffer_index, sendBuffer_peerEquiv, packValue, exchangeSlot,
    sendRegion_of_recv, Region.payloadCoord_payload (recvRegion PS PD t c j.val) g hg]

/-- A destination owner is a valid coordinate of the source's process grid too, the two
pencils having the same process grid. -/
theorem valid_of_change {N M : ℕ} {PS PD : Pencil N M} {t : Fin M} (h : DecompChange PS PD t)
    {c : Fin M → ℕ} (hc : PD.Valid c) : PS.Valid c := by
  intro t'
  rw [h.parts]
  exact hc t'

/-- **The writer of a destination slot.** The destination slot `e * localLen + off layoutD g`
is written by unpacking the receive buffer of the peer `j` whose receive region holds `g`,
at that very coordinate and trailing index: `unpack_write_unique` gives one writer per slot
and `recvRegion_existsUnique` one peer per coordinate. -/
theorem unpackSlot_writer {N M : ℕ} (PS PD : Pencil N M) (t : Fin M) (h : DecompChange PS PD t)
    (c : Fin M → ℕ) (hc : PD.Valid c) (extra : ℕ) {g : Fin N → ℕ} (j : Fin (PS.parts t))
    (hj : g ∈ (recvRegion PS PD t c j).toSet) (e : Fin extra)
    (hlt : dstSlot PD c e.val g < (PD.layout c).localLen * extra) :
    unpackWriter PS PD t h c hc extra (dstSlot PD c e.val g) hlt = (j, e, g) :=
  (unpack_write_unique PS PD t h c hc extra hlt).unique
    (unpackWriter_spec PS PD t h c hc extra _ hlt) ⟨hj, rfl⟩

/-- **Theorem 4: the destination storage slot holds the source value.** For every in-bounds
global coordinate `g`, destination owner `cD`, source owner `cS` and trailing index `e`, the
destination slot `e * localLen + off layoutD g` of `cD` is written by unpacking the receive
buffer of the peer `j` that holds `g` (`unpackSlot_writer`), the value that arrives is the
source storage of `g` (`unpackSlot_value` on the exchange buffers), and the sender the
exchange names is the source owner (`recvRegion_peer_eq_owner`, `owner_eq_update`). -/
theorem distributedTranspose_owner_value {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M)
    (h : DecompChange PS PD t) (extra : ℕ) (src : (Fin M → ℕ) → ℕ → α)
    {g : Fin N → ℕ} (hin : ∀ a, g a < PS.globalShape a) {cS cD : Fin M → ℕ}
    (hS : PS.Owns g cS) (hD : PD.Owns g cD) (e : Fin extra)
    (j : Fin (PS.parts t)) (hj : g ∈ (recvRegion PS PD t cD j).toSet) :
    unpackSlot PS PD t cD (valid_of_change h hD.1 t) extra src j e g hj =
      src cS (e.val * (PS.layout cS).localLen + (PS.layout cS).off g) := by
  have hpeer : j.val = cS t := recvRegion_peer_eq_owner PS PD t h hin hS hD hj
  have hcs : cS = Function.update cD t j.val := by
    rw [owner_eq_update PS PD t h hin hS hD, hpeer]
  rw [unpackSlot_value PS PD t cD (valid_of_change h hD.1 t) extra src j e g hj, hcs]

/-- **Theorem 4 at a destination slot.** The destination slot `e * localLen + off layoutD g`
of rank `cD` is written by unpacking the receive buffer of peer `j` at coordinate `g`, and the
value is the source owner's: the writer is `(j, e, g)` and `unpackSlot` at that writer is
`src cS (e * localLen + off layoutS g)`. -/
theorem distributedTranspose_slot_value {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M)
    (h : DecompChange PS PD t) (extra : ℕ) (src : (Fin M → ℕ) → ℕ → α)
    {g : Fin N → ℕ} (hin : ∀ a, g a < PS.globalShape a) {cS cD : Fin M → ℕ}
    (hS : PS.Owns g cS) (hD : PD.Owns g cD) (e : Fin extra)
    (j : Fin (PS.parts t)) (hj : g ∈ (recvRegion PS PD t cD j).toSet)
    (hlt : dstSlot PD cD e.val g < (PD.layout cD).localLen * extra) :
    unpackWriter PS PD t h cD hD.1 extra (dstSlot PD cD e.val g) hlt = (j, e, g) ∧
      unpackSlot PS PD t cD (valid_of_change h hD.1 t) extra src j e g hj =
        src cS (e.val * (PS.layout cS).localLen + (PS.layout cS).off g) :=
  ⟨unpackSlot_writer PS PD t h cD hD.1 extra j hj e hlt,
    distributedTranspose_owner_value PS PD t h extra src hin hS hD e j hj⟩

/-! ## The `skip_self` path -/

/-- A destination slot names its trailing index and its coordinate: the offset of an in-box
coordinate is below `localLen`, so the trailing index is the quotient and the coordinate is
the one whose offset is the remainder. The direct copy therefore writes every slot at most
once. -/
theorem dstSlot_inj {N M : ℕ} (PD : Pencil N M) (c : Fin M → ℕ) {g g' : Fin N → ℕ}
    (hg : g ∈ (PD.box c).toSet) (hg' : g' ∈ (PD.box c).toSet) {e e' : ℕ}
    (hs : dstSlot PD c e g = dstSlot PD c e' g') : e = e' ∧ g = g' := by
  have hlen : 0 < (PD.layout c).localLen := by
    have := Layout.off_lt_localLen (PD.layout c) g hg
    omega
  have hoff : (PD.layout c).off g < (PD.layout c).localLen :=
    Layout.off_lt_localLen (PD.layout c) g hg
  have hoff' : (PD.layout c).off g' < (PD.layout c).localLen :=
    Layout.off_lt_localLen (PD.layout c) g' hg'
  have hdiv : e = e' := by
    have h := congrArg (· / (PD.layout c).localLen) hs
    rw [dstSlot, dstSlot] at h
    rw [Nat.mul_comm e (PD.layout c).localLen, Nat.mul_comm e' (PD.layout c).localLen] at h
    simp only [Nat.mul_add_div hlen, Nat.div_eq_of_lt hoff, Nat.div_eq_of_lt hoff',
      Nat.add_zero] at h
    exact h
  revert hs
  rw [hdiv]
  intro hs
  have hmod : (PD.layout c).off g = (PD.layout c).off g' := by
    have h := congrArg (· % (PD.layout c).localLen) hs
    rw [dstSlot, dstSlot, Nat.mul_comm e' (PD.layout c).localLen] at h
    simp only [Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt hoff, Nat.mod_eq_of_lt hoff'] at h
    exact h
  exact ⟨rfl, Layout.off_injOn (PD.layout c) hg hg' hmod⟩

/-- `copy_self_region`: the direct copy of the self region. `copy_self_region_regions` reads
`source[e * localLen + off layoutS g]` and writes `destination[e * localLen + off layoutD g]`
for the same global coordinate `g`, without touching a payload buffer; this is the value, and
the destination slot is `dstSlot`. -/
def selfCopyValue {N M : ℕ} {α : Type} (PS : Pencil N M) (c : Fin M → ℕ)
    (src : (Fin M → ℕ) → ℕ → α) (e : ℕ) (g : Fin N → ℕ) : α :=
  src c (e * (PS.layout c).localLen + (PS.layout c).off g)

/-- The `skip_self` path at one writer: the direct copy when the writer's peer is this rank
(`copy_self_region`), the unpack of the receive buffer otherwise
(`unpack_destination_except_self`). -/
noncomputable def skipSelfAt {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M)
    (c : Fin M → ℕ) (hct : c t < PS.parts t) (extra : ℕ)
    (w : Fin (PS.parts t) × Fin extra × (Fin N → ℕ))
    (hw : w.2.2 ∈ (recvRegion PS PD t c w.1).toSet) (src : (Fin M → ℕ) → ℕ → α) : α :=
  if w.1.val = c t then selfCopyValue PS c src w.2.1.val w.2.2
  else unpackSlot PS PD t c hct extra src w.1 w.2.1 w.2.2 hw

/-- **`skip_self` at the self peer is the direct copy.** When the writer's peer is this rank,
`skip_self` runs `copy_self_region`; the receive buffer is not read at all. -/
theorem skipSelfAt_self {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M)
    (c : Fin M → ℕ) (hct : c t < PS.parts t) (extra : ℕ)
    (w : Fin (PS.parts t) × Fin extra × (Fin N → ℕ))
    (hw : w.2.2 ∈ (recvRegion PS PD t c w.1).toSet) (src : (Fin M → ℕ) → ℕ → α)
    (hself : w.1.val = c t) :
    skipSelfAt PS PD t c hct extra w hw src = selfCopyValue PS c src w.2.1.val w.2.2 := by
  unfold skipSelfAt
  rw [ite_eq_left hself]

/-- **`skip_self` off the self peer unpacks.** For every other writer, `skip_self` runs
`unpack_destination` on the receive buffer as in the full path. -/
theorem skipSelfAt_peer {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M)
    (c : Fin M → ℕ) (hct : c t < PS.parts t) (extra : ℕ)
    (w : Fin (PS.parts t) × Fin extra × (Fin N → ℕ))
    (hw : w.2.2 ∈ (recvRegion PS PD t c w.1).toSet) (src : (Fin M → ℕ) → ℕ → α)
    (hne : w.1.val ≠ c t) :
    skipSelfAt PS PD t c hct extra w hw src = unpackSlot PS PD t c hct extra src w.1 w.2.1 w.2.2 hw := by
  unfold skipSelfAt
  rw [ite_eq_right hne]

/-- **`skip_self`, value preservation at one writer.** The combined path leaves, at the
writer's destination slot, the value of the writer's coordinate in the source owner's storage.
The self writer is the direct copy of `layoutS -> layoutD`, the other writers unpack, and in
both cases the sender the path names is the source owner. -/
theorem skipSelfAt_value {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M)
    (h : DecompChange PS PD t) (c : Fin M → ℕ) (hc : PD.Valid c) (extra : ℕ)
    (w : Fin (PS.parts t) × Fin extra × (Fin N → ℕ))
    (hw : w.2.2 ∈ (recvRegion PS PD t c w.1).toSet) (src : (Fin M → ℕ) → ℕ → α)
    {cS : Fin M → ℕ} (hS : PS.Owns w.2.2 cS) (hD : PD.Owns w.2.2 c)
    (hin : ∀ a, w.2.2 a < PS.globalShape a) :
    skipSelfAt PS PD t c (valid_of_change h hc t) extra w hw src =
      src cS (w.2.1.val * (PS.layout cS).localLen + (PS.layout cS).off w.2.2) := by
  have hpeer : w.1.val = cS t := recvRegion_peer_eq_owner PS PD t h hin hS hD hw
  by_cases hself : w.1.val = c t
  · rw [skipSelfAt_self PS PD t c (valid_of_change h hc t) extra w hw src hself]
    have hcs : cS = c := by
      rw [owner_eq_update PS PD t h hin hS hD, ← hpeer, hself, Function.update_eq_self]
    rw [hcs]
    rfl
  · rw [skipSelfAt_peer PS PD t c (valid_of_change h hc t) extra w hw src hself,
      unpackSlot_value PS PD t c (valid_of_change h hc t) extra src w.1 w.2.1 w.2.2 hw]
    have hcs : cS = Function.update c t w.1.val := by
      rw [owner_eq_update PS PD t h hin hS hD, hpeer]
    rw [hcs]

/-- **`skip_self`, value preservation at a destination slot.** For every in-bounds global
coordinate `g`, its peer `j`, destination owner `cD`, source owner `cS` and trailing index
`e`, the `skip_self` path leaves the source owner's value of `g` at the destination slot
`e * localLen + off layoutD g`. That slot's writer is `(j, e, g)` (`unpackSlot_writer`), so
the slot is the direct copy's when `j` is this rank and the unpack's otherwise, and
`skipSelfAt_value` gives the value in both cases. -/
theorem skipSelf_value {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M)
    (h : DecompChange PS PD t) (extra : ℕ) (src : (Fin M → ℕ) → ℕ → α)
    {g : Fin N → ℕ} (hin : ∀ a, g a < PS.globalShape a) {cS cD : Fin M → ℕ}
    (hS : PS.Owns g cS) (hD : PD.Owns g cD) (e : Fin extra) (j : Fin (PS.parts t))
    (hj : g ∈ (recvRegion PS PD t cD j).toSet) :
    skipSelfAt PS PD t cD (valid_of_change h hD.1 t) extra (j, e, g) hj src =
      src cS (e.val * (PS.layout cS).localLen + (PS.layout cS).off g) :=
  skipSelfAt_value PS PD t h cD hD.1 extra (j, e, g) hj src hS hD hin

/-- **`skip_self`, every slot is written.** Every destination slot of rank `c` belongs to the
self region's direct copy or to the unpack of one other peer: `unpack_write_unique` names the
slot's writer and `selfCopySlot_not_unpacked` keeps the two sets apart. -/
theorem skipSelf_written {N M : ℕ} (PS PD : Pencil N M) (t : Fin M) (h : DecompChange PS PD t)
    (c : Fin M → ℕ) (hc : PD.Valid c) (extra i : ℕ)
    (hi : i < (PD.layout c).localLen * extra) :
    ∃ (e : Fin extra) (g : Fin N → ℕ), i = dstSlot PD c e.val g ∧
      (g ∈ (recvRegion PS PD t c (c t)).toSet ∨
        ∃ j : Fin (PS.parts t), j.val ≠ c t ∧ g ∈ (recvRegion PS PD t c j).toSet) := by
  have hspec := unpackWriter_spec PS PD t h c hc extra i hi
  refine ⟨(unpackWriter PS PD t h c hc extra i hi).2.1,
    (unpackWriter PS PD t h c hc extra i hi).2.2, hspec.2, ?_⟩
  by_cases hself : (unpackWriter PS PD t h c hc extra i hi).1.val = c t
  · exact Or.inl (hself ▸ hspec.1)
  · exact Or.inr ⟨_, hself, hspec.1⟩

/-- **`skip_self`, exactly-once writes.** A slot the direct copy writes is never one the
unpack writes for another peer: the writer of that slot is unique (`unpack_write_unique`), the
direct copy's writer is this rank's own peer, and an unpack writer must be a different peer.
`skip_self` skips exactly that peer. -/
theorem selfCopySlot_not_unpacked {N M : ℕ} (PS PD : Pencil N M) (t : Fin M)
    (h : DecompChange PS PD t) (c : Fin M → ℕ) (hc : PD.Valid c) {g g' : Fin N → ℕ}
    (e e' : Fin extra) (hg : g ∈ (recvRegion PS PD t c (c t)).toSet)
    (j : Fin (PS.parts t)) (hj : j.val ≠ c t)
    (hg' : g' ∈ (recvRegion PS PD t c j).toSet) :
    dstSlot PD c e.val g ≠ dstSlot PD c e'.val g' := by
  intro hs
  have hlt : dstSlot PD c e.val g < (PD.layout c).localLen * extra :=
    dstSlot_lt PD c (recvRegion_subset PS PD t c (c t) hg) e.isLt
  have huniq := unpack_write_unique PS PD t h c hc extra hlt
  have hw : (⟨c t, valid_of_change h hc t⟩, e, g) = (j, e', g') :=
    huniq.unique ⟨hg, rfl⟩ ⟨hg', hs⟩
  exact hj (congrArg (fun w => w.1.val) hw).symm

/-- **`skip_self` at a destination slot.** The destination slot `e * localLen + off layoutD g`
of rank `cD` is written by `skip_self` at the writer `(j, e, g)` -- the direct copy when `j` is
this rank, the unpack of the receive buffer otherwise (`skipSelfAt_self`,
`skipSelfAt_peer`) -- and the value is the source owner's. -/
theorem skipSelf_slot_value {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M)
    (h : DecompChange PS PD t) (extra : ℕ) (src : (Fin M → ℕ) → ℕ → α)
    {g : Fin N → ℕ} (hin : ∀ a, g a < PS.globalShape a) {cS cD : Fin M → ℕ}
    (hS : PS.Owns g cS) (hD : PD.Owns g cD) (e : Fin extra)
    (j : Fin (PS.parts t)) (hj : g ∈ (recvRegion PS PD t cD j).toSet)
    (hlt : dstSlot PD cD e.val g < (PD.layout cD).localLen * extra) :
    unpackWriter PS PD t h cD hD.1 extra (dstSlot PD cD e.val g) hlt = (j, e, g) ∧
      skipSelfAt PS PD t cD (valid_of_change h hD.1 t) extra (j, e, g) hj src =
        src cS (e.val * (PS.layout cS).localLen + (PS.layout cS).off g) :=
  ⟨unpackSlot_writer PS PD t h cD hD.1 extra j hj e hlt,
    skipSelf_value PS PD t h extra src hin hS hD e j hj⟩

/-! ## Refinement to `PencilSpec.Spec.Transpose` -/

/-- `dstSlot` satisfies the first-principles `UniqueValueOrigin` contract. -/
theorem dstSlot_refines_uniqueValueOrigin {N M : ℕ} (PD : Pencil N M)
    (cd : Fin M → ℕ) (extra : ℕ) :
    PencilSpec.Spec.Transpose.UniqueValueOrigin PD.toPencilDist cd extra
      (fun g e => dstSlot PD cd e g) := by
  intro g₁ g₂ h₁ h₂ e₁ _ e₂ _ hs
  have h1' : PD.Owns g₁ cd := (Pencil.toPencilDist_owns_iff PD cd g₁).mp h₁
  have h2' : PD.Owns g₂ cd := (Pencil.toPencilDist_owns_iff PD cd g₂).mp h₂
  have ⟨he, hg⟩ := dstSlot_inj PD cd h1'.2 h2'.2 hs
  exact ⟨hg, he⟩

private theorem unpackSlot_congr_writer {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M)
    (cD : Fin M → ℕ) (hc : cD t < PS.parts t) (extra : ℕ) (src : (Fin M → ℕ) → ℕ → α)
    {w₁ w₂ : Fin (PS.parts t) × Fin extra × (Fin N → ℕ)} (hw : w₁ = w₂)
    (h₁ : w₁.2.2 ∈ (recvRegion PS PD t cD w₁.1.val).toSet)
    (h₂ : w₂.2.2 ∈ (recvRegion PS PD t cD w₂.1.val).toSet) :
    unpackSlot PS PD t cD hc extra src w₁.1 w₁.2.1 w₁.2.2 h₁ =
      unpackSlot PS PD t cD hc extra src w₂.1 w₂.2.1 w₂.2.2 h₂ := by
  subst hw
  rfl

private theorem skipSelfAt_congr_writer {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M)
    (cD : Fin M → ℕ) (hc : cD t < PS.parts t) (extra : ℕ) (src : (Fin M → ℕ) → ℕ → α)
    {w₁ w₂ : Fin (PS.parts t) × Fin extra × (Fin N → ℕ)} (hw : w₁ = w₂)
    (h₁ : w₁.2.2 ∈ (recvRegion PS PD t cD w₁.1.val).toSet)
    (h₂ : w₂.2.2 ∈ (recvRegion PS PD t cD w₂.1.val).toSet) :
    skipSelfAt PS PD t cD hc extra w₁ h₁ src =
      skipSelfAt PS PD t cD hc extra w₂ h₂ src := by
  subst hw
  rfl

/-- Destination storage populated by the distributed transpose unpack. -/
noncomputable def distributedDstBuf {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M)
    (h : DecompChange PS PD t) (extra : ℕ) (src : (Fin M → ℕ) → ℕ → α) (fallback : α)
    (cd : Fin M → ℕ) (slot : ℕ) : α := by
  classical
  exact if hc : PD.Valid cd then
    if hlt : slot < (PD.layout cd).localLen * extra then
      let w := unpackWriter PS PD t h cd hc extra slot hlt
      unpackSlot PS PD t cd (valid_of_change h hc t) extra src w.1 w.2.1 w.2.2
        (unpackWriter_spec PS PD t h cd hc extra slot hlt).1
    else
      fallback
  else
    fallback

/-- Destination storage populated by the `skip_self` transpose path. -/
noncomputable def skipSelfDstBuf {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M)
    (h : DecompChange PS PD t) (extra : ℕ) (src : (Fin M → ℕ) → ℕ → α) (fallback : α)
    (cd : Fin M → ℕ) (slot : ℕ) : α := by
  classical
  exact if hc : PD.Valid cd then
    if hlt : slot < (PD.layout cd).localLen * extra then
      let w := unpackWriter PS PD t h cd hc extra slot hlt
      skipSelfAt PS PD t cd (valid_of_change h hc t) extra w
        (unpackWriter_spec PS PD t h cd hc extra slot hlt).1 src
    else
      fallback
  else
    fallback

private theorem transpose_refines_spec_core {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M)
    (h : DecompChange PS PD t) (extra : ℕ) (src : (Fin M → ℕ) → ℕ → α)
    (dst : (Fin M → ℕ) → ℕ → α)
    (hslot : ∀ {g cs cd} (e : ℕ), (∀ a, g a < PS.globalShape a) → PS.Owns g cs → PD.Owns g cd →
      e < extra → g ∈ (recvRegion PS PD t cd (cs t)).toSet →
      dstSlot PD cd e g < (PD.layout cd).localLen * extra →
      dst cd (dstSlot PD cd e g) = src cs (e * (PS.layout cs).localLen + (PS.layout cs).off g)) :
    PencilSpec.Spec.Transpose.DistributedTransposePreservesValues
      PS.toPencilDist PD.toPencilDist
      (fun c g e => e * (PS.layout c).localLen + (PS.layout c).off g)
      (fun c g e => dstSlot PD c e g) src dst extra := by
  refine ⟨h.shape, fun g hg cs cd hcs hcd e he => ?_⟩
  have hS : PS.Owns g cs := (Pencil.toPencilDist_owns_iff PS cs g).mp hcs
  have hD : PD.Owns g cd := (Pencil.toPencilDist_owns_iff PD cd g).mp hcd
  have hj : g ∈ (recvRegion PS PD t cd (cs t)).toSet := by
    rw [recvRegion, Region.mem_inter_iff]
    exact ⟨by rw [← owner_eq_update PS PD t h hg hS hD]; exact hS.2, hD.2⟩
  exact hslot e hg hS hD he hj (dstSlot_lt PD cd hD.2 he)

/-- Full distributed transpose unpack satisfies `Spec.Transpose.DistributedTransposePreservesValues`. -/
theorem distributedTranspose_refines_spec {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M)
    (h : DecompChange PS PD t) (extra : ℕ) (src : (Fin M → ℕ) → ℕ → α) (fallback : α) :
    PencilSpec.Spec.Transpose.DistributedTransposePreservesValues
      PS.toPencilDist PD.toPencilDist
      (fun c g e => e * (PS.layout c).localLen + (PS.layout c).off g)
      (fun c g e => dstSlot PD c e g)
      src (distributedDstBuf PS PD t h extra src fallback) extra :=
  transpose_refines_spec_core PS PD t h extra src _ fun e hg hS hD he hj hlt => by
    have hpair := distributedTranspose_slot_value PS PD t h extra src hg hS hD ⟨e, he⟩
      ⟨_, hS.1 t⟩ hj hlt
    unfold distributedDstBuf
    rw [dite_eq_left hD.1, dite_eq_left hlt]
    exact (unpackSlot_congr_writer PS PD t _ (valid_of_change h hD.1 t) extra src hpair.1
      (unpackWriter_spec PS PD t h _ hD.1 extra _ hlt).1 hj).trans hpair.2

/-- The `skip_self` transpose path satisfies `Spec.Transpose.DistributedTransposePreservesValues`. -/
theorem skipSelf_refines_spec {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M)
    (h : DecompChange PS PD t) (extra : ℕ) (src : (Fin M → ℕ) → ℕ → α) (fallback : α) :
    PencilSpec.Spec.Transpose.DistributedTransposePreservesValues
      PS.toPencilDist PD.toPencilDist
      (fun c g e => e * (PS.layout c).localLen + (PS.layout c).off g)
      (fun c g e => dstSlot PD c e g)
      src (skipSelfDstBuf PS PD t h extra src fallback) extra :=
  transpose_refines_spec_core PS PD t h extra src _ fun e hg hS hD he hj hlt => by
    have hpair := skipSelf_slot_value PS PD t h extra src hg hS hD ⟨e, he⟩ ⟨_, hS.1 t⟩ hj hlt
    unfold skipSelfDstBuf
    rw [dite_eq_left hD.1, dite_eq_left hlt]
    exact (skipSelfAt_congr_writer PS PD t _ (valid_of_change h hD.1 t) extra src hpair.1
      (unpackWriter_spec PS PD t h _ hD.1 extra _ hlt).1 hj).trans hpair.2

end PencilSpec.Algorithm.TransposeExchange
