import PencilSpec.Algorithm.Array.RegionWalk.Core

/-! The walks of a distributed transpose: direct copies between layouts, wire-axis permutations
and the send, receive and self loops. -/
namespace PencilSpec.Algorithm.Array.RegionWalk.Distributed

open ArrayLayout Transpose.LayoutAndLocal TransposeBuffer TransposeDistributed TransposeExchange

open Finset
open RegionWalk.Core

section Between

variable {n : ℕ} {Ls Ld : Layout (n + 1)} {r : Region (n + 1)}

/-- **The direct copy.** Lane `i` of run `p` of `copy_region_between` reads the source storage
offset and writes the destination storage offset of the same coordinate, the one payload slot
`p * runLen + i` decodes to, for both copy forms. -/
theorem betweenCopy_eq (hs : Preflight Ls r) (hd : Preflight Ld r) (p i : ℕ)
    (hp : p < (regionWalk Ls r).outerLen) (hi : i < (regionWalk Ls r).runLen) :
    betweenCopy (regionWalk Ls r) (regionWalk Ld r) p i =
      (Ls.off (r.payloadCoord (p * (regionWalk Ls r).runLen + i)),
        Ld.off (r.payloadCoord (p * (regionWalk Ls r).runLen + i))) := by
  have hsrc := cursorAt_off hs p i hp hi
  have hdst := cursorAt_off hd p i hp hi
  unfold betweenCopy
  split
  · next hone =>
    rw [hone.1] at hsrc
    rw [hone.2] at hdst
    simp only [Nat.mul_one] at hsrc hdst
    rw [hsrc, hdst]
    rfl
  · rw [hsrc, hdst]
    rfl

/-- The lane that holds coordinate `g` copies `Ls.off g` to `Ld.off g`. -/
theorem betweenCopy_coord (hs : Preflight Ls r) (hd : Preflight Ld r) {g : Fin (n + 1) → ℕ}
    (hg : g ∈ r.toSet) :
    betweenCopy (regionWalk Ls r) (regionWalk Ld r) (r.payload g / (regionWalk Ls r).runLen)
        (r.payload g % (regionWalk Ls r).runLen) = (Ls.off g, Ld.off g) := by
  obtain ⟨hp, hi, hk⟩ := slot_run hs (r.payload g) (Region.payload_lt r g hg)
  rw [betweenCopy_eq hs hd _ _ hp hi, hk, Region.payloadCoord_payload r g hg]

end Between

/-! ## Wire-axis permutation invariance (`permuted_region_walk` / `choose_wire_permutation`) -/
section WirePermutation

/-- Re-indexes a layout's logical axes by wire permutation `w`: wire axis `k` denotes logical axis
`w k`, and memory position `m` holds wire axis `w.symm (L.perm m)`. -/
def permuteLayout {N : ℕ} (w : Equiv.Perm (Fin N)) (L : Layout N) : Layout N where
  lo k := L.lo (w k)
  hi k := L.hi (w k)
  perm := L.perm.trans w.symm

/-- Re-indexes a region's logical axes by wire permutation `w`. -/
def permuteRegion {N : ℕ} (w : Equiv.Perm (Fin N)) (r : Region N) : Region N where
  lo k := r.lo (w k)
  hi k := r.hi (w k)

/-- Re-indexing by `w` leaves every logical coordinate's storage offset unchanged. -/
theorem permuteLayout_off {N : ℕ} (w : Equiv.Perm (Fin N)) (L : Layout N) (g : Fin N → ℕ) :
    (permuteLayout w L).off (g ∘ w) = L.off g := by
  rw [Layout.off_eq_finColMajor_mem, Layout.off_eq_finColMajor_mem]
  have hExt : (permuteLayout w L).memExt = L.memExt := by
    funext p; simp [Layout.memExt, Layout.ext, permuteLayout]
  have hIdx : (permuteLayout w L).memIdx (g ∘ w) = L.memIdx g := by
    funext p; simp [Layout.memIdx, permuteLayout]
  rw [hExt, hIdx]

/-- Re-indexing by `w` preserves `Preflight`. -/
theorem Preflight.permute {N : ℕ} (w : Equiv.Perm (Fin N)) {L : Layout N} {r : Region N}
    (h : Preflight L r) : Preflight (permuteLayout w L) (permuteRegion w r) where
  lo_le k := h.lo_le (w k)
  hi_le k := h.hi_le (w k)
  nonempty k := h.nonempty (w k)

/-- Re-indexing by `w` preserves the region's element count (`size`). -/
theorem permuteRegion_size {N : ℕ} (w : Equiv.Perm (Fin N)) (r : Region N) :
    (permuteRegion w r).size = r.size := by
  unfold Region.size Region.ext permuteRegion
  exact Fintype.prod_equiv w _ _ (fun _ => rfl)

/-- Membership in `r.toSet` transfers to `g ∘ w ∈ (permuteRegion w r).toSet`. -/
theorem mem_permuteRegion_toSet {N : ℕ} (w : Equiv.Perm (Fin N)) {r : Region N}
    {g : Fin N → ℕ} (hg : g ∈ r.toSet) : (g ∘ w) ∈ (permuteRegion w r).toSet :=
  fun k => hg (w k)

/-- Choosing `w = L.perm` makes wire axis `0` unit-stride (`runStride = 1`, contiguous `memcpy`). -/
theorem permuteLayout_self_stride_zero {n : ℕ} (L : Layout (n + 1)) :
    (permuteLayout L.perm L).stride 0 = 1 := by
  have hperm : (permuteLayout L.perm L).perm = Equiv.refl (Fin (n + 1)) := by
    ext p; simp [permuteLayout]
  have h0 : (permuteLayout L.perm L).stride ((permuteLayout L.perm L).perm 0) =
      ∏ q ∈ Finset.univ.filter (fun q : Fin (n + 1) => q < 0), (permuteLayout L.perm L).memExt q :=
    Layout.stride_perm (permuteLayout L.perm L) 0
  rw [hperm] at h0
  simpa using h0

/-- For any agreed wire permutation `w` and any logical point `g ∈ r.toSet`, packing via
`regionWalk (permuteLayout w Ls) (permuteRegion w r)` writes `Ls.off g` to payload slot `s`,
and unpacking via `regionWalk (permuteLayout w Ld) (permuteRegion w r)` reads that exact
payload slot `s` and writes `Ld.off g`. -/
theorem permuted_pack_unpack_roundtrip {n : ℕ} (w : Equiv.Perm (Fin (n + 1)))
    {Ls Ld : Layout (n + 1)} {r : Region (n + 1)}
    (hs : Preflight Ls r) (hd : Preflight Ld r) {g : Fin (n + 1) → ℕ} (hg : g ∈ r.toSet) :
    let rw := permuteRegion w r
    let ws := regionWalk (permuteLayout w Ls) rw
    let wd := regionWalk (permuteLayout w Ld) rw
    let s := rw.payload (g ∘ w)
    payloadCopy ws true (s / ws.runLen) (s % ws.runLen) = (Ls.off g, s) ∧
    payloadCopy wd false (s / wd.runLen) (s % wd.runLen) = (s, Ld.off g) := by
  intro rw ws wd s
  have hgw : g ∘ w ∈ rw.toSet := mem_permuteRegion_toSet w hg
  have hps : Preflight (permuteLayout w Ls) rw := Preflight.permute w hs
  have hpd : Preflight (permuteLayout w Ld) rw := Preflight.permute w hd
  constructor
  · rw [payloadCopy_pack_coord hps hgw, permuteLayout_off]
  · rw [payloadCopy_unpack_swap, payloadCopy_pack_coord hpd hgw, permuteLayout_off]
    rfl

end WirePermutation

/-! ## The walks of a distributed transpose -/

/-- A nonempty region is nonempty on every axis. -/
theorem lo_lt_hi_of_size_pos {N : ℕ} (r : Region N) (h : 0 < r.size) (a : Fin N) :
    r.lo a < r.hi a := by
  rcases Nat.eq_zero_or_pos (r.ext a) with h0 | hpos
  · have : r.size = 0 := Finset.prod_eq_zero (Finset.mem_univ a) h0
    omega
  · unfold Region.ext at hpos
    omega

theorem lo_lt_hi_of_mem {N : ℕ} (r : Region N) {g : Fin N → ℕ} (hg : g ∈ r.toSet) (a : Fin N) :
    r.lo a < r.hi a :=
  lt_of_le_of_lt (hg a).1 (hg a).2

/-- An intersection region passes the preflight against the left box. -/
theorem preflight_inter_left {N : ℕ} (R R' : Region N) (perm : Equiv.Perm (Fin N))
    (hne : ∀ a, (R.inter R').lo a < (R.inter R').hi a) : Preflight (R.layout perm) (R.inter R') :=
  ⟨fun _ => le_max_left _ _, fun a => by
    have := hne a
    simp only [Region.inter, Region.layout] at this ⊢
    split_ifs at this ⊢ <;> omega, hne⟩

/-- An intersection region passes the preflight against the right box. -/
theorem preflight_inter_right {N : ℕ} (R R' : Region N) (perm : Equiv.Perm (Fin N))
    (hne : ∀ a, (R.inter R').lo a < (R.inter R').hi a) : Preflight (R'.layout perm) (R.inter R') :=
  ⟨fun _ => le_max_right _ _, fun a => by
    have := hne a
    simp only [Region.inter, Region.layout] at this ⊢
    split_ifs at this ⊢ <;> omega, hne⟩

section Pencil

variable {n M : ℕ} (PS PD : Pencil (n + 1) M) (t : Fin M)

/-- Wire-permuted `storage_walk` (`transpose.rs::permuted_region_walk`) that
`transfer_region_regions` packs with under agreed wire axis order `w`. -/
def permutedSendWalk (w : Equiv.Perm (Fin (n + 1))) (c : Fin M → ℕ) (k : ℕ) : Walk n :=
  regionWalk (permuteLayout w (PS.layout c)) (permuteRegion w (sendRegion PS PD t c k))

/-- Wire-permuted `storage_walk` (`transpose.rs::permuted_region_walk`) that
`transfer_region_regions` unpacks with under agreed wire axis order `w`. -/
def permutedRecvWalk (w : Equiv.Perm (Fin (n + 1))) (c : Fin M → ℕ) (j : ℕ) : Walk n :=
  regionWalk (permuteLayout w (PD.layout c)) (permuteRegion w (recvRegion PS PD t c j))

private lemma recv_preflight {c : Fin M → ℕ} {j : ℕ} {g : Fin (n + 1) → ℕ}
    (hg : g ∈ (recvRegion PS PD t c j).toSet) :
    Preflight (PD.layout c) (recvRegion PS PD t c j) :=
  preflight_inter_right _ _ _ (lo_lt_hi_of_mem _ hg)

private lemma send_of_recv_preflight {c : Fin M → ℕ} {j : ℕ} {g : Fin (n + 1) → ℕ}
    (hg : g ∈ (recvRegion PS PD t c j).toSet) :
    Preflight (PS.layout (Function.update c t j)) (recvRegion PS PD t c j) := by
  rw [← sendRegion_of_recv PS PD t c j]
  exact preflight_inter_left _ _ _ fun a => by
    have hlt := lo_lt_hi_of_mem _ hg a; rwa [← sendRegion_of_recv] at hlt

/-- The modeled pack lane for peer `k`, trailing index `e` and payload slot `s` reads `packValue`
from source storage and has the write index `PeerSlot.index` for that slot. -/
theorem pack_loop {α : Type} (cS : Fin M → ℕ) (extra : ℕ) (k : Fin (PS.parts t)) (e : Fin extra)
    (s : Fin (sendSize PS PD t cS k)) (src : (Fin M → ℕ) → ℕ → α) :
    s.val / (sendWalk PS PD t cS k).runLen < (sendWalk PS PD t cS k).outerLen ∧
      s.val % (sendWalk PS PD t cS k).runLen < (sendWalk PS PD t cS k).runLen ∧
      src cS (e.val * (PS.layout cS).localLen +
          (payloadCopy (sendWalk PS PD t cS k) true (s.val / (sendWalk PS PD t cS k).runLen)
            (s.val % (sendWalk PS PD t cS k).runLen)).1) =
        packValue PS PD t cS extra k e s src ∧
      sendSegStart PS PD t cS extra k.val e.val +
          (payloadCopy (sendWalk PS PD t cS k) true (s.val / (sendWalk PS PD t cS k).runLen)
            (s.val % (sendWalk PS PD t cS k).runLen)).2 =
        PeerSlot.index (⟨k, e, s⟩ : PeerSlot (PS.parts t) extra (sendSize PS PD t cS)) := by
  have h : Preflight (PS.layout cS) (sendRegion PS PD t cS k) :=
    preflight_inter_left _ _ _ (lo_lt_hi_of_size_pos _ ((Nat.zero_le _).trans_lt s.isLt))
  obtain ⟨hp, hi, hk⟩ := slot_run h s.val s.isLt
  exact ⟨hp, hi, by simp [sendWalk, payloadCopy_pack h _ _ hp hi, hk, packValue],
    by simp [sendWalk, payloadCopy_pack h _ _ hp hi, hk, sendIndex_seg]⟩

/-- The modeled unpack lane for peer `j`, trailing index `e` and coordinate `g` has read index
`unpackIndex` in the receive buffer and write index `dstSlot` in destination storage. -/
theorem unpack_loop (c : Fin M → ℕ) (extra : ℕ) (j : Fin (PS.parts t)) (e : Fin extra)
    {g : Fin (n + 1) → ℕ} (hg : g ∈ (recvRegion PS PD t c j).toSet) :
    (recvRegion PS PD t c j).payload g / (recvWalk PS PD t c j).runLen <
        (recvWalk PS PD t c j).outerLen ∧
      (recvRegion PS PD t c j).payload g % (recvWalk PS PD t c j).runLen <
        (recvWalk PS PD t c j).runLen ∧
      recvSegStart PS PD t c extra j.val e.val +
          (payloadCopy (recvWalk PS PD t c j) false
            ((recvRegion PS PD t c j).payload g / (recvWalk PS PD t c j).runLen)
            ((recvRegion PS PD t c j).payload g % (recvWalk PS PD t c j).runLen)).1 =
        (unpackIndex PS PD t c extra j e g hg).val ∧
      e.val * (PD.layout c).localLen +
          (payloadCopy (recvWalk PS PD t c j) false
            ((recvRegion PS PD t c j).payload g / (recvWalk PS PD t c j).runLen)
            ((recvRegion PS PD t c j).payload g % (recvWalk PS PD t c j).runLen)).2 =
        dstSlot PD c e.val g := by
  have h := recv_preflight PS PD t hg
  obtain ⟨hp, hi, -⟩ := slot_run h _ (Region.payload_lt _ g hg)
  exact ⟨hp, hi,
    by simp [recvWalk, payloadCopy_unpack_swap, payloadCopy_pack_coord h hg, unpackIndex],
    by simp [recvWalk, payloadCopy_unpack_swap, payloadCopy_pack_coord h hg, dstSlot]⟩

/-- The self peer's send and receive regions are the same rectangle (theorem 2 at `k = c t`). -/
theorem selfRegion_eq (c : Fin M → ℕ) :
    sendRegion PS PD t c (c t) = recvRegion PS PD t c (c t) := by
  unfold sendRegion recvRegion; rw [Function.update_eq_self]

/-- An in-place self lane unpacks the original value from the *send* segment. The receive walk
supplies the relative lane, not its receive displacement. -/
theorem packed_self_loop {α : Type} (c : Fin M → ℕ) (hc : c t < PS.parts t)
    (extra : ℕ) (e : Fin extra) {g : Fin (n + 1) → ℕ}
    (hg : g ∈ (recvRegion PS PD t c (c t)).toSet) (src : (Fin M → ℕ) → ℕ → α) :
    let w := recvWalk PS PD t c (c t)
    let slot := (recvRegion PS PD t c (c t)).payload g
    let lane := payloadCopy w false (slot / w.runLen) (slot % w.runLen)
    ∃ i : Fin (sendLen PS PD t c extra),
      i.val = sendSegStart PS PD t c extra (c t) e.val + lane.1 ∧
      sendBuffer PS PD t c extra src i = selfCopyValue PS c src e.val g ∧
      e.val * (PD.layout c).localLen + lane.2 = dstSlot PD c e.val g := by
  intro w slot lane
  let j : Fin (PS.parts t) := ⟨c t, hc⟩
  have hs : slot < sendSize PS PD t c j := by
    change slot < (sendRegion PS PD t c (c t)).size
    rw [selfRegion_eq]; exact Region.payload_lt _ _ hg
  let s : Fin (sendSize PS PD t c j) := ⟨slot, hs⟩
  refine ⟨⟨PeerSlot.index (⟨j, e, s⟩ : PeerSlot (PS.parts t) extra (sendSize PS PD t c)),
      PeerSlot.index_lt_len _⟩, ?_, ?_, (unpack_loop PS PD t c extra j e hg).2.2.2⟩
  · simpa [lane, w, slot, recvWalk, payloadCopy_unpack_swap,
      payloadCopy_pack_coord (recv_preflight PS PD t hg) hg] using sendIndex_seg PS PD t c extra j e s
  · rw [sendBuffer_index]
    change src c (e.val * (PS.layout c).localLen +
      (PS.layout c).off ((sendRegion PS PD t c (c t)).payloadCoord slot)) = _
    rw [selfRegion_eq, Region.payloadCoord_payload _ _ hg]; rfl

/-- The modeled self-copy lane for coordinate `g` and trailing index `e` reads `selfCopyValue`
from source storage and has the write index `dstSlot`. -/
theorem self_loop {α : Type} (c : Fin M → ℕ) (e : ℕ) {g : Fin (n + 1) → ℕ}
    (hg : g ∈ (recvRegion PS PD t c (c t)).toSet) (src : (Fin M → ℕ) → ℕ → α) :
    (recvRegion PS PD t c (c t)).payload g / (sendWalk PS PD t c (c t)).runLen <
        (sendWalk PS PD t c (c t)).outerLen ∧
      (recvRegion PS PD t c (c t)).payload g % (sendWalk PS PD t c (c t)).runLen <
        (sendWalk PS PD t c (c t)).runLen ∧
      src c (e * (PS.layout c).localLen +
          (betweenCopy (sendWalk PS PD t c (c t)) (recvWalk PS PD t c (c t))
            ((recvRegion PS PD t c (c t)).payload g / (sendWalk PS PD t c (c t)).runLen)
            ((recvRegion PS PD t c (c t)).payload g % (sendWalk PS PD t c (c t)).runLen)).1) =
        selfCopyValue PS c src e g ∧
      e * (PD.layout c).localLen +
          (betweenCopy (sendWalk PS PD t c (c t)) (recvWalk PS PD t c (c t))
            ((recvRegion PS PD t c (c t)).payload g / (sendWalk PS PD t c (c t)).runLen)
            ((recvRegion PS PD t c (c t)).payload g % (sendWalk PS PD t c (c t)).runLen)).2 =
        dstSlot PD c e g := by
  have hs : Preflight (PS.layout c) (recvRegion PS PD t c (c t)) := by
    simpa [Function.update_eq_self] using send_of_recv_preflight PS PD t hg
  have hd := recv_preflight PS PD t hg
  obtain ⟨hp, hi, -⟩ := slot_run hs _ (Region.payload_lt _ g hg)
  rw [show sendWalk PS PD t c (c t) = regionWalk (PS.layout c) (recvRegion PS PD t c (c t)) by
    rw [sendWalk, selfRegion_eq]]
  exact ⟨hp, hi, by simp [recvWalk, betweenCopy_coord hs hd hg, selfCopyValue],
    by simp [recvWalk, betweenCopy_coord hs hd hg, dstSlot]⟩

/-- **Wire-permuted distributed pack/exchange/unpack composition.** Under any agreed wire
permutation `w` (`transpose.rs::choose_wire_permutation`), for every destination rank `c`,
sender peer `j`, trailing extra index `e`, and coordinate `g ∈ recvRegion PS PD t c j`: - the
permuted payload slot `s` lies inside both the sender's and receiver's peer slice (`sendSize`
/ `recvSize`); - the sender's `permutedSendWalk` reads `(PS.layout cS).off g` in extra block
`e` and writes flat send-buffer index `sendSegStart ... + s = PeerSlot.index ⟨⟨c t, hct⟩, e,
s⟩`; - the receiver's `permutedRecvWalk` reads flat receive-buffer index `recvSegStart ... + s
= PeerSlot.index ⟨j, e, s⟩` (the exact slot copied from the sender's `PeerSlot.index ⟨⟨c t,
hct⟩, e, s⟩` by `exchange_payloads`) and writes `dstSlot PD c e.val g`. -/
theorem permuted_pack_unpack_exchange_loop {α : Type} (w : Equiv.Perm (Fin (n + 1)))
    (c : Fin M → ℕ) (hct : c t < PS.parts t) (extra : ℕ) (j : Fin (PS.parts t)) (e : Fin extra)
    {g : Fin (n + 1) → ℕ} (hg : g ∈ (recvRegion PS PD t c j.val).toSet)
    (src : (Fin M → ℕ) → ℕ → α) :
    let cS := Function.update c t j.val
    let k : Fin (PS.parts t) := ⟨c t, hct⟩
    let rw := permuteRegion w (recvRegion PS PD t c j.val)
    let ws := permutedSendWalk PS PD t w cS (c t)
    let wd := permutedRecvWalk PS PD t w c j.val
    let s := rw.payload (g ∘ w)
    let packLane := payloadCopy ws true (s / ws.runLen) (s % ws.runLen)
    let unpackLane := payloadCopy wd false (s / wd.runLen) (s % wd.runLen)
    ∃ (hsSend : s < sendSize PS PD t cS k) (hsRecv : s < recvSize PS PD t c j),
      s / ws.runLen < ws.outerLen ∧
      s % ws.runLen < ws.runLen ∧
      s / wd.runLen < wd.outerLen ∧
      s % wd.runLen < wd.runLen ∧
      src cS (e.val * (PS.layout cS).localLen + packLane.1) =
        src cS (e.val * (PS.layout cS).localLen + (PS.layout cS).off g) ∧
      sendSegStart PS PD t cS extra k.val e.val + packLane.2 =
        PeerSlot.index (⟨k, e, ⟨s, hsSend⟩⟩ : PeerSlot (PS.parts t) extra (sendSize PS PD t cS)) ∧
      recvSegStart PS PD t c extra j.val e.val + unpackLane.1 =
        PeerSlot.index (⟨j, e, ⟨s, hsRecv⟩⟩ : PeerSlot (PS.parts t) extra (recvSize PS PD t c)) ∧
      e.val * (PD.layout c).localLen + unpackLane.2 = dstSlot PD c e.val g := by
  intro cS k rw ws wd s packLane unpackLane
  have hreg := sendRegion_of_recv PS PD t c j.val
  have hsRw : s < rw.size := Region.payload_lt rw (g ∘ w) (mem_permuteRegion_toSet w hg)
  have hsRecv : s < recvSize PS PD t c j := by
    change s < (recvRegion PS PD t c j.val).size; rwa [← permuteRegion_size w]
  have hsSend : s < sendSize PS PD t cS k := by
    change s < (sendRegion PS PD t cS (c t)).size; rwa [hreg]
  have hps0 := send_of_recv_preflight PS PD t hg
  have hpd0 := recv_preflight PS PD t hg
  have hwsEq : ws = regionWalk (permuteLayout w (PS.layout cS)) rw := by
    simp [ws, permutedSendWalk, cS, rw, hreg]
  obtain ⟨hp, hu⟩ := permuted_pack_unpack_roundtrip w hps0 hpd0 hg
  obtain ⟨hps1, hps2, -⟩ := slot_run (Preflight.permute w hps0) s hsRw
  obtain ⟨hpd1, hpd2, -⟩ := slot_run (Preflight.permute w hpd0) s hsRw
  have hp' : packLane = ((PS.layout cS).off g, s) := by simpa only [packLane, hwsEq] using hp
  have hu' : unpackLane = (s, (PD.layout c).off g) := by
    simpa only [unpackLane, wd, permutedRecvWalk] using hu
  exact ⟨hsSend, hsRecv, hwsEq ▸ hps1, hwsEq ▸ hps2, hpd1, hpd2, by rw [hp'],
    by rw [hp', sendIndex_seg], by rw [hu', recvIndex_seg], by rw [hu']; rfl⟩

/-- **Wire-permuted in-place self-unpack composition.** Under any agreed wire permutation `w`,
packing the self peer (`k = c t`) with `permutedSendWalk` reads `selfCopyValue` and writes
flat send-buffer index `sendSegStart ... + s`, and in-place unpacking with `permutedRecvWalk`
reads that exact flat send-buffer index and writes `dstSlot PD c e.val g`. -/
theorem permuted_packed_self_loop {α : Type} (w : Equiv.Perm (Fin (n + 1)))
    (c : Fin M → ℕ) (hc : c t < PS.parts t) (extra : ℕ) (e : Fin extra)
    {g : Fin (n + 1) → ℕ} (hg : g ∈ (recvRegion PS PD t c (c t)).toSet)
    (src : (Fin M → ℕ) → ℕ → α) :
    let j : Fin (PS.parts t) := ⟨c t, hc⟩
    let rw := permuteRegion w (recvRegion PS PD t c (c t))
    let ws := permutedSendWalk PS PD t w c (c t)
    let wd := permutedRecvWalk PS PD t w c (c t)
    let s := rw.payload (g ∘ w)
    let packLane := payloadCopy ws true (s / ws.runLen) (s % ws.runLen)
    let unpackLane := payloadCopy wd false (s / wd.runLen) (s % wd.runLen)
    ∃ (hsSend : s < sendSize PS PD t c j),
      let idx := PeerSlot.index (⟨j, e, ⟨s, hsSend⟩⟩ : PeerSlot (PS.parts t) extra (sendSize PS PD t c))
      idx < sendLen PS PD t c extra ∧
      src c (e.val * (PS.layout c).localLen + packLane.1) = selfCopyValue PS c src e.val g ∧
      sendSegStart PS PD t c extra (c t) e.val + packLane.2 = idx ∧
      sendSegStart PS PD t c extra (c t) e.val + unpackLane.1 = idx ∧
      e.val * (PD.layout c).localLen + unpackLane.2 = dstSlot PD c e.val g := by
  intro j rw ws wd s packLane unpackLane
  have hupd : Function.update c t j.val = c := Function.update_eq_self t c
  obtain ⟨hsSend, hsRecv, -, -, -, -, hsrc, hsendIdx, hrecvIdx, hdst⟩ :=
    permuted_pack_unpack_exchange_loop PS PD t w c hc extra j e hg src
  have hsSend' : s < sendSize PS PD t c j := hupd ▸ hsSend
  have hu1 : unpackLane.1 = s :=
    Nat.add_left_cancel (hrecvIdx.trans (recvIndex_seg PS PD t c extra j e ⟨s, hsRecv⟩).symm)
  exact ⟨hsSend', PeerSlot.index_lt_len _, by simpa only [hupd, selfCopyValue] using hsrc,
    by simpa only [hupd, sendIndex_seg] using hsendIdx, by rw [hu1, sendIndex_seg], hdst⟩

end Pencil

end PencilSpec.Algorithm.Array.RegionWalk.Distributed
