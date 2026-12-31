import Aeneas
import PencilSpec.Impl.Array.Transpose.TransferBounds
import PencilSpec.Impl.Array.Transpose.PeerTable

/-! Refinement of `TransposeExchange` (`packValue`, `sendBuffer`, `unpackIndex`, `selfCopyValue`,
`skipSelfAt`) across `pack_source`, `transfer_region_regions`, `copy_self_region_regions`, and
`unpack_views`, covering both `Serial` and `Exec<'_>` (multi-batch `Region::blocks` and
single-batch parallel `Exec::copy` slab-split). -/
namespace PencilSpec.Impl.Array.Transpose.ExchangeBuffers

open Aeneas Aeneas.Std Result
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.TransposeKernel
open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
open PencilSpec.Algorithm.Array.TransposeBuffer
open PencilSpec.Algorithm.Array.TransposeDistributed
open PencilSpec.Algorithm.Array.TransposeExchange
open PencilSpec.Algorithm.Array.RegionWalk.Core
open PencilSpec.Algorithm.Array.RegionWalk.Distributed
open PencilSpec.Impl.Array.Transpose.RegionWalk
open PencilSpec.Impl.Array.Transpose.RegionCopy
open PencilSpec.Impl.Array.Transpose.SlabCopy
open PencilSpec.Impl.Array.Transpose.TransferBounds
open PencilSpec.Impl.Array.Transpose.Regions
open PencilSpec.Impl.Array.Transpose.Shared
open PencilSpec.Impl.Array.Transpose.PeerTable

private def mkUsize (v : ℕ) (hv : v ≤ Usize.max) : Std.Usize :=
  Usize.ofNatCore v (by
    have h1 := usize_max_eq
    have h2 : 0 < 2 ^ System.Platform.numBits := Nat.two_pow_pos _
    change v < 2 ^ System.Platform.numBits
    omega)

private theorem mkUsize_val (v : ℕ) (hv : v ≤ Usize.max) : (mkUsize v hv).val = v := rfl

private theorem result_ok_inj {α : Type} {a b : α} (h : (ok a : Result α) = ok b) : a = b := by
  have h1 := congrArg (fun r : Result α => r ⦃ fun x => x = b ⦄) h
  simpa using h1

/-! ## Disjoint pass composition & lane helpers -/

/-- A sequence of `m` buffer updates `buf 0 → buf 1 → ... → buf m` where step `j` writes `target`
on its owned slot set `owned j` and preserves all other indices leaves `target` on every owned slot
and preserves every slot owned by no step. -/
theorem disjoint_pass_fold {α : Type} {m : ℕ}
    (owned : Fin m → ℕ → Prop) (target : ℕ → α)
    (hdisj : ∀ j₁ j₂ : Fin m, j₁ ≠ j₂ → ∀ x, owned j₁ x → ¬ owned j₂ x)
    (buf : Fin (m + 1) → List α)
    (hstep : ∀ j : Fin m,
      (∀ x, owned j x → (buf j.succ)[x]? = some (target x)) ∧
      (∀ x, ¬ owned j x → (buf j.succ)[x]? = (buf j.castSucc)[x]?)) :
    (∀ (j : Fin m) (x : ℕ), owned j x → (buf (Fin.last m))[x]? = some (target x)) ∧
    (∀ x, (∀ j : Fin m, ¬ owned j x) → (buf (Fin.last m))[x]? = (buf 0)[x]?) := by
  suffices h : ∀ (k : ℕ) (hk : k ≤ m),
      (∀ (j : Fin m), j.val < k → ∀ x, owned j x →
        (buf ⟨k, Nat.lt_succ_of_le hk⟩)[x]? = some (target x)) ∧
      (∀ x, (∀ (j : Fin m), j.val < k → ¬ owned j x) →
        (buf ⟨k, Nat.lt_succ_of_le hk⟩)[x]? = (buf 0)[x]?) by
    obtain ⟨h1, h2⟩ := h m le_rfl
    exact ⟨fun j x hx => h1 j j.isLt x hx, fun x hx => h2 x (fun j _ => hx j)⟩
  intro k hk
  induction k with
  | zero => exact ⟨fun j hj => by omega, fun _ _ => rfl⟩
  | succ k ih =>
    obtain ⟨ih1, ih2⟩ := ih (Nat.le_of_succ_le hk)
    let jk : Fin m := ⟨k, hk⟩
    have hsucc : (⟨k + 1, Nat.lt_succ_of_le hk⟩ : Fin (m + 1)) = jk.succ := rfl
    have hcast : (⟨k, Nat.lt_succ_of_le (Nat.le_of_succ_le hk)⟩ : Fin (m + 1)) = jk.castSucc := rfl
    obtain ⟨hw, hp⟩ := hstep jk
    constructor
    · intro j hj x hx
      rw [hsucc]
      by_cases hjk : j = jk
      · subst hjk; exact hw x hx
      · have hnot : ¬ owned jk x := hdisj j jk hjk x hx
        rw [hp x hnot, ← hcast]
        exact ih1 j (by have : j.val ≠ k := fun h => hjk (Fin.ext h); omega) x hx
    · intro x hx
      rw [hsucc, hp x (hx jk (Nat.lt_succ_self k)), ← hcast]
      exact ih2 x (fun j hj => hx j (Nat.lt_succ_of_lt hj))

section LaneHelpers

variable {n : ℕ}

/-- Every coordinate `g ∈ r.toSet` has a pack lane reading `L.off g` and writing
`(permuteRegion w r).payload (g ∘ w)`. -/
theorem permuted_pack_lane (w : Equiv.Perm (Fin (n + 1))) {L : Layout (n + 1)}
    {r : Region (n + 1)} (h : Preflight L r) {g : Fin (n + 1) → ℕ} (hg : g ∈ r.toSet) :
    let rw := permuteRegion w r
    let walk := regionWalk (permuteLayout w L) rw
    let s := rw.payload (g ∘ w)
    s / walk.runLen < walk.outerLen ∧
    s % walk.runLen < walk.runLen ∧
    payloadCopy walk true (s / walk.runLen) (s % walk.runLen) = (L.off g, s) := by
  intro rw walk s
  have hgw : g ∘ w ∈ rw.toSet := mem_permuteRegion_toSet w hg
  have hpw : Preflight (permuteLayout w L) rw := Preflight.permute w h
  obtain ⟨hp, hi, -⟩ := slot_run hpw s (Region.payload_lt rw (g ∘ w) hgw)
  refine ⟨hp, hi, ?_⟩
  rw [payloadCopy_pack_coord hpw hgw, permuteLayout_off]

/-- Any pack lane `(p, i)` writes a payload slot `< r.size`. -/
theorem permuted_pack_dst_lt (w : Equiv.Perm (Fin (n + 1))) {L : Layout (n + 1)}
    {r : Region (n + 1)} (h : Preflight L r) {p i : ℕ}
    (hp : p < (regionWalk (permuteLayout w L) (permuteRegion w r)).outerLen)
    (hi : i < (regionWalk (permuteLayout w L) (permuteRegion w r)).runLen) :
    (payloadCopy (regionWalk (permuteLayout w L) (permuteRegion w r)) true p i).2 < r.size := by
  have hpw : Preflight (permuteLayout w L) (permuteRegion w r) := Preflight.permute w h
  rw [payloadCopy_pack hpw p i hp hi, ← permuteRegion_size w r]
  exact slot_lt (permuteLayout w L) p i hp hi

/-- Every coordinate `g ∈ r.toSet` has a `betweenCopy` lane `(p, i)` reading `Ls.off g` and
writing `Ld.off g`. -/
theorem betweenCopy_coord_lane {Ls Ld : Layout (n + 1)} {r : Region (n + 1)}
    (hs : Preflight Ls r) (hd : Preflight Ld r) {g : Fin (n + 1) → ℕ} (hg : g ∈ r.toSet) :
    let wS := regionWalk Ls r
    let wD := regionWalk Ld r
    let s := r.payload g
    s / wS.runLen < wS.outerLen ∧
    s % wS.runLen < wS.runLen ∧
    betweenCopy wS wD (s / wS.runLen) (s % wS.runLen) = (Ls.off g, Ld.off g) := by
  intro wS wD s
  obtain ⟨hp, hi, -⟩ := slot_run hs s (Region.payload_lt r g hg)
  have hrl : wD.runLen = wS.runLen := by simp [wS, wD, regionWalk, Walk.runLen]
  have hpcS := congrArg Prod.fst (payloadCopy_pack_coord hs hg)
  have hpcD := congrArg Prod.fst (payloadCopy_pack_coord hd hg)
  simp only [payloadCopy, runIndex_eq, ↓reduceIte] at hpcS hpcD
  rw [hrl] at hpcD
  refine ⟨hp, hi, ?_⟩
  unfold betweenCopy
  split_ifs with h1
  · obtain ⟨h1a, h1b⟩ := h1
    rw [h1a, Nat.mul_one] at hpcS
    rw [h1b, Nat.mul_one] at hpcD
    exact Prod.ext hpcS hpcD
  · exact Prod.ext hpcS hpcD

/-- Any `betweenCopy` lane `(p, i)` writes `Ld.off g` for some `g ∈ r.toSet`. -/
theorem betweenCopy_dst_coord {Ls Ld : Layout (n + 1)} {r : Region (n + 1)}
    (hs : Preflight Ls r) (hd : Preflight Ld r) {p i : ℕ}
    (hp : p < (regionWalk Ls r).outerLen) (hi : i < (regionWalk Ls r).runLen) :
    ∃ g ∈ r.toSet, (betweenCopy (regionWalk Ls r) (regionWalk Ld r) p i).2 = Ld.off g := by
  have hlt := slot_lt Ls p i hp hi
  let g := r.payloadCoord (p * (regionWalk Ls r).runLen + i)
  have hg : g ∈ r.toSet := Region.payloadCoord_mem r hs.ext_pos _ hlt
  have hrl : (regionWalk Ld r).runLen = (regionWalk Ls r).runLen := by
    simp [regionWalk, Walk.runLen]
  have hol : (regionWalk Ld r).outerLen = (regionWalk Ls r).outerLen := by
    simp [regionWalk, Walk.outerLen, Walk.outerExt]
  refine ⟨g, hg, ?_⟩
  have hpcD := congrArg Prod.fst (payloadCopy_pack hd p i (hol.symm ▸ hp) (hrl.symm ▸ hi))
  simp only [payloadCopy, runIndex_eq, ↓reduceIte, hrl] at hpcD
  unfold betweenCopy
  split_ifs with h1
  · simpa [h1.2, g] using hpcD
  · exact hpcD

/-- Peer segment upper bound `sendDisp k * extra + sendSize k * extra ≤ sendLen`. -/
theorem send_peer_seg_le_sendLen {M : ℕ} (PS PD : Pencil (n + 1) M) (t : Fin M)
    (c : Fin M → ℕ) (extra : ℕ) (k : Fin (PS.parts t)) :
    sendDisp PS PD t c k.val * extra + sendSize PS PD t c k.val * extra ≤
      sendLen PS PD t c extra := by
  rw [← Nat.add_mul]
  have h1 : sendDisp PS PD t c k.val + sendSize PS PD t c k.val =
      PeerSlot.disp (sendSize PS PD t c) (k.val + 1) :=
    (PeerSlot.disp_succ (sendSize PS PD t c) k.val).symm
  have h2 : PeerSlot.disp (sendSize PS PD t c) (k.val + 1) ≤
      PeerSlot.disp (sendSize PS PD t c) (PS.parts t) :=
    PeerSlot.disp_mono (sendSize PS PD t c) (Nat.succ_le_of_lt k.isLt)
  rw [h1]
  exact Nat.mul_le_mul_right extra h2

/-- Peer segment upper bound `recvDisp j * extra + recvSize j * extra ≤ recvLen`. -/
theorem recv_peer_seg_le_recvLen {M : ℕ} (PS PD : Pencil (n + 1) M) (t : Fin M)
    (c : Fin M → ℕ) (extra : ℕ) (j : Fin (PS.parts t)) :
    recvDisp PS PD t c j.val * extra + recvSize PS PD t c j.val * extra ≤
      recvLen PS PD t c extra := by
  rw [← Nat.add_mul]
  have h1 : recvDisp PS PD t c j.val + recvSize PS PD t c j.val =
      PeerSlot.disp (recvSize PS PD t c) (j.val + 1) :=
    (PeerSlot.disp_succ (recvSize PS PD t c) j.val).symm
  have h2 : PeerSlot.disp (recvSize PS PD t c) (j.val + 1) ≤
      PeerSlot.disp (recvSize PS PD t c) (PS.parts t) :=
    PeerSlot.disp_mono (recvSize PS PD t c) (Nat.succ_le_of_lt j.isLt)
  rw [h1]
  exact Nat.mul_le_mul_right extra h2

/-- Two distinct peers' send segments `[sendDisp k * extra, (sendDisp k + sendSize k) * extra)`
are disjoint. -/
theorem send_seg_peer_disjoint {M : ℕ} (PS PD : Pencil (n + 1) M) (t : Fin M)
    (c : Fin M → ℕ) (extra : ℕ) {k₁ k₂ : Fin (PS.parts t)} (hne : k₁ ≠ k₂) {x : ℕ}
    (h1 : sendDisp PS PD t c k₁.val * extra ≤ x ∧
      x < sendDisp PS PD t c k₁.val * extra + sendSize PS PD t c k₁.val * extra)
    (h2 : sendDisp PS PD t c k₂.val * extra ≤ x ∧
      x < sendDisp PS PD t c k₂.val * extra + sendSize PS PD t c k₂.val * extra) : False := by
  rcases Nat.lt_or_gt_of_ne (fun h => hne (Fin.ext h)) with hlt | hgt
  · have hmono : sendDisp PS PD t c k₁.val + sendSize PS PD t c k₁.val ≤
        sendDisp PS PD t c k₂.val := by
      unfold sendDisp
      rw [← PeerSlot.disp_succ]
      exact PeerSlot.disp_mono _ (Nat.succ_le_of_lt hlt)
    have hmul := Nat.mul_le_mul_right extra hmono
    rw [Nat.add_mul] at hmul; omega
  · have hmono : sendDisp PS PD t c k₂.val + sendSize PS PD t c k₂.val ≤
        sendDisp PS PD t c k₁.val := by
      unfold sendDisp
      rw [← PeerSlot.disp_succ]
      exact PeerSlot.disp_mono _ (Nat.succ_le_of_lt hgt)
    have hmul := Nat.mul_le_mul_right extra hmono
    rw [Nat.add_mul] at hmul; omega

/-- Every index in peer `k`'s send segment decomposes into `(e, s)` via `wireSendEquiv`. -/
theorem send_seg_slot_decomp {M : ℕ} (PS PD : Pencil (n + 1) M) (t : Fin M)
    (w : Equiv.Perm (Fin (n + 1))) (c : Fin M → ℕ) (extra : ℕ)
    (k : Fin (PS.parts t)) {x : ℕ}
    (hx_lo : sendDisp PS PD t c k.val * extra ≤ x)
    (hx_hi : x < sendDisp PS PD t c k.val * extra + sendSize PS PD t c k.val * extra) :
    ∃ (e : Fin extra) (s : Fin (sendSize PS PD t c k.val)),
      x = (wireSendEquiv PS PD t w c extra
        (PeerSlot.peerEquiv (PS.parts t) extra (sendSize PS PD t c) ⟨k, e, s⟩)).val := by
  have hmul_pos : 0 < sendSize PS PD t c k.val * extra := by omega
  have hsz_pos : 0 < sendSize PS PD t c k.val := Nat.pos_of_mul_pos_right hmul_pos
  have hex_pos : 0 < extra := Nat.pos_of_mul_pos_left hmul_pos
  let d := x - sendDisp PS PD t c k.val * extra
  have hd_lt : d < sendSize PS PD t c k.val * extra := by omega
  have he_lt : d / sendSize PS PD t c k.val < extra := by
    rw [Nat.div_lt_iff_lt_mul hsz_pos, Nat.mul_comm]; exact hd_lt
  have hr_lt : d % sendSize PS PD t c k.val < sendSize PS PD t c k.val :=
    Nat.mod_lt d hsz_pos
  let e : Fin extra := ⟨d / sendSize PS PD t c k.val, he_lt⟩
  let r : Fin (sendSize PS PD t c k.val) := ⟨d % sendSize PS PD t c k.val, hr_lt⟩
  let s : Fin (sendSize PS PD t c k.val) := (wireSlot w (sendRegion PS PD t c k.val) hsz_pos).symm r
  refine ⟨e, s, ?_⟩
  have hws : (wireSlot w (sendRegion PS PD t c k.val)
      (Nat.lt_of_le_of_lt (Nat.zero_le _) s.isLt) s).val = r.val :=
    congrArg Fin.val (Equiv.apply_symm_apply (wireSlot w (sendRegion PS PD t c k.val) hsz_pos) r)
  rw [wireSendEquiv_peerEquiv, hws]
  have hdiv : d = e.val * sendSize PS PD t c k.val + r.val := by
    have := (Nat.div_add_mod d (sendSize PS PD t c k.val)).symm
    rw [Nat.mul_comm] at this; exact this
  unfold sendSegStart
  omega

/-- Two distinct peers' receive regions own disjoint destination slot sets. -/
theorem recv_slot_peer_disjoint {M : ℕ} (PS PD : Pencil (n + 1) M) (t : Fin M)
    (h : DecompChange PS PD t) (c : Fin M → ℕ) (hc : PD.Valid c) (extra : ℕ)
    {j₁ j₂ : Fin (PS.parts t)} (hne : j₁ ≠ j₂) {x : ℕ}
    (h1 : ∃ e₁ < extra, ∃ g₁ ∈ (recvRegion PS PD t c j₁.val).toSet, x = dstSlot PD c e₁ g₁)
    (h2 : ∃ e₂ < extra, ∃ g₂ ∈ (recvRegion PS PD t c j₂.val).toSet, x = dstSlot PD c e₂ g₂) :
    False := by
  obtain ⟨e₁, he₁, g₁, hg₁, rfl⟩ := h1
  obtain ⟨e₂, he₂, g₂, hg₂, heq⟩ := h2
  have hb₁ := recvRegion_subset PS PD t c j₁.val hg₁
  have hb₂ := recvRegion_subset PS PD t c j₂.val hg₂
  obtain ⟨rfl, rfl⟩ := dstSlot_inj PD c hb₁ hb₂ heq
  exact hne (((recvRegion_existsUnique PS PD t h c hc g₁).mp hb₁).unique hg₁ hg₂)

/-- Build a `Slice α` from a contiguous slice `[base, base + len)` of `xs : List α`. -/
def listSubSlice {α : Type} (xs : List α) (base len : ℕ) (_hfit : base + len ≤ xs.length)
    (hmax : len ≤ Usize.max) : Slice α :=
  Slice.from ((xs.drop base).take len) (by
    simp only [List.length_take, List.length_drop]; omega)

theorem listSubSlice_len {α : Type} (xs : List α) (base len : ℕ) (hfit : base + len ≤ xs.length)
    (hmax : len ≤ Usize.max) : (listSubSlice xs base len hfit hmax).length = len := by
  show (Slice.from ((xs.drop base).take len) _).val.length = len
  rw [Slice.from_val, List.length_take, List.length_drop]; omega

theorem listSubSlice_get {α : Type} (xs : List α) (base len : ℕ) (_hfit : base + len ≤ xs.length)
    (hmax : len ≤ Usize.max) {i : ℕ} (hi : i < len) :
    (listSubSlice xs base len _hfit hmax).val[i]? = xs[base + i]? := by
  show (Slice.from ((xs.drop base).take len) _).val[i]? = xs[base + i]?
  rw [Slice.from_val, List.getElem?_take, List.getElem?_drop, ite_eq_left hi]

end LaneHelpers

/-! ## `TransposeExchange` coverage finals (#445, 6b2b2) -/

section ExchangeFinals

variable {n M : ℕ} {T : Type} {inst : core.marker.Copy T}

/-- **`TransposeExchange.packValue` (`TransposePlanCore::pack_source`).**
Staged on `peer_transfer_slice` before any slice/walk/copy binding:
1. When `extra = 0`, `sendSize = 0`, or `skip_coord = some peer.coordinate`, `peer_transfer_slice`
   returns `Ok none` (skipped).
2. When it overflows `Usize.max`, `peer_transfer_slice` returns `Err CountOverflow`.
3. Otherwise `peer_transfer_slice` returns `Ok (some sl)` with `sl.spatial_len = sendSize` and
   `sl.segment_start = sendDisp * extra`; for every batch `e < extra`, `batch_block_bounds` slices
   `[e * localLen, (e + 1) * localLen)` and `[sendSegStart k e, sendSegStart k e + sendSize)`,
   and `copy_region(true)` writes `packValue PS PD t cS extra k e s src` at `wireSlot w _ s`
   (verbatim `s` when `w = Equiv.refl _`) while preserving indices `≥ sendSize`. -/
theorem pack_value_final (PS PD : Pencil (n + 1) M) (t : Fin M)
    (w : Equiv.Perm (Fin (n + 1))) (cS : Fin M → ℕ) (k : Fin (PS.parts t))
    (peer : PeerSegment) (skip_coord : Option Std.Usize) (extra_count : Std.Usize)
    (src : (Fin M → ℕ) → ℕ → T)
    (hsl : peer.send_len.val = sendSize PS PD t cS k.val)
    (hsd : peer.send_displacement.val = sendDisp PS PD t cS k.val) :
    let skipped := extra_count.val = 0 ∨ sendSize PS PD t cS k.val = 0 ∨
      skip_coord = some peer.coordinate
    if skipped then
      peer_transfer_slice peer true skip_coord none extra_count = ok (.Ok none)
    else if sendDisp PS PD t cS k.val * extra_count.val +
        sendSize PS PD t cS k.val * extra_count.val ≤ Usize.max then
      ∃ sl, peer_transfer_slice peer true skip_coord none extra_count = ok (.Ok (some sl)) ∧
        sl.spatial_len.val = sendSize PS PD t cS k.val ∧
        sl.segment_start.val = sendDisp PS PD t cS k.val * extra_count.val ∧
        sl.segment_end.val = sendDisp PS PD t cS k.val * extra_count.val +
          sendSize PS PD t cS k.val * extra_count.val ∧
        ∀ (hpos : 0 < sendSize PS PD t cS k.val),
          ∀ (extent stride sc dc : Slice Std.Usize) (outer_len start rs local_len batch : Std.Usize)
            (src_block_s dst_block_s : Slice T),
            let Ls := permuteLayout w (PS.layout cS)
            let rs_reg := permuteRegion w (sendRegion PS PD t cS k.val)
            (PS.layout cS).localLen ≤ Usize.max →
            local_len.val = (PS.layout cS).localLen →
            ∀ (hbe : batch.val < extra_count.val),
            batch.val * local_len.val + local_len.val ≤ Usize.max →
            vals extent = List.ofFn (regionWalk Ls rs_reg).extent →
            vals stride = List.ofFn (regionWalk Ls rs_reg).stride →
            start.val = (regionWalk Ls rs_reg).start →
            rs.val = (regionWalk Ls rs_reg).runStride →
            outer_len.val = (regionWalk Ls rs_reg).outerLen →
            sc.length = n + 1 → dc.length = n + 1 →
            (∀ j : Fin n, (vals sc)[j.val + 1]! = 0) →
            (∀ j : Fin n, (vals dc)[j.val + 1]! = 0) →
            (PS.layout cS).localLen ≤ src_block_s.length →
            sendSize PS PD t cS k.val ≤ dst_block_s.length →
            (∀ i < (PS.layout cS).localLen,
              src_block_s.val[i]? = some (src cS (batch.val * (PS.layout cS).localLen + i))) →
            ∃ b c1 c2 dst',
              batch_block_bounds batch 0#usize local_len batch sl.segment_start sl.spatial_len =
                ok (.Ok b) ∧
              b.src_start.val = batch.val * (PS.layout cS).localLen ∧
              b.dst_start.val = sendSegStart PS PD t cS extra_count.val k.val batch.val ∧
              b.dst_end.val = sendSegStart PS PD t cS extra_count.val k.val batch.val +
                sendSize PS PD t cS k.val ∧
              copy_region inst extent outer_len false start rs stride sc true 0#usize 1#usize
                stride dc src_block_s dst_block_s = ok (.Ok (), c1, c2, dst') ∧
              (∀ s : Fin (sendSize PS PD t cS k.val),
                dst'.val[(wireSlot w (sendRegion PS PD t cS k.val) hpos s).val]? =
                  some (packValue PS PD t cS extra_count.val k ⟨batch.val, hbe⟩ s src)) ∧
              (∀ x, sendSize PS PD t cS k.val ≤ x → dst'.val[x]? = dst_block_s.val[x]?)
    else
      peer_transfer_slice peer true skip_coord none extra_count = ok (.Err .CountOverflow) := by
  intro skipped
  have hseg := send_seg_start_final PS PD t cS k.val peer true skip_coord none extra_count
    0#usize 0#usize hsl hsd (fun h => by cases h) (fun h => by cases h)
  dsimp only at hseg
  by_cases hsk : skipped
  · rw [ite_eq_left hsk]; simpa [skipped, hsk] using hseg
  · rw [ite_eq_right hsk]
    by_cases hbound : sendDisp PS PD t cS k.val * extra_count.val +
        sendSize PS PD t cS k.val * extra_count.val ≤ Usize.max
    · rw [ite_eq_left hbound]
      rw [ite_eq_right hsk, ite_eq_left hbound] at hseg
      obtain ⟨sl, hrun, -, hsl', hst', hend', -⟩ := hseg
      refine ⟨sl, hrun, hsl', hst', hend', fun hpos extent stride sc dc outer_len start rs
          local_len batch src_block_s dst_block_s hmax hloc hbe hsrcFit he hs hst hrs hol
          hcS hcD hzS hzD hsrcLen hdstLen hsrcVal => ?_⟩
      have hseg_fit : sl.segment_start.val + batch.val * sl.spatial_len.val + sl.spatial_len.val ≤
          Usize.max := by
        rw [hst', hsl']
        have hmul : (batch.val + 1) * sendSize PS PD t cS k.val ≤
            extra_count.val * sendSize PS PD t cS k.val :=
          Nat.mul_le_mul_right _ (Nat.succ_le_of_lt hbe)
        rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm extra_count.val] at hmul
        omega
      have hbb := batch_block_bounds_spec batch 0#usize local_len batch sl.segment_start sl.spatial_len
      dsimp only at hbb
      rw [ite_eq_left ⟨by simpa using hsrcFit, hseg_fit⟩] at hbb
      obtain ⟨b, hbrun, hbs, -, hbd, hbde⟩ := hbb
      have hp0 : Preflight (PS.layout cS) (sendRegion PS PD t cS k.val) :=
        preflight_inter_left _ _ _ (lo_lt_hi_of_size_pos _ hpos)
      have hpw : Preflight (permuteLayout w (PS.layout cS))
          (permuteRegion w (sendRegion PS PD t cS k.val)) := Preflight.permute w hp0
      have hmaxw : (permuteLayout w (PS.layout cS)).localLen ≤ Usize.max := by
        rw [permuteLayout_localLen]; exact hmax
      have hszw : (permuteRegion w (sendRegion PS PD t cS k.val)).size = sendSize PS PD t cS k.val :=
        permuteRegion_size w _
      obtain ⟨c1, c2, dst', hcopy, hlanes, hpres⟩ :=
        RegionCopy.copy_region_payloadCopy_final (inst := inst) true
          (permuteLayout w (PS.layout cS)) (permuteRegion w (sendRegion PS PD t cS k.val)) hpw hmaxw
          extent stride sc dc outer_len start rs src_block_s dst_block_s
          he hs hst hrs hol hcS hcD hzS hzD
          (by simpa [permuteLayout_localLen] using hsrcLen) (by simpa [hszw] using hdstLen)
      refine ⟨b, c1, c2, dst', hbrun, by simpa [hloc] using hbs,
        by rw [hbd, hst', hsl']; rfl, by rw [hbde, hbd, hst', hsl']; rfl, hcopy, ?_, ?_⟩
      · intro s
        let r := sendRegion PS PD t cS k.val
        let g := r.payloadCoord s.val
        have hg : g ∈ r.toSet := Region.payloadCoord_mem r hp0.ext_pos s.val s.isLt
        obtain ⟨hp, hi, hpc⟩ := permuted_pack_lane w hp0 hg
        have hget := hlanes _ hp _ hi
        rw [hpc] at hget
        have hws : (wireSlot w r hpos s).val = (permuteRegion w r).payload (g ∘ w) := rfl
        rw [hws, hget, hsrcVal _ (Layout.off_lt_localLen _ _ (hp0.inBox hg))]
        rfl
      · intro x hx
        refine hpres x fun p hp i hi hxeq => ?_
        have hlt : (payloadCopy (regionWalk (permuteLayout w (PS.layout cS))
            (permuteRegion w (sendRegion PS PD t cS k.val))) true p i).2 <
            sendSize PS PD t cS k.val := permuted_pack_dst_lt w hp0 hp hi
        omega
    · rw [ite_eq_right hbound]
      simpa [skipped, hsk, hbound] using hseg

/-- Per-peer walk parameters for packing peer `k` of `PS → PD` along `t`. -/
structure PackPeerInputs (n : ℕ) where
  extent : Slice Std.Usize
  stride : Slice Std.Usize
  sc : Slice Std.Usize
  dc : Slice Std.Usize
  outer_len : Std.Usize
  start : Std.Usize
  rs : Std.Usize

/-- Validity of `PackPeerInputs` for a nonempty send region of peer `k`. -/
def PackPeerInputs.Valid {n M : ℕ} (PS PD : Pencil (n + 1) M) (t : Fin M)
    (w : Equiv.Perm (Fin (n + 1))) (cS : Fin M → ℕ) (k : Fin (PS.parts t))
    (inp : PackPeerInputs n) : Prop :=
  let Ls := permuteLayout w (PS.layout cS)
  let r := permuteRegion w (sendRegion PS PD t cS k.val)
  vals inp.extent = List.ofFn (regionWalk Ls r).extent ∧
  vals inp.stride = List.ofFn (regionWalk Ls r).stride ∧
  inp.start.val = (regionWalk Ls r).start ∧
  inp.rs.val = (regionWalk Ls r).runStride ∧
  inp.outer_len.val = (regionWalk Ls r).outerLen ∧
  inp.sc.length = n + 1 ∧ inp.dc.length = n + 1 ∧
  (∀ j : Fin n, (vals inp.sc)[j.val + 1]! = 0) ∧
  (∀ j : Fin n, (vals inp.dc)[j.val + 1]! = 0)

/-- Shared peer-loop pack refinement parameterized by `skip_coord`: used for both
`TransposeExchange.sendBuffer` (`skip_coord = none`) and `TransposeExecution.Setting.pack`
(`skip_coord = if T.inPlace then none else some selfCoord`). -/
theorem pack_loop_refines (PS PD : Pencil (n + 1) M) (t : Fin M)
    (w : Equiv.Perm (Fin (n + 1))) (cS : Fin M → ℕ)
    (peers : Fin (PS.parts t) → PeerSegment) (skip_coord : Option Std.Usize)
    (extra_count local_len : Std.Usize) (src : (Fin M → ℕ) → ℕ → T)
    (hpeers : ∀ k : Fin (PS.parts t),
      (peers k).send_len.val = sendSize PS PD t cS k.val ∧
      (peers k).send_displacement.val = sendDisp PS PD t cS k.val)
    (hloc : local_len.val = (PS.layout cS).localLen)
    (hsendFit : sendLen PS PD t cS extra_count.val ≤ Usize.max)
    (hsrcFit : (PS.layout cS).localLen * extra_count.val ≤ Usize.max)
    (inputs : Fin (PS.parts t) → PackPeerInputs n)
    (hinp : ∀ k : Fin (PS.parts t), 0 < sendSize PS PD t cS k.val →
      (inputs k).Valid PS PD t w cS k) :
    (∀ k : Fin (PS.parts t),
      if extra_count.val = 0 ∨ sendSize PS PD t cS k.val = 0 ∨ skip_coord = some (peers k).coordinate then
        peer_transfer_slice (peers k) true skip_coord none extra_count = ok (.Ok none)
      else
        ∃ sl, peer_transfer_slice (peers k) true skip_coord none extra_count = ok (.Ok (some sl)) ∧
          sl.spatial_len.val = sendSize PS PD t cS k.val ∧
          sl.segment_start.val = sendDisp PS PD t cS k.val * extra_count.val ∧
          sl.segment_end.val = sendDisp PS PD t cS k.val * extra_count.val +
            sendSize PS PD t cS k.val * extra_count.val) ∧
    (∀ (src_buf : List T) (buf : Fin (PS.parts t + 1) → List T),
      (PS.layout cS).localLen * extra_count.val ≤ src_buf.length →
      (∀ i < (PS.layout cS).localLen * extra_count.val, src_buf[i]? = some (src cS i)) →
      (∀ k : Fin (PS.parts t), sendLen PS PD t cS extra_count.val ≤ (buf k.castSucc).length) →
      (∀ k : Fin (PS.parts t),
        (peer_transfer_slice (peers k) true skip_coord none extra_count = ok (.Ok none) →
          buf k.succ = buf k.castSucc) ∧
        (∀ sl, peer_transfer_slice (peers k) true skip_coord none extra_count = ok (.Ok (some sl)) →
          (∀ x, x < sl.segment_start.val ∨ sl.segment_end.val ≤ x →
            (buf k.succ)[x]? = (buf k.castSucc)[x]?) ∧
          ∀ (batch : Std.Usize), batch.val < extra_count.val →
            ∀ b, batch_block_bounds batch 0#usize local_len batch sl.segment_start sl.spatial_len =
              ok (.Ok b) →
            ∀ (src_s dst_s : Slice T),
              src_s.length = (PS.layout cS).localLen →
              dst_s.length = sl.spatial_len.val →
              (∀ i < src_s.length, src_s.val[i]? = src_buf[b.src_start.val + i]?) →
              (∀ i < dst_s.length, dst_s.val[i]? = (buf k.castSucc)[b.dst_start.val + i]?) →
              ∀ c1 c2 dst',
                copy_region inst (inputs k).extent (inputs k).outer_len false (inputs k).start
                  (inputs k).rs (inputs k).stride (inputs k).sc true 0#usize 1#usize
                  (inputs k).stride (inputs k).dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                ∀ i < sl.spatial_len.val, (buf k.succ)[b.dst_start.val + i]? = dst'.val[i]?)) →
      (∀ i : Fin (sendLen PS PD t cS extra_count.val),
        let k := ((PeerSlot.peerEquiv (PS.parts t) extra_count.val (sendSize PS PD t cS)).symm i).1
        if skip_coord = some (peers k).coordinate then
          (buf (Fin.last (PS.parts t)))[(wireSendEquiv PS PD t w cS extra_count.val i).val]? =
            (buf 0)[(wireSendEquiv PS PD t w cS extra_count.val i).val]?
        else
          (buf (Fin.last (PS.parts t)))[(wireSendEquiv PS PD t w cS extra_count.val i).val]? =
            some (sendBuffer PS PD t cS extra_count.val src i)) ∧
      (∀ x, sendLen PS PD t cS extra_count.val ≤ x →
        (buf (Fin.last (PS.parts t)))[x]? = (buf 0)[x]?)) := by
  have hfitPeer : ∀ k : Fin (PS.parts t),
      sendDisp PS PD t cS k.val * extra_count.val +
        sendSize PS PD t cS k.val * extra_count.val ≤ Usize.max := fun k =>
    le_trans (send_peer_seg_le_sendLen PS PD t cS extra_count.val k) hsendFit
  have hslice : ∀ k : Fin (PS.parts t),
      if extra_count.val = 0 ∨ sendSize PS PD t cS k.val = 0 ∨
          skip_coord = some (peers k).coordinate then
        peer_transfer_slice (peers k) true skip_coord none extra_count = ok (.Ok none)
      else
        ∃ sl, peer_transfer_slice (peers k) true skip_coord none extra_count = ok (.Ok (some sl)) ∧
          sl.spatial_len.val = sendSize PS PD t cS k.val ∧
          sl.segment_start.val = sendDisp PS PD t cS k.val * extra_count.val ∧
          sl.segment_end.val = sendDisp PS PD t cS k.val * extra_count.val +
            sendSize PS PD t cS k.val * extra_count.val := fun k => by
    have hp := pack_value_final (inst := inst) PS PD t w cS k (peers k) skip_coord extra_count src
      (hpeers k).1 (hpeers k).2
    dsimp only at hp
    by_cases hsk : extra_count.val = 0 ∨ sendSize PS PD t cS k.val = 0 ∨
        skip_coord = some (peers k).coordinate
    · rw [ite_eq_left hsk] at hp ⊢; exact hp
    · rw [ite_eq_right hsk, ite_eq_left (hfitPeer k)] at hp
      rw [ite_eq_right hsk]
      obtain ⟨sl, h1, h2, h3, h4, -⟩ := hp
      exact ⟨sl, h1, h2, h3, h4⟩
  refine ⟨hslice, fun src_buf buf hsrcBufLen hsrcBufVal hbufLen hsteps => ?_⟩
  by_cases h0 : extra_count.val = 0
  · have hlen0 : sendLen PS PD t cS extra_count.val = 0 := by simp [sendLen, PeerSlot.len, h0]
    have hconst : ∀ k : Fin (PS.parts t), buf k.succ = buf k.castSucc := fun k => by
      have hs := hslice k
      rw [ite_eq_left (Or.inl h0)] at hs
      exact (hsteps k).1 hs
    have hfinal_eq : buf (Fin.last (PS.parts t)) = buf 0 := by
      have hfold := disjoint_pass_fold (fun _ _ => False) (fun _ => src cS 0)
        (fun _ _ _ _ hf => False.elim hf) buf
        (fun k => ⟨fun _ hf => False.elim hf, fun _ _ => by rw [hconst k]⟩)
      exact List.ext_getElem? (fun x => hfold.2 x (fun _ hf => hf))
    exact ⟨fun i => absurd i.isLt (by omega), fun x _ => by rw [hfinal_eq]⟩
  · have hex_pos : 0 < extra_count.val := Nat.pos_of_ne_zero h0
    have hmaxLoc : (PS.layout cS).localLen ≤ Usize.max :=
      le_trans (Nat.le_mul_of_pos_right _ hex_pos) hsrcFit
    let owned (k : Fin (PS.parts t)) (x : ℕ) : Prop :=
      skip_coord ≠ some (peers k).coordinate ∧
      sendDisp PS PD t cS k.val * extra_count.val ≤ x ∧
      x < sendDisp PS PD t cS k.val * extra_count.val +
        sendSize PS PD t cS k.val * extra_count.val
    let target (x : ℕ) : T :=
      if hx : x < sendLen PS PD t cS extra_count.val then
        sendBuffer PS PD t cS extra_count.val src
          ((wireSendEquiv PS PD t w cS extra_count.val).symm ⟨x, hx⟩)
      else src cS 0
    have hdisj : ∀ k₁ k₂ : Fin (PS.parts t), k₁ ≠ k₂ → ∀ x, owned k₁ x → ¬ owned k₂ x :=
      fun k₁ k₂ hne x h1 h2 => send_seg_peer_disjoint PS PD t cS extra_count.val hne h1.2 h2.2
    have hfold := disjoint_pass_fold owned target hdisj buf (fun k => by
      by_cases hsk : skip_coord = some (peers k).coordinate ∨ sendSize PS PD t cS k.val = 0
      · have hsk' : extra_count.val = 0 ∨ sendSize PS PD t cS k.val = 0 ∨
            skip_coord = some (peers k).coordinate := by
          rcases hsk with h | h
          · exact Or.inr (Or.inr h)
          · exact Or.inr (Or.inl h)
        have hnone := hslice k; rw [ite_eq_left hsk'] at hnone
        have heq := (hsteps k).1 hnone
        refine ⟨fun x hx => ?_, fun x _ => by rw [heq]⟩
        rcases hsk with h | h
        · exact absurd h hx.1
        · dsimp only [owned] at hx; rw [h, Nat.zero_mul] at hx; omega
      · push Not at hsk
        obtain ⟨hnsk, hsz_ne⟩ := hsk
        have hpos : 0 < sendSize PS PD t cS k.val := Nat.pos_of_ne_zero hsz_ne
        have hns : ¬ (extra_count.val = 0 ∨ sendSize PS PD t cS k.val = 0 ∨
            skip_coord = some (peers k).coordinate) := by
          intro h; rcases h with h | h | h
          · exact h0 h
          · exact hsz_ne h
          · exact hnsk h
        have hp := pack_value_final (inst := inst) PS PD t w cS k (peers k) skip_coord extra_count
          src (hpeers k).1 (hpeers k).2
        dsimp only at hp
        rw [ite_eq_right hns, ite_eq_left (hfitPeer k)] at hp
        obtain ⟨sl, hslRun, hslLen, hslStart, hslEnd, hbody⟩ := hp
        obtain ⟨hpres_out, hbatch_step⟩ := (hsteps k).2 sl hslRun
        refine ⟨fun x hx => ?_, fun x hnx => ?_⟩
        · obtain ⟨e, s, rfl⟩ := send_seg_slot_decomp PS PD t w cS extra_count.val k hx.2.1 hx.2.2
          have hbatch_fit : e.val ≤ Usize.max := by
            have h1 : extra_count.val ≤ Usize.max := by
              rw [usize_max_eq]
              have hb := extra_count.hBounds
              change extra_count.val < 2 ^ System.Platform.numBits at hb
              omega
            exact le_trans (Nat.le_of_lt e.isLt) h1
          let batchU : Std.Usize := mkUsize e.val hbatch_fit
          have hbe : batchU.val < extra_count.val := by rw [mkUsize_val]; exact e.isLt
          have hsrcBatchFit : batchU.val * local_len.val + local_len.val ≤ Usize.max := by
            rw [mkUsize_val, hloc]
            have hmul : (e.val + 1) * (PS.layout cS).localLen ≤
                extra_count.val * (PS.layout cS).localLen :=
              Nat.mul_le_mul_right _ (Nat.succ_le_of_lt e.isLt)
            rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm extra_count.val] at hmul
            omega
          have hsrcSliceFit : batchU.val * (PS.layout cS).localLen + (PS.layout cS).localLen ≤
              src_buf.length := by
            have hmul : (batchU.val + 1) * (PS.layout cS).localLen ≤
                extra_count.val * (PS.layout cS).localLen :=
              Nat.mul_le_mul_right _ (Nat.succ_le_of_lt hbe)
            rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm extra_count.val] at hmul
            omega
          let src_s := listSubSlice src_buf (batchU.val * (PS.layout cS).localLen)
            (PS.layout cS).localLen hsrcSliceFit hmaxLoc
          have hdstSliceFit : sendSegStart PS PD t cS extra_count.val k.val batchU.val +
              sendSize PS PD t cS k.val ≤ (buf k.castSucc).length := by
            have hseg : sendSegStart PS PD t cS extra_count.val k.val batchU.val +
                sendSize PS PD t cS k.val ≤ sendLen PS PD t cS extra_count.val :=
              sendSeg_lt_sendLen PS PD t cS extra_count.val k.isLt batchU.val hbe
            have := hbufLen k; omega
          have hmaxSz : sendSize PS PD t cS k.val ≤ Usize.max := by
            have h1 := send_peer_seg_le_sendLen PS PD t cS extra_count.val k
            have h2 := Nat.le_mul_of_pos_right (sendSize PS PD t cS k.val) hex_pos
            omega
          let dst_s := listSubSlice (buf k.castSucc)
            (sendSegStart PS PD t cS extra_count.val k.val batchU.val)
            (sendSize PS PD t cS k.val) hdstSliceFit hmaxSz
          obtain ⟨he, hs, hst, hrs, hol, hcS, hcD, hzS, hzD⟩ := hinp k hpos
          obtain ⟨b, c1, c2, dst', hbb, hbss, hbds, -, hcopy, hpack, -⟩ :=
            hbody hpos (inputs k).extent (inputs k).stride (inputs k).sc (inputs k).dc
              (inputs k).outer_len (inputs k).start (inputs k).rs local_len batchU src_s dst_s
              hmaxLoc hloc hbe hsrcBatchFit he hs hst hrs hol hcS hcD hzS hzD
              (by rw [listSubSlice_len]) (by rw [listSubSlice_len])
              (fun i hi => by
                have hlt_src : batchU.val * (PS.layout cS).localLen + i <
                    (PS.layout cS).localLen * extra_count.val := by
                  have hmul : (batchU.val + 1) * (PS.layout cS).localLen ≤
                      extra_count.val * (PS.layout cS).localLen :=
                    Nat.mul_le_mul_right _ (Nat.succ_le_of_lt hbe)
                  rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm extra_count.val] at hmul
                  omega
                rw [listSubSlice_get _ _ _ _ _ hi, hsrcBufVal _ hlt_src])
          have hagree := hbatch_step batchU hbe b hbb src_s dst_s
            (listSubSlice_len _ _ _ _ _) (by rw [listSubSlice_len, hslLen])
            (fun i hi => by
              rw [listSubSlice_len] at hi
              rw [listSubSlice_get _ _ _ _ _ hi, hbss])
            (fun i hi => by
              rw [listSubSlice_len] at hi
              rw [listSubSlice_get _ _ _ _ _ hi, hbds])
            c1 c2 dst' hcopy
          let ws := wireSlot w (sendRegion PS PD t cS k.val) hpos s
          have hidx_eq : (wireSendEquiv PS PD t w cS extra_count.val
              (PeerSlot.peerEquiv (PS.parts t) extra_count.val (sendSize PS PD t cS) ⟨k, e, s⟩)).val =
              b.dst_start.val + ws.val := by
            rw [wireSendEquiv_peerEquiv, hbds]; rfl
          have hlt_sl : ws.val < sl.spatial_len.val := by rw [hslLen]; exact ws.isLt
          rw [hidx_eq, hagree ws.val hlt_sl, hpack s]
          have hlt_len : (wireSendEquiv PS PD t w cS extra_count.val
              (PeerSlot.peerEquiv (PS.parts t) extra_count.val (sendSize PS PD t cS) ⟨k, e, s⟩)).val <
              sendLen PS PD t cS extra_count.val := Fin.isLt _
          simp only [target, ← hidx_eq, hlt_len, ↓reduceDIte]
          congr 1
          have hsymm : (wireSendEquiv PS PD t w cS extra_count.val).symm
              ⟨(wireSendEquiv PS PD t w cS extra_count.val
                (PeerSlot.peerEquiv (PS.parts t) extra_count.val (sendSize PS PD t cS) ⟨k, e, s⟩)).val,
                hlt_len⟩ =
              PeerSlot.peerEquiv (PS.parts t) extra_count.val (sendSize PS PD t cS) ⟨k, e, s⟩ := by
            exact Equiv.symm_apply_apply (wireSendEquiv PS PD t w cS extra_count.val) _
          rw [hsymm, sendBuffer_peerEquiv]; rfl
        · refine hpres_out x ?_
          rw [hslStart, hslEnd]
          by_contra hnot
          push Not at hnot
          exact hnx ⟨hnsk, hnot.1, hnot.2⟩)
    refine ⟨fun i => ?_, fun x hx => hfold.2 x (fun k hown => ?_)⟩
    · set slot := (PeerSlot.peerEquiv (PS.parts t) extra_count.val (sendSize PS PD t cS)).symm i
      have hi_eq : i = PeerSlot.peerEquiv (PS.parts t) extra_count.val (sendSize PS PD t cS) slot :=
        (Equiv.apply_symm_apply _ i).symm
      have hseg_lo : sendDisp PS PD t cS slot.1.val * extra_count.val ≤
          (wireSendEquiv PS PD t w cS extra_count.val i).val := by
        have hws := wireSendEquiv_peerEquiv PS PD t w cS extra_count.val slot.1 slot.2.1 slot.2.2
        rw [← hi_eq] at hws
        rw [hws]; unfold sendSegStart; omega
      have hseg_hi : (wireSendEquiv PS PD t w cS extra_count.val i).val <
          sendDisp PS PD t cS slot.1.val * extra_count.val +
            sendSize PS PD t cS slot.1.val * extra_count.val := by
        have hws := wireSendEquiv_peerEquiv PS PD t w cS extra_count.val slot.1 slot.2.1 slot.2.2
        rw [← hi_eq] at hws
        rw [hws]
        unfold sendSegStart
        have hws_lt : (wireSlot w (sendRegion PS PD t cS slot.1.val)
            (Nat.lt_of_le_of_lt (Nat.zero_le _) slot.2.2.isLt) slot.2.2).val <
            sendSize PS PD t cS slot.1.val := (wireSlot _ _ _ _).isLt
        have hmul : (slot.2.1.val + 1) * sendSize PS PD t cS slot.1.val ≤
            extra_count.val * sendSize PS PD t cS slot.1.val :=
          Nat.mul_le_mul_right _ (Nat.succ_le_of_lt slot.2.1.isLt)
        rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm extra_count.val] at hmul
        omega
      by_cases hsk : skip_coord = some (peers slot.1).coordinate
      · rw [ite_eq_left hsk]
        refine hfold.2 _ fun k' hown => ?_
        by_cases hk : k' = slot.1
        · subst hk; exact hown.1 hsk
        · exact send_seg_peer_disjoint PS PD t cS extra_count.val hk hown.2 ⟨hseg_lo, hseg_hi⟩
      · rw [ite_eq_right hsk]
        have hres := hfold.1 slot.1 _ ⟨hsk, hseg_lo, hseg_hi⟩
        rw [hres]
        simp only [target, Fin.isLt, ↓reduceDIte]
        congr 1
        exact congrArg (sendBuffer PS PD t cS extra_count.val src)
          (Equiv.symm_apply_apply (wireSendEquiv PS PD t w cS extra_count.val) i)
    · have hle := send_peer_seg_le_sendLen PS PD t cS extra_count.val k
      omega

/-- **`TransposeExchange.sendBuffer` (`TransposePlanCore::pack_source`).**
Packing all peers with `skip_self = false` (`skip_coord = none`) via `peer_transfer_slice`,
`batch_block_bounds`, and `copy_region(true)` produces the flat `sendBuffer` under `wireSendEquiv`
(verbatim `sendBuffer` when `w = Equiv.refl _`) at every index `< sendLen`, and preserves every
tail slot `≥ sendLen`. -/
theorem send_buffer_final (PS PD : Pencil (n + 1) M) (t : Fin M)
    (w : Equiv.Perm (Fin (n + 1))) (cS : Fin M → ℕ)
    (peers : Fin (PS.parts t) → PeerSegment) (extra_count local_len : Std.Usize)
    (src : (Fin M → ℕ) → ℕ → T)
    (hpeers : ∀ k : Fin (PS.parts t),
      (peers k).send_len.val = sendSize PS PD t cS k.val ∧
      (peers k).send_displacement.val = sendDisp PS PD t cS k.val)
    (hloc : local_len.val = (PS.layout cS).localLen)
    (hsendFit : sendLen PS PD t cS extra_count.val ≤ Usize.max)
    (hsrcFit : (PS.layout cS).localLen * extra_count.val ≤ Usize.max)
    (inputs : Fin (PS.parts t) → PackPeerInputs n)
    (hinp : ∀ k : Fin (PS.parts t), 0 < sendSize PS PD t cS k.val →
      (inputs k).Valid PS PD t w cS k) :
    (∀ k : Fin (PS.parts t),
      if extra_count.val = 0 ∨ sendSize PS PD t cS k.val = 0 then
        peer_transfer_slice (peers k) true none none extra_count = ok (.Ok none)
      else
        ∃ sl, peer_transfer_slice (peers k) true none none extra_count = ok (.Ok (some sl)) ∧
          sl.spatial_len.val = sendSize PS PD t cS k.val ∧
          sl.segment_start.val = sendDisp PS PD t cS k.val * extra_count.val ∧
          sl.segment_end.val = sendDisp PS PD t cS k.val * extra_count.val +
            sendSize PS PD t cS k.val * extra_count.val) ∧
    (∀ (src_buf : List T) (buf : Fin (PS.parts t + 1) → List T),
      (PS.layout cS).localLen * extra_count.val ≤ src_buf.length →
      (∀ i < (PS.layout cS).localLen * extra_count.val, src_buf[i]? = some (src cS i)) →
      (∀ k : Fin (PS.parts t), sendLen PS PD t cS extra_count.val ≤ (buf k.castSucc).length) →
      (∀ k : Fin (PS.parts t),
        (peer_transfer_slice (peers k) true none none extra_count = ok (.Ok none) →
          buf k.succ = buf k.castSucc) ∧
        (∀ sl, peer_transfer_slice (peers k) true none none extra_count = ok (.Ok (some sl)) →
          (∀ x, x < sl.segment_start.val ∨ sl.segment_end.val ≤ x →
            (buf k.succ)[x]? = (buf k.castSucc)[x]?) ∧
          ∀ (batch : Std.Usize), batch.val < extra_count.val →
            ∀ b, batch_block_bounds batch 0#usize local_len batch sl.segment_start sl.spatial_len =
              ok (.Ok b) →
            ∀ (src_s dst_s : Slice T),
              src_s.length = (PS.layout cS).localLen →
              dst_s.length = sl.spatial_len.val →
              (∀ i < src_s.length, src_s.val[i]? = src_buf[b.src_start.val + i]?) →
              (∀ i < dst_s.length, dst_s.val[i]? = (buf k.castSucc)[b.dst_start.val + i]?) →
              ∀ c1 c2 dst',
                copy_region inst (inputs k).extent (inputs k).outer_len false (inputs k).start
                  (inputs k).rs (inputs k).stride (inputs k).sc true 0#usize 1#usize
                  (inputs k).stride (inputs k).dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                ∀ i < sl.spatial_len.val, (buf k.succ)[b.dst_start.val + i]? = dst'.val[i]?)) →
      (∀ i : Fin (sendLen PS PD t cS extra_count.val),
        (buf (Fin.last (PS.parts t)))[(wireSendEquiv PS PD t w cS extra_count.val i).val]? =
          some (sendBuffer PS PD t cS extra_count.val src i)) ∧
      (∀ x, sendLen PS PD t cS extra_count.val ≤ x →
        (buf (Fin.last (PS.parts t)))[x]? = (buf 0)[x]?)) := by
  obtain ⟨h1, h2⟩ := pack_loop_refines (inst := inst) PS PD t w cS peers none extra_count
    local_len src hpeers hloc hsendFit hsrcFit inputs hinp
  refine ⟨fun k => by simpa using h1 k, fun src_buf buf hl hv hb hs => ?_⟩
  obtain ⟨ha, ht⟩ := h2 src_buf buf hl hv hb hs
  exact ⟨fun i => by simpa using ha i, ht⟩

/-- **`TransposeExchange.unpackIndex` (`transfer_region_regions` + `Region::blocks` / `Exec::copy`).**
Staged on `peer_transfer_slice` for a receive-buffer peer (`packed_self_coord ≠ some peer.coordinate`),
covering BOTH `Serial`/multi-batch `Region::blocks` AND single-batch parallel `Exec::copy`
slab-split:
1. Skipped (`extra = 0`, `recvSize = 0`, or `skip_coord = some peer.coordinate`) → `Ok none`.
2. Overflow → `Err CountOverflow`.
3. Active (`Ok (some sl)` with `sl.use_send_source = false`):
   - In `Region::blocks`, `batch_block_bounds` + `copy_region(false, false)` reads the receive buffer
     at `b.src_start + payload = (wireRecvEquiv ... (unpackIndex ... j e g hg)).val` and writes
     `dstSlot PD c e g`.
   - In single-batch `Exec::copy` (`extra_count = 1`), `batch_block_bounds(0, ...)` +
     `select_slab_split` + `packed_walk_strides` + `slab_walk` + `copy_region(false, false)` over
     any covering slab partition reads the exact same flat index
     `(wireRecvEquiv ... (unpackIndex ... j 0 g hg)).val` and writes `dstSlot PD c 0 g`. -/
theorem unpack_index_final (PS PD : Pencil (n + 1) M) (t : Fin M)
    (w : Equiv.Perm (Fin (n + 1))) (c : Fin M → ℕ) (j : Fin (PS.parts t))
    (peer : PeerSegment) (skip_coord packed_self_coord : Option Std.Usize)
    (extra_count local_len : Std.Usize)
    (hrl : peer.receive_len.val = recvSize PS PD t c j.val)
    (hrd : peer.receive_displacement.val = recvDisp PS PD t c j.val)
    (hnp : packed_self_coord ≠ some peer.coordinate)
    (hloc : local_len.val = (PD.layout c).localLen) :
    let skipped := extra_count.val = 0 ∨ recvSize PS PD t c j.val = 0 ∨
      skip_coord = some peer.coordinate
    if skipped then
      peer_transfer_slice peer false skip_coord packed_self_coord extra_count = ok (.Ok none)
    else if recvDisp PS PD t c j.val * extra_count.val +
        recvSize PS PD t c j.val * extra_count.val ≤ Usize.max then
      ∃ sl, peer_transfer_slice peer false skip_coord packed_self_coord extra_count =
          ok (.Ok (some sl)) ∧
        sl.use_send_source = false ∧
        sl.spatial_len.val = recvSize PS PD t c j.val ∧
        sl.segment_start.val = recvDisp PS PD t c j.val * extra_count.val ∧
        sl.segment_end.val = recvDisp PS PD t c j.val * extra_count.val +
          recvSize PS PD t c j.val * extra_count.val ∧
        (0 < recvSize PS PD t c j.val →
          ∀ (extent stride pstride_buf sc dc : Slice Std.Usize)
            (outer_len run_len start rs max_off : Std.Usize),
            let Ld := permuteLayout w (PD.layout c)
            let rd := permuteRegion w (recvRegion PS PD t c j.val)
            (PD.layout c).localLen ≤ Usize.max →
            vals extent = List.ofFn (regionWalk Ld rd).extent →
            vals stride = List.ofFn (regionWalk Ld rd).stride →
            pstride_buf.length = n + 1 →
            start.val = (regionWalk Ld rd).start →
            rs.val = (regionWalk Ld rd).runStride →
            outer_len.val = (regionWalk Ld rd).outerLen →
            run_len.val = (regionWalk Ld rd).runLen →
            max_off.val = walkMaxOffset (regionWalk Ld rd) →
            sc.length = n + 1 → dc.length = n + 1 →
            (∀ k : Fin n, (vals sc)[k.val + 1]! = 0) →
            (∀ k : Fin n, (vals dc)[k.val + 1]! = 0) →
            -- (A) `Region::blocks` (`Serial::copy` and `Exec::copy` multi-batch / unsplit)
            (∀ (first : ℕ) (src_batch dst_batch : Std.Usize) (recv_buf : List T)
              (src_block_s dst_block_s : Slice T),
              src_batch.val = first + dst_batch.val →
              ∀ (hbe : src_batch.val < extra_count.val),
              dst_batch.val * local_len.val + local_len.val ≤ Usize.max →
              recvSize PS PD t c j.val ≤ src_block_s.length →
              (PD.layout c).localLen ≤ dst_block_s.length →
              (∀ s < recvSize PS PD t c j.val,
                src_block_s.val[s]? = recv_buf[sl.segment_start.val + src_batch.val * sl.spatial_len.val + s]?) →
              ∃ b c1 c2 dst',
                batch_block_bounds src_batch sl.segment_start sl.spatial_len dst_batch 0#usize local_len =
                  ok (.Ok b) ∧
                copy_region inst extent outer_len true start rs stride sc false start rs
                  stride dc src_block_s dst_block_s = ok (.Ok (), c1, c2, dst') ∧
                (∀ g (hg : g ∈ (recvRegion PS PD t c j.val).toSet),
                  let idx := wireRecvEquiv PS PD t w c extra_count.val
                    (unpackIndex PS PD t c extra_count.val j ⟨src_batch.val, hbe⟩ g hg)
                  first * (PD.layout c).localLen + b.dst_start.val + (PD.layout c).off g =
                    dstSlot PD c src_batch.val g ∧
                  b.src_start.val + (permuteRegion w (recvRegion PS PD t c j.val)).payload (g ∘ w) =
                    idx.val ∧
                  dst'.val[(PD.layout c).off g]? = recv_buf[idx.val]?) ∧
                (∀ x, (∀ g ∈ (recvRegion PS PD t c j.val).toSet,
                    first * (PD.layout c).localLen + b.dst_start.val + x ≠
                      dstSlot PD c src_batch.val g) →
                  dst'.val[x]? = dst_block_s.val[x]?)) ∧
            -- (B) `Exec::copy` single-batch parallel slab-split (`extra_count = 1`)
            (∀ (hex1 : extra_count.val = 1),
              ∀ (recv_buf : List T) (src_block_s dst_block_s : Slice T),
                recvSize PS PD t c j.val ≤ src_block_s.length →
                (PD.layout c).localLen ≤ dst_block_s.length →
                (∀ s < recvSize PS PD t c j.val,
                  src_block_s.val[s]? = recv_buf[sl.segment_start.val + s]?) →
                ∃ b, batch_block_bounds 0#usize sl.segment_start sl.spatial_len 0#usize 0#usize local_len =
                    ok (.Ok b) ∧
                  ∃ splitOpt, select_slab_split extent stride start = ok (.Ok splitOpt) ∧
                    ∀ split, splitOpt = some split →
                      split.dst_start.val + split.dst_len.val ≤ (PD.layout c).localLen ∧
                      ∃ pmax pstride, packed_walk_strides extent pstride_buf = ok (.Ok pmax, pstride) ∧
                        ∃ (ax : Fin (n + 1)), split.axis.val = ax.val ∧
                          (∀ (first count base : Std.Usize) (part : Slice T),
                            0 < count.val →
                            first.val + count.val ≤ (permuteRegion w (recvRegion PS PD t c j.val)).ext ax →
                            base.val = split.dst_start.val + first.val * split.slab.val →
                            part.length = count.val * split.slab.val →
                            ∃ ssum sext dsum dext c1 c2 part',
                              slab_walk extent pstride 0#usize outer_len run_len 1#usize pmax split.axis
                                first count 0#usize = ok (.Ok ssum, sext) ∧
                              slab_walk extent stride start outer_len run_len rs max_off split.axis
                                first count base = ok (.Ok dsum, dext) ∧
                              copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride pstride sc
                                false dsum.start dsum.run_stride stride dc src_block_s part =
                                  ok (.Ok (), c1, c2, part') ∧
                              part'.length = part.length) ∧
                          ∀ (slabs : List (ℕ × ℕ)) (dstFinal : List T),
                            CoversSlabs ((permuteRegion w (recvRegion PS PD t c j.val)).ext ax) slabs →
                            (∀ x, x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                              dstFinal[x]? = dst_block_s.val[x]?) →
                            (∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice T),
                              first.val = s.1 → count.val = s.2 →
                              base.val = split.dst_start.val + s.1 * split.slab.val →
                              part.length = s.2 * split.slab.val →
                              (∀ y < part.length, part.val[y]? = dst_block_s.val[base.val + y]?) →
                              ∀ ssum sext dsum dext c1 c2 part',
                                slab_walk extent pstride 0#usize outer_len run_len 1#usize pmax split.axis
                                  first count 0#usize = ok (.Ok ssum, sext) →
                                slab_walk extent stride start outer_len run_len rs max_off split.axis
                                  first count base = ok (.Ok dsum, dext) →
                                copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride pstride sc
                                  false dsum.start dsum.run_stride stride dc src_block_s part =
                                    ok (.Ok (), c1, c2, part') →
                                ∀ y < part.length, dstFinal[base.val + y]? = part'.val[y]?) →
                            (∀ g (hg : g ∈ (recvRegion PS PD t c j.val).toSet),
                              let idx := wireRecvEquiv PS PD t w c extra_count.val
                                (unpackIndex PS PD t c extra_count.val j ⟨0, by omega⟩ g hg)
                              b.src_start.val + (permuteRegion w (recvRegion PS PD t c j.val)).payload (g ∘ w) =
                                idx.val ∧
                              dstFinal[dstSlot PD c 0 g]? = recv_buf[idx.val]?) ∧
                            (∀ x, (∀ g ∈ (recvRegion PS PD t c j.val).toSet, x ≠ dstSlot PD c 0 g) →
                              dstFinal[x]? = dst_block_s.val[x]?)))
    else
      peer_transfer_slice peer false skip_coord packed_self_coord extra_count =
        ok (.Err .CountOverflow) := by
  intro skipped
  have hseg := recv_seg_start_final PS PD t c j.val peer skip_coord packed_self_coord extra_count
    0#usize 0#usize local_len hrl hrd hnp
  dsimp only at hseg
  by_cases hsk : skipped
  · rw [ite_eq_left hsk]; simpa [skipped, hsk] using hseg
  · rw [ite_eq_right hsk]
    by_cases hbound : recvDisp PS PD t c j.val * extra_count.val +
        recvSize PS PD t c j.val * extra_count.val ≤ Usize.max
    · rw [ite_eq_left hbound]
      rw [ite_eq_right hsk, ite_eq_left hbound] at hseg
      obtain ⟨sl, hrun, huse, hsl', hst', hend', -⟩ := hseg
      refine ⟨sl, hrun, huse, hsl', hst', hend', fun hpos extent stride pstride_buf sc dc
          outer_len run_len start rs max_off hmax he hs hpsb hst hrs hol hrl' hmo hcS hcD hzS hzD => ?_⟩
      obtain ⟨hblocks, hslab⟩ := dst_slot_final (inst := inst) PS PD t w c j.val hpos hmax
        extent stride pstride_buf sc dc outer_len run_len start rs max_off
        he hs hpsb hst hrs hol hrl' hmo hcS hcD hzS hzD
      constructor
      · intro first src_batch dst_batch recv_buf src_block_s dst_block_s hbatch hbe hdstFit
          hsrcLen hdstLen hsrcVal
        have hseg_fit : sl.segment_start.val + src_batch.val * sl.spatial_len.val +
            sl.spatial_len.val ≤ Usize.max := by
          rw [hst', hsl']
          have hmul : (src_batch.val + 1) * recvSize PS PD t c j.val ≤
              extra_count.val * recvSize PS PD t c j.val :=
            Nat.mul_le_mul_right _ (Nat.succ_le_of_lt hbe)
          rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm extra_count.val] at hmul
          omega
        obtain ⟨b, c1, c2, dst', hbb, hcopy, hwrites, hpres⟩ :=
          hblocks first src_batch sl.segment_start sl.spatial_len dst_batch local_len
            src_block_s dst_block_s hbatch hseg_fit hdstFit hloc hsrcLen hdstLen
        have hbs : b.src_start.val = recvSegStart PS PD t c extra_count.val j.val src_batch.val := by
          have hspec := batch_block_bounds_spec src_batch sl.segment_start sl.spatial_len dst_batch
            0#usize local_len
          dsimp only at hspec
          rw [ite_eq_left ⟨hseg_fit, by simpa using hdstFit⟩] at hspec
          obtain ⟨b', hbb', hbs', -⟩ := hspec
          have hb_eq : b' = b := core.result.Result.Ok.inj (result_ok_inj (hbb'.symm.trans hbb))
          subst hb_eq
          rw [hbs', hst', hsl']; rfl
        refine ⟨b, c1, c2, dst', hbb, hcopy, fun g hg => ?_, hpres⟩
        obtain ⟨hslot, hval⟩ := hwrites g hg
        have hidx := wireRecvEquiv_unpackIndex PS PD t w c extra_count.val j ⟨src_batch.val, hbe⟩ hg
        have hpay_lt : (permuteRegion w (recvRegion PS PD t c j.val)).payload (g ∘ w) <
            recvSize PS PD t c j.val := by
          unfold recvSize
          rw [← permuteRegion_size w]
          exact Region.payload_lt _ _ (mem_permuteRegion_toSet w hg)
        refine ⟨hslot, by rw [hbs, hidx], ?_⟩
        rw [hval, hsrcVal _ hpay_lt, hst', hsl', hidx]; rfl
      · intro hex1 recv_buf src_block_s dst_block_s hsrcLen hdstLen hsrcVal
        have hseg_fit : sl.segment_start.val + sl.spatial_len.val ≤ Usize.max := by
          rw [hst', hsl', hex1, Nat.mul_one]
          rw [hex1, Nat.mul_one, Nat.mul_one] at hbound
          exact hbound
        obtain ⟨b, hbb, splitOpt, hsel, hrest⟩ :=
          hslab sl.segment_start sl.spatial_len local_len src_block_s dst_block_s
            hseg_fit hloc hsrcLen hdstLen
        have hbs : b.src_start.val = recvSegStart PS PD t c extra_count.val j.val 0 := by
          have hspec := batch_block_bounds_spec 0#usize sl.segment_start sl.spatial_len 0#usize
            0#usize local_len
          dsimp only at hspec
          rw [ite_eq_left ⟨by simpa using hseg_fit, by simpa [hloc] using hmax⟩] at hspec
          obtain ⟨b', hbb', hbs', -⟩ := hspec
          have hb_eq : b' = b := core.result.Result.Ok.inj (result_ok_inj (hbb'.symm.trans hbb))
          subst hb_eq
          simpa [hst', recvSegStart] using hbs'
        refine ⟨b, hbb, splitOpt, hsel, fun split hsome => ?_⟩
        obtain ⟨hbnd, pmax, pstride, hpack, ax, hax, hcalls, hreas⟩ := hrest split hsome
        refine ⟨hbnd, pmax, pstride, hpack, ax, hax, hcalls, fun slabs dstFinal hcov hout hin => ?_⟩
        obtain ⟨hw, hp⟩ := hreas slabs dstFinal hcov hout hin
        refine ⟨fun g hg => ?_, hp⟩
        have hidx := wireRecvEquiv_unpackIndex PS PD t w c extra_count.val j ⟨0, by omega⟩ hg
        have hpay_lt : (permuteRegion w (recvRegion PS PD t c j.val)).payload (g ∘ w) <
            recvSize PS PD t c j.val := by
          unfold recvSize
          rw [← permuteRegion_size w]
          exact Region.payload_lt _ _ (mem_permuteRegion_toSet w hg)
        refine ⟨by rw [hbs, hidx], ?_⟩
        rw [hw g hg, hsrcVal _ hpay_lt, hst', hidx]; simp [recvSegStart]
    · rw [ite_eq_right hbound]
      simpa [skipped, hsk, hbound] using hseg

/-- **`TransposeExchange.selfCopyValue` (`copy_self_region_regions`).**
Staged on `extra_count = 0` and `region_spatial_len`:
1. When `extra_count = 0` or `selfRegion.size = 0`, `region_spatial_len` returns `Ok 0` (when
   `selfRegion.size = 0`) and `copy_self_region_regions` returns without copying.
2. When `0 < extra_count` and `0 < selfRegion.size`, `region_spatial_len` returns
   `Ok v` (`v.val = selfRegion.size`), and BOTH `Region::blocks` (`Serial::copy` and `Exec::copy`
   multi-batch/unsplit) AND single-batch parallel `Exec::copy` slab-split (`select_slab_split` +
   `slab_walk` on source and destination + `copy_region(false, false)`) write
   `selfCopyValue PS c src e g` at `dstSlot PD c e g` for every `g ∈ selfRegion` and preserve
   every slot outside `selfRegion`. -/
theorem self_copy_value_final (PS PD : Pencil (n + 1) M) (t : Fin M) (c : Fin M → ℕ)
    (extra_count src_local_len dst_local_len : Std.Usize)
    (self_ranges : Slice AxisRange) (src : (Fin M → ℕ) → ℕ → T)
    (hstarts : starts self_ranges = List.ofFn (sendRegion PS PD t c (c t)).lo)
    (hends : ends self_ranges = List.ofFn (sendRegion PS PD t c (c t)).hi)
    (hszFit : (sendRegion PS PD t c (c t)).size ≤ Usize.max)
    (hsrcLoc : src_local_len.val = (PS.layout c).localLen)
    (hdstLoc : dst_local_len.val = (PD.layout c).localLen) :
    let selfReg := sendRegion PS PD t c (c t)
    ∃ spU, region_spatial_len self_ranges = ok (.Ok spU) ∧ spU.val = selfReg.size ∧
      (0 < extra_count.val → 0 < selfReg.size →
        ∀ (extent sstride dstride sc dc : Slice Std.Usize)
          (outer_len run_len sstart srs smax dstart drs dmax : Std.Usize),
          (PS.layout c).localLen ≤ Usize.max →
          (PD.layout c).localLen ≤ Usize.max →
          vals extent = List.ofFn (regionWalk (PS.layout c) selfReg).extent →
          vals sstride = List.ofFn (regionWalk (PS.layout c) selfReg).stride →
          vals dstride = List.ofFn (regionWalk (PD.layout c) selfReg).stride →
          sstart.val = (regionWalk (PS.layout c) selfReg).start →
          dstart.val = (regionWalk (PD.layout c) selfReg).start →
          srs.val = (regionWalk (PS.layout c) selfReg).runStride →
          drs.val = (regionWalk (PD.layout c) selfReg).runStride →
          outer_len.val = (regionWalk (PS.layout c) selfReg).outerLen →
          run_len.val = (regionWalk (PS.layout c) selfReg).runLen →
          smax.val = walkMaxOffset (regionWalk (PS.layout c) selfReg) →
          dmax.val = walkMaxOffset (regionWalk (PD.layout c) selfReg) →
          sc.length = n + 1 → dc.length = n + 1 →
          (∀ k : Fin n, (vals sc)[k.val + 1]! = 0) →
          (∀ k : Fin n, (vals dc)[k.val + 1]! = 0) →
          -- (A) `Region::blocks` (`Serial::copy` and `Exec::copy` multi-batch / unsplit)
          (∀ (first : ℕ) (src_batch dst_batch : Std.Usize) (src_block_s dst_block_s : Slice T),
            src_batch.val = first + dst_batch.val →
            src_batch.val * src_local_len.val + src_local_len.val ≤ Usize.max →
            dst_batch.val * dst_local_len.val + dst_local_len.val ≤ Usize.max →
            (PS.layout c).localLen ≤ src_block_s.length →
            (PD.layout c).localLen ≤ dst_block_s.length →
            (∀ i < (PS.layout c).localLen,
              src_block_s.val[i]? = some (src c (src_batch.val * (PS.layout c).localLen + i))) →
            ∃ b c1 c2 dst',
              batch_block_bounds src_batch 0#usize src_local_len dst_batch 0#usize dst_local_len =
                ok (.Ok b) ∧
              b.src_start.val = src_batch.val * (PS.layout c).localLen ∧
              copy_region inst extent outer_len false sstart srs sstride sc false dstart drs
                dstride dc src_block_s dst_block_s = ok (.Ok (), c1, c2, dst') ∧
              (∀ g ∈ selfReg.toSet,
                first * (PD.layout c).localLen + b.dst_start.val + (PD.layout c).off g =
                  dstSlot PD c src_batch.val g ∧
                dst'.val[(PD.layout c).off g]? = some (selfCopyValue PS c src src_batch.val g)) ∧
              (∀ x, (∀ g ∈ selfReg.toSet,
                  first * (PD.layout c).localLen + b.dst_start.val + x ≠
                    dstSlot PD c src_batch.val g) →
                dst'.val[x]? = dst_block_s.val[x]?)) ∧
          -- (B) `Exec::copy` single-batch parallel slab-split (`extra_count = 1`)
          (extra_count.val = 1 →
            ∀ (src_block_s dst_block_s : Slice T),
              (PS.layout c).localLen ≤ src_block_s.length →
              (PD.layout c).localLen ≤ dst_block_s.length →
              (∀ i < (PS.layout c).localLen, src_block_s.val[i]? = some (src c i)) →
              ∃ b, batch_block_bounds 0#usize 0#usize src_local_len 0#usize 0#usize dst_local_len =
                  ok (.Ok b) ∧
                ∃ splitOpt, select_slab_split extent dstride dstart = ok (.Ok splitOpt) ∧
                  ∀ split, splitOpt = some split →
                    split.dst_start.val + split.dst_len.val ≤ (PD.layout c).localLen ∧
                    ∃ (ax : Fin (n + 1)), split.axis.val = ax.val ∧
                      (∀ (first count base : Std.Usize) (part : Slice T),
                        0 < count.val → first.val + count.val ≤ selfReg.ext ax →
                        base.val = split.dst_start.val + first.val * split.slab.val →
                        part.length = count.val * split.slab.val →
                        ∃ ssum sext dsum dext c1 c2 part',
                          slab_walk extent sstride sstart outer_len run_len srs smax split.axis
                            first count 0#usize = ok (.Ok ssum, sext) ∧
                          slab_walk extent dstride dstart outer_len run_len drs dmax split.axis
                            first count base = ok (.Ok dsum, dext) ∧
                          copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride sstride sc
                            false dsum.start dsum.run_stride dstride dc src_block_s part =
                              ok (.Ok (), c1, c2, part') ∧
                          part'.length = part.length) ∧
                      ∀ (slabs : List (ℕ × ℕ)) (dstFinal : List T),
                        CoversSlabs (selfReg.ext ax) slabs →
                        (∀ x, x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                          dstFinal[x]? = dst_block_s.val[x]?) →
                        (∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice T),
                          first.val = s.1 → count.val = s.2 →
                          base.val = split.dst_start.val + s.1 * split.slab.val →
                          part.length = s.2 * split.slab.val →
                          (∀ y < part.length, part.val[y]? = dst_block_s.val[base.val + y]?) →
                          ∀ ssum sext dsum dext c1 c2 part',
                            slab_walk extent sstride sstart outer_len run_len srs smax split.axis
                              first count 0#usize = ok (.Ok ssum, sext) →
                            slab_walk extent dstride dstart outer_len run_len drs dmax split.axis
                              first count base = ok (.Ok dsum, dext) →
                            copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride sstride sc
                              false dsum.start dsum.run_stride dstride dc src_block_s part =
                                ok (.Ok (), c1, c2, part') →
                            ∀ y < part.length, dstFinal[base.val + y]? = part'.val[y]?) →
                        (∀ g ∈ selfReg.toSet,
                          dstFinal[dstSlot PD c 0 g]? = some (selfCopyValue PS c src 0 g)) ∧
                        (∀ x, (∀ g ∈ selfReg.toSet, x ≠ dstSlot PD c 0 g) →
                          dstFinal[x]? = dst_block_s.val[x]?))) := by
  intro selfReg
  have hle : ∀ a : Fin (n + 1), selfReg.lo a ≤ selfReg.hi a := fun a => by
    unfold selfReg sendRegion Region.inter
    dsimp only
    split_ifs <;> omega
  obtain ⟨spU, hres, hsp⟩ := region_len_ok self_ranges selfReg hstarts hends hle hszFit
  refine ⟨spU, hres, hsp, fun _ hpos extent sstride dstride sc dc outer_len run_len sstart srs smax
      dstart drs dmax hmaxS hmaxD he hsS hsD hstS hstD hrsS hrsD hol hrl hmoS hmoD hcS hcD hzS hzD => ?_⟩
  have hlt_lo : ∀ a, selfReg.lo a < selfReg.hi a := lo_lt_hi_of_size_pos selfReg hpos
  have hpS : Preflight (PS.layout c) selfReg := preflight_inter_left _ _ _ hlt_lo
  have hpD : Preflight (PD.layout c) selfReg := by
    have hself : selfReg = Region.inter (PS.box c) (PD.box c) := by
      simp [selfReg, sendRegion, Function.update_eq_self]
    rw [hself] at hlt_lo ⊢
    exact preflight_inter_right _ _ _ hlt_lo
  constructor
  · intro first src_batch dst_batch src_block_s dst_block_s hbatch hsrcFit hdstFit hsrcLen hdstLen hsrcVal
    have hbb := batch_block_bounds_spec src_batch 0#usize src_local_len dst_batch 0#usize dst_local_len
    dsimp only at hbb
    rw [ite_eq_left ⟨by simpa using hsrcFit, by simpa using hdstFit⟩] at hbb
    obtain ⟨b, hbrun, hbs, -, hbd, -⟩ := hbb
    have hbs' : b.src_start.val = src_batch.val * (PS.layout c).localLen := by
      simpa [hsrcLoc] using hbs
    have hbd' : b.dst_start.val = dst_batch.val * (PD.layout c).localLen := by
      simpa [hdstLoc] using hbd
    obtain ⟨⟨c1, c2, dst', hcopy, hlanes, hpres⟩, -⟩ :=
      SlabCopy.copy_region_betweenCopy_final (inst := inst) (PS.layout c) (PD.layout c) selfReg
        hpS hpD hmaxS hmaxD extent sstride dstride sc dc outer_len run_len sstart srs smax
        dstart drs dmax src_block_s dst_block_s he hsS hsD hstS hstD hrsS hrsD hol hrl hmoS hmoD
        hcS hcD hzS hzD hsrcLen hdstLen
    refine ⟨b, c1, c2, dst', hbrun, hbs', hcopy, fun g hg => ?_, fun x hx => ?_⟩
    · have hslot : first * (PD.layout c).localLen + b.dst_start.val + (PD.layout c).off g =
          dstSlot PD c src_batch.val g := by
        rw [hbd', hbatch, dstSlot, Nat.add_mul]
      obtain ⟨hp, hi, hbc⟩ := betweenCopy_coord_lane hpS hpD hg
      have hget := hlanes _ hp _ hi
      rw [hbc] at hget
      rw [hget, hsrcVal _ (Layout.off_lt_localLen _ _ (hpS.inBox hg))]
      exact ⟨hslot, rfl⟩
    · refine hpres x fun p hp i hi hxeq => ?_
      obtain ⟨g, hg, hgoff⟩ := betweenCopy_dst_coord hpS hpD hp hi
      rw [hgoff] at hxeq
      exact hx g hg (by rw [hbd', hbatch, dstSlot, Nat.add_mul, hxeq])
  · intro _ src_block_s dst_block_s hsrcLen hdstLen hsrcVal
    have hbb := batch_block_bounds_spec 0#usize 0#usize src_local_len 0#usize 0#usize dst_local_len
    dsimp only at hbb
    rw [ite_eq_left ⟨by simpa [hsrcLoc] using hmaxS, by simpa [hdstLoc] using hmaxD⟩] at hbb
    obtain ⟨b, hbrun, -⟩ := hbb
    obtain ⟨-, splitOpt, hsel, hrest⟩ :=
      SlabCopy.copy_region_betweenCopy_final (inst := inst) (PS.layout c) (PD.layout c) selfReg
        hpS hpD hmaxS hmaxD extent sstride dstride sc dc outer_len run_len sstart srs smax
        dstart drs dmax src_block_s dst_block_s he hsS hsD hstS hstD hrsS hrsD hol hrl hmoS hmoD
        hcS hcD hzS hzD hsrcLen hdstLen
    refine ⟨b, hbrun, splitOpt, hsel, fun split hsome => ?_⟩
    obtain ⟨hbnd, ax, hax, hcalls, hreas⟩ := hrest split hsome
    refine ⟨hbnd, ax, hax, hcalls, fun slabs dstFinal hcov hout hin => ?_⟩
    obtain ⟨hw, hp⟩ := hreas slabs dstFinal hcov hout hin
    refine ⟨fun g hg => ?_, fun x hx => ?_⟩
    · obtain ⟨hp', hi', hbc⟩ := betweenCopy_coord_lane hpS hpD hg
      have hget := hw _ hp' _ hi'
      rw [hbc] at hget
      have hslot0 : dstSlot PD c 0 g = (PD.layout c).off g := by simp [dstSlot]
      rw [hslot0, hget, hsrcVal _ (Layout.off_lt_localLen _ _ (hpS.inBox hg))]
      simp [selfCopyValue]
    · refine hp x fun p hp' i hi' hxeq => ?_
      obtain ⟨g, hg, hgoff⟩ := betweenCopy_dst_coord hpS hpD hp' hi'
      rw [hgoff] at hxeq
      exact hx g hg (by simpa [dstSlot] using hxeq)

/-- Per-peer walk parameters for unpacking peer `j` of `PS → PD` along `t`. -/
structure UnpackPeerInputs (n : ℕ) where
  extent : Slice Std.Usize
  stride : Slice Std.Usize
  pstride_buf : Slice Std.Usize
  sc : Slice Std.Usize
  dc : Slice Std.Usize
  outer_len : Std.Usize
  run_len : Std.Usize
  start : Std.Usize
  rs : Std.Usize
  max_off : Std.Usize

/-- Validity of `UnpackPeerInputs` for a nonempty receive region of peer `j`. -/
def UnpackPeerInputs.Valid {n M : ℕ} (PS PD : Pencil (n + 1) M) (t : Fin M)
    (w : Equiv.Perm (Fin (n + 1))) (c : Fin M → ℕ) (j : Fin (PS.parts t))
    (inp : UnpackPeerInputs n) : Prop :=
  let Ld := permuteLayout w (PD.layout c)
  let r := permuteRegion w (recvRegion PS PD t c j.val)
  vals inp.extent = List.ofFn (regionWalk Ld r).extent ∧
  vals inp.stride = List.ofFn (regionWalk Ld r).stride ∧
  inp.pstride_buf.length = n + 1 ∧
  inp.start.val = (regionWalk Ld r).start ∧
  inp.rs.val = (regionWalk Ld r).runStride ∧
  inp.outer_len.val = (regionWalk Ld r).outerLen ∧
  inp.run_len.val = (regionWalk Ld r).runLen ∧
  inp.max_off.val = walkMaxOffset (regionWalk Ld r) ∧
  inp.sc.length = n + 1 ∧ inp.dc.length = n + 1 ∧
  (∀ k : Fin n, (vals inp.sc)[k.val + 1]! = 0) ∧
  (∀ k : Fin n, (vals inp.dc)[k.val + 1]! = 0)

/-- Walk parameters for `copy_self_region_regions`. -/
structure SelfCopyInputs (n : ℕ) where
  extent : Slice Std.Usize
  sstride : Slice Std.Usize
  dstride : Slice Std.Usize
  sc : Slice Std.Usize
  dc : Slice Std.Usize
  outer_len : Std.Usize
  run_len : Std.Usize
  sstart : Std.Usize
  srs : Std.Usize
  smax : Std.Usize
  dstart : Std.Usize
  drs : Std.Usize
  dmax : Std.Usize

/-- Validity of `SelfCopyInputs` for a nonempty self region. -/
def SelfCopyInputs.Valid {n M : ℕ} (PS PD : Pencil (n + 1) M) (t : Fin M)
    (c : Fin M → ℕ) (inp : SelfCopyInputs n) : Prop :=
  let selfReg := sendRegion PS PD t c (c t)
  vals inp.extent = List.ofFn (regionWalk (PS.layout c) selfReg).extent ∧
  vals inp.sstride = List.ofFn (regionWalk (PS.layout c) selfReg).stride ∧
  vals inp.dstride = List.ofFn (regionWalk (PD.layout c) selfReg).stride ∧
  inp.sstart.val = (regionWalk (PS.layout c) selfReg).start ∧
  inp.dstart.val = (regionWalk (PD.layout c) selfReg).start ∧
  inp.srs.val = (regionWalk (PS.layout c) selfReg).runStride ∧
  inp.drs.val = (regionWalk (PD.layout c) selfReg).runStride ∧
  inp.outer_len.val = (regionWalk (PS.layout c) selfReg).outerLen ∧
  inp.run_len.val = (regionWalk (PS.layout c) selfReg).runLen ∧
  inp.smax.val = walkMaxOffset (regionWalk (PS.layout c) selfReg) ∧
  inp.dmax.val = walkMaxOffset (regionWalk (PD.layout c) selfReg) ∧
  inp.sc.length = n + 1 ∧ inp.dc.length = n + 1 ∧
  (∀ k : Fin n, (vals inp.sc)[k.val + 1]! = 0) ∧
  (∀ k : Fin n, (vals inp.dc)[k.val + 1]! = 0)

/-- **`TransposeExchange.skipSelfAt` (`TransposePlanCore::unpack_views`).**
Composes step 1 (`copy_self_region_regions`, writing the self peer directly from `src_buf`) and
step 2 (`transfer_region_regions` with `skip_coord = some selfCoord`, skipping self in the receive
buffer and unpacking all other peers `j ≠ self`) under BOTH `Serial`/multi-batch `Region::blocks`
and single-batch parallel `Exec::copy` slab-split:
- On the self peer `j.val = c t`, `peer_transfer_slice` returns `Ok none` (receive buffer is never
  read at self), while `copy_self_region_regions` (`region_spatial_len` + `batch_block_bounds` +
  `copy_region` / `select_slab_split` + `slab_walk`) writes `selfCopyValue = skipSelfAt`.
- On every non-self peer `j.val ≠ c t`, `peer_transfer_slice` returns `Ok (some sl)` with
  `sl.use_send_source = false`, and `batch_block_bounds` + `copy_region` (or `select_slab_split` +
  `packed_walk_strides` + `slab_walk` + `copy_region` when `extra_count = 1`) reads `recv_buf` at
  `wireRecvEquiv (unpackIndex ...)` and writes `unpackSlot = skipSelfAt`. -/
theorem skip_self_at_final (PS PD : Pencil (n + 1) M) (t : Fin M)
    (w : Equiv.Perm (Fin (n + 1))) (c : Fin M → ℕ) (hct : c t < PS.parts t)
    (extra_count src_local_len dst_local_len : Std.Usize)
    (self_ranges : Slice AxisRange) (selfCoord : Std.Usize)
    (peers : Fin (PS.parts t) → PeerSegment)
    (src : (Fin M → ℕ) → ℕ → T) (recv_buf : List T)
    (hstarts : starts self_ranges = List.ofFn (sendRegion PS PD t c (c t)).lo)
    (hends : ends self_ranges = List.ofFn (sendRegion PS PD t c (c t)).hi)
    (hszFit : (sendRegion PS PD t c (c t)).size ≤ Usize.max)
    (hsrcLoc : src_local_len.val = (PS.layout c).localLen)
    (hdstLoc : dst_local_len.val = (PD.layout c).localLen)
    (hpeers : ∀ j : Fin (PS.parts t),
      (peers j).receive_len.val = recvSize PS PD t c j.val ∧
      (peers j).receive_displacement.val = recvDisp PS PD t c j.val ∧
      ((peers j).coordinate = selfCoord ↔ j.val = c t))
    (hrecvFit : recvLen PS PD t c extra_count.val ≤ Usize.max)
    (hrecvVal : ∀ i : Fin (recvLen PS PD t c extra_count.val),
      ((PeerSlot.peerEquiv (PS.parts t) extra_count.val (recvSize PS PD t c)).symm i).1.val ≠ c t →
      recv_buf[(wireRecvEquiv PS PD t w c extra_count.val i).val]? =
        some (exchangedBuffer PS PD t c hct extra_count.val src i)) :
    -- Step 1 (`copy_self_region_regions`): self region length & copy for any writer on the self peer
    (∃ spU, region_spatial_len self_ranges = ok (.Ok spU) ∧
      spU.val = (sendRegion PS PD t c (c t)).size) ∧
    -- Step 2 (`transfer_region_regions` with `skip_coord = some selfCoord`):
    -- self peer is ALWAYS skipped (`Ok none`), and every non-self peer matches `skipSelfAt`
    (∀ j : Fin (PS.parts t),
      if extra_count.val = 0 ∨ recvSize PS PD t c j.val = 0 ∨ j.val = c t then
        peer_transfer_slice (peers j) false (some selfCoord) none extra_count = ok (.Ok none)
      else
        ∃ sl, peer_transfer_slice (peers j) false (some selfCoord) none extra_count =
            ok (.Ok (some sl)) ∧
          sl.use_send_source = false ∧
          sl.spatial_len.val = recvSize PS PD t c j.val ∧
          sl.segment_start.val = recvDisp PS PD t c j.val * extra_count.val) ∧
    -- Value agreement at every writer `wr = (j, e, g)` on BOTH `Serial`/multi-batch and
    -- single-batch parallel `Exec::copy` slab-split:
    (∀ (wr : Fin (PS.parts t) × Fin extra_count.val × (Fin (n + 1) → ℕ))
       (hwr : wr.2.2 ∈ (recvRegion PS PD t c wr.1.val).toSet)
       (selfInp : SelfCopyInputs n) (peerInp : UnpackPeerInputs n),
       (PS.layout c).localLen ≤ Usize.max →
       (PD.layout c).localLen ≤ Usize.max →
       (wr.1.val = c t → selfInp.Valid PS PD t c) →
       (wr.1.val ≠ c t → peerInp.Valid PS PD t w c wr.1) →
       if wr.1.val = c t then
         -- Step 2 skips self, step 1 copies `skipSelfAt` (`Serial` + `Exec` slab-split)
         peer_transfer_slice (peers wr.1) false (some selfCoord) none extra_count = ok (.Ok none) ∧
         (∀ (first : ℕ) (src_batch dst_batch : Std.Usize) (src_block_s dst_block_s : Slice T),
           src_batch.val = wr.2.1.val →
           src_batch.val = first + dst_batch.val →
           src_batch.val * src_local_len.val + src_local_len.val ≤ Usize.max →
           dst_batch.val * dst_local_len.val + dst_local_len.val ≤ Usize.max →
           (PS.layout c).localLen ≤ src_block_s.length →
           (PD.layout c).localLen ≤ dst_block_s.length →
           (∀ i < (PS.layout c).localLen,
             src_block_s.val[i]? = some (src c (src_batch.val * (PS.layout c).localLen + i))) →
           ∃ b c1 c2 dst',
             batch_block_bounds src_batch 0#usize src_local_len dst_batch 0#usize dst_local_len =
               ok (.Ok b) ∧
             copy_region inst selfInp.extent selfInp.outer_len false selfInp.sstart selfInp.srs
               selfInp.sstride selfInp.sc false selfInp.dstart selfInp.drs selfInp.dstride
               selfInp.dc src_block_s dst_block_s = ok (.Ok (), c1, c2, dst') ∧
             first * (PD.layout c).localLen + b.dst_start.val + (PD.layout c).off wr.2.2 =
               dstSlot PD c wr.2.1.val wr.2.2 ∧
             dst'.val[(PD.layout c).off wr.2.2]? =
               some (skipSelfAt PS PD t c hct extra_count.val wr hwr src)) ∧
         (extra_count.val = 1 →
           ∀ (src_block_s dst_block_s : Slice T),
             (PS.layout c).localLen ≤ src_block_s.length →
             (PD.layout c).localLen ≤ dst_block_s.length →
             (∀ i < (PS.layout c).localLen, src_block_s.val[i]? = some (src c i)) →
             ∃ b, batch_block_bounds 0#usize 0#usize src_local_len 0#usize 0#usize dst_local_len =
                 ok (.Ok b) ∧
               ∃ splitOpt, select_slab_split selfInp.extent selfInp.dstride selfInp.dstart =
                   ok (.Ok splitOpt) ∧
                 ∀ split, splitOpt = some split →
                   ∃ (ax : Fin (n + 1)), split.axis.val = ax.val ∧
                     ∀ (slabs : List (ℕ × ℕ)) (dstFinal : List T),
                       CoversSlabs ((sendRegion PS PD t c (c t)).ext ax) slabs →
                       (∀ x, x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                         dstFinal[x]? = dst_block_s.val[x]?) →
                       (∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice T),
                         first.val = s.1 → count.val = s.2 →
                         base.val = split.dst_start.val + s.1 * split.slab.val →
                         part.length = s.2 * split.slab.val →
                         (∀ y < part.length, part.val[y]? = dst_block_s.val[base.val + y]?) →
                         ∀ ssum sext dsum dext c1 c2 part',
                           slab_walk selfInp.extent selfInp.sstride selfInp.sstart selfInp.outer_len
                             selfInp.run_len selfInp.srs selfInp.smax split.axis first count 0#usize =
                             ok (.Ok ssum, sext) →
                           slab_walk selfInp.extent selfInp.dstride selfInp.dstart selfInp.outer_len
                             selfInp.run_len selfInp.drs selfInp.dmax split.axis first count base =
                             ok (.Ok dsum, dext) →
                           copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride
                             selfInp.sstride selfInp.sc false dsum.start dsum.run_stride
                             selfInp.dstride selfInp.dc src_block_s part =
                               ok (.Ok (), c1, c2, part') →
                           ∀ y < part.length, dstFinal[base.val + y]? = part'.val[y]?) →
                       dstFinal[dstSlot PD c wr.2.1.val wr.2.2]? =
                         some (skipSelfAt PS PD t c hct extra_count.val wr hwr src))
       else
         -- Non-self peer: `transfer_region_regions` unpacks `skipSelfAt` (`Serial` + `Exec` slab-split)
         ∃ sl, peer_transfer_slice (peers wr.1) false (some selfCoord) none extra_count =
             ok (.Ok (some sl)) ∧
           sl.use_send_source = false ∧
           (∀ (first : ℕ) (src_batch dst_batch : Std.Usize) (src_block_s dst_block_s : Slice T),
             src_batch.val = wr.2.1.val →
             src_batch.val = first + dst_batch.val →
             dst_batch.val * dst_local_len.val + dst_local_len.val ≤ Usize.max →
             recvSize PS PD t c wr.1.val ≤ src_block_s.length →
             (PD.layout c).localLen ≤ dst_block_s.length →
             (∀ s < recvSize PS PD t c wr.1.val,
               src_block_s.val[s]? = recv_buf[sl.segment_start.val + src_batch.val * sl.spatial_len.val + s]?) →
             ∃ b c1 c2 dst',
               batch_block_bounds src_batch sl.segment_start sl.spatial_len dst_batch 0#usize dst_local_len =
                 ok (.Ok b) ∧
               copy_region inst peerInp.extent peerInp.outer_len true peerInp.start peerInp.rs
                 peerInp.stride peerInp.sc false peerInp.start peerInp.rs peerInp.stride peerInp.dc
                 src_block_s dst_block_s = ok (.Ok (), c1, c2, dst') ∧
               first * (PD.layout c).localLen + b.dst_start.val + (PD.layout c).off wr.2.2 =
                 dstSlot PD c wr.2.1.val wr.2.2 ∧
               dst'.val[(PD.layout c).off wr.2.2]? =
                 some (skipSelfAt PS PD t c hct extra_count.val wr hwr src)) ∧
           (extra_count.val = 1 →
             ∀ (src_block_s dst_block_s : Slice T),
               recvSize PS PD t c wr.1.val ≤ src_block_s.length →
               (PD.layout c).localLen ≤ dst_block_s.length →
               (∀ s < recvSize PS PD t c wr.1.val,
                 src_block_s.val[s]? = recv_buf[sl.segment_start.val + s]?) →
               ∃ b, batch_block_bounds 0#usize sl.segment_start sl.spatial_len 0#usize 0#usize dst_local_len =
                   ok (.Ok b) ∧
                 ∃ splitOpt, select_slab_split peerInp.extent peerInp.stride peerInp.start =
                     ok (.Ok splitOpt) ∧
                   ∀ split, splitOpt = some split →
                     ∃ pmax pstride, packed_walk_strides peerInp.extent peerInp.pstride_buf =
                         ok (.Ok pmax, pstride) ∧
                       ∃ (ax : Fin (n + 1)), split.axis.val = ax.val ∧
                         ∀ (slabs : List (ℕ × ℕ)) (dstFinal : List T),
                           CoversSlabs ((permuteRegion w (recvRegion PS PD t c wr.1.val)).ext ax) slabs →
                           (∀ x, x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                             dstFinal[x]? = dst_block_s.val[x]?) →
                           (∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice T),
                             first.val = s.1 → count.val = s.2 →
                             base.val = split.dst_start.val + s.1 * split.slab.val →
                             part.length = s.2 * split.slab.val →
                             (∀ y < part.length, part.val[y]? = dst_block_s.val[base.val + y]?) →
                             ∀ ssum sext dsum dext c1 c2 part',
                               slab_walk peerInp.extent pstride 0#usize peerInp.outer_len
                                 peerInp.run_len 1#usize pmax split.axis first count 0#usize =
                                 ok (.Ok ssum, sext) →
                               slab_walk peerInp.extent peerInp.stride peerInp.start peerInp.outer_len
                                 peerInp.run_len peerInp.rs peerInp.max_off split.axis first count base =
                                 ok (.Ok dsum, dext) →
                               copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride
                                 pstride peerInp.sc false dsum.start dsum.run_stride peerInp.stride
                                 peerInp.dc src_block_s part = ok (.Ok (), c1, c2, part') →
                               ∀ y < part.length, dstFinal[base.val + y]? = part'.val[y]?) →
                           dstFinal[dstSlot PD c wr.2.1.val wr.2.2]? =
                             some (skipSelfAt PS PD t c hct extra_count.val wr hwr src))) := by
  obtain ⟨spU, hspRun, hspVal, hselfBody⟩ :=
    self_copy_value_final (inst := inst) PS PD t c extra_count src_local_len dst_local_len
      self_ranges src hstarts hends hszFit hsrcLoc hdstLoc
  have hfitPeer : ∀ j : Fin (PS.parts t),
      recvDisp PS PD t c j.val * extra_count.val +
        recvSize PS PD t c j.val * extra_count.val ≤ Usize.max := fun j =>
    le_trans (recv_peer_seg_le_recvLen PS PD t c extra_count.val j) hrecvFit
  have hskip_iff : ∀ j : Fin (PS.parts t),
      (some selfCoord = some (peers j).coordinate) ↔ j.val = c t := fun j => by
    simp only [Option.some.injEq, eq_comm (a := selfCoord), (hpeers j).2.2]
  have hstep2 : ∀ j : Fin (PS.parts t),
      if extra_count.val = 0 ∨ recvSize PS PD t c j.val = 0 ∨ j.val = c t then
        peer_transfer_slice (peers j) false (some selfCoord) none extra_count = ok (.Ok none)
      else
        ∃ sl, peer_transfer_slice (peers j) false (some selfCoord) none extra_count =
            ok (.Ok (some sl)) ∧
          sl.use_send_source = false ∧
          sl.spatial_len.val = recvSize PS PD t c j.val ∧
          sl.segment_start.val = recvDisp PS PD t c j.val * extra_count.val := fun j => by
    have hu := unpack_index_final (inst := inst) PS PD t w c j (peers j) (some selfCoord) none
      extra_count dst_local_len (hpeers j).1 (hpeers j).2.1 (by simp) hdstLoc
    dsimp only at hu
    by_cases hsk : extra_count.val = 0 ∨ recvSize PS PD t c j.val = 0 ∨ j.val = c t
    · have hsk' : extra_count.val = 0 ∨ recvSize PS PD t c j.val = 0 ∨
          some selfCoord = some (peers j).coordinate := by
        simpa [hskip_iff j] using hsk
      rw [ite_eq_left hsk', ] at hu
      rw [ite_eq_left hsk]; exact hu
    · have hsk' : ¬ (extra_count.val = 0 ∨ recvSize PS PD t c j.val = 0 ∨
          some selfCoord = some (peers j).coordinate) := by
        simpa [hskip_iff j] using hsk
      rw [ite_eq_right hsk', ite_eq_left (hfitPeer j)] at hu
      rw [ite_eq_right hsk]
      obtain ⟨sl, h1, h2, h3, h4, -⟩ := hu
      exact ⟨sl, h1, h2, h3, h4⟩
  refine ⟨⟨spU, hspRun, hspVal⟩, hstep2, fun wr hwr selfInp peerInp hmaxS hmaxD hselfV hpeerV => ?_⟩
  have hex_pos : 0 < extra_count.val := Nat.lt_of_le_of_lt (Nat.zero_le _) wr.2.1.isLt
  have hsz_pos : 0 < recvSize PS PD t c wr.1.val :=
    Nat.lt_of_le_of_lt (Nat.zero_le _) (Region.payload_lt _ wr.2.2 hwr)
  by_cases hself : wr.1.val = c t
  · rw [ite_eq_left hself]
    have hnone := hstep2 wr.1; rw [ite_eq_left (Or.inr (Or.inr hself))] at hnone
    have hselfReg : sendRegion PS PD t c (c t) = recvRegion PS PD t c wr.1.val := by
      rw [hself]
      have hsr := sendRegion_of_recv PS PD t c (c t)
      rw [Function.update_eq_self] at hsr
      exact hsr
    have hg_self : wr.2.2 ∈ (sendRegion PS PD t c (c t)).toSet := by rwa [hselfReg]
    have hsz_self : 0 < (sendRegion PS PD t c (c t)).size := by
      rw [hselfReg]; exact hsz_pos
    obtain ⟨he, hsS, hsD, hstS, hstD, hrsS, hrsD, hol, hrl, hmoS, hmoD, hcS, hcD, hzS, hzD⟩ :=
      hselfV hself
    obtain ⟨hbl, hsl⟩ := hselfBody hex_pos hsz_self selfInp.extent selfInp.sstride selfInp.dstride
      selfInp.sc selfInp.dc selfInp.outer_len selfInp.run_len selfInp.sstart selfInp.srs
      selfInp.smax selfInp.dstart selfInp.drs selfInp.dmax hmaxS hmaxD
      he hsS hsD hstS hstD hrsS hrsD hol hrl hmoS hmoD hcS hcD hzS hzD
    refine ⟨hnone, fun first src_batch dst_batch src_block_s dst_block_s hbe hbatch hsf hdf hslen hdlen hsval => ?_,
      fun hex1 src_block_s dst_block_s hslen hdlen hsval => ?_⟩
    · obtain ⟨b, c1, c2, dst', hbb, -, hcopy, hwrites, -⟩ :=
        hbl first src_batch dst_batch src_block_s dst_block_s hbatch hsf hdf hslen hdlen hsval
      obtain ⟨hslot, hval⟩ := hwrites wr.2.2 hg_self
      rw [hbe] at hslot hval
      rw [skipSelfAt_self PS PD t c hct extra_count.val wr hwr src hself]
      exact ⟨b, c1, c2, dst', hbb, hcopy, hslot, hval⟩
    · obtain ⟨b, hbb, splitOpt, hsel, hrest⟩ := hsl hex1 src_block_s dst_block_s hslen hdlen hsval
      refine ⟨b, hbb, splitOpt, hsel, fun split hsome => ?_⟩
      obtain ⟨-, ax, hax, -, hreas⟩ := hrest split hsome
      refine ⟨ax, hax, fun slabs dstFinal hcov hout hin => ?_⟩
      obtain ⟨hw, -⟩ := hreas slabs dstFinal hcov hout hin
      have hwr0 : wr.2.1.val = 0 := by have := wr.2.1.isLt; omega
      rw [hwr0, skipSelfAt_self PS PD t c hct extra_count.val wr hwr src hself, hwr0]
      exact hw wr.2.2 hg_self
  · rw [ite_eq_right hself]
    have hns : ¬ (extra_count.val = 0 ∨ recvSize PS PD t c wr.1.val = 0 ∨
        some selfCoord = some (peers wr.1).coordinate) := by
      intro h; rcases h with h | h | h
      · omega
      · omega
      · exact hself ((hskip_iff wr.1).mp h)
    have hu := unpack_index_final (inst := inst) PS PD t w c wr.1 (peers wr.1) (some selfCoord) none
      extra_count dst_local_len (hpeers wr.1).1 (hpeers wr.1).2.1 (by simp) hdstLoc
    dsimp only at hu
    rw [ite_eq_right hns, ite_eq_left (hfitPeer wr.1)] at hu
    obtain ⟨sl, hslRun, huse, -, -, -, hbody⟩ := hu
    obtain ⟨he, hs, hpsb, hst, hrs, hol, hrl, hmo, hcS, hcD, hzS, hzD⟩ := hpeerV hself
    obtain ⟨hbl, hsl⟩ := hbody hsz_pos peerInp.extent peerInp.stride peerInp.pstride_buf peerInp.sc
      peerInp.dc peerInp.outer_len peerInp.run_len peerInp.start peerInp.rs peerInp.max_off
      hmaxD he hs hpsb hst hrs hol hrl hmo hcS hcD hzS hzD
    have hrecv_at : ∀ (e : Fin extra_count.val),
        recv_buf[(wireRecvEquiv PS PD t w c extra_count.val
          (unpackIndex PS PD t c extra_count.val wr.1 e wr.2.2 hwr)).val]? =
          some (unpackSlot PS PD t c hct extra_count.val src wr.1 e wr.2.2 hwr) := fun e => by
      refine hrecvVal (unpackIndex PS PD t c extra_count.val wr.1 e wr.2.2 hwr) ?_
      have hpeer : ((PeerSlot.peerEquiv (PS.parts t) extra_count.val (recvSize PS PD t c)).symm
          (unpackIndex PS PD t c extra_count.val wr.1 e wr.2.2 hwr)).1 = wr.1 := by
        rw [unpackIndex_eq]
        exact congrArg Sigma.fst (PeerSlot.peerEquiv_symm_index (size := recvSize PS PD t c) _)
      rw [hpeer]; exact hself
    refine ⟨sl, hslRun, huse, fun first src_batch dst_batch src_block_s dst_block_s hbe hbatch hdf hslen hdlen hsval => ?_,
      fun hex1 src_block_s dst_block_s hslen hdlen hsval => ?_⟩
    · have hbe_lt : src_batch.val < extra_count.val := by rw [hbe]; exact wr.2.1.isLt
      obtain ⟨b, c1, c2, dst', hbb, hcopy, hwrites, -⟩ :=
        hbl first src_batch dst_batch recv_buf src_block_s dst_block_s hbatch hbe_lt hdf hslen hdlen hsval
      obtain ⟨hslot, -, hval⟩ := hwrites wr.2.2 hwr
      have hfin : (⟨src_batch.val, hbe_lt⟩ : Fin extra_count.val) = wr.2.1 := Fin.ext hbe
      rw [hfin] at hval
      rw [hbe] at hslot
      rw [skipSelfAt_peer PS PD t c hct extra_count.val wr hwr src hself, ← hrecv_at wr.2.1]
      exact ⟨b, c1, c2, dst', hbb, hcopy, hslot, hval⟩
    · obtain ⟨b, hbb, splitOpt, hsel, hrest⟩ := hsl hex1 recv_buf src_block_s dst_block_s hslen hdlen hsval
      refine ⟨b, hbb, splitOpt, hsel, fun split hsome => ?_⟩
      obtain ⟨-, pmax, pstride, hpack, ax, hax, -, hreas⟩ := hrest split hsome
      refine ⟨pmax, pstride, hpack, ax, hax, fun slabs dstFinal hcov hout hin => ?_⟩
      obtain ⟨hw, -⟩ := hreas slabs dstFinal hcov hout hin
      obtain ⟨-, hval⟩ := hw wr.2.2 hwr
      have hwr0 : wr.2.1 = ⟨0, by omega⟩ := Fin.ext (by have := wr.2.1.isLt; omega)
      rw [hwr0, skipSelfAt_peer PS PD t c hct extra_count.val wr hwr src hself, hwr0,
        ← hrecv_at ⟨0, by omega⟩]
      exact hval

end ExchangeFinals

end PencilSpec.Impl.Array.Transpose.ExchangeBuffers
