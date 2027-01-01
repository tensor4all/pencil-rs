import Aeneas
import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Array.TransposeExchange
import PencilSpec.Algorithm.Array.TransposeExecution
import PencilSpec.Impl.TransposeKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Array.Transpose.TransferBounds
import PencilSpec.Impl.Array.Transpose.ExchangeBuffers
import PencilSpec.Impl.Array.Transpose.ExecutionSteps
import PencilSpec.Impl.Array.Transpose.PeerTable

/-!
# Point-to-point transpose plan and payload exchange under `MpiSemantics` (#445, 10c1)

Composes the extracted transpose pack/unpack kernels (`peer_transfer_slice`, `region_spatial_len`,
`batch_block_bounds`, `copy_region`, `select_slab_split`, `packed_walk_strides`, `slab_walk`)
with `MpiSemantics.p2pRecv` on the changed-axis subcommunicator for
`PointToPointTransposePlan::execute_views` (`point_to_point_transpose.rs`, `transpose.rs`,
`transpose/unpack.rs`):

- `p2p_exchange_wire_bridge`: connects per-sender packed send buffers (under any wire axis
  permutation `w`), `peer_transfer_slice` send/receive post selection, and `MpiSemantics.p2pRecv`
  to `TransposeExchange.exchangedBuffer` on every non-self receive wire slot while leaving the
  self receive segment and tail slots untouched.
- `plan_final`: refines `TransposeExecution.plan` through `peer_transfer_slice` on the send and
  receive post loops.
- `exchangedBuffer_final`, `unpackSlot_final`, `distributedDstBuf_final`, `skipSelfDstBuf_final`:
  end-to-end pack (`skip_self = true`) -> `MpiSemantics.p2pRecv` -> `unpack_views` (`Serial` and
  parallel `Exec` slab-split) refinements for all four `TransposeExchange` buffer/slot targets.
-/

namespace PencilSpec.Impl.Array.Transpose.P2pExchange

open Aeneas Aeneas.Std Result
open PencilSpec.Algorithm
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.TransposeKernel
open PencilSpec.Algorithm.Array.RegionWalk.Distributed
open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
open PencilSpec.Algorithm.Array.TransposeBuffer
open PencilSpec.Algorithm.Array.TransposeDistributed
open PencilSpec.Algorithm.Array.TransposeExchange
open PencilSpec.Algorithm.Array.TransposeExecution
open PencilSpec.Impl.Array.Transpose.Regions
open PencilSpec.Impl.Array.Transpose.Shared
open PencilSpec.Impl.Array.Transpose.SlabCopy
open PencilSpec.Impl.Array.Transpose.TransferBounds
open PencilSpec.Impl.Array.Transpose.ExchangeBuffers
open PencilSpec.Impl.Array.Transpose.ExecutionSteps

/-- Every pencil axis has a positive partition count, so `MpiSemantics (P.parts t)` applies
directly on the changed-axis subcommunicator. -/
instance pencilPartsNeZero {N M : ℕ} (P : Pencil N M) (t : Fin M) : NeZero (P.parts t) :=
  ⟨Nat.ne_of_gt (P.parts_pos t)⟩

/-! ## Wire-order alignment between sender and receiver slices -/

private theorem disp_add_le_disp (size : ℕ → ℕ) {i j : ℕ} (hij : i < j) :
    PeerSlot.disp size i + size i ≤ PeerSlot.disp size j := by
  have hsucc : PeerSlot.disp size i + size i = PeerSlot.disp size (i + 1) := by
    simp [PeerSlot.disp, Finset.sum_range_succ]
  rw [hsucc]
  unfold PeerSlot.disp
  exact Finset.sum_le_sum_of_subset (Finset.range_mono hij)

private theorem wireRecvEquiv_peerEquiv {n M : ℕ} (PS PD : Pencil (n + 1) M) (t : Fin M)
    (w : Equiv.Perm (Fin (n + 1))) (c : Fin M → ℕ) (extra : ℕ)
    (j : Fin (PS.parts t)) (e : Fin extra) (s : Fin (recvSize PS PD t c j)) :
    (wireRecvEquiv PS PD t w c extra
      (PeerSlot.peerEquiv (PS.parts t) extra (recvSize PS PD t c) ⟨j, e, s⟩)).val =
      recvSegStart PS PD t c extra j.val e.val +
        (wireSlot w (recvRegion PS PD t c j.val)
          (Nat.lt_of_le_of_lt (Nat.zero_le _) s.isLt) s).val := by
  unfold wireRecvEquiv wireBufEquiv
  change ((PeerSlot.peerEquiv (PS.parts t) extra (fun j => (recvRegion PS PD t c j).size))
    (wirePeerSlotEquiv w (PS.parts t) extra (recvRegion PS PD t c)
      ((PeerSlot.peerEquiv (PS.parts t) extra (fun j => (recvRegion PS PD t c j).size)).symm
        ((PeerSlot.peerEquiv (PS.parts t) extra (fun j => (recvRegion PS PD t c j).size))
          ⟨j, e, s⟩)))).val = _
  rw [Equiv.symm_apply_apply]
  exact recvIndex_seg PS PD t c extra j e _

private theorem wireSlot_congr {n : ℕ} (w : Equiv.Perm (Fin (n + 1)))
    {r₁ r₂ : Region (n + 1)} (heq : r₁ = r₂) (h₁ : 0 < r₁.size) (h₂ : 0 < r₂.size)
    (s₁ : Fin r₁.size) (s₂ : Fin r₂.size) (hs : s₁.val = s₂.val) :
    (wireSlot w r₁ h₁ s₁).val = (wireSlot w r₂ h₂ s₂).val := by
  subst heq
  have : s₁ = s₂ := Fin.ext hs
  subst this
  rfl

private theorem wireSend_recv_offset_eq {n M : ℕ} (PS PD : Pencil (n + 1) M) (t : Fin M)
    (w : Equiv.Perm (Fin (n + 1))) (c : Fin M → ℕ) (hct : c t < PS.parts t)
    (extra : ℕ) (j : Fin (PS.parts t)) (e : Fin extra) (s : Fin (recvSize PS PD t c j)) :
    let cS := Function.update c t j.val
    let rSlot : Fin (recvLen PS PD t c extra) :=
      PeerSlot.peerEquiv (PS.parts t) extra (recvSize PS PD t c) ⟨j, e, s⟩
    let sSlot : Fin (sendLen PS PD t cS extra) :=
      PeerSlot.peerEquiv (PS.parts t) extra (sendSize PS PD t cS)
        ⟨⟨c t, hct⟩, e, exchangeSlot PS PD t c j s⟩
    let off := e.val * recvSize PS PD t c j.val +
      (wireSlot w (recvRegion PS PD t c j.val)
        (Nat.lt_of_le_of_lt (Nat.zero_le _) s.isLt) s).val
    off < recvSize PS PD t c j.val * extra ∧
    (wireRecvEquiv PS PD t w c extra rSlot).val =
      recvDisp PS PD t c j.val * extra + off ∧
    (wireSendEquiv PS PD t w cS extra sSlot).val =
      sendDisp PS PD t cS (c t) * extra + off := by
  intro cS rSlot sSlot off
  have hreg : sendRegion PS PD t cS (c t) = recvRegion PS PD t c j.val :=
    sendRegion_of_recv PS PD t c j.val
  have hsz : sendSize PS PD t cS (c t) = recvSize PS PD t c j.val := by
    unfold sendSize recvSize; rw [hreg]
  have hw_lt : (wireSlot w (recvRegion PS PD t c j.val)
      (Nat.lt_of_le_of_lt (Nat.zero_le _) s.isLt) s).val < recvSize PS PD t c j.val :=
    (wireSlot w (recvRegion PS PD t c j.val) (Nat.lt_of_le_of_lt (Nat.zero_le _) s.isLt) s).isLt
  have hoff_lt : off < recvSize PS PD t c j.val * extra := by
    have h1 : e.val + 1 ≤ extra := e.isLt
    have h2 : (e.val + 1) * recvSize PS PD t c j.val ≤ extra * recvSize PS PD t c j.val :=
      Nat.mul_le_mul_right _ h1
    rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm extra] at h2
    dsimp [off]; omega
  refine ⟨hoff_lt, ?_, ?_⟩
  · rw [wireRecvEquiv_peerEquiv]
    unfold recvSegStart
    dsimp [off]
    omega
  · rw [wireSendEquiv_peerEquiv]
    unfold sendSegStart
    have hws : (wireSlot w (sendRegion PS PD t cS (c t))
        (Nat.lt_of_le_of_lt (Nat.zero_le _) (exchangeSlot PS PD t c j s).isLt)
        (exchangeSlot PS PD t c j s)).val =
        (wireSlot w (recvRegion PS PD t c j.val)
          (Nat.lt_of_le_of_lt (Nat.zero_le _) s.isLt) s).val :=
      wireSlot_congr w hreg _ _ _ _ rfl
    rw [hws, hsz]
    dsimp [off]
    omega

/-! ## Subcommunicator point-to-point exchange bridge under `MpiSemantics.p2pRecv` -/

/-- **`MpiSemantics.p2pRecv` exchange bridge.**
Given per-rank peer tables on the 1-D subcommunicator along axis `t` (`m = PS.parts t` ranks),
each sender's packed send buffer (from `pack_source`), `peer_transfer_slice` selecting non-self
nonzero send and receive slices, and `subSem.p2pRecv` delivering each non-self sender's slice to
receiver `c t`:
1. Every non-self receive wire slot holds `exchangedBuffer PS PD t c hct extra src i`.
2. Every self receive wire slot and every tail slot `≥ recvLen` stays equal to `recvBefore`. -/
theorem p2p_exchange_wire_bridge {n M : ℕ} {α : Type}
    (PS PD : Pencil (n + 1) M) (t : Fin M)
    (subSem : MpiSemantics (PS.parts t))
    (w : Equiv.Perm (Fin (n + 1))) (c : Fin M → ℕ) (hct : c t < PS.parts t)
    (extra_count : Std.Usize) (src : (Fin M → ℕ) → ℕ → α)
    (peers : Fin (PS.parts t) → Fin (PS.parts t) → PeerSegment)
    (selfCoord : Fin (PS.parts t) → Std.Usize)
    (hpeers : ∀ (j k : Fin (PS.parts t)),
      let cj := Function.update c t j.val
      (peers j k).send_len.val = sendSize PS PD t cj k.val ∧
      (peers j k).send_displacement.val = sendDisp PS PD t cj k.val ∧
      (peers j k).receive_len.val = recvSize PS PD t cj k.val ∧
      (peers j k).receive_displacement.val = recvDisp PS PD t cj k.val ∧
      ((peers j k).coordinate = selfCoord j ↔ k.val = j.val))
    (hsendFit : ∀ j : Fin (PS.parts t),
      sendLen PS PD t (Function.update c t j.val) extra_count.val ≤ Usize.max)
    (hrecvFit : recvLen PS PD t c extra_count.val ≤ Usize.max) :
    let rIdx : Fin (PS.parts t) := ⟨c t, hct⟩
    (∀ (j k : Fin (PS.parts t)),
      if extra_count.val = 0 ∨
          sendSize PS PD t (Function.update c t j.val) k.val = 0 ∨ k.val = j.val then
        peer_transfer_slice (peers j k) true (some (selfCoord j)) none extra_count = ok (.Ok none)
      else
        ∃ sl, peer_transfer_slice (peers j k) true (some (selfCoord j)) none extra_count =
            ok (.Ok (some sl)) ∧
          sl.spatial_len.val = sendSize PS PD t (Function.update c t j.val) k.val ∧
          sl.segment_start.val =
            sendDisp PS PD t (Function.update c t j.val) k.val * extra_count.val ∧
          sl.segment_end.val =
            sendDisp PS PD t (Function.update c t j.val) k.val * extra_count.val +
              sendSize PS PD t (Function.update c t j.val) k.val * extra_count.val) ∧
    (∀ j : Fin (PS.parts t),
      if extra_count.val = 0 ∨ recvSize PS PD t c j.val = 0 then
        peer_transfer_slice (peers rIdx j) false none (some (selfCoord rIdx)) extra_count =
          ok (.Ok none)
      else
        ∃ sl, peer_transfer_slice (peers rIdx j) false none (some (selfCoord rIdx)) extra_count =
            ok (.Ok (some sl)) ∧
          sl.use_send_source = decide (j.val = c t) ∧
          sl.spatial_len.val = recvSize PS PD t c j.val ∧
          sl.segment_end.val - sl.segment_start.val =
            recvSize PS PD t c j.val * extra_count.val ∧
          (j.val ≠ c t →
            sl.segment_start.val = recvDisp PS PD t c j.val * extra_count.val ∧
            sl.segment_end.val =
              recvDisp PS PD t c j.val * extra_count.val +
                recvSize PS PD t c j.val * extra_count.val)) ∧
    (∀ (sendBuf : Fin (PS.parts t) → List α)
       (sendSlices : Fin (PS.parts t) → Fin (PS.parts t) → List α)
       (recvBefore recvAfter : List α),
      (∀ j : Fin (PS.parts t),
        ∀ i : Fin (sendLen PS PD t (Function.update c t j.val) extra_count.val),
          ((PeerSlot.peerEquiv (PS.parts t) extra_count.val
            (sendSize PS PD t (Function.update c t j.val))).symm i).1.val ≠ j.val →
          (sendBuf j)[(wireSendEquiv PS PD t w (Function.update c t j.val)
            extra_count.val i).val]? =
            some (sendBuffer PS PD t (Function.update c t j.val) extra_count.val src i)) →
      (∀ (j k : Fin (PS.parts t)) (sl : PeerTransferSlice),
        peer_transfer_slice (peers j k) true (some (selfCoord j)) none extra_count =
          ok (.Ok (some sl)) →
        ∀ off < sl.segment_end.val - sl.segment_start.val,
          (sendSlices j k)[off]? = (sendBuf j)[sl.segment_start.val + off]?) →
      (∀ (j : Fin (PS.parts t)) (sl : PeerTransferSlice),
        peer_transfer_slice (peers rIdx j) false none (some (selfCoord rIdx)) extra_count =
          ok (.Ok (some sl)) →
        sl.use_send_source = false →
        ∀ off < sl.segment_end.val - sl.segment_start.val,
          recvAfter[sl.segment_start.val + off]? = (subSem.p2pRecv sendSlices rIdx j)[off]?) →
      (∀ x,
        (∀ (j : Fin (PS.parts t)) (sl : PeerTransferSlice),
          peer_transfer_slice (peers rIdx j) false none (some (selfCoord rIdx)) extra_count =
            ok (.Ok (some sl)) →
          sl.use_send_source = false →
          x < sl.segment_start.val ∨ sl.segment_end.val ≤ x) →
        recvAfter[x]? = recvBefore[x]?) →
      (∀ i : Fin (recvLen PS PD t c extra_count.val),
        ((PeerSlot.peerEquiv (PS.parts t) extra_count.val (recvSize PS PD t c)).symm i).1.val ≠
          c t →
        recvAfter[(wireRecvEquiv PS PD t w c extra_count.val i).val]? =
          some (exchangedBuffer PS PD t c hct extra_count.val src i)) ∧
      (∀ i : Fin (recvLen PS PD t c extra_count.val),
        ((PeerSlot.peerEquiv (PS.parts t) extra_count.val (recvSize PS PD t c)).symm i).1.val =
          c t →
        recvAfter[(wireRecvEquiv PS PD t w c extra_count.val i).val]? =
          recvBefore[(wireRecvEquiv PS PD t w c extra_count.val i).val]?) ∧
      (∀ x, recvLen PS PD t c extra_count.val ≤ x → recvAfter[x]? = recvBefore[x]?)) := by
  intro rIdx
  have hcr : Function.update c t rIdx.val = c := Function.update_eq_self t c
  have hsendPost : ∀ (j k : Fin (PS.parts t)),
      if extra_count.val = 0 ∨
          sendSize PS PD t (Function.update c t j.val) k.val = 0 ∨ k.val = j.val then
        peer_transfer_slice (peers j k) true (some (selfCoord j)) none extra_count = ok (.Ok none)
      else
        ∃ sl, peer_transfer_slice (peers j k) true (some (selfCoord j)) none extra_count =
            ok (.Ok (some sl)) ∧
          sl.spatial_len.val = sendSize PS PD t (Function.update c t j.val) k.val ∧
          sl.segment_start.val =
            sendDisp PS PD t (Function.update c t j.val) k.val * extra_count.val ∧
          sl.segment_end.val =
            sendDisp PS PD t (Function.update c t j.val) k.val * extra_count.val +
              sendSize PS PD t (Function.update c t j.val) k.val * extra_count.val := by
    intro j k
    have hspec := peer_transfer_slice_spec (peers j k) true (some (selfCoord j)) none extra_count
    dsimp only at hspec
    simp only [↓reduceIte, true_or, Bool.true_eq_false, and_false] at hspec
    obtain ⟨hsl, hsd, _, _, hsc⟩ := hpeers j k
    have hsk_iff : (extra_count.val = 0 ∨ (peers j k).send_len.val = 0 ∨
        some (selfCoord j) = some (peers j k).coordinate) ↔
        (extra_count.val = 0 ∨ sendSize PS PD t (Function.update c t j.val) k.val = 0 ∨
          k.val = j.val) := by
      simp only [hsl, Option.some.injEq, eq_comm (a := selfCoord j), hsc]
    have hfit : sendDisp PS PD t (Function.update c t j.val) k.val * extra_count.val +
        sendSize PS PD t (Function.update c t j.val) k.val * extra_count.val ≤ Usize.max :=
      le_trans (send_peer_seg_le_sendLen PS PD t (Function.update c t j.val) extra_count.val k)
        (hsendFit j)
    by_cases hsk : extra_count.val = 0 ∨
        sendSize PS PD t (Function.update c t j.val) k.val = 0 ∨ k.val = j.val
    · rw [ite_eq_left hsk]
      rw [ite_eq_left (hsk_iff.mpr hsk)] at hspec
      exact hspec
    · rw [ite_eq_right hsk]
      have hsk' : ¬ (extra_count.val = 0 ∨ (peers j k).send_len.val = 0 ∨
          some (selfCoord j) = some (peers j k).coordinate) := mt hsk_iff.mp hsk
      have hfit' : (peers j k).send_displacement.val * extra_count.val +
          (peers j k).send_len.val * extra_count.val ≤ Usize.max := by
        simpa [hsl, hsd] using hfit
      rw [ite_eq_right hsk', ite_eq_left hfit'] at hspec
      obtain ⟨sl, hslEq, _, hsp, hst, hen⟩ := hspec
      exact ⟨sl, hslEq, by rw [hsp, hsl], by rw [hst, hsd], by rw [hen, hsd, hsl]⟩
  have hrecvPost : ∀ j : Fin (PS.parts t),
      if extra_count.val = 0 ∨ recvSize PS PD t c j.val = 0 then
        peer_transfer_slice (peers rIdx j) false none (some (selfCoord rIdx)) extra_count =
          ok (.Ok none)
      else
        ∃ sl, peer_transfer_slice (peers rIdx j) false none (some (selfCoord rIdx)) extra_count =
            ok (.Ok (some sl)) ∧
          sl.use_send_source = decide (j.val = c t) ∧
          sl.spatial_len.val = recvSize PS PD t c j.val ∧
          sl.segment_end.val - sl.segment_start.val =
            recvSize PS PD t c j.val * extra_count.val ∧
          (j.val ≠ c t →
            sl.segment_start.val = recvDisp PS PD t c j.val * extra_count.val ∧
            sl.segment_end.val =
              recvDisp PS PD t c j.val * extra_count.val +
                recvSize PS PD t c j.val * extra_count.val) := by
    intro j
    have hspec :=
      peer_transfer_slice_spec (peers rIdx j) false none (some (selfCoord rIdx)) extra_count
    dsimp only at hspec
    simp only [Bool.false_eq_true, ↓reduceIte, false_or, and_true] at hspec
    obtain ⟨hsl, hsd, hrl, hrd, hsc⟩ := hpeers rIdx j
    rw [hcr] at hsl hsd hrl hrd
    have hsc' : (peers rIdx j).coordinate = selfCoord rIdx ↔ j.val = c t := by simpa [rIdx] using hsc
    by_cases hsk : extra_count.val = 0 ∨ recvSize PS PD t c j.val = 0
    · rw [ite_eq_left hsk]
      have hsk' : extra_count.val = 0 ∨ (peers rIdx j).receive_len.val = 0 ∨
          (none : Option Std.Usize) = some (peers rIdx j).coordinate := by
        simpa [hrl] using hsk
      rw [ite_eq_left hsk'] at hspec
      exact hspec
    · rw [ite_eq_right hsk]
      have hsk' : ¬ (extra_count.val = 0 ∨ (peers rIdx j).receive_len.val = 0 ∨
          (none : Option Std.Usize) = some (peers rIdx j).coordinate) := by
        simpa [hrl] using hsk
      have hfit' : (if some (selfCoord rIdx) = some (peers rIdx j).coordinate
          then (peers rIdx j).send_displacement.val else (peers rIdx j).receive_displacement.val) *
          extra_count.val + (peers rIdx j).receive_len.val * extra_count.val ≤ Usize.max := by
        by_cases hself : j.val = c t
        · have hce : selfCoord rIdx = (peers rIdx j).coordinate := (hsc'.mpr hself).symm
          have hselfSize : recvSize PS PD t c j.val = sendSize PS PD t c j.val := by
            rw [hself]; unfold recvSize sendSize; rw [sendRegion_self]
          simp only [hce, ↓reduceIte, hsd, hrl, hselfSize]
          exact le_trans (send_peer_seg_le_sendLen PS PD t c extra_count.val j)
            (by simpa [hcr] using hsendFit rIdx)
        · have hce : selfCoord rIdx ≠ (peers rIdx j).coordinate := fun h => hself (hsc'.mp h.symm)
          simp only [Option.some.injEq, hce, ↓reduceIte, hrd, hrl]
          exact le_trans (recv_peer_seg_le_recvLen PS PD t c extra_count.val j) hrecvFit
      rw [ite_eq_right hsk', ite_eq_left hfit'] at hspec
      obtain ⟨sl, hslEq, huse, hsp, hst, hen⟩ := hspec
      have huse' : sl.use_send_source = decide (j.val = c t) := by
        rw [huse]
        apply decide_eq_decide.mpr
        simp only [Option.some.injEq, eq_comm (a := selfCoord rIdx), hsc']
      refine ⟨sl, hslEq, huse', by rw [hsp, hrl], by rw [hen, hst, hrl]; omega, fun hne => ?_⟩
      have hce : selfCoord rIdx ≠ (peers rIdx j).coordinate := fun h => hne (hsc'.mp h.symm)
      simp only [Option.some.injEq, hce, ↓reduceIte] at hst hen
      exact ⟨by rw [hst, hrd], by rw [hen, hrd, hrl]⟩
  refine ⟨hsendPost, hrecvPost, fun sendBuf sendSlices recvBefore recvAfter
      hsendVal hsliceSend hsliceRecv hpres => ?_⟩
  refine ⟨?_, ?_, ?_⟩
  · intro i hne
    set wSlot := (PeerSlot.peerEquiv (PS.parts t) extra_count.val (recvSize PS PD t c)).symm i
    have hiEq : i = PeerSlot.peerEquiv (PS.parts t) extra_count.val (recvSize PS PD t c) wSlot :=
      (Equiv.apply_symm_apply _ i).symm
    rcases wSlot with ⟨j, e, s⟩
    change j.val ≠ c t at hne
    have hpos_ex : extra_count.val ≠ 0 := Nat.ne_of_gt (Nat.zero_lt_of_lt e.isLt)
    have hpos_sz : recvSize PS PD t c j.val ≠ 0 := Nat.ne_of_gt (Nat.zero_lt_of_lt s.isLt)
    have hj_ne_r : j ≠ rIdx := fun h => hne (congrArg Fin.val h)
    have hr_ne_j : rIdx.val ≠ j.val := Ne.symm hne
    have hreg : sendRegion PS PD t (Function.update c t j.val) (c t) = recvRegion PS PD t c j.val :=
      sendRegion_of_recv PS PD t c j.val
    have hsz : sendSize PS PD t (Function.update c t j.val) (c t) = recvSize PS PD t c j.val := by
      unfold sendSize recvSize; rw [hreg]
    have hrecvP := hrecvPost j
    rw [ite_eq_right (by omega)] at hrecvP
    obtain ⟨slR, hslR, huseR, _, hlenR, hboundsR⟩ := hrecvP
    have huseF : slR.use_send_source = false := by rw [huseR]; exact decide_eq_false hne
    obtain ⟨hstR, henR⟩ := hboundsR hne
    have hsendP := hsendPost j rIdx
    rw [ite_eq_right (by simp only [rIdx, hsz]; omega)] at hsendP
    obtain ⟨slS, hslS, _, hstS, henS⟩ := hsendP
    obtain ⟨hoff_lt, hrecvIdx, hsendIdx⟩ := wireSend_recv_offset_eq PS PD t w c hct extra_count.val j e s
    set off := e.val * recvSize PS PD t c j.val +
      (wireSlot w (recvRegion PS PD t c j.val) (Nat.lt_of_le_of_lt (Nat.zero_le _) s.isLt) s).val
    rw [hiEq, hrecvIdx, ← hstR]
    rw [hsliceRecv j slR hslR huseF off (by rw [hlenR]; exact hoff_lt)]
    rw [subSem.p2pRecv_match sendSlices j rIdx hj_ne_r]
    rw [hsliceSend j rIdx slS hslS off (by rw [henS, hstS, hsz]; omega)]
    have hstS' : slS.segment_start.val = sendDisp PS PD t (Function.update c t j.val) (c t) * extra_count.val := hstS
    rw [hstS', ← hsendIdx]
    have hsSlotNe :
        ((PeerSlot.peerEquiv (PS.parts t) extra_count.val
            (sendSize PS PD t (Function.update c t j.val))).symm
          (PeerSlot.peerEquiv (PS.parts t) extra_count.val
            (sendSize PS PD t (Function.update c t j.val))
            ⟨⟨c t, hct⟩, e, exchangeSlot PS PD t c j s⟩)).1.val ≠ j.val := by
      rw [Equiv.symm_apply_apply]; exact hr_ne_j
    rw [hsendVal j _ hsSlotNe]
    congr 1
    unfold exchangedBuffer
    exact congrArg
      (fun x : PeerSlot (PS.parts t) extra_count.val (recvSize PS PD t c) =>
        sendBuffer PS PD t (Function.update c t x.1.val) extra_count.val src
          (PeerSlot.peerEquiv (PS.parts t) extra_count.val
            (sendSize PS PD t (Function.update c t x.1.val))
            ⟨⟨c t, hct⟩, x.2.1, exchangeSlot PS PD t c x.1 x.2.2⟩))
      (Equiv.symm_apply_apply (PeerSlot.peerEquiv (PS.parts t) extra_count.val (recvSize PS PD t c))
        ⟨j, e, s⟩).symm
  · intro i hself
    apply hpres
    intro j sl hsl huseF
    have hne : j.val ≠ c t := by
      have hrecvP := hrecvPost j
      by_cases hsk : extra_count.val = 0 ∨ recvSize PS PD t c j.val = 0
      · rw [ite_eq_left hsk] at hrecvP
        have h := hrecvP.symm.trans hsl
        have := congrArg (fun x : Result _ => x ⦃ fun r => r = .Ok (some sl) ⦄) h
        simp at this
      · rw [ite_eq_right hsk] at hrecvP
        obtain ⟨sl', hsl', huse', _, _, _⟩ := hrecvP
        have h := hsl'.symm.trans hsl
        have hEq : sl' = sl := by
          have := congrArg (fun x : Result _ => x ⦃ fun r => r = .Ok (some sl) ⦄) h
          simpa using this
        subst hEq
        rw [huseF] at huse'
        exact of_decide_eq_false huse'.symm
    have hrecvP := hrecvPost j
    by_cases hsk : extra_count.val = 0 ∨ recvSize PS PD t c j.val = 0
    · rw [ite_eq_left hsk] at hrecvP
      have h := hrecvP.symm.trans hsl
      have := congrArg (fun x : Result _ => x ⦃ fun r => r = .Ok (some sl) ⦄) h
      simp at this
    · rw [ite_eq_right hsk] at hrecvP
      obtain ⟨sl', hsl', _, _, _, hbounds⟩ := hrecvP
      have hEq : sl' = sl := by
        have h := hsl'.symm.trans hsl
        have := congrArg (fun x : Result _ => x ⦃ fun r => r = .Ok (some sl) ⦄) h
        simpa using this
      subst hEq
      obtain ⟨hst, hen⟩ := hbounds hne
      rw [hst, hen]
      set wSlot := (PeerSlot.peerEquiv (PS.parts t) extra_count.val (recvSize PS PD t c)).symm i
      have hiEq : i = PeerSlot.peerEquiv (PS.parts t) extra_count.val (recvSize PS PD t c) wSlot :=
        (Equiv.apply_symm_apply _ i).symm
      rcases wSlot with ⟨js, e, s⟩
      change js.val = c t at hself
      rw [hiEq, wireRecvEquiv_peerEquiv]
      have hlo : recvDisp PS PD t c js.val * extra_count.val ≤
          recvSegStart PS PD t c extra_count.val js.val e.val +
            (wireSlot w (recvRegion PS PD t c js.val)
              (Nat.lt_of_le_of_lt (Nat.zero_le _) s.isLt) s).val := by
        unfold recvSegStart; omega
      have hhi : recvSegStart PS PD t c extra_count.val js.val e.val +
          (wireSlot w (recvRegion PS PD t c js.val)
            (Nat.lt_of_le_of_lt (Nat.zero_le _) s.isLt) s).val <
          recvDisp PS PD t c js.val * extra_count.val +
            recvSize PS PD t c js.val * extra_count.val := by
        have hw_lt : (wireSlot w (recvRegion PS PD t c js.val)
            (Nat.lt_of_le_of_lt (Nat.zero_le _) s.isLt) s).val < recvSize PS PD t c js.val :=
          (wireSlot w (recvRegion PS PD t c js.val)
            (Nat.lt_of_le_of_lt (Nat.zero_le _) s.isLt) s).isLt
        have h1 : (e.val + 1) * recvSize PS PD t c js.val ≤
            extra_count.val * recvSize PS PD t c js.val := Nat.mul_le_mul_right _ e.isLt
        rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm extra_count.val] at h1
        unfold recvSegStart; omega
      have hdisj : j.val < js.val ∨ js.val < j.val := by omega
      rcases hdisj with hlt | hgt
      · right
        have hle := disp_add_le_disp (recvSize PS PD t c) hlt
        have hmul : (recvDisp PS PD t c j.val + recvSize PS PD t c j.val) * extra_count.val ≤
            recvDisp PS PD t c js.val * extra_count.val := Nat.mul_le_mul_right _ hle
        rw [Nat.add_mul] at hmul
        omega
      · left
        have hle := disp_add_le_disp (recvSize PS PD t c) hgt
        have hmul : (recvDisp PS PD t c js.val + recvSize PS PD t c js.val) * extra_count.val ≤
            recvDisp PS PD t c j.val * extra_count.val := Nat.mul_le_mul_right _ hle
        rw [Nat.add_mul] at hmul
        omega
  · intro x hx
    apply hpres
    intro j sl hsl huseF
    have hrecvP := hrecvPost j
    by_cases hsk : extra_count.val = 0 ∨ recvSize PS PD t c j.val = 0
    · rw [ite_eq_left hsk] at hrecvP
      have h := hrecvP.symm.trans hsl
      have := congrArg (fun x : Result _ => x ⦃ fun r => r = .Ok (some sl) ⦄) h
      simp at this
    · rw [ite_eq_right hsk] at hrecvP
      obtain ⟨sl', hsl', huse', _, _, hbounds⟩ := hrecvP
      have hEq : sl' = sl := by
        have h := hsl'.symm.trans hsl
        have := congrArg (fun x : Result _ => x ⦃ fun r => r = .Ok (some sl) ⦄) h
        simpa using this
      subst hEq
      have hne : j.val ≠ c t := by rw [huseF] at huse'; exact of_decide_eq_false huse'.symm
      obtain ⟨_, hen⟩ := hbounds hne
      right
      rw [hen]
      exact le_trans (recv_peer_seg_le_recvLen PS PD t c extra_count.val j) hx

/-! ## Ordered receive-tail cursor and rotated send post lists (`execute_point_to_point_exchange_core`) -/

/-- Extract the `PeerTransferSlice` from a `peer_transfer_slice` ITree result when it succeeds with
`Ok (some sl)`, and `none` otherwise. -/
noncomputable def extractSlice
    (r : Result (core.result.Result (Option PeerTransferSlice) TransposeKernelError)) :
    Option PeerTransferSlice := by
  classical
  exact if h : ∃ sl, r = ok (.Ok (some sl)) then some h.choose else none

private lemma extractSlice_ok_some (sl : PeerTransferSlice) :
    extractSlice (ok (.Ok (some sl))) = some sl := by
  classical
  have hex : ∃ s, (ok (.Ok (some sl)) :
      Result (core.result.Result (Option PeerTransferSlice) TransposeKernelError)) =
      ok (.Ok (some s)) := ⟨sl, rfl⟩
  simp only [extractSlice, dite_eq_left hex]
  have h := hex.choose_spec
  have h' := congrArg (fun r : Result _ => r ⦃ fun v => v = .Ok (some sl) ⦄) h
  simp only [WP.spec_ok, core.result.Result.Ok.injEq, Option.some.injEq] at h'
  exact congrArg some (of_eq_true h'.symm)

private lemma extractSlice_ok_none :
    extractSlice (ok (.Ok none)) = none := by
  classical
  have hne : ¬ ∃ s, (ok (.Ok none) :
      Result (core.result.Result (Option PeerTransferSlice) TransposeKernelError)) =
      ok (.Ok (some s)) := by
    rintro ⟨s, hs⟩
    have h' := congrArg (fun r : Result _ => r ⦃ fun v => v = .Ok none ⦄) hs
    simp at h'
  simp only [extractSlice, dite_eq_right hne]

/-- Element count split off `receive_tail` for peer `j` during `execute_point_to_point_exchange_core`'s
receive loop (`let count = slice.segment_end - slice.segment_start;
let (segment, rest) = receive_tail.split_at_mut(count); receive_tail = rest`). -/
noncomputable def recvTailAdvance {m : ℕ} (peers : Fin m → PeerSegment)
    (selfCoord extra_count : Std.Usize) (j : Fin m) : ℕ :=
  match extractSlice (peer_transfer_slice (peers j) false none (some selfCoord) extra_count) with
  | some sl => sl.segment_end.val - sl.segment_start.val
  | none => 0

/-- Cursor offset into `workspace.receive_buffer[..receive_len]` before peer `k`, obtained by
splitting off the first `k` peer segments in subcommunicator rank order `0, ..., k - 1`. -/
noncomputable def recvTailCursor {m : ℕ} (peers : Fin m → PeerSegment)
    (selfCoord extra_count : Std.Usize) (k : ℕ) : ℕ :=
  ((List.finRange m).take k).foldl (fun acc j => acc + recvTailAdvance peers selfCoord extra_count j) 0

/-- Exact ordered receive posts `(peer, start, end)` emitted by `execute_point_to_point_exchange_core`
in subcommunicator rank order (`for peer in &plan.segments`), using `recvTailCursor` to select each
posted slice `[cursor, cursor + count)`. -/
noncomputable def orderedRecvPosts {m : ℕ} (peers : Fin m → PeerSegment)
    (selfCoord extra_count : Std.Usize) : List (Fin m × ℕ × ℕ) :=
  (List.finRange m).filterMap fun j =>
    match extractSlice (peer_transfer_slice (peers j) false none (some selfCoord) extra_count) with
    | some sl =>
      if sl.use_send_source then none
      else
        let start := recvTailCursor peers selfCoord extra_count j.val
        let count := sl.segment_end.val - sl.segment_start.val
        some (j, start, start + count)
    | none => none

/-- Rotated subcommunicator peer order `from_self.iter().chain(before)` produced by
`plan.segments.split_at(local.rank)`. -/
def rotatedPeerOrder (m selfRank : ℕ) : List (Fin m) :=
  (List.finRange m).drop selfRank ++ (List.finRange m).take selfRank

/-- Exact ordered send posts `(peer, start, end)` emitted by `execute_point_to_point_exchange_core`
in rotated subcommunicator order (`for peer in from_self.iter().chain(before)`). -/
noncomputable def orderedSendPosts {m : ℕ} (peers : Fin m → PeerSegment) (selfRank : ℕ)
    (selfCoord extra_count : Std.Usize) : List (Fin m × ℕ × ℕ) :=
  (rotatedPeerOrder m selfRank).filterMap fun j =>
    match extractSlice (peer_transfer_slice (peers j) true (some selfCoord) none extra_count) with
    | some sl => some (j, sl.segment_start.val, sl.segment_end.val)
    | none => none

private lemma foldl_add_eq_sum {α : Type} (l : List α) (f : α → ℕ) (init : ℕ) :
    l.foldl (fun acc x => acc + f x) init = init + (l.map f).sum := by
  induction l generalizing init with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons, List.map_cons, List.sum_cons]
    rw [ih (init + f x)]
    omega

private lemma finRange_take_map_sum {m : ℕ} (f : ℕ → ℕ) (k : ℕ) (hk : k ≤ m) :
    (((List.finRange m).take k).map (fun j : Fin m => f j.val)).sum =
      (Finset.range k).sum f := by
  induction k with
  | zero => simp
  | succ k ih =>
    have hlt : k < m := Nat.lt_of_succ_le hk
    have hlen : k < (List.finRange m).length := by simpa using hlt
    rw [List.take_succ_eq_append_getElem hlen, List.map_append, List.sum_append,
      ih (Nat.le_of_succ_le hk), Finset.sum_range_succ]
    simp

/-- For any valid peer table, `recvTailCursor` at peer `k` equals `PeerSlot.disp recvSize k * extra_count`,
so each posted receive's `receive_tail.split_at_mut(count)` slice equals `[recvDisp * extra_count,
recvDisp * extra_count + recvSize * extra_count)` and the full loop consumes exactly `recvLen`. -/
theorem recvTailCursor_eq {n M : ℕ} (PS PD : Pencil (n + 1) M) (t : Fin M)
    (c : Fin M → ℕ) (extra_count : Std.Usize)
    (peers : Fin (PS.parts t) → PeerSegment) (selfCoord : Std.Usize)
    (hpeers : ∀ j : Fin (PS.parts t),
      (peers j).send_len.val = sendSize PS PD t c j.val ∧
      (peers j).send_displacement.val = sendDisp PS PD t c j.val ∧
      (peers j).receive_len.val = recvSize PS PD t c j.val ∧
      (peers j).receive_displacement.val = recvDisp PS PD t c j.val ∧
      ((peers j).coordinate = selfCoord ↔ j.val = c t))
    (hsendFit : sendLen PS PD t c extra_count.val ≤ Usize.max)
    (hrecvFit : recvLen PS PD t c extra_count.val ≤ Usize.max)
    (k : ℕ) (hk : k ≤ PS.parts t) :
    recvTailCursor peers selfCoord extra_count k =
      PeerSlot.disp (recvSize PS PD t c) k * extra_count.val := by
  have hadv : ∀ j : Fin (PS.parts t),
      recvTailAdvance peers selfCoord extra_count j =
        recvSize PS PD t c j.val * extra_count.val := by
    intro j
    obtain ⟨hsl, hsd, hrl, hrd, hsc⟩ := hpeers j
    have hspec := peer_transfer_slice_spec (peers j) false none (some selfCoord) extra_count
    dsimp only at hspec
    simp only [Bool.false_eq_true, ↓reduceIte, false_or, and_true] at hspec
    unfold recvTailAdvance
    by_cases hsk : extra_count.val = 0 ∨ recvSize PS PD t c j.val = 0
    · have hsk' : extra_count.val = 0 ∨ (peers j).receive_len.val = 0 ∨
          (none : Option Std.Usize) = some (peers j).coordinate := by
        simpa [hrl] using hsk
      rw [ite_eq_left hsk'] at hspec
      rw [hspec, extractSlice_ok_none]
      rcases hsk with h0 | h0 <;> simp [h0]
    · have hsk' : ¬ (extra_count.val = 0 ∨ (peers j).receive_len.val = 0 ∨
          (none : Option Std.Usize) = some (peers j).coordinate) := by
        simpa [hrl] using hsk
      have hfit' : (if some selfCoord = some (peers j).coordinate
          then (peers j).send_displacement.val else (peers j).receive_displacement.val) *
          extra_count.val + (peers j).receive_len.val * extra_count.val ≤ Usize.max := by
        by_cases hself : j.val = c t
        · have hce : selfCoord = (peers j).coordinate := (hsc.mpr hself).symm
          have hselfSize : recvSize PS PD t c j.val = sendSize PS PD t c j.val := by
            rw [hself]; unfold recvSize sendSize; rw [sendRegion_self]
          simp only [hce, ↓reduceIte, hsd, hrl, hselfSize]
          exact le_trans (send_peer_seg_le_sendLen PS PD t c extra_count.val j) hsendFit
        · have hce : selfCoord ≠ (peers j).coordinate := fun h => hself (hsc.mp h.symm)
          simp only [Option.some.injEq, hce, ↓reduceIte, hrd, hrl]
          exact le_trans (recv_peer_seg_le_recvLen PS PD t c extra_count.val j) hrecvFit
      rw [ite_eq_right hsk', ite_eq_left hfit'] at hspec
      obtain ⟨sl, hslEq, _, _, hst, hen⟩ := hspec
      rw [hslEq, extractSlice_ok_some]
      dsimp only
      rw [hen, hst, hrl]
      exact Nat.add_sub_cancel_left _ _
  unfold recvTailCursor
  rw [foldl_add_eq_sum, Nat.zero_add]
  have hmap : ((List.finRange (PS.parts t)).take k).map (recvTailAdvance peers selfCoord extra_count) =
      ((List.finRange (PS.parts t)).take k).map (fun j : Fin (PS.parts t) =>
        recvSize PS PD t c j.val * extra_count.val) := by
    exact List.map_congr_left fun j _ => hadv j
  rw [hmap, finRange_take_map_sum (fun i => recvSize PS PD t c i * extra_count.val) k hk]
  rw [← Finset.sum_mul]
  rfl

/-- `orderedRecvPosts` produces the exact rank-ordered list of non-self nonzero receive edges
with cursor-selected slices `[recvDisp * extra_count, recvDisp * extra_count + recvSize * extra_count)`. -/
theorem orderedRecvPosts_eq_coord {n M : ℕ} (PS PD : Pencil (n + 1) M) (t : Fin M)
    (c : Fin M → ℕ) (extra_count : Std.Usize)
    (peers : Fin (PS.parts t) → PeerSegment) (selfCoord : Std.Usize)
    (hpeers : ∀ j : Fin (PS.parts t),
      (peers j).send_len.val = sendSize PS PD t c j.val ∧
      (peers j).send_displacement.val = sendDisp PS PD t c j.val ∧
      (peers j).receive_len.val = recvSize PS PD t c j.val ∧
      (peers j).receive_displacement.val = recvDisp PS PD t c j.val ∧
      ((peers j).coordinate = selfCoord ↔ j.val = c t))
    (hsendFit : sendLen PS PD t c extra_count.val ≤ Usize.max)
    (hrecvFit : recvLen PS PD t c extra_count.val ≤ Usize.max) :
    orderedRecvPosts peers selfCoord extra_count =
      (List.finRange (PS.parts t)).filterMap fun j =>
        if j.val ≠ c t ∧ recvSize PS PD t c j.val * extra_count.val ≠ 0 then
          some (j, recvDisp PS PD t c j.val * extra_count.val,
                   recvDisp PS PD t c j.val * extra_count.val +
                     recvSize PS PD t c j.val * extra_count.val)
        else none := by
  unfold orderedRecvPosts
  congr 1
  funext j
  obtain ⟨hsl, hsd, hrl, hrd, hsc⟩ := hpeers j
  have hcur := recvTailCursor_eq PS PD t c extra_count peers selfCoord hpeers hsendFit hrecvFit
    j.val (Nat.le_of_lt j.isLt)
  have hspec := peer_transfer_slice_spec (peers j) false none (some selfCoord) extra_count
  dsimp only at hspec
  simp only [Bool.false_eq_true, ↓reduceIte, false_or, and_true] at hspec
  by_cases hsk : extra_count.val = 0 ∨ recvSize PS PD t c j.val = 0
  · have hsk' : extra_count.val = 0 ∨ (peers j).receive_len.val = 0 ∨
        (none : Option Std.Usize) = some (peers j).coordinate := by
      simpa [hrl] using hsk
    rw [ite_eq_left hsk'] at hspec
    rw [hspec, extractSlice_ok_none]
    have hm0 : recvSize PS PD t c j.val * extra_count.val = 0 := by
      rcases hsk with h0 | h0 <;> simp [h0]
    simp [hm0]
  · have hsk' : ¬ (extra_count.val = 0 ∨ (peers j).receive_len.val = 0 ∨
        (none : Option Std.Usize) = some (peers j).coordinate) := by
      simpa [hrl] using hsk
    have hmul : recvSize PS PD t c j.val * extra_count.val ≠ 0 :=
      Nat.mul_ne_zero (by tauto) (by tauto)
    by_cases hself : j.val = c t
    · have hce : selfCoord = (peers j).coordinate := (hsc.mpr hself).symm
      have hselfSize : recvSize PS PD t c j.val = sendSize PS PD t c j.val := by
        rw [hself]; unfold recvSize sendSize; rw [sendRegion_self]
      have hfit' : (if some selfCoord = some (peers j).coordinate
          then (peers j).send_displacement.val else (peers j).receive_displacement.val) *
          extra_count.val + (peers j).receive_len.val * extra_count.val ≤ Usize.max := by
        simp only [hce, ↓reduceIte, hsd, hrl, hselfSize]
        exact le_trans (send_peer_seg_le_sendLen PS PD t c extra_count.val j) hsendFit
      rw [ite_eq_right hsk', ite_eq_left hfit'] at hspec
      obtain ⟨sl, hslEq, huse, _, _, _⟩ := hspec
      rw [hslEq, extractSlice_ok_some]
      simp [huse, hce, hself]
    · have hce : selfCoord ≠ (peers j).coordinate := fun h => hself (hsc.mp h.symm)
      have hfit' : (if some selfCoord = some (peers j).coordinate
          then (peers j).send_displacement.val else (peers j).receive_displacement.val) *
          extra_count.val + (peers j).receive_len.val * extra_count.val ≤ Usize.max := by
        simp only [Option.some.injEq, hce, ↓reduceIte, hrd, hrl]
        exact le_trans (recv_peer_seg_le_recvLen PS PD t c extra_count.val j) hrecvFit
      rw [ite_eq_right hsk', ite_eq_left hfit'] at hspec
      obtain ⟨sl, hslEq, huse, _, hst, hen⟩ := hspec
      rw [hslEq, extractSlice_ok_some]
      simp only [Option.some.injEq, hce, ↓reduceIte] at huse hst hen
      have huseF : sl.use_send_source = false := by simpa using huse
      have hcnt : sl.segment_end.val - sl.segment_start.val =
          recvSize PS PD t c j.val * extra_count.val := by
        rw [hen, hst, hrl]; exact Nat.add_sub_cancel_left _ _
      simp [huseF, hcur, hcnt, hself, hmul, recvDisp]

/-- `orderedSendPosts` produces the exact rotated-order list (`from_self ++ before`) of non-self
nonzero send edges with slices `[sendDisp * extra_count, sendDisp * extra_count + sendSize * extra_count)`. -/
theorem orderedSendPosts_eq_coord {n M : ℕ} (PS PD : Pencil (n + 1) M) (t : Fin M)
    (c : Fin M → ℕ) (selfRank : ℕ) (extra_count : Std.Usize)
    (peers : Fin (PS.parts t) → PeerSegment) (selfCoord : Std.Usize)
    (hpeers : ∀ j : Fin (PS.parts t),
      (peers j).send_len.val = sendSize PS PD t c j.val ∧
      (peers j).send_displacement.val = sendDisp PS PD t c j.val ∧
      (peers j).receive_len.val = recvSize PS PD t c j.val ∧
      (peers j).receive_displacement.val = recvDisp PS PD t c j.val ∧
      ((peers j).coordinate = selfCoord ↔ j.val = c t))
    (hsendFit : sendLen PS PD t c extra_count.val ≤ Usize.max) :
    orderedSendPosts peers selfRank selfCoord extra_count =
      (rotatedPeerOrder (PS.parts t) selfRank).filterMap fun j =>
        if j.val ≠ c t ∧ sendSize PS PD t c j.val * extra_count.val ≠ 0 then
          some (j, sendDisp PS PD t c j.val * extra_count.val,
                   sendDisp PS PD t c j.val * extra_count.val +
                     sendSize PS PD t c j.val * extra_count.val)
        else none := by
  unfold orderedSendPosts
  congr 1
  funext j
  obtain ⟨hsl, hsd, _, _, hsc⟩ := hpeers j
  have hspec := peer_transfer_slice_spec (peers j) true (some selfCoord) none extra_count
  dsimp only at hspec
  simp only [↓reduceIte, true_or, Bool.true_eq_false, and_false] at hspec
  by_cases hsk : extra_count.val = 0 ∨ sendSize PS PD t c j.val = 0 ∨ j.val = c t
  · have hsk' : extra_count.val = 0 ∨ (peers j).send_len.val = 0 ∨
        some selfCoord = some (peers j).coordinate := by
      simpa [hsl, Option.some.injEq, eq_comm (a := selfCoord), hsc] using hsk
    rw [ite_eq_left hsk'] at hspec
    rw [hspec, extractSlice_ok_none]
    have hnot : ¬ (j.val ≠ c t ∧ sendSize PS PD t c j.val * extra_count.val ≠ 0) := by
      rcases hsk with h0 | h0 | h0 <;> simp [h0]
    exact (ite_eq_right hnot).symm
  · have hsk' : ¬ (extra_count.val = 0 ∨ (peers j).send_len.val = 0 ∨
        some selfCoord = some (peers j).coordinate) := by
      simpa [hsl, Option.some.injEq, eq_comm (a := selfCoord), hsc] using hsk
    have hfit' : (peers j).send_displacement.val * extra_count.val +
        (peers j).send_len.val * extra_count.val ≤ Usize.max := by
      rw [hsd, hsl]
      exact le_trans (send_peer_seg_le_sendLen PS PD t c extra_count.val j) hsendFit
    rw [ite_eq_right hsk', ite_eq_left hfit'] at hspec
    obtain ⟨sl, hslEq, _, _, hst, hen⟩ := hspec
    rw [hslEq, extractSlice_ok_some]
    have hne : j.val ≠ c t := by tauto
    have hmul : sendSize PS PD t c j.val * extra_count.val ≠ 0 :=
      Nat.mul_ne_zero (by tauto) (by tauto)
    simp [hne, hmul, hst, hen, hsd, hsl]

/-! ## `TransposeExecution.plan` (`execute_point_to_point_exchange_core` post loops) -/

/-- **`TransposeExecution.plan`** (`PointToPointTransposePlan::execute_views`):
on the changed-axis subcommunicator (`subSem : MpiSemantics (PS.parts t)`), `peer_transfer_slice`
decides every outgoing send edge `(plan ...).edge r j` and every incoming receive edge
`(plan ...).edge (F.peer r j) (F.index r)` (when `RankIsCoord lookup` and subcommunicator
embedding `embeds` hold), gives the exact non-self slice bounds passed to `immediate_send_with_tag`
and `immediate_receive_into_with_tag`, proves the `receive_tail.split_at_mut` cursor selects each
proved receive slice and consumes `recvLen`, and proves the exact rank-ordered receive post list
and rotated send post list (`from_self ++ before`). -/
theorem plan_final {n M k : ℕ} (PS PD : Pencil (n + 1) M) (t : Fin M)
    (_subSem : MpiSemantics (PS.parts t))
    (F : PencilSpec.Algorithm.Array.P2pOverlap.Model.Fibres k (PS.parts t))
    (coords : Fin k → Fin M → ℕ) (lookup : Fin (PS.parts t) → ℕ)
    (rankIsCoord : RankIsCoord lookup)
    (preflight reserved : Fin k → Bool)
    (r : Fin k) (extra_count : Std.Usize)
    (peers : Fin (PS.parts t) → PeerSegment) (selfCoord : Std.Usize)
    (hpeers : ∀ j : Fin (PS.parts t),
      (peers j).send_len.val = sendSize PS PD t (coords r) (lookup j) ∧
      (peers j).send_displacement.val = sendDisp PS PD t (coords r) (lookup j) ∧
      (peers j).receive_len.val = recvSize PS PD t (coords r) (lookup j) ∧
      (peers j).receive_displacement.val = recvDisp PS PD t (coords r) (lookup j) ∧
      ((peers j).coordinate = selfCoord ↔ lookup j = coords r t))
    (hsendFit : sendLen PS PD t (coords r) extra_count.val ≤ Usize.max)
    (hrecvFit : recvLen PS PD t (coords r) extra_count.val ≤ Usize.max) :
    let P := PencilSpec.Algorithm.Array.TransposeExecution.plan PS PD t extra_count.val F coords
      lookup preflight reserved
    (∀ j : Fin (PS.parts t),
      if P.edge r j then
        ∃ sl, peer_transfer_slice (peers j) true (some selfCoord) none extra_count =
            ok (.Ok (some sl)) ∧
          sl.spatial_len.val = sendSize PS PD t (coords r) (lookup j) ∧
          sl.segment_start.val = sendDisp PS PD t (coords r) (lookup j) * extra_count.val ∧
          sl.segment_end.val = sendDisp PS PD t (coords r) (lookup j) * extra_count.val +
            sendSize PS PD t (coords r) (lookup j) * extra_count.val
      else
        peer_transfer_slice (peers j) true (some selfCoord) none extra_count = ok (.Ok none)) ∧
    orderedSendPosts peers (F.index r).val selfCoord extra_count =
      (rotatedPeerOrder (PS.parts t) (F.index r).val).filterMap (fun j =>
        if P.edge r j then
          some (j, sendDisp PS PD t (coords r) (lookup j) * extra_count.val,
                   sendDisp PS PD t (coords r) (lookup j) * extra_count.val +
                     sendSize PS PD t (coords r) (lookup j) * extra_count.val)
        else none) ∧
    (∀ j : Fin (PS.parts t),
      recvTailCursor peers selfCoord extra_count j.val =
        recvDisp PS PD t (coords r) (lookup j) * extra_count.val) ∧
    recvTailCursor peers selfCoord extra_count (PS.parts t) =
      recvLen PS PD t (coords r) extra_count.val ∧
    ((∀ j : Fin (PS.parts t), coords (F.peer r j) = Function.update (coords r) t (lookup j)) →
      (∀ j : Fin (PS.parts t),
        if P.edge (F.peer r j) (F.index r) then
          ∃ sl, peer_transfer_slice (peers j) false none (some selfCoord) extra_count =
              ok (.Ok (some sl)) ∧
            sl.use_send_source = false ∧
            sl.spatial_len.val = recvSize PS PD t (coords r) (lookup j) ∧
            sl.segment_start.val = recvDisp PS PD t (coords r) (lookup j) * extra_count.val ∧
            sl.segment_end.val = recvDisp PS PD t (coords r) (lookup j) * extra_count.val +
              recvSize PS PD t (coords r) (lookup j) * extra_count.val
        else
          peer_transfer_slice (peers j) false none (some selfCoord) extra_count = ok (.Ok none) ∨
          ∃ sl, peer_transfer_slice (peers j) false none (some selfCoord) extra_count =
              ok (.Ok (some sl)) ∧ sl.use_send_source = true) ∧
      orderedRecvPosts peers selfCoord extra_count =
        (List.finRange (PS.parts t)).filterMap (fun j =>
          if P.edge (F.peer r j) (F.index r) then
            some (j, recvDisp PS PD t (coords r) (lookup j) * extra_count.val,
                     recvDisp PS PD t (coords r) (lookup j) * extra_count.val +
                       recvSize PS PD t (coords r) (lookup j) * extra_count.val)
          else none)) := by
  intro P
  have hpeers' : ∀ j : Fin (PS.parts t),
      (peers j).send_len.val = sendSize PS PD t (coords r) j.val ∧
      (peers j).send_displacement.val = sendDisp PS PD t (coords r) j.val ∧
      (peers j).receive_len.val = recvSize PS PD t (coords r) j.val ∧
      (peers j).receive_displacement.val = recvDisp PS PD t (coords r) j.val ∧
      ((peers j).coordinate = selfCoord ↔ j.val = coords r t) := by
    intro j
    simpa only [rankIsCoord j] using hpeers j
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro j
    have hspec := peer_transfer_slice_spec (peers j) true (some selfCoord) none extra_count
    dsimp only at hspec
    simp only [↓reduceIte, true_or, Bool.true_eq_false, and_false] at hspec
    obtain ⟨hsl, hsd, _, _, hsc⟩ := hpeers j
    have hedge : P.edge r j = true ↔
        (lookup j ≠ coords r t ∧ sendSize PS PD t (coords r) (lookup j) * extra_count.val ≠ 0) := by
      simp only [P, PencilSpec.Algorithm.Array.TransposeExecution.plan, Bool.and_eq_true,
        decide_eq_true_eq]
    have hfit : sendDisp PS PD t (coords r) (lookup j) * extra_count.val +
        sendSize PS PD t (coords r) (lookup j) * extra_count.val ≤ Usize.max := by
      rw [rankIsCoord j]
      exact le_trans (send_peer_seg_le_sendLen PS PD t (coords r) extra_count.val j) hsendFit
    by_cases he : P.edge r j = true
    · rw [ite_eq_left he]
      obtain ⟨hne, hmul⟩ := hedge.mp he
      have hex0 : extra_count.val ≠ 0 := right_ne_zero_of_mul hmul
      have hsz0 : sendSize PS PD t (coords r) (lookup j) ≠ 0 := left_ne_zero_of_mul hmul
      have hsk' : ¬ (extra_count.val = 0 ∨ (peers j).send_len.val = 0 ∨
          some selfCoord = some (peers j).coordinate) := by
        simp only [hsl, Option.some.injEq, eq_comm (a := selfCoord), hsc]; tauto
      have hfit' : (peers j).send_displacement.val * extra_count.val +
          (peers j).send_len.val * extra_count.val ≤ Usize.max := by
        simpa [hsl, hsd] using hfit
      rw [ite_eq_right hsk', ite_eq_left hfit'] at hspec
      obtain ⟨sl, hslEq, _, hsp, hst, hen⟩ := hspec
      exact ⟨sl, hslEq, by rw [hsp, hsl], by rw [hst, hsd], by rw [hen, hsd, hsl]⟩
    · rw [ite_eq_right he]
      have hnot : ¬ (lookup j ≠ coords r t ∧
          sendSize PS PD t (coords r) (lookup j) * extra_count.val ≠ 0) := mt hedge.mpr he
      have hsk' : extra_count.val = 0 ∨ (peers j).send_len.val = 0 ∨
          some selfCoord = some (peers j).coordinate := by
        simp only [hsl, Option.some.injEq, eq_comm (a := selfCoord), hsc]
        by_cases h1 : lookup j = coords r t
        · exact Or.inr (Or.inr h1)
        · have hm0 : sendSize PS PD t (coords r) (lookup j) * extra_count.val = 0 := by
            by_contra hm; exact hnot ⟨h1, hm⟩
          rcases Nat.mul_eq_zero.mp hm0 with h2 | h3
          · exact Or.inr (Or.inl h2)
          · exact Or.inl h3
      rw [ite_eq_left hsk'] at hspec
      exact hspec
  · rw [orderedSendPosts_eq_coord PS PD t (coords r) (F.index r).val extra_count peers selfCoord
      hpeers' hsendFit]
    congr 1
    funext j
    simp only [P, PencilSpec.Algorithm.Array.TransposeExecution.plan, rankIsCoord j,
      Bool.and_eq_true, decide_eq_true_eq]
  · intro j
    rw [recvTailCursor_eq PS PD t (coords r) extra_count peers selfCoord hpeers' hsendFit hrecvFit
      j.val (Nat.le_of_lt j.isLt), rankIsCoord j]
    rfl
  · rw [recvTailCursor_eq PS PD t (coords r) extra_count peers selfCoord hpeers' hsendFit hrecvFit
      (PS.parts t) (Nat.le_refl _)]
    rfl
  · intro hembeds
    have hself : lookup (F.index r) = coords r t := by
      have h := congrFun (hembeds (F.index r)) t
      rwa [F.peer_index, Function.update_self, eq_comm] at h
    have hedgeRecv : ∀ j : Fin (PS.parts t),
        P.edge (F.peer r j) (F.index r) = true ↔
          (j.val ≠ coords r t ∧ recvSize PS PD t (coords r) j.val * extra_count.val ≠ 0) := by
      intro j
      have hpeerCoord : coords (F.peer r j) t = lookup j := by
        rw [hembeds j, Function.update_self]
      have hreg : sendRegion PS PD t (coords (F.peer r j)) (lookup (F.index r)) =
          recvRegion PS PD t (coords r) (lookup j) := by
        rw [hembeds j, hself]
        exact sendRegion_of_recv PS PD t (coords r) (lookup j)
      have hszEq : sendSize PS PD t (coords (F.peer r j)) (coords r t) =
          recvSize PS PD t (coords r) (lookup j) := by
        unfold sendSize recvSize
        rw [hself] at hreg
        rw [hreg]
      simp only [P, PencilSpec.Algorithm.Array.TransposeExecution.plan, Bool.and_eq_true,
        decide_eq_true_eq, hself, hpeerCoord, hszEq, rankIsCoord j, ne_comm]
    refine ⟨fun j => ?_, ?_⟩
    · have hedge : P.edge (F.peer r j) (F.index r) = true ↔
          (lookup j ≠ coords r t ∧ recvSize PS PD t (coords r) (lookup j) * extra_count.val ≠ 0) := by
        simpa only [rankIsCoord j] using hedgeRecv j
      have hspec := peer_transfer_slice_spec (peers j) false none (some selfCoord) extra_count
      dsimp only at hspec
      simp only [Bool.false_eq_true, ↓reduceIte, false_or, and_true] at hspec
      obtain ⟨hsl, hsd, hrl, hrd, hsc⟩ := hpeers j
      by_cases he : P.edge (F.peer r j) (F.index r) = true
      · rw [ite_eq_left he]
        obtain ⟨hne, hmul⟩ := hedge.mp he
        have hex0 : extra_count.val ≠ 0 := right_ne_zero_of_mul hmul
        have hsz0 : recvSize PS PD t (coords r) (lookup j) ≠ 0 := left_ne_zero_of_mul hmul
        have hsk' : ¬ (extra_count.val = 0 ∨ (peers j).receive_len.val = 0 ∨
            (none : Option Std.Usize) = some (peers j).coordinate) := by
          simp only [hrl]; tauto
        have hce : selfCoord ≠ (peers j).coordinate := fun h => hne (hsc.mp h.symm)
        have hfit' : (if some selfCoord = some (peers j).coordinate
            then (peers j).send_displacement.val else (peers j).receive_displacement.val) *
            extra_count.val + (peers j).receive_len.val * extra_count.val ≤ Usize.max := by
          simp only [Option.some.injEq, hce, ↓reduceIte, hrd, hrl, rankIsCoord j]
          exact le_trans (recv_peer_seg_le_recvLen PS PD t (coords r) extra_count.val j) hrecvFit
        rw [ite_eq_right hsk', ite_eq_left hfit'] at hspec
        obtain ⟨sl, hslEq, huse, hsp, hst, hen⟩ := hspec
        simp only [Option.some.injEq, hce, ↓reduceIte] at huse hst hen
        exact ⟨sl, hslEq, by simpa using huse, by rw [hsp, hrl], by rw [hst, hrd], by rw [hen, hrd, hrl]⟩
      · rw [ite_eq_right he]
        by_cases hsk : extra_count.val = 0 ∨ recvSize PS PD t (coords r) (lookup j) = 0
        · left
          have hsk' : extra_count.val = 0 ∨ (peers j).receive_len.val = 0 ∨
              (none : Option Std.Usize) = some (peers j).coordinate := by
            simpa [hrl] using hsk
          rw [ite_eq_left hsk'] at hspec
          exact hspec
        · right
          have hselfJ : lookup j = coords r t := by
            by_contra hne
            exact he (hedge.mpr ⟨hne, Nat.mul_ne_zero (by tauto) (by tauto)⟩)
          have hce : selfCoord = (peers j).coordinate := (hsc.mpr hselfJ).symm
          have hsk' : ¬ (extra_count.val = 0 ∨ (peers j).receive_len.val = 0 ∨
              (none : Option Std.Usize) = some (peers j).coordinate) := by
            simpa [hrl] using hsk
          have hselfSize : recvSize PS PD t (coords r) j.val =
              sendSize PS PD t (coords r) j.val := by
            have hj : j.val = coords r t := (rankIsCoord j).symm.trans hselfJ
            rw [hj]; unfold recvSize sendSize; rw [sendRegion_self]
          have hfit' : (if some selfCoord = some (peers j).coordinate
              then (peers j).send_displacement.val else (peers j).receive_displacement.val) *
              extra_count.val + (peers j).receive_len.val * extra_count.val ≤ Usize.max := by
            simp only [hce, ↓reduceIte, hsd, hrl, rankIsCoord j, hselfSize]
            exact le_trans (send_peer_seg_le_sendLen PS PD t (coords r) extra_count.val j) hsendFit
          rw [ite_eq_right hsk', ite_eq_left hfit'] at hspec
          obtain ⟨sl, hslEq, huse, _, _, _⟩ := hspec
          exact ⟨sl, hslEq, by simp [huse, hce]⟩
    · rw [orderedRecvPosts_eq_coord PS PD t (coords r) extra_count peers selfCoord hpeers'
        hsendFit hrecvFit]
      congr 1
      funext j
      by_cases he : P.edge (F.peer r j) (F.index r) = true
      · have hc := (hedgeRecv j).mp he
        rw [ite_eq_left hc, ite_eq_left he, rankIsCoord j]
      · have hc : ¬ (j.val ≠ coords r t ∧ recvSize PS PD t (coords r) j.val * extra_count.val ≠ 0) :=
          mt (hedgeRecv j).mpr he
        rw [ite_eq_right hc, ite_eq_right he]

/-! ## Four-way identity of `TransposeExchange` values at every destination slot -/

private theorem unpackFrom_eq_all_four {n M : ℕ} {α : Type}
    (PS PD : Pencil (n + 1) M) (t : Fin M) (h : DecompChange PS PD t)
    (c : Fin M → ℕ) (hc : PD.Valid c) (extra : ℕ) (src : (Fin M → ℕ) → ℕ → α)
    (before : ℕ → α) (fallback : α)
    (slot : ℕ) (hlt : slot < (PD.layout c).localLen * extra) :
    let hct := valid_of_change h hc t
    let wr := unpackWriter PS PD t h c hc extra slot hlt
    let hwr := (unpackWriter_spec PS PD t h c hc extra slot hlt).1
    let u := unpackFrom PS PD t h extra c hc (selfCopy PS src c)
      (exchangedBuffer PS PD t c hct extra src) before slot
    u = exchangedBuffer PS PD t c hct extra src (unpackIndex PS PD t c extra wr.1 wr.2.1 wr.2.2 hwr) ∧
    u = unpackSlot PS PD t c hct extra src wr.1 wr.2.1 wr.2.2 hwr ∧
    u = distributedDstBuf PS PD t h extra src fallback c slot ∧
    u = skipSelfDstBuf PS PD t h extra src fallback c slot := by
  intro hct wr hwr u
  have hu_skip : u = skipSelfDstBuf PS PD t h extra src fallback c slot := by
    unfold u unpackFrom skipSelfDstBuf skipSelfAt unpackSlot selfCopy
    rw [dite_eq_left hc, dite_eq_left hlt, dite_eq_left hlt]
  have hskip_eq_unpack :
      skipSelfAt PS PD t c hct extra wr hwr src =
      unpackSlot PS PD t c hct extra src wr.1 wr.2.1 wr.2.2 hwr := by
    by_cases hself : wr.1.val = c t
    · rw [skipSelfAt_self PS PD t c hct extra wr hwr src hself,
          unpackSlot_value PS PD t c hct extra src wr.1 wr.2.1 wr.2.2 hwr,
          hself, Function.update_eq_self]
      rfl
    · exact skipSelfAt_peer PS PD t c hct extra wr hwr src hself
  have hdist_eq : distributedDstBuf PS PD t h extra src fallback c slot =
      unpackSlot PS PD t c hct extra src wr.1 wr.2.1 wr.2.2 hwr := by
    unfold distributedDstBuf
    rw [dite_eq_left hc, dite_eq_left hlt]
  have hskip_eq : skipSelfDstBuf PS PD t h extra src fallback c slot =
      skipSelfAt PS PD t c hct extra wr hwr src := by
    unfold skipSelfDstBuf
    rw [dite_eq_left hc, dite_eq_left hlt]
  have hu_unpack : u = unpackSlot PS PD t c hct extra src wr.1 wr.2.1 wr.2.2 hwr :=
    hu_skip.trans (hskip_eq.trans hskip_eq_unpack)
  exact ⟨hu_unpack, hu_unpack, hu_unpack.trans hdist_eq.symm, hu_skip⟩

/-! ## End-to-end `PointToPointTransposePlan::execute_views` payload composition -/

/-- Shared end-to-end pack (`skip_self = true`) -> `subSem.p2pRecv` -> `unpack_views`
(`Serial` and parallel `Exec` slab-split) core theorem used by all four `TransposeExchange` finals. -/
private theorem p2p_views_end_to_end {n M : ℕ} {α : Type} {inst : core.marker.Copy α}
    (PS PD : Pencil (n + 1) M) (t : Fin M) (h : DecompChange PS PD t)
    (subSem : MpiSemantics (PS.parts t))
    (w : Equiv.Perm (Fin (n + 1))) (c : Fin M → ℕ) (hc : PD.Valid c)
    (extra_count : Std.Usize) (src_local_len : Fin (PS.parts t) → Std.Usize)
    (dst_local_len : Std.Usize) (self_ranges : Slice AxisRange)
    (peers : Fin (PS.parts t) → Fin (PS.parts t) → PeerSegment)
    (selfCoord : Fin (PS.parts t) → Std.Usize)
    (src : (Fin M → ℕ) → ℕ → α) (before : ℕ → α)
    (hstarts : starts self_ranges = List.ofFn (sendRegion PS PD t c (c t)).lo)
    (hends : ends self_ranges = List.ofFn (sendRegion PS PD t c (c t)).hi)
    (hszFit : (sendRegion PS PD t c (c t)).size ≤ Usize.max)
    (hsrcLoc : ∀ j : Fin (PS.parts t),
      (src_local_len j).val = (PS.layout (Function.update c t j.val)).localLen)
    (hdstLoc : dst_local_len.val = (PD.layout c).localLen)
    (hpeers : ∀ (j k : Fin (PS.parts t)),
      let cj := Function.update c t j.val
      (peers j k).send_len.val = sendSize PS PD t cj k.val ∧
      (peers j k).send_displacement.val = sendDisp PS PD t cj k.val ∧
      (peers j k).receive_len.val = recvSize PS PD t cj k.val ∧
      (peers j k).receive_displacement.val = recvDisp PS PD t cj k.val ∧
      ((peers j k).coordinate = selfCoord j ↔ k.val = j.val))
    (hsendFit : ∀ j : Fin (PS.parts t),
      sendLen PS PD t (Function.update c t j.val) extra_count.val ≤ Usize.max)
    (hsrcFit : ∀ j : Fin (PS.parts t),
      (PS.layout (Function.update c t j.val)).localLen * extra_count.val ≤ Usize.max)
    (hdstFit : (PD.layout c).localLen * extra_count.val ≤ Usize.max)
    (hrecvFit : recvLen PS PD t c extra_count.val ≤ Usize.max)
    (srcBuf : Fin (PS.parts t) → List α)
    (sendBufSeq : Fin (PS.parts t) → Fin (PS.parts t + 1) → List α)
    (sendSlices : Fin (PS.parts t) → Fin (PS.parts t) → List α)
    (recvBefore recvAfter dstBefore dstAfterSelf : List α)
    (dstBuf : Fin (PS.parts t + 1) → List α)
    (hsrcBufLen : ∀ j : Fin (PS.parts t),
      (PS.layout (Function.update c t j.val)).localLen * extra_count.val ≤ (srcBuf j).length)
    (hsrcBufVal : ∀ j : Fin (PS.parts t),
      ∀ i < (PS.layout (Function.update c t j.val)).localLen * extra_count.val,
        (srcBuf j)[i]? = some (src (Function.update c t j.val) i))
    (hsendBufLen : ∀ (j k : Fin (PS.parts t)),
      sendLen PS PD t (Function.update c t j.val) extra_count.val ≤ (sendBufSeq j k.castSucc).length)
    (hpackSteps : ∀ (j k : Fin (PS.parts t)),
      (peer_transfer_slice (peers j k) true (some (selfCoord j)) none extra_count = ok (.Ok none) →
        sendBufSeq j k.succ = sendBufSeq j k.castSucc) ∧
      (∀ sl, peer_transfer_slice (peers j k) true (some (selfCoord j)) none extra_count =
          ok (.Ok (some sl)) →
        ∃ (inp : PackPeerInputs n), inp.Valid PS PD t w (Function.update c t j.val) k ∧
          (∀ x, x < sl.segment_start.val ∨ sl.segment_end.val ≤ x →
            (sendBufSeq j k.succ)[x]? = (sendBufSeq j k.castSucc)[x]?) ∧
          ∀ (batch : Std.Usize), batch.val < extra_count.val →
            ∀ b, batch_block_bounds batch 0#usize (src_local_len j) batch sl.segment_start
              sl.spatial_len = ok (.Ok b) →
            ∀ (src_s dst_s : Slice α),
              src_s.length = (PS.layout (Function.update c t j.val)).localLen →
              dst_s.length = sl.spatial_len.val →
              (∀ i < src_s.length, src_s.val[i]? = (srcBuf j)[b.src_start.val + i]?) →
              (∀ i < dst_s.length, dst_s.val[i]? = (sendBufSeq j k.castSucc)[b.dst_start.val + i]?) →
              ∀ c1 c2 dst',
                copy_region inst inp.extent inp.outer_len false inp.start
                  inp.rs inp.stride inp.sc true 0#usize 1#usize
                  inp.stride inp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                ∀ i < sl.spatial_len.val, (sendBufSeq j k.succ)[b.dst_start.val + i]? = dst'.val[i]?))
    (hsliceSend : ∀ (j k : Fin (PS.parts t)) (sl : PeerTransferSlice),
      peer_transfer_slice (peers j k) true (some (selfCoord j)) none extra_count =
        ok (.Ok (some sl)) →
      ∀ off < sl.segment_end.val - sl.segment_start.val,
        (sendSlices j k)[off]? = (sendBufSeq j (Fin.last (PS.parts t)))[sl.segment_start.val + off]?)
    (hrecvLen : recvLen PS PD t c extra_count.val ≤ recvAfter.length)
    (hsliceRecv : ∀ (j : Fin (PS.parts t)) (sl : PeerTransferSlice),
      peer_transfer_slice (peers ⟨c t, valid_of_change h hc t⟩ j) false none
        (some (selfCoord ⟨c t, valid_of_change h hc t⟩)) extra_count = ok (.Ok (some sl)) →
      sl.use_send_source = false →
      ∀ off < sl.segment_end.val - sl.segment_start.val,
        recvAfter[sl.segment_start.val + off]? =
          (subSem.p2pRecv sendSlices ⟨c t, valid_of_change h hc t⟩ j)[off]?)
    (hrecvPres : ∀ x,
      (∀ (j : Fin (PS.parts t)) (sl : PeerTransferSlice),
        peer_transfer_slice (peers ⟨c t, valid_of_change h hc t⟩ j) false none
          (some (selfCoord ⟨c t, valid_of_change h hc t⟩)) extra_count = ok (.Ok (some sl)) →
        sl.use_send_source = false →
        x < sl.segment_start.val ∨ sl.segment_end.val ≤ x) →
      recvAfter[x]? = recvBefore[x]?)
    (hdst0 : dstBuf 0 = dstAfterSelf)
    (hdstBeforeLen : (PD.layout c).localLen * extra_count.val ≤ dstBefore.length)
    (hdstBeforeVal : ∀ x < dstBefore.length, dstBefore[x]? = some (before x))
    (hdstBufLen : ∀ j : Fin (PS.parts t),
      (PD.layout c).localLen * extra_count.val ≤ (dstBuf j.castSucc).length)
    (hselfZero : extra_count.val = 0 → dstAfterSelf = dstBefore)
    (hselfStep : ∀ spU, 0 < extra_count.val → region_spatial_len self_ranges = ok (.Ok spU) →
      (spU.val = 0 → dstAfterSelf = dstBefore) ∧
      (0 < spU.val →
        ∃ (selfInp : SelfCopyInputs n), selfInp.Valid PS PD t c ∧
          (((∀ x, (PD.layout c).localLen * extra_count.val ≤ x →
              dstAfterSelf[x]? = dstBefore[x]?) ∧
            ∃ chunks : List (ℕ × ℕ),
              CoversSlabs extra_count.val chunks ∧
              ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                ∀ (src_batch dst_batch : Std.Usize),
                  src_batch.val = ch.1 + i → dst_batch.val = i →
                  ∀ b, batch_block_bounds src_batch 0#usize (src_local_len ⟨c t, valid_of_change h hc t⟩)
                    dst_batch 0#usize dst_local_len = ok (.Ok b) →
                  ∀ (src_s dst_s : Slice α),
                    src_s.length = (PS.layout c).localLen → dst_s.length = (PD.layout c).localLen →
                    (∀ i < src_s.length, src_s.val[i]? = (srcBuf ⟨c t, valid_of_change h hc t⟩)[b.src_start.val + i]?) →
                    (∀ y < dst_s.length, dst_s.val[y]? =
                      dstBefore[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]?) →
                    ∀ c1 c2 dst',
                      copy_region inst selfInp.extent selfInp.outer_len false selfInp.sstart selfInp.srs
                        selfInp.sstride selfInp.sc false selfInp.dstart selfInp.drs selfInp.dstride
                        selfInp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                      ∀ y < (PD.layout c).localLen,
                        dstAfterSelf[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]? = dst'.val[y]?)
          ∨
          (extra_count.val = 1 ∧
            (∀ x, (PD.layout c).localLen ≤ x → dstAfterSelf[x]? = dstBefore[x]?) ∧
            ∃ split, select_slab_split selfInp.extent selfInp.dstride selfInp.dstart =
                ok (.Ok (some split)) ∧
            ∀ b, batch_block_bounds 0#usize 0#usize (src_local_len ⟨c t, valid_of_change h hc t⟩)
              0#usize 0#usize dst_local_len = ok (.Ok b) →
            ∀ (ax : Fin (n + 1)), split.axis.val = ax.val →
            ∃ slabs : List (ℕ × ℕ),
              CoversSlabs ((sendRegion PS PD t c (c t)).ext ax) slabs ∧
              (∀ x < (PD.layout c).localLen,
                x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                dstAfterSelf[x]? = dstBefore[x]?) ∧
              ∀ (src_s dst_s : Slice α),
                src_s.length = (PS.layout c).localLen → dst_s.length = (PD.layout c).localLen →
                (∀ i < src_s.length, src_s.val[i]? = (srcBuf ⟨c t, valid_of_change h hc t⟩)[i]?) →
                (∀ y < dst_s.length, dst_s.val[y]? = dstBefore[y]?) →
                ∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice α),
                  first.val = s.1 → count.val = s.2 →
                  base.val = split.dst_start.val + s.1 * split.slab.val →
                  part.length = s.2 * split.slab.val →
                  (∀ y < part.length, part.val[y]? = dst_s.val[base.val + y]?) →
                  ∀ ssum sext dsum dext c1 c2 part',
                    slab_walk selfInp.extent selfInp.sstride selfInp.sstart selfInp.outer_len
                      selfInp.run_len selfInp.srs selfInp.smax split.axis first count 0#usize =
                      ok (.Ok ssum, sext) →
                    slab_walk selfInp.extent selfInp.dstride selfInp.dstart selfInp.outer_len
                      selfInp.run_len selfInp.drs selfInp.dmax split.axis first count base =
                      ok (.Ok dsum, dext) →
                    copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride selfInp.sstride
                      selfInp.sc false dsum.start dsum.run_stride selfInp.dstride selfInp.dc src_s part =
                      ok (.Ok (), c1, c2, part') →
                    ∀ y < part.length, dstAfterSelf[base.val + y]? = part'.val[y]?))))
    (hunpackSteps : ∀ j : Fin (PS.parts t),
      (peer_transfer_slice (peers ⟨c t, valid_of_change h hc t⟩ j) false
          (some (selfCoord ⟨c t, valid_of_change h hc t⟩)) none extra_count = ok (.Ok none) →
        dstBuf j.succ = dstBuf j.castSucc) ∧
      (∀ sl, peer_transfer_slice (peers ⟨c t, valid_of_change h hc t⟩ j) false
          (some (selfCoord ⟨c t, valid_of_change h hc t⟩)) none extra_count = ok (.Ok (some sl)) →
        ∃ (peerInp : UnpackPeerInputs n), peerInp.Valid PS PD t w c j ∧
          (((∀ x, (PD.layout c).localLen * extra_count.val ≤ x →
              (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
            ∃ chunks : List (ℕ × ℕ),
              CoversSlabs extra_count.val chunks ∧
              ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                ∀ (src_batch dst_batch : Std.Usize),
                  src_batch.val = ch.1 + i → dst_batch.val = i →
                  ∀ b, batch_block_bounds src_batch sl.segment_start sl.spatial_len dst_batch 0#usize
                    dst_local_len = ok (.Ok b) →
                  ∀ (src_s dst_s : Slice α),
                    src_s.length = sl.spatial_len.val → dst_s.length = (PD.layout c).localLen →
                    (∀ s < src_s.length, src_s.val[s]? = recvAfter[b.src_start.val + s]?) →
                    (∀ y < dst_s.length, dst_s.val[y]? =
                      (dstBuf j.castSucc)[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]?) →
                    ∀ c1 c2 dst',
                      copy_region inst peerInp.extent peerInp.outer_len true peerInp.start
                        peerInp.rs peerInp.stride peerInp.sc false peerInp.start
                        peerInp.rs peerInp.stride peerInp.dc src_s dst_s =
                        ok (.Ok (), c1, c2, dst') →
                      ∀ y < (PD.layout c).localLen,
                        (dstBuf j.succ)[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]? = dst'.val[y]?)
          ∨
          (extra_count.val = 1 ∧
            (∀ x, (PD.layout c).localLen ≤ x → (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
            ∃ split, select_slab_split peerInp.extent peerInp.stride peerInp.start =
                ok (.Ok (some split)) ∧
            ∀ b, batch_block_bounds 0#usize sl.segment_start sl.spatial_len 0#usize 0#usize
              dst_local_len = ok (.Ok b) →
            ∀ pmax pstride, packed_walk_strides peerInp.extent peerInp.pstride_buf =
              ok (.Ok pmax, pstride) →
            ∀ (ax : Fin (n + 1)), split.axis.val = ax.val →
            ∃ slabs : List (ℕ × ℕ),
              CoversSlabs ((permuteRegion w (recvRegion PS PD t c j.val)).ext ax) slabs ∧
              (∀ x < (PD.layout c).localLen,
                x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
              ∀ (src_s dst_s : Slice α),
                src_s.length = sl.spatial_len.val → dst_s.length = (PD.layout c).localLen →
                (∀ s < src_s.length, src_s.val[s]? = recvAfter[b.src_start.val + s]?) →
                (∀ y < dst_s.length, dst_s.val[y]? = (dstBuf j.castSucc)[y]?) →
                ∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice α),
                  first.val = s.1 → count.val = s.2 →
                  base.val = split.dst_start.val + s.1 * split.slab.val →
                  part.length = s.2 * split.slab.val →
                  (∀ y < part.length, part.val[y]? = dst_s.val[base.val + y]?) →
                  ∀ ssum sext dsum dext c1 c2 part',
                    slab_walk peerInp.extent pstride 0#usize peerInp.outer_len
                      peerInp.run_len 1#usize pmax split.axis first count 0#usize =
                      ok (.Ok ssum, sext) →
                    slab_walk peerInp.extent peerInp.stride peerInp.start peerInp.outer_len
                      peerInp.run_len peerInp.rs peerInp.max_off split.axis first count base =
                      ok (.Ok dsum, dext) →
                    copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride pstride
                      peerInp.sc false dsum.start dsum.run_stride peerInp.stride peerInp.dc src_s part =
                      ok (.Ok (), c1, c2, part') →
                    ∀ y < part.length, (dstBuf j.succ)[base.val + y]? = part'.val[y]?)))) :
    let hct := valid_of_change h hc t
    (∀ i : Fin (recvLen PS PD t c extra_count.val),
      ((PeerSlot.peerEquiv (PS.parts t) extra_count.val (recvSize PS PD t c)).symm i).1.val ≠ c t →
      recvAfter[(wireRecvEquiv PS PD t w c extra_count.val i).val]? =
        some (exchangedBuffer PS PD t c hct extra_count.val src i)) ∧
    (∀ slot < (PD.layout c).localLen * extra_count.val,
      (dstBuf (Fin.last (PS.parts t)))[slot]? =
        some (unpackFrom PS PD t h extra_count.val c hc (selfCopy PS src c)
          (exchangedBuffer PS PD t c hct extra_count.val src) before slot)) ∧
    (∀ x, (PD.layout c).localLen * extra_count.val ≤ x →
      (dstBuf (Fin.last (PS.parts t)))[x]? = dstBefore[x]?) := by
  intro hct
  let rIdx : Fin (PS.parts t) := ⟨c t, hct⟩
  have hcr : Function.update c t rIdx.val = c := Function.update_eq_self t c
  have hpackVal : ∀ j : Fin (PS.parts t),
      ∀ i : Fin (sendLen PS PD t (Function.update c t j.val) extra_count.val),
        ((PeerSlot.peerEquiv (PS.parts t) extra_count.val
          (sendSize PS PD t (Function.update c t j.val))).symm i).1.val ≠ j.val →
        (sendBufSeq j (Fin.last (PS.parts t)))[(wireSendEquiv PS PD t w (Function.update c t j.val)
          extra_count.val i).val]? =
          some (sendBuffer PS PD t (Function.update c t j.val) extra_count.val src i) := by
    intro j i hne
    have hpack := (pack_loop_refines (inst := inst) PS PD t w (Function.update c t j.val)
      (peers j) (some (selfCoord j)) extra_count (src_local_len j) src
      (fun k => ⟨(hpeers j k).1, (hpeers j k).2.1⟩) (hsrcLoc j) (hsendFit j) (hsrcFit j)).2
      (srcBuf j) (sendBufSeq j) (hsrcBufLen j) (hsrcBufVal j) (hsendBufLen j) (hpackSteps j)
    have hi := hpack.1 i
    have hnot : some (selfCoord j) ≠
        some (peers j ((PeerSlot.peerEquiv (PS.parts t) extra_count.val
          (sendSize PS PD t (Function.update c t j.val))).symm i).1).coordinate := by
      intro heq
      exact hne ((hpeers j _).2.2.2.2.mp (Option.some.inj heq).symm)
    simpa [hnot] using hi
  obtain ⟨_, _, hbridge⟩ :=
    p2p_exchange_wire_bridge PS PD t subSem w c hct extra_count src peers selfCoord
      hpeers hsendFit hrecvFit
  obtain ⟨hrecvExch, _, _⟩ :=
    hbridge (fun j => sendBufSeq j (Fin.last (PS.parts t))) sendSlices recvBefore recvAfter
      hpackVal hsliceSend hsliceRecv hrecvPres
  have hunpack := (unpack_from_views_final (inst := inst) PS PD t h w c hc extra_count
    (src_local_len rIdx) dst_local_len self_ranges (selfCoord rIdx) (peers rIdx) src
    (exchangedBuffer PS PD t c hct extra_count.val src) before
    hstarts hends hszFit (by simpa [hcr] using hsrcLoc rIdx) hdstLoc
    (fun j => by
      obtain ⟨_, _, hrl, hrd, hsc⟩ := hpeers rIdx j
      rw [hcr] at hrl hrd
      exact ⟨hrl, hrd, by simpa [rIdx] using hsc⟩)
    (by simpa [hcr] using hsrcFit rIdx) hdstFit hrecvFit).2.2
    (srcBuf rIdx) recvAfter dstBefore dstAfterSelf dstBuf hdst0
    (by simpa [hcr] using hsrcBufLen rIdx)
    (fun i hi => by simpa [hcr] using hsrcBufVal rIdx i (by simpa [hcr] using hi))
    hrecvLen hrecvExch hdstBeforeLen hdstBeforeVal hdstBufLen hselfZero hselfStep hunpackSteps
  refine ⟨hrecvExch, fun slot hlt => hunpack.1 slot (lt_of_lt_of_le hlt hdstBeforeLen), hunpack.2⟩

/-! ## `TransposeExchange.{exchangedBuffer, unpackSlot, distributedDstBuf, skipSelfDstBuf}` -/

/-- **`TransposeExchange.exchangedBuffer`** (`PointToPointTransposePlan::execute_views`,
observation `dst-buffer`): end-to-end composition of `pack_source` (`skip_self = true`),
`subSem.p2pRecv` on the changed-axis subcommunicator, and `unpack_views` (`Serial` and parallel
`Exec` slab-split). Proves `recvAfter` holds `exchangedBuffer` on every non-self receive wire
slot and every active destination slot holds `exchangedBuffer` at its writer's `unpackIndex`,
while preserving tail slots. -/
theorem exchangedBuffer_final {n M : ℕ} {α : Type} {inst : core.marker.Copy α}
    (PS PD : Pencil (n + 1) M) (t : Fin M) (h : DecompChange PS PD t)
    (subSem : MpiSemantics (PS.parts t))
    (w : Equiv.Perm (Fin (n + 1))) (c : Fin M → ℕ) (hc : PD.Valid c)
    (extra_count : Std.Usize) (src_local_len : Fin (PS.parts t) → Std.Usize)
    (dst_local_len : Std.Usize) (self_ranges : Slice AxisRange)
    (peers : Fin (PS.parts t) → Fin (PS.parts t) → PeerSegment)
    (selfCoord : Fin (PS.parts t) → Std.Usize)
    (src : (Fin M → ℕ) → ℕ → α) (before : ℕ → α)
    (hstarts : starts self_ranges = List.ofFn (sendRegion PS PD t c (c t)).lo)
    (hends : ends self_ranges = List.ofFn (sendRegion PS PD t c (c t)).hi)
    (hszFit : (sendRegion PS PD t c (c t)).size ≤ Usize.max)
    (hsrcLoc : ∀ j : Fin (PS.parts t),
      (src_local_len j).val = (PS.layout (Function.update c t j.val)).localLen)
    (hdstLoc : dst_local_len.val = (PD.layout c).localLen)
    (hpeers : ∀ (j k : Fin (PS.parts t)),
      let cj := Function.update c t j.val
      (peers j k).send_len.val = sendSize PS PD t cj k.val ∧
      (peers j k).send_displacement.val = sendDisp PS PD t cj k.val ∧
      (peers j k).receive_len.val = recvSize PS PD t cj k.val ∧
      (peers j k).receive_displacement.val = recvDisp PS PD t cj k.val ∧
      ((peers j k).coordinate = selfCoord j ↔ k.val = j.val))
    (hsendFit : ∀ j : Fin (PS.parts t),
      sendLen PS PD t (Function.update c t j.val) extra_count.val ≤ Usize.max)
    (hsrcFit : ∀ j : Fin (PS.parts t),
      (PS.layout (Function.update c t j.val)).localLen * extra_count.val ≤ Usize.max)
    (hdstFit : (PD.layout c).localLen * extra_count.val ≤ Usize.max)
    (hrecvFit : recvLen PS PD t c extra_count.val ≤ Usize.max)
    (srcBuf : Fin (PS.parts t) → List α)
    (sendBufSeq : Fin (PS.parts t) → Fin (PS.parts t + 1) → List α)
    (sendSlices : Fin (PS.parts t) → Fin (PS.parts t) → List α)
    (recvBefore recvAfter dstBefore dstAfterSelf : List α)
    (dstBuf : Fin (PS.parts t + 1) → List α)
    (hsrcBufLen : ∀ j : Fin (PS.parts t),
      (PS.layout (Function.update c t j.val)).localLen * extra_count.val ≤ (srcBuf j).length)
    (hsrcBufVal : ∀ j : Fin (PS.parts t),
      ∀ i < (PS.layout (Function.update c t j.val)).localLen * extra_count.val,
        (srcBuf j)[i]? = some (src (Function.update c t j.val) i))
    (hsendBufLen : ∀ (j k : Fin (PS.parts t)),
      sendLen PS PD t (Function.update c t j.val) extra_count.val ≤ (sendBufSeq j k.castSucc).length)
    (hpackSteps : ∀ (j k : Fin (PS.parts t)),
      (peer_transfer_slice (peers j k) true (some (selfCoord j)) none extra_count = ok (.Ok none) →
        sendBufSeq j k.succ = sendBufSeq j k.castSucc) ∧
      (∀ sl, peer_transfer_slice (peers j k) true (some (selfCoord j)) none extra_count =
          ok (.Ok (some sl)) →
        ∃ (inp : PackPeerInputs n), inp.Valid PS PD t w (Function.update c t j.val) k ∧
          (∀ x, x < sl.segment_start.val ∨ sl.segment_end.val ≤ x →
            (sendBufSeq j k.succ)[x]? = (sendBufSeq j k.castSucc)[x]?) ∧
          ∀ (batch : Std.Usize), batch.val < extra_count.val →
            ∀ b, batch_block_bounds batch 0#usize (src_local_len j) batch sl.segment_start
              sl.spatial_len = ok (.Ok b) →
            ∀ (src_s dst_s : Slice α),
              src_s.length = (PS.layout (Function.update c t j.val)).localLen →
              dst_s.length = sl.spatial_len.val →
              (∀ i < src_s.length, src_s.val[i]? = (srcBuf j)[b.src_start.val + i]?) →
              (∀ i < dst_s.length, dst_s.val[i]? = (sendBufSeq j k.castSucc)[b.dst_start.val + i]?) →
              ∀ c1 c2 dst',
                copy_region inst inp.extent inp.outer_len false inp.start
                  inp.rs inp.stride inp.sc true 0#usize 1#usize
                  inp.stride inp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                ∀ i < sl.spatial_len.val, (sendBufSeq j k.succ)[b.dst_start.val + i]? = dst'.val[i]?))
    (hsliceSend : ∀ (j k : Fin (PS.parts t)) (sl : PeerTransferSlice),
      peer_transfer_slice (peers j k) true (some (selfCoord j)) none extra_count =
        ok (.Ok (some sl)) →
      ∀ off < sl.segment_end.val - sl.segment_start.val,
        (sendSlices j k)[off]? = (sendBufSeq j (Fin.last (PS.parts t)))[sl.segment_start.val + off]?)
    (hrecvLen : recvLen PS PD t c extra_count.val ≤ recvAfter.length)
    (hsliceRecv : ∀ (j : Fin (PS.parts t)) (sl : PeerTransferSlice),
      peer_transfer_slice (peers ⟨c t, valid_of_change h hc t⟩ j) false none
        (some (selfCoord ⟨c t, valid_of_change h hc t⟩)) extra_count = ok (.Ok (some sl)) →
      sl.use_send_source = false →
      ∀ off < sl.segment_end.val - sl.segment_start.val,
        recvAfter[sl.segment_start.val + off]? =
          (subSem.p2pRecv sendSlices ⟨c t, valid_of_change h hc t⟩ j)[off]?)
    (hrecvPres : ∀ x,
      (∀ (j : Fin (PS.parts t)) (sl : PeerTransferSlice),
        peer_transfer_slice (peers ⟨c t, valid_of_change h hc t⟩ j) false none
          (some (selfCoord ⟨c t, valid_of_change h hc t⟩)) extra_count = ok (.Ok (some sl)) →
        sl.use_send_source = false →
        x < sl.segment_start.val ∨ sl.segment_end.val ≤ x) →
      recvAfter[x]? = recvBefore[x]?)
    (hdst0 : dstBuf 0 = dstAfterSelf)
    (hdstBeforeLen : (PD.layout c).localLen * extra_count.val ≤ dstBefore.length)
    (hdstBeforeVal : ∀ x < dstBefore.length, dstBefore[x]? = some (before x))
    (hdstBufLen : ∀ j : Fin (PS.parts t),
      (PD.layout c).localLen * extra_count.val ≤ (dstBuf j.castSucc).length)
    (hselfZero : extra_count.val = 0 → dstAfterSelf = dstBefore)
    (hselfStep : ∀ spU, 0 < extra_count.val → region_spatial_len self_ranges = ok (.Ok spU) →
      (spU.val = 0 → dstAfterSelf = dstBefore) ∧
      (0 < spU.val →
        ∃ (selfInp : SelfCopyInputs n), selfInp.Valid PS PD t c ∧
          (((∀ x, (PD.layout c).localLen * extra_count.val ≤ x →
              dstAfterSelf[x]? = dstBefore[x]?) ∧
            ∃ chunks : List (ℕ × ℕ),
              CoversSlabs extra_count.val chunks ∧
              ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                ∀ (src_batch dst_batch : Std.Usize),
                  src_batch.val = ch.1 + i → dst_batch.val = i →
                  ∀ b, batch_block_bounds src_batch 0#usize (src_local_len ⟨c t, valid_of_change h hc t⟩)
                    dst_batch 0#usize dst_local_len = ok (.Ok b) →
                  ∀ (src_s dst_s : Slice α),
                    src_s.length = (PS.layout c).localLen → dst_s.length = (PD.layout c).localLen →
                    (∀ i < src_s.length, src_s.val[i]? = (srcBuf ⟨c t, valid_of_change h hc t⟩)[b.src_start.val + i]?) →
                    (∀ y < dst_s.length, dst_s.val[y]? =
                      dstBefore[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]?) →
                    ∀ c1 c2 dst',
                      copy_region inst selfInp.extent selfInp.outer_len false selfInp.sstart selfInp.srs
                        selfInp.sstride selfInp.sc false selfInp.dstart selfInp.drs selfInp.dstride
                        selfInp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                      ∀ y < (PD.layout c).localLen,
                        dstAfterSelf[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]? = dst'.val[y]?)
          ∨
          (extra_count.val = 1 ∧
            (∀ x, (PD.layout c).localLen ≤ x → dstAfterSelf[x]? = dstBefore[x]?) ∧
            ∃ split, select_slab_split selfInp.extent selfInp.dstride selfInp.dstart =
                ok (.Ok (some split)) ∧
            ∀ b, batch_block_bounds 0#usize 0#usize (src_local_len ⟨c t, valid_of_change h hc t⟩)
              0#usize 0#usize dst_local_len = ok (.Ok b) →
            ∀ (ax : Fin (n + 1)), split.axis.val = ax.val →
            ∃ slabs : List (ℕ × ℕ),
              CoversSlabs ((sendRegion PS PD t c (c t)).ext ax) slabs ∧
              (∀ x < (PD.layout c).localLen,
                x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                dstAfterSelf[x]? = dstBefore[x]?) ∧
              ∀ (src_s dst_s : Slice α),
                src_s.length = (PS.layout c).localLen → dst_s.length = (PD.layout c).localLen →
                (∀ i < src_s.length, src_s.val[i]? = (srcBuf ⟨c t, valid_of_change h hc t⟩)[i]?) →
                (∀ y < dst_s.length, dst_s.val[y]? = dstBefore[y]?) →
                ∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice α),
                  first.val = s.1 → count.val = s.2 →
                  base.val = split.dst_start.val + s.1 * split.slab.val →
                  part.length = s.2 * split.slab.val →
                  (∀ y < part.length, part.val[y]? = dst_s.val[base.val + y]?) →
                  ∀ ssum sext dsum dext c1 c2 part',
                    slab_walk selfInp.extent selfInp.sstride selfInp.sstart selfInp.outer_len
                      selfInp.run_len selfInp.srs selfInp.smax split.axis first count 0#usize =
                      ok (.Ok ssum, sext) →
                    slab_walk selfInp.extent selfInp.dstride selfInp.dstart selfInp.outer_len
                      selfInp.run_len selfInp.drs selfInp.dmax split.axis first count base =
                      ok (.Ok dsum, dext) →
                    copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride selfInp.sstride
                      selfInp.sc false dsum.start dsum.run_stride selfInp.dstride selfInp.dc src_s part =
                      ok (.Ok (), c1, c2, part') →
                    ∀ y < part.length, dstAfterSelf[base.val + y]? = part'.val[y]?))))
    (hunpackSteps : ∀ j : Fin (PS.parts t),
      (peer_transfer_slice (peers ⟨c t, valid_of_change h hc t⟩ j) false
          (some (selfCoord ⟨c t, valid_of_change h hc t⟩)) none extra_count = ok (.Ok none) →
        dstBuf j.succ = dstBuf j.castSucc) ∧
      (∀ sl, peer_transfer_slice (peers ⟨c t, valid_of_change h hc t⟩ j) false
          (some (selfCoord ⟨c t, valid_of_change h hc t⟩)) none extra_count = ok (.Ok (some sl)) →
        ∃ (peerInp : UnpackPeerInputs n), peerInp.Valid PS PD t w c j ∧
          (((∀ x, (PD.layout c).localLen * extra_count.val ≤ x →
              (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
            ∃ chunks : List (ℕ × ℕ),
              CoversSlabs extra_count.val chunks ∧
              ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                ∀ (src_batch dst_batch : Std.Usize),
                  src_batch.val = ch.1 + i → dst_batch.val = i →
                  ∀ b, batch_block_bounds src_batch sl.segment_start sl.spatial_len dst_batch 0#usize
                    dst_local_len = ok (.Ok b) →
                  ∀ (src_s dst_s : Slice α),
                    src_s.length = sl.spatial_len.val → dst_s.length = (PD.layout c).localLen →
                    (∀ s < src_s.length, src_s.val[s]? = recvAfter[b.src_start.val + s]?) →
                    (∀ y < dst_s.length, dst_s.val[y]? =
                      (dstBuf j.castSucc)[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]?) →
                    ∀ c1 c2 dst',
                      copy_region inst peerInp.extent peerInp.outer_len true peerInp.start
                        peerInp.rs peerInp.stride peerInp.sc false peerInp.start
                        peerInp.rs peerInp.stride peerInp.dc src_s dst_s =
                        ok (.Ok (), c1, c2, dst') →
                      ∀ y < (PD.layout c).localLen,
                        (dstBuf j.succ)[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]? = dst'.val[y]?)
          ∨
          (extra_count.val = 1 ∧
            (∀ x, (PD.layout c).localLen ≤ x → (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
            ∃ split, select_slab_split peerInp.extent peerInp.stride peerInp.start =
                ok (.Ok (some split)) ∧
            ∀ b, batch_block_bounds 0#usize sl.segment_start sl.spatial_len 0#usize 0#usize
              dst_local_len = ok (.Ok b) →
            ∀ pmax pstride, packed_walk_strides peerInp.extent peerInp.pstride_buf =
              ok (.Ok pmax, pstride) →
            ∀ (ax : Fin (n + 1)), split.axis.val = ax.val →
            ∃ slabs : List (ℕ × ℕ),
              CoversSlabs ((permuteRegion w (recvRegion PS PD t c j.val)).ext ax) slabs ∧
              (∀ x < (PD.layout c).localLen,
                x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
              ∀ (src_s dst_s : Slice α),
                src_s.length = sl.spatial_len.val → dst_s.length = (PD.layout c).localLen →
                (∀ s < src_s.length, src_s.val[s]? = recvAfter[b.src_start.val + s]?) →
                (∀ y < dst_s.length, dst_s.val[y]? = (dstBuf j.castSucc)[y]?) →
                ∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice α),
                  first.val = s.1 → count.val = s.2 →
                  base.val = split.dst_start.val + s.1 * split.slab.val →
                  part.length = s.2 * split.slab.val →
                  (∀ y < part.length, part.val[y]? = dst_s.val[base.val + y]?) →
                  ∀ ssum sext dsum dext c1 c2 part',
                    slab_walk peerInp.extent pstride 0#usize peerInp.outer_len
                      peerInp.run_len 1#usize pmax split.axis first count 0#usize =
                      ok (.Ok ssum, sext) →
                    slab_walk peerInp.extent peerInp.stride peerInp.start peerInp.outer_len
                      peerInp.run_len peerInp.rs peerInp.max_off split.axis first count base =
                      ok (.Ok dsum, dext) →
                    copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride pstride
                      peerInp.sc false dsum.start dsum.run_stride peerInp.stride peerInp.dc src_s part =
                      ok (.Ok (), c1, c2, part') →
                    ∀ y < part.length, (dstBuf j.succ)[base.val + y]? = part'.val[y]?)))) :
    let hct := valid_of_change h hc t
    (∀ i : Fin (recvLen PS PD t c extra_count.val),
      ((PeerSlot.peerEquiv (PS.parts t) extra_count.val (recvSize PS PD t c)).symm i).1.val ≠ c t →
      recvAfter[(wireRecvEquiv PS PD t w c extra_count.val i).val]? =
        some (exchangedBuffer PS PD t c hct extra_count.val src i)) ∧
    (∀ slot (hlt : slot < (PD.layout c).localLen * extra_count.val),
      let wr := unpackWriter PS PD t h c hc extra_count.val slot hlt
      let hwr := (unpackWriter_spec PS PD t h c hc extra_count.val slot hlt).1
      (dstBuf (Fin.last (PS.parts t)))[slot]? =
        some (exchangedBuffer PS PD t c hct extra_count.val src
          (unpackIndex PS PD t c extra_count.val wr.1 wr.2.1 wr.2.2 hwr))) ∧
    (∀ x, (PD.layout c).localLen * extra_count.val ≤ x →
      (dstBuf (Fin.last (PS.parts t)))[x]? = dstBefore[x]?) := by
  obtain ⟨hrecv, hdst, htail⟩ := p2p_views_end_to_end PS PD t h subSem w c hc extra_count
    src_local_len dst_local_len self_ranges peers selfCoord src before hstarts hends hszFit
    hsrcLoc hdstLoc hpeers hsendFit hsrcFit hdstFit hrecvFit srcBuf sendBufSeq sendSlices
    recvBefore recvAfter dstBefore dstAfterSelf dstBuf hsrcBufLen hsrcBufVal hsendBufLen
    hpackSteps hsliceSend hrecvLen hsliceRecv hrecvPres hdst0 hdstBeforeLen hdstBeforeVal
    hdstBufLen hselfZero hselfStep hunpackSteps
  refine ⟨hrecv, fun slot hlt => ?_, htail⟩
  rw [hdst slot hlt]
  congr 1
  exact (unpackFrom_eq_all_four PS PD t h c hc extra_count.val src before (before 0) slot hlt).1

/-- **`TransposeExchange.unpackSlot`** (`PointToPointTransposePlan::execute_views`,
observation `dst-buffer`): end-to-end composition proving that for every writer `(j, e, g)` with
`g ∈ recvRegion`, `dstBuf (Fin.last _)` holds `unpackSlot PS PD t c hct extra src j e g hg` at
`dstSlot PD c e.val g`, while preserving tail slots. -/
theorem unpackSlot_final {n M : ℕ} {α : Type} {inst : core.marker.Copy α}
    (PS PD : Pencil (n + 1) M) (t : Fin M) (h : DecompChange PS PD t)
    (subSem : MpiSemantics (PS.parts t))
    (w : Equiv.Perm (Fin (n + 1))) (c : Fin M → ℕ) (hc : PD.Valid c)
    (extra_count : Std.Usize) (src_local_len : Fin (PS.parts t) → Std.Usize)
    (dst_local_len : Std.Usize) (self_ranges : Slice AxisRange)
    (peers : Fin (PS.parts t) → Fin (PS.parts t) → PeerSegment)
    (selfCoord : Fin (PS.parts t) → Std.Usize)
    (src : (Fin M → ℕ) → ℕ → α) (before : ℕ → α)
    (hstarts : starts self_ranges = List.ofFn (sendRegion PS PD t c (c t)).lo)
    (hends : ends self_ranges = List.ofFn (sendRegion PS PD t c (c t)).hi)
    (hszFit : (sendRegion PS PD t c (c t)).size ≤ Usize.max)
    (hsrcLoc : ∀ j : Fin (PS.parts t),
      (src_local_len j).val = (PS.layout (Function.update c t j.val)).localLen)
    (hdstLoc : dst_local_len.val = (PD.layout c).localLen)
    (hpeers : ∀ (j k : Fin (PS.parts t)),
      let cj := Function.update c t j.val
      (peers j k).send_len.val = sendSize PS PD t cj k.val ∧
      (peers j k).send_displacement.val = sendDisp PS PD t cj k.val ∧
      (peers j k).receive_len.val = recvSize PS PD t cj k.val ∧
      (peers j k).receive_displacement.val = recvDisp PS PD t cj k.val ∧
      ((peers j k).coordinate = selfCoord j ↔ k.val = j.val))
    (hsendFit : ∀ j : Fin (PS.parts t),
      sendLen PS PD t (Function.update c t j.val) extra_count.val ≤ Usize.max)
    (hsrcFit : ∀ j : Fin (PS.parts t),
      (PS.layout (Function.update c t j.val)).localLen * extra_count.val ≤ Usize.max)
    (hdstFit : (PD.layout c).localLen * extra_count.val ≤ Usize.max)
    (hrecvFit : recvLen PS PD t c extra_count.val ≤ Usize.max)
    (srcBuf : Fin (PS.parts t) → List α)
    (sendBufSeq : Fin (PS.parts t) → Fin (PS.parts t + 1) → List α)
    (sendSlices : Fin (PS.parts t) → Fin (PS.parts t) → List α)
    (recvBefore recvAfter dstBefore dstAfterSelf : List α)
    (dstBuf : Fin (PS.parts t + 1) → List α)
    (hsrcBufLen : ∀ j : Fin (PS.parts t),
      (PS.layout (Function.update c t j.val)).localLen * extra_count.val ≤ (srcBuf j).length)
    (hsrcBufVal : ∀ j : Fin (PS.parts t),
      ∀ i < (PS.layout (Function.update c t j.val)).localLen * extra_count.val,
        (srcBuf j)[i]? = some (src (Function.update c t j.val) i))
    (hsendBufLen : ∀ (j k : Fin (PS.parts t)),
      sendLen PS PD t (Function.update c t j.val) extra_count.val ≤ (sendBufSeq j k.castSucc).length)
    (hpackSteps : ∀ (j k : Fin (PS.parts t)),
      (peer_transfer_slice (peers j k) true (some (selfCoord j)) none extra_count = ok (.Ok none) →
        sendBufSeq j k.succ = sendBufSeq j k.castSucc) ∧
      (∀ sl, peer_transfer_slice (peers j k) true (some (selfCoord j)) none extra_count =
          ok (.Ok (some sl)) →
        ∃ (inp : PackPeerInputs n), inp.Valid PS PD t w (Function.update c t j.val) k ∧
          (∀ x, x < sl.segment_start.val ∨ sl.segment_end.val ≤ x →
            (sendBufSeq j k.succ)[x]? = (sendBufSeq j k.castSucc)[x]?) ∧
          ∀ (batch : Std.Usize), batch.val < extra_count.val →
            ∀ b, batch_block_bounds batch 0#usize (src_local_len j) batch sl.segment_start
              sl.spatial_len = ok (.Ok b) →
            ∀ (src_s dst_s : Slice α),
              src_s.length = (PS.layout (Function.update c t j.val)).localLen →
              dst_s.length = sl.spatial_len.val →
              (∀ i < src_s.length, src_s.val[i]? = (srcBuf j)[b.src_start.val + i]?) →
              (∀ i < dst_s.length, dst_s.val[i]? = (sendBufSeq j k.castSucc)[b.dst_start.val + i]?) →
              ∀ c1 c2 dst',
                copy_region inst inp.extent inp.outer_len false inp.start
                  inp.rs inp.stride inp.sc true 0#usize 1#usize
                  inp.stride inp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                ∀ i < sl.spatial_len.val, (sendBufSeq j k.succ)[b.dst_start.val + i]? = dst'.val[i]?))
    (hsliceSend : ∀ (j k : Fin (PS.parts t)) (sl : PeerTransferSlice),
      peer_transfer_slice (peers j k) true (some (selfCoord j)) none extra_count =
        ok (.Ok (some sl)) →
      ∀ off < sl.segment_end.val - sl.segment_start.val,
        (sendSlices j k)[off]? = (sendBufSeq j (Fin.last (PS.parts t)))[sl.segment_start.val + off]?)
    (hrecvLen : recvLen PS PD t c extra_count.val ≤ recvAfter.length)
    (hsliceRecv : ∀ (j : Fin (PS.parts t)) (sl : PeerTransferSlice),
      peer_transfer_slice (peers ⟨c t, valid_of_change h hc t⟩ j) false none
        (some (selfCoord ⟨c t, valid_of_change h hc t⟩)) extra_count = ok (.Ok (some sl)) →
      sl.use_send_source = false →
      ∀ off < sl.segment_end.val - sl.segment_start.val,
        recvAfter[sl.segment_start.val + off]? =
          (subSem.p2pRecv sendSlices ⟨c t, valid_of_change h hc t⟩ j)[off]?)
    (hrecvPres : ∀ x,
      (∀ (j : Fin (PS.parts t)) (sl : PeerTransferSlice),
        peer_transfer_slice (peers ⟨c t, valid_of_change h hc t⟩ j) false none
          (some (selfCoord ⟨c t, valid_of_change h hc t⟩)) extra_count = ok (.Ok (some sl)) →
        sl.use_send_source = false →
        x < sl.segment_start.val ∨ sl.segment_end.val ≤ x) →
      recvAfter[x]? = recvBefore[x]?)
    (hdst0 : dstBuf 0 = dstAfterSelf)
    (hdstBeforeLen : (PD.layout c).localLen * extra_count.val ≤ dstBefore.length)
    (hdstBeforeVal : ∀ x < dstBefore.length, dstBefore[x]? = some (before x))
    (hdstBufLen : ∀ j : Fin (PS.parts t),
      (PD.layout c).localLen * extra_count.val ≤ (dstBuf j.castSucc).length)
    (hselfZero : extra_count.val = 0 → dstAfterSelf = dstBefore)
    (hselfStep : ∀ spU, 0 < extra_count.val → region_spatial_len self_ranges = ok (.Ok spU) →
      (spU.val = 0 → dstAfterSelf = dstBefore) ∧
      (0 < spU.val →
        ∃ (selfInp : SelfCopyInputs n), selfInp.Valid PS PD t c ∧
          (((∀ x, (PD.layout c).localLen * extra_count.val ≤ x →
              dstAfterSelf[x]? = dstBefore[x]?) ∧
            ∃ chunks : List (ℕ × ℕ),
              CoversSlabs extra_count.val chunks ∧
              ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                ∀ (src_batch dst_batch : Std.Usize),
                  src_batch.val = ch.1 + i → dst_batch.val = i →
                  ∀ b, batch_block_bounds src_batch 0#usize (src_local_len ⟨c t, valid_of_change h hc t⟩)
                    dst_batch 0#usize dst_local_len = ok (.Ok b) →
                  ∀ (src_s dst_s : Slice α),
                    src_s.length = (PS.layout c).localLen → dst_s.length = (PD.layout c).localLen →
                    (∀ i < src_s.length, src_s.val[i]? = (srcBuf ⟨c t, valid_of_change h hc t⟩)[b.src_start.val + i]?) →
                    (∀ y < dst_s.length, dst_s.val[y]? =
                      dstBefore[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]?) →
                    ∀ c1 c2 dst',
                      copy_region inst selfInp.extent selfInp.outer_len false selfInp.sstart selfInp.srs
                        selfInp.sstride selfInp.sc false selfInp.dstart selfInp.drs selfInp.dstride
                        selfInp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                      ∀ y < (PD.layout c).localLen,
                        dstAfterSelf[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]? = dst'.val[y]?)
          ∨
          (extra_count.val = 1 ∧
            (∀ x, (PD.layout c).localLen ≤ x → dstAfterSelf[x]? = dstBefore[x]?) ∧
            ∃ split, select_slab_split selfInp.extent selfInp.dstride selfInp.dstart =
                ok (.Ok (some split)) ∧
            ∀ b, batch_block_bounds 0#usize 0#usize (src_local_len ⟨c t, valid_of_change h hc t⟩)
              0#usize 0#usize dst_local_len = ok (.Ok b) →
            ∀ (ax : Fin (n + 1)), split.axis.val = ax.val →
            ∃ slabs : List (ℕ × ℕ),
              CoversSlabs ((sendRegion PS PD t c (c t)).ext ax) slabs ∧
              (∀ x < (PD.layout c).localLen,
                x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                dstAfterSelf[x]? = dstBefore[x]?) ∧
              ∀ (src_s dst_s : Slice α),
                src_s.length = (PS.layout c).localLen → dst_s.length = (PD.layout c).localLen →
                (∀ i < src_s.length, src_s.val[i]? = (srcBuf ⟨c t, valid_of_change h hc t⟩)[i]?) →
                (∀ y < dst_s.length, dst_s.val[y]? = dstBefore[y]?) →
                ∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice α),
                  first.val = s.1 → count.val = s.2 →
                  base.val = split.dst_start.val + s.1 * split.slab.val →
                  part.length = s.2 * split.slab.val →
                  (∀ y < part.length, part.val[y]? = dst_s.val[base.val + y]?) →
                  ∀ ssum sext dsum dext c1 c2 part',
                    slab_walk selfInp.extent selfInp.sstride selfInp.sstart selfInp.outer_len
                      selfInp.run_len selfInp.srs selfInp.smax split.axis first count 0#usize =
                      ok (.Ok ssum, sext) →
                    slab_walk selfInp.extent selfInp.dstride selfInp.dstart selfInp.outer_len
                      selfInp.run_len selfInp.drs selfInp.dmax split.axis first count base =
                      ok (.Ok dsum, dext) →
                    copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride selfInp.sstride
                      selfInp.sc false dsum.start dsum.run_stride selfInp.dstride selfInp.dc src_s part =
                      ok (.Ok (), c1, c2, part') →
                    ∀ y < part.length, dstAfterSelf[base.val + y]? = part'.val[y]?))))
    (hunpackSteps : ∀ j : Fin (PS.parts t),
      (peer_transfer_slice (peers ⟨c t, valid_of_change h hc t⟩ j) false
          (some (selfCoord ⟨c t, valid_of_change h hc t⟩)) none extra_count = ok (.Ok none) →
        dstBuf j.succ = dstBuf j.castSucc) ∧
      (∀ sl, peer_transfer_slice (peers ⟨c t, valid_of_change h hc t⟩ j) false
          (some (selfCoord ⟨c t, valid_of_change h hc t⟩)) none extra_count = ok (.Ok (some sl)) →
        ∃ (peerInp : UnpackPeerInputs n), peerInp.Valid PS PD t w c j ∧
          (((∀ x, (PD.layout c).localLen * extra_count.val ≤ x →
              (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
            ∃ chunks : List (ℕ × ℕ),
              CoversSlabs extra_count.val chunks ∧
              ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                ∀ (src_batch dst_batch : Std.Usize),
                  src_batch.val = ch.1 + i → dst_batch.val = i →
                  ∀ b, batch_block_bounds src_batch sl.segment_start sl.spatial_len dst_batch 0#usize
                    dst_local_len = ok (.Ok b) →
                  ∀ (src_s dst_s : Slice α),
                    src_s.length = sl.spatial_len.val → dst_s.length = (PD.layout c).localLen →
                    (∀ s < src_s.length, src_s.val[s]? = recvAfter[b.src_start.val + s]?) →
                    (∀ y < dst_s.length, dst_s.val[y]? =
                      (dstBuf j.castSucc)[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]?) →
                    ∀ c1 c2 dst',
                      copy_region inst peerInp.extent peerInp.outer_len true peerInp.start
                        peerInp.rs peerInp.stride peerInp.sc false peerInp.start
                        peerInp.rs peerInp.stride peerInp.dc src_s dst_s =
                        ok (.Ok (), c1, c2, dst') →
                      ∀ y < (PD.layout c).localLen,
                        (dstBuf j.succ)[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]? = dst'.val[y]?)
          ∨
          (extra_count.val = 1 ∧
            (∀ x, (PD.layout c).localLen ≤ x → (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
            ∃ split, select_slab_split peerInp.extent peerInp.stride peerInp.start =
                ok (.Ok (some split)) ∧
            ∀ b, batch_block_bounds 0#usize sl.segment_start sl.spatial_len 0#usize 0#usize
              dst_local_len = ok (.Ok b) →
            ∀ pmax pstride, packed_walk_strides peerInp.extent peerInp.pstride_buf =
              ok (.Ok pmax, pstride) →
            ∀ (ax : Fin (n + 1)), split.axis.val = ax.val →
            ∃ slabs : List (ℕ × ℕ),
              CoversSlabs ((permuteRegion w (recvRegion PS PD t c j.val)).ext ax) slabs ∧
              (∀ x < (PD.layout c).localLen,
                x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
              ∀ (src_s dst_s : Slice α),
                src_s.length = sl.spatial_len.val → dst_s.length = (PD.layout c).localLen →
                (∀ s < src_s.length, src_s.val[s]? = recvAfter[b.src_start.val + s]?) →
                (∀ y < dst_s.length, dst_s.val[y]? = (dstBuf j.castSucc)[y]?) →
                ∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice α),
                  first.val = s.1 → count.val = s.2 →
                  base.val = split.dst_start.val + s.1 * split.slab.val →
                  part.length = s.2 * split.slab.val →
                  (∀ y < part.length, part.val[y]? = dst_s.val[base.val + y]?) →
                  ∀ ssum sext dsum dext c1 c2 part',
                    slab_walk peerInp.extent pstride 0#usize peerInp.outer_len
                      peerInp.run_len 1#usize pmax split.axis first count 0#usize =
                      ok (.Ok ssum, sext) →
                    slab_walk peerInp.extent peerInp.stride peerInp.start peerInp.outer_len
                      peerInp.run_len peerInp.rs peerInp.max_off split.axis first count base =
                      ok (.Ok dsum, dext) →
                    copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride pstride
                      peerInp.sc false dsum.start dsum.run_stride peerInp.stride peerInp.dc src_s part =
                      ok (.Ok (), c1, c2, part') →
                    ∀ y < part.length, (dstBuf j.succ)[base.val + y]? = part'.val[y]?)))) :
    let hct := valid_of_change h hc t
    (∀ (j : Fin (PS.parts t)) (e : Fin extra_count.val) (g : Fin (n + 1) → ℕ)
       (hg : g ∈ (recvRegion PS PD t c j.val).toSet),
      (dstBuf (Fin.last (PS.parts t)))[dstSlot PD c e.val g]? =
        some (unpackSlot PS PD t c hct extra_count.val src j e g hg)) ∧
    (∀ x, (PD.layout c).localLen * extra_count.val ≤ x →
      (dstBuf (Fin.last (PS.parts t)))[x]? = dstBefore[x]?) := by
  obtain ⟨_, hdst, htail⟩ := p2p_views_end_to_end PS PD t h subSem w c hc extra_count
    src_local_len dst_local_len self_ranges peers selfCoord src before hstarts hends hszFit
    hsrcLoc hdstLoc hpeers hsendFit hsrcFit hdstFit hrecvFit srcBuf sendBufSeq sendSlices
    recvBefore recvAfter dstBefore dstAfterSelf dstBuf hsrcBufLen hsrcBufVal hsendBufLen
    hpackSteps hsliceSend hrecvLen hsliceRecv hrecvPres hdst0 hdstBeforeLen hdstBeforeVal
    hdstBufLen hselfZero hselfStep hunpackSteps
  refine ⟨fun j e g hg => ?_, htail⟩
  have hlt : dstSlot PD c e.val g < (PD.layout c).localLen * extra_count.val :=
    dstSlot_lt PD c (recvRegion_subset PS PD t c j.val hg) e.isLt
  rw [hdst _ hlt]
  congr 1
  have hu := (unpackFrom_eq_all_four PS PD t h c hc extra_count.val src before (before 0)
    (dstSlot PD c e.val g) hlt).2.1
  have hw := unpackSlot_writer PS PD t h c hc extra_count.val j hg e hlt
  rw [hu]
  have h1 : unpackSlot PS PD t c (valid_of_change h hc t) extra_count.val src
      (unpackWriter PS PD t h c hc extra_count.val (dstSlot PD c e.val g) hlt).1
      (unpackWriter PS PD t h c hc extra_count.val (dstSlot PD c e.val g) hlt).2.1
      (unpackWriter PS PD t h c hc extra_count.val (dstSlot PD c e.val g) hlt).2.2
      (unpackWriter_spec PS PD t h c hc extra_count.val (dstSlot PD c e.val g) hlt).1 =
      unpackSlot PS PD t c (valid_of_change h hc t) extra_count.val src j e g hg := by
    rw [unpackSlot_value, unpackSlot_value, hw]
  exact h1

/-- **`TransposeExchange.distributedDstBuf`** (`PointToPointTransposePlan::execute_views`,
observation `dst-buffer`): end-to-end composition proving that every active destination slot
holds `distributedDstBuf PS PD t h extra src fallback c slot`, while preserving tail slots. -/
theorem distributedDstBuf_final {n M : ℕ} {α : Type} {inst : core.marker.Copy α}
    (PS PD : Pencil (n + 1) M) (t : Fin M) (h : DecompChange PS PD t)
    (subSem : MpiSemantics (PS.parts t))
    (w : Equiv.Perm (Fin (n + 1))) (c : Fin M → ℕ) (hc : PD.Valid c)
    (extra_count : Std.Usize) (src_local_len : Fin (PS.parts t) → Std.Usize)
    (dst_local_len : Std.Usize) (self_ranges : Slice AxisRange)
    (peers : Fin (PS.parts t) → Fin (PS.parts t) → PeerSegment)
    (selfCoord : Fin (PS.parts t) → Std.Usize)
    (src : (Fin M → ℕ) → ℕ → α) (before : ℕ → α) (fallback : α)
    (hstarts : starts self_ranges = List.ofFn (sendRegion PS PD t c (c t)).lo)
    (hends : ends self_ranges = List.ofFn (sendRegion PS PD t c (c t)).hi)
    (hszFit : (sendRegion PS PD t c (c t)).size ≤ Usize.max)
    (hsrcLoc : ∀ j : Fin (PS.parts t),
      (src_local_len j).val = (PS.layout (Function.update c t j.val)).localLen)
    (hdstLoc : dst_local_len.val = (PD.layout c).localLen)
    (hpeers : ∀ (j k : Fin (PS.parts t)),
      let cj := Function.update c t j.val
      (peers j k).send_len.val = sendSize PS PD t cj k.val ∧
      (peers j k).send_displacement.val = sendDisp PS PD t cj k.val ∧
      (peers j k).receive_len.val = recvSize PS PD t cj k.val ∧
      (peers j k).receive_displacement.val = recvDisp PS PD t cj k.val ∧
      ((peers j k).coordinate = selfCoord j ↔ k.val = j.val))
    (hsendFit : ∀ j : Fin (PS.parts t),
      sendLen PS PD t (Function.update c t j.val) extra_count.val ≤ Usize.max)
    (hsrcFit : ∀ j : Fin (PS.parts t),
      (PS.layout (Function.update c t j.val)).localLen * extra_count.val ≤ Usize.max)
    (hdstFit : (PD.layout c).localLen * extra_count.val ≤ Usize.max)
    (hrecvFit : recvLen PS PD t c extra_count.val ≤ Usize.max)
    (srcBuf : Fin (PS.parts t) → List α)
    (sendBufSeq : Fin (PS.parts t) → Fin (PS.parts t + 1) → List α)
    (sendSlices : Fin (PS.parts t) → Fin (PS.parts t) → List α)
    (recvBefore recvAfter dstBefore dstAfterSelf : List α)
    (dstBuf : Fin (PS.parts t + 1) → List α)
    (hsrcBufLen : ∀ j : Fin (PS.parts t),
      (PS.layout (Function.update c t j.val)).localLen * extra_count.val ≤ (srcBuf j).length)
    (hsrcBufVal : ∀ j : Fin (PS.parts t),
      ∀ i < (PS.layout (Function.update c t j.val)).localLen * extra_count.val,
        (srcBuf j)[i]? = some (src (Function.update c t j.val) i))
    (hsendBufLen : ∀ (j k : Fin (PS.parts t)),
      sendLen PS PD t (Function.update c t j.val) extra_count.val ≤ (sendBufSeq j k.castSucc).length)
    (hpackSteps : ∀ (j k : Fin (PS.parts t)),
      (peer_transfer_slice (peers j k) true (some (selfCoord j)) none extra_count = ok (.Ok none) →
        sendBufSeq j k.succ = sendBufSeq j k.castSucc) ∧
      (∀ sl, peer_transfer_slice (peers j k) true (some (selfCoord j)) none extra_count =
          ok (.Ok (some sl)) →
        ∃ (inp : PackPeerInputs n), inp.Valid PS PD t w (Function.update c t j.val) k ∧
          (∀ x, x < sl.segment_start.val ∨ sl.segment_end.val ≤ x →
            (sendBufSeq j k.succ)[x]? = (sendBufSeq j k.castSucc)[x]?) ∧
          ∀ (batch : Std.Usize), batch.val < extra_count.val →
            ∀ b, batch_block_bounds batch 0#usize (src_local_len j) batch sl.segment_start
              sl.spatial_len = ok (.Ok b) →
            ∀ (src_s dst_s : Slice α),
              src_s.length = (PS.layout (Function.update c t j.val)).localLen →
              dst_s.length = sl.spatial_len.val →
              (∀ i < src_s.length, src_s.val[i]? = (srcBuf j)[b.src_start.val + i]?) →
              (∀ i < dst_s.length, dst_s.val[i]? = (sendBufSeq j k.castSucc)[b.dst_start.val + i]?) →
              ∀ c1 c2 dst',
                copy_region inst inp.extent inp.outer_len false inp.start
                  inp.rs inp.stride inp.sc true 0#usize 1#usize
                  inp.stride inp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                ∀ i < sl.spatial_len.val, (sendBufSeq j k.succ)[b.dst_start.val + i]? = dst'.val[i]?))
    (hsliceSend : ∀ (j k : Fin (PS.parts t)) (sl : PeerTransferSlice),
      peer_transfer_slice (peers j k) true (some (selfCoord j)) none extra_count =
        ok (.Ok (some sl)) →
      ∀ off < sl.segment_end.val - sl.segment_start.val,
        (sendSlices j k)[off]? = (sendBufSeq j (Fin.last (PS.parts t)))[sl.segment_start.val + off]?)
    (hrecvLen : recvLen PS PD t c extra_count.val ≤ recvAfter.length)
    (hsliceRecv : ∀ (j : Fin (PS.parts t)) (sl : PeerTransferSlice),
      peer_transfer_slice (peers ⟨c t, valid_of_change h hc t⟩ j) false none
        (some (selfCoord ⟨c t, valid_of_change h hc t⟩)) extra_count = ok (.Ok (some sl)) →
      sl.use_send_source = false →
      ∀ off < sl.segment_end.val - sl.segment_start.val,
        recvAfter[sl.segment_start.val + off]? =
          (subSem.p2pRecv sendSlices ⟨c t, valid_of_change h hc t⟩ j)[off]?)
    (hrecvPres : ∀ x,
      (∀ (j : Fin (PS.parts t)) (sl : PeerTransferSlice),
        peer_transfer_slice (peers ⟨c t, valid_of_change h hc t⟩ j) false none
          (some (selfCoord ⟨c t, valid_of_change h hc t⟩)) extra_count = ok (.Ok (some sl)) →
        sl.use_send_source = false →
        x < sl.segment_start.val ∨ sl.segment_end.val ≤ x) →
      recvAfter[x]? = recvBefore[x]?)
    (hdst0 : dstBuf 0 = dstAfterSelf)
    (hdstBeforeLen : (PD.layout c).localLen * extra_count.val ≤ dstBefore.length)
    (hdstBeforeVal : ∀ x < dstBefore.length, dstBefore[x]? = some (before x))
    (hdstBufLen : ∀ j : Fin (PS.parts t),
      (PD.layout c).localLen * extra_count.val ≤ (dstBuf j.castSucc).length)
    (hselfZero : extra_count.val = 0 → dstAfterSelf = dstBefore)
    (hselfStep : ∀ spU, 0 < extra_count.val → region_spatial_len self_ranges = ok (.Ok spU) →
      (spU.val = 0 → dstAfterSelf = dstBefore) ∧
      (0 < spU.val →
        ∃ (selfInp : SelfCopyInputs n), selfInp.Valid PS PD t c ∧
          (((∀ x, (PD.layout c).localLen * extra_count.val ≤ x →
              dstAfterSelf[x]? = dstBefore[x]?) ∧
            ∃ chunks : List (ℕ × ℕ),
              CoversSlabs extra_count.val chunks ∧
              ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                ∀ (src_batch dst_batch : Std.Usize),
                  src_batch.val = ch.1 + i → dst_batch.val = i →
                  ∀ b, batch_block_bounds src_batch 0#usize (src_local_len ⟨c t, valid_of_change h hc t⟩)
                    dst_batch 0#usize dst_local_len = ok (.Ok b) →
                  ∀ (src_s dst_s : Slice α),
                    src_s.length = (PS.layout c).localLen → dst_s.length = (PD.layout c).localLen →
                    (∀ i < src_s.length, src_s.val[i]? = (srcBuf ⟨c t, valid_of_change h hc t⟩)[b.src_start.val + i]?) →
                    (∀ y < dst_s.length, dst_s.val[y]? =
                      dstBefore[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]?) →
                    ∀ c1 c2 dst',
                      copy_region inst selfInp.extent selfInp.outer_len false selfInp.sstart selfInp.srs
                        selfInp.sstride selfInp.sc false selfInp.dstart selfInp.drs selfInp.dstride
                        selfInp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                      ∀ y < (PD.layout c).localLen,
                        dstAfterSelf[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]? = dst'.val[y]?)
          ∨
          (extra_count.val = 1 ∧
            (∀ x, (PD.layout c).localLen ≤ x → dstAfterSelf[x]? = dstBefore[x]?) ∧
            ∃ split, select_slab_split selfInp.extent selfInp.dstride selfInp.dstart =
                ok (.Ok (some split)) ∧
            ∀ b, batch_block_bounds 0#usize 0#usize (src_local_len ⟨c t, valid_of_change h hc t⟩)
              0#usize 0#usize dst_local_len = ok (.Ok b) →
            ∀ (ax : Fin (n + 1)), split.axis.val = ax.val →
            ∃ slabs : List (ℕ × ℕ),
              CoversSlabs ((sendRegion PS PD t c (c t)).ext ax) slabs ∧
              (∀ x < (PD.layout c).localLen,
                x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                dstAfterSelf[x]? = dstBefore[x]?) ∧
              ∀ (src_s dst_s : Slice α),
                src_s.length = (PS.layout c).localLen → dst_s.length = (PD.layout c).localLen →
                (∀ i < src_s.length, src_s.val[i]? = (srcBuf ⟨c t, valid_of_change h hc t⟩)[i]?) →
                (∀ y < dst_s.length, dst_s.val[y]? = dstBefore[y]?) →
                ∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice α),
                  first.val = s.1 → count.val = s.2 →
                  base.val = split.dst_start.val + s.1 * split.slab.val →
                  part.length = s.2 * split.slab.val →
                  (∀ y < part.length, part.val[y]? = dst_s.val[base.val + y]?) →
                  ∀ ssum sext dsum dext c1 c2 part',
                    slab_walk selfInp.extent selfInp.sstride selfInp.sstart selfInp.outer_len
                      selfInp.run_len selfInp.srs selfInp.smax split.axis first count 0#usize =
                      ok (.Ok ssum, sext) →
                    slab_walk selfInp.extent selfInp.dstride selfInp.dstart selfInp.outer_len
                      selfInp.run_len selfInp.drs selfInp.dmax split.axis first count base =
                      ok (.Ok dsum, dext) →
                    copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride selfInp.sstride
                      selfInp.sc false dsum.start dsum.run_stride selfInp.dstride selfInp.dc src_s part =
                      ok (.Ok (), c1, c2, part') →
                    ∀ y < part.length, dstAfterSelf[base.val + y]? = part'.val[y]?))))
    (hunpackSteps : ∀ j : Fin (PS.parts t),
      (peer_transfer_slice (peers ⟨c t, valid_of_change h hc t⟩ j) false
          (some (selfCoord ⟨c t, valid_of_change h hc t⟩)) none extra_count = ok (.Ok none) →
        dstBuf j.succ = dstBuf j.castSucc) ∧
      (∀ sl, peer_transfer_slice (peers ⟨c t, valid_of_change h hc t⟩ j) false
          (some (selfCoord ⟨c t, valid_of_change h hc t⟩)) none extra_count = ok (.Ok (some sl)) →
        ∃ (peerInp : UnpackPeerInputs n), peerInp.Valid PS PD t w c j ∧
          (((∀ x, (PD.layout c).localLen * extra_count.val ≤ x →
              (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
            ∃ chunks : List (ℕ × ℕ),
              CoversSlabs extra_count.val chunks ∧
              ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                ∀ (src_batch dst_batch : Std.Usize),
                  src_batch.val = ch.1 + i → dst_batch.val = i →
                  ∀ b, batch_block_bounds src_batch sl.segment_start sl.spatial_len dst_batch 0#usize
                    dst_local_len = ok (.Ok b) →
                  ∀ (src_s dst_s : Slice α),
                    src_s.length = sl.spatial_len.val → dst_s.length = (PD.layout c).localLen →
                    (∀ s < src_s.length, src_s.val[s]? = recvAfter[b.src_start.val + s]?) →
                    (∀ y < dst_s.length, dst_s.val[y]? =
                      (dstBuf j.castSucc)[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]?) →
                    ∀ c1 c2 dst',
                      copy_region inst peerInp.extent peerInp.outer_len true peerInp.start
                        peerInp.rs peerInp.stride peerInp.sc false peerInp.start
                        peerInp.rs peerInp.stride peerInp.dc src_s dst_s =
                        ok (.Ok (), c1, c2, dst') →
                      ∀ y < (PD.layout c).localLen,
                        (dstBuf j.succ)[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]? = dst'.val[y]?)
          ∨
          (extra_count.val = 1 ∧
            (∀ x, (PD.layout c).localLen ≤ x → (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
            ∃ split, select_slab_split peerInp.extent peerInp.stride peerInp.start =
                ok (.Ok (some split)) ∧
            ∀ b, batch_block_bounds 0#usize sl.segment_start sl.spatial_len 0#usize 0#usize
              dst_local_len = ok (.Ok b) →
            ∀ pmax pstride, packed_walk_strides peerInp.extent peerInp.pstride_buf =
              ok (.Ok pmax, pstride) →
            ∀ (ax : Fin (n + 1)), split.axis.val = ax.val →
            ∃ slabs : List (ℕ × ℕ),
              CoversSlabs ((permuteRegion w (recvRegion PS PD t c j.val)).ext ax) slabs ∧
              (∀ x < (PD.layout c).localLen,
                x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
              ∀ (src_s dst_s : Slice α),
                src_s.length = sl.spatial_len.val → dst_s.length = (PD.layout c).localLen →
                (∀ s < src_s.length, src_s.val[s]? = recvAfter[b.src_start.val + s]?) →
                (∀ y < dst_s.length, dst_s.val[y]? = (dstBuf j.castSucc)[y]?) →
                ∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice α),
                  first.val = s.1 → count.val = s.2 →
                  base.val = split.dst_start.val + s.1 * split.slab.val →
                  part.length = s.2 * split.slab.val →
                  (∀ y < part.length, part.val[y]? = dst_s.val[base.val + y]?) →
                  ∀ ssum sext dsum dext c1 c2 part',
                    slab_walk peerInp.extent pstride 0#usize peerInp.outer_len
                      peerInp.run_len 1#usize pmax split.axis first count 0#usize =
                      ok (.Ok ssum, sext) →
                    slab_walk peerInp.extent peerInp.stride peerInp.start peerInp.outer_len
                      peerInp.run_len peerInp.rs peerInp.max_off split.axis first count base =
                      ok (.Ok dsum, dext) →
                    copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride pstride
                      peerInp.sc false dsum.start dsum.run_stride peerInp.stride peerInp.dc src_s part =
                      ok (.Ok (), c1, c2, part') →
                    ∀ y < part.length, (dstBuf j.succ)[base.val + y]? = part'.val[y]?)))) :
    (∀ slot < (PD.layout c).localLen * extra_count.val,
      (dstBuf (Fin.last (PS.parts t)))[slot]? =
        some (distributedDstBuf PS PD t h extra_count.val src fallback c slot)) ∧
    (∀ x, (PD.layout c).localLen * extra_count.val ≤ x →
      (dstBuf (Fin.last (PS.parts t)))[x]? = dstBefore[x]?) := by
  obtain ⟨_, hdst, htail⟩ := p2p_views_end_to_end PS PD t h subSem w c hc extra_count
    src_local_len dst_local_len self_ranges peers selfCoord src before hstarts hends hszFit
    hsrcLoc hdstLoc hpeers hsendFit hsrcFit hdstFit hrecvFit srcBuf sendBufSeq sendSlices
    recvBefore recvAfter dstBefore dstAfterSelf dstBuf hsrcBufLen hsrcBufVal hsendBufLen
    hpackSteps hsliceSend hrecvLen hsliceRecv hrecvPres hdst0 hdstBeforeLen hdstBeforeVal
    hdstBufLen hselfZero hselfStep hunpackSteps
  refine ⟨fun slot hlt => ?_, htail⟩
  rw [hdst slot hlt]
  congr 1
  exact (unpackFrom_eq_all_four PS PD t h c hc extra_count.val src before fallback slot hlt).2.2.1

/-- **`TransposeExchange.skipSelfDstBuf`** (`PointToPointTransposePlan::execute_views`,
observation `dst-buffer`): end-to-end composition proving self is skipped in pack/exchange/unpack
and copied directly via `copy_self_region_regions`, and every active destination slot holds
`skipSelfDstBuf PS PD t h extra src fallback c slot`, while preserving tail slots. -/
theorem skipSelfDstBuf_final {n M : ℕ} {α : Type} {inst : core.marker.Copy α}
    (PS PD : Pencil (n + 1) M) (t : Fin M) (h : DecompChange PS PD t)
    (subSem : MpiSemantics (PS.parts t))
    (w : Equiv.Perm (Fin (n + 1))) (c : Fin M → ℕ) (hc : PD.Valid c)
    (extra_count : Std.Usize) (src_local_len : Fin (PS.parts t) → Std.Usize)
    (dst_local_len : Std.Usize) (self_ranges : Slice AxisRange)
    (peers : Fin (PS.parts t) → Fin (PS.parts t) → PeerSegment)
    (selfCoord : Fin (PS.parts t) → Std.Usize)
    (src : (Fin M → ℕ) → ℕ → α) (before : ℕ → α) (fallback : α)
    (hstarts : starts self_ranges = List.ofFn (sendRegion PS PD t c (c t)).lo)
    (hends : ends self_ranges = List.ofFn (sendRegion PS PD t c (c t)).hi)
    (hszFit : (sendRegion PS PD t c (c t)).size ≤ Usize.max)
    (hsrcLoc : ∀ j : Fin (PS.parts t),
      (src_local_len j).val = (PS.layout (Function.update c t j.val)).localLen)
    (hdstLoc : dst_local_len.val = (PD.layout c).localLen)
    (hpeers : ∀ (j k : Fin (PS.parts t)),
      let cj := Function.update c t j.val
      (peers j k).send_len.val = sendSize PS PD t cj k.val ∧
      (peers j k).send_displacement.val = sendDisp PS PD t cj k.val ∧
      (peers j k).receive_len.val = recvSize PS PD t cj k.val ∧
      (peers j k).receive_displacement.val = recvDisp PS PD t cj k.val ∧
      ((peers j k).coordinate = selfCoord j ↔ k.val = j.val))
    (hsendFit : ∀ j : Fin (PS.parts t),
      sendLen PS PD t (Function.update c t j.val) extra_count.val ≤ Usize.max)
    (hsrcFit : ∀ j : Fin (PS.parts t),
      (PS.layout (Function.update c t j.val)).localLen * extra_count.val ≤ Usize.max)
    (hdstFit : (PD.layout c).localLen * extra_count.val ≤ Usize.max)
    (hrecvFit : recvLen PS PD t c extra_count.val ≤ Usize.max)
    (srcBuf : Fin (PS.parts t) → List α)
    (sendBufSeq : Fin (PS.parts t) → Fin (PS.parts t + 1) → List α)
    (sendSlices : Fin (PS.parts t) → Fin (PS.parts t) → List α)
    (recvBefore recvAfter dstBefore dstAfterSelf : List α)
    (dstBuf : Fin (PS.parts t + 1) → List α)
    (hsrcBufLen : ∀ j : Fin (PS.parts t),
      (PS.layout (Function.update c t j.val)).localLen * extra_count.val ≤ (srcBuf j).length)
    (hsrcBufVal : ∀ j : Fin (PS.parts t),
      ∀ i < (PS.layout (Function.update c t j.val)).localLen * extra_count.val,
        (srcBuf j)[i]? = some (src (Function.update c t j.val) i))
    (hsendBufLen : ∀ (j k : Fin (PS.parts t)),
      sendLen PS PD t (Function.update c t j.val) extra_count.val ≤ (sendBufSeq j k.castSucc).length)
    (hpackSteps : ∀ (j k : Fin (PS.parts t)),
      (peer_transfer_slice (peers j k) true (some (selfCoord j)) none extra_count = ok (.Ok none) →
        sendBufSeq j k.succ = sendBufSeq j k.castSucc) ∧
      (∀ sl, peer_transfer_slice (peers j k) true (some (selfCoord j)) none extra_count =
          ok (.Ok (some sl)) →
        ∃ (inp : PackPeerInputs n), inp.Valid PS PD t w (Function.update c t j.val) k ∧
          (∀ x, x < sl.segment_start.val ∨ sl.segment_end.val ≤ x →
            (sendBufSeq j k.succ)[x]? = (sendBufSeq j k.castSucc)[x]?) ∧
          ∀ (batch : Std.Usize), batch.val < extra_count.val →
            ∀ b, batch_block_bounds batch 0#usize (src_local_len j) batch sl.segment_start
              sl.spatial_len = ok (.Ok b) →
            ∀ (src_s dst_s : Slice α),
              src_s.length = (PS.layout (Function.update c t j.val)).localLen →
              dst_s.length = sl.spatial_len.val →
              (∀ i < src_s.length, src_s.val[i]? = (srcBuf j)[b.src_start.val + i]?) →
              (∀ i < dst_s.length, dst_s.val[i]? = (sendBufSeq j k.castSucc)[b.dst_start.val + i]?) →
              ∀ c1 c2 dst',
                copy_region inst inp.extent inp.outer_len false inp.start
                  inp.rs inp.stride inp.sc true 0#usize 1#usize
                  inp.stride inp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                ∀ i < sl.spatial_len.val, (sendBufSeq j k.succ)[b.dst_start.val + i]? = dst'.val[i]?))
    (hsliceSend : ∀ (j k : Fin (PS.parts t)) (sl : PeerTransferSlice),
      peer_transfer_slice (peers j k) true (some (selfCoord j)) none extra_count =
        ok (.Ok (some sl)) →
      ∀ off < sl.segment_end.val - sl.segment_start.val,
        (sendSlices j k)[off]? = (sendBufSeq j (Fin.last (PS.parts t)))[sl.segment_start.val + off]?)
    (hrecvLen : recvLen PS PD t c extra_count.val ≤ recvAfter.length)
    (hsliceRecv : ∀ (j : Fin (PS.parts t)) (sl : PeerTransferSlice),
      peer_transfer_slice (peers ⟨c t, valid_of_change h hc t⟩ j) false none
        (some (selfCoord ⟨c t, valid_of_change h hc t⟩)) extra_count = ok (.Ok (some sl)) →
      sl.use_send_source = false →
      ∀ off < sl.segment_end.val - sl.segment_start.val,
        recvAfter[sl.segment_start.val + off]? =
          (subSem.p2pRecv sendSlices ⟨c t, valid_of_change h hc t⟩ j)[off]?)
    (hrecvPres : ∀ x,
      (∀ (j : Fin (PS.parts t)) (sl : PeerTransferSlice),
        peer_transfer_slice (peers ⟨c t, valid_of_change h hc t⟩ j) false none
          (some (selfCoord ⟨c t, valid_of_change h hc t⟩)) extra_count = ok (.Ok (some sl)) →
        sl.use_send_source = false →
        x < sl.segment_start.val ∨ sl.segment_end.val ≤ x) →
      recvAfter[x]? = recvBefore[x]?)
    (hdst0 : dstBuf 0 = dstAfterSelf)
    (hdstBeforeLen : (PD.layout c).localLen * extra_count.val ≤ dstBefore.length)
    (hdstBeforeVal : ∀ x < dstBefore.length, dstBefore[x]? = some (before x))
    (hdstBufLen : ∀ j : Fin (PS.parts t),
      (PD.layout c).localLen * extra_count.val ≤ (dstBuf j.castSucc).length)
    (hselfZero : extra_count.val = 0 → dstAfterSelf = dstBefore)
    (hselfStep : ∀ spU, 0 < extra_count.val → region_spatial_len self_ranges = ok (.Ok spU) →
      (spU.val = 0 → dstAfterSelf = dstBefore) ∧
      (0 < spU.val →
        ∃ (selfInp : SelfCopyInputs n), selfInp.Valid PS PD t c ∧
          (((∀ x, (PD.layout c).localLen * extra_count.val ≤ x →
              dstAfterSelf[x]? = dstBefore[x]?) ∧
            ∃ chunks : List (ℕ × ℕ),
              CoversSlabs extra_count.val chunks ∧
              ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                ∀ (src_batch dst_batch : Std.Usize),
                  src_batch.val = ch.1 + i → dst_batch.val = i →
                  ∀ b, batch_block_bounds src_batch 0#usize (src_local_len ⟨c t, valid_of_change h hc t⟩)
                    dst_batch 0#usize dst_local_len = ok (.Ok b) →
                  ∀ (src_s dst_s : Slice α),
                    src_s.length = (PS.layout c).localLen → dst_s.length = (PD.layout c).localLen →
                    (∀ i < src_s.length, src_s.val[i]? = (srcBuf ⟨c t, valid_of_change h hc t⟩)[b.src_start.val + i]?) →
                    (∀ y < dst_s.length, dst_s.val[y]? =
                      dstBefore[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]?) →
                    ∀ c1 c2 dst',
                      copy_region inst selfInp.extent selfInp.outer_len false selfInp.sstart selfInp.srs
                        selfInp.sstride selfInp.sc false selfInp.dstart selfInp.drs selfInp.dstride
                        selfInp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                      ∀ y < (PD.layout c).localLen,
                        dstAfterSelf[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]? = dst'.val[y]?)
          ∨
          (extra_count.val = 1 ∧
            (∀ x, (PD.layout c).localLen ≤ x → dstAfterSelf[x]? = dstBefore[x]?) ∧
            ∃ split, select_slab_split selfInp.extent selfInp.dstride selfInp.dstart =
                ok (.Ok (some split)) ∧
            ∀ b, batch_block_bounds 0#usize 0#usize (src_local_len ⟨c t, valid_of_change h hc t⟩)
              0#usize 0#usize dst_local_len = ok (.Ok b) →
            ∀ (ax : Fin (n + 1)), split.axis.val = ax.val →
            ∃ slabs : List (ℕ × ℕ),
              CoversSlabs ((sendRegion PS PD t c (c t)).ext ax) slabs ∧
              (∀ x < (PD.layout c).localLen,
                x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                dstAfterSelf[x]? = dstBefore[x]?) ∧
              ∀ (src_s dst_s : Slice α),
                src_s.length = (PS.layout c).localLen → dst_s.length = (PD.layout c).localLen →
                (∀ i < src_s.length, src_s.val[i]? = (srcBuf ⟨c t, valid_of_change h hc t⟩)[i]?) →
                (∀ y < dst_s.length, dst_s.val[y]? = dstBefore[y]?) →
                ∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice α),
                  first.val = s.1 → count.val = s.2 →
                  base.val = split.dst_start.val + s.1 * split.slab.val →
                  part.length = s.2 * split.slab.val →
                  (∀ y < part.length, part.val[y]? = dst_s.val[base.val + y]?) →
                  ∀ ssum sext dsum dext c1 c2 part',
                    slab_walk selfInp.extent selfInp.sstride selfInp.sstart selfInp.outer_len
                      selfInp.run_len selfInp.srs selfInp.smax split.axis first count 0#usize =
                      ok (.Ok ssum, sext) →
                    slab_walk selfInp.extent selfInp.dstride selfInp.dstart selfInp.outer_len
                      selfInp.run_len selfInp.drs selfInp.dmax split.axis first count base =
                      ok (.Ok dsum, dext) →
                    copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride selfInp.sstride
                      selfInp.sc false dsum.start dsum.run_stride selfInp.dstride selfInp.dc src_s part =
                      ok (.Ok (), c1, c2, part') →
                    ∀ y < part.length, dstAfterSelf[base.val + y]? = part'.val[y]?))))
    (hunpackSteps : ∀ j : Fin (PS.parts t),
      (peer_transfer_slice (peers ⟨c t, valid_of_change h hc t⟩ j) false
          (some (selfCoord ⟨c t, valid_of_change h hc t⟩)) none extra_count = ok (.Ok none) →
        dstBuf j.succ = dstBuf j.castSucc) ∧
      (∀ sl, peer_transfer_slice (peers ⟨c t, valid_of_change h hc t⟩ j) false
          (some (selfCoord ⟨c t, valid_of_change h hc t⟩)) none extra_count = ok (.Ok (some sl)) →
        ∃ (peerInp : UnpackPeerInputs n), peerInp.Valid PS PD t w c j ∧
          (((∀ x, (PD.layout c).localLen * extra_count.val ≤ x →
              (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
            ∃ chunks : List (ℕ × ℕ),
              CoversSlabs extra_count.val chunks ∧
              ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                ∀ (src_batch dst_batch : Std.Usize),
                  src_batch.val = ch.1 + i → dst_batch.val = i →
                  ∀ b, batch_block_bounds src_batch sl.segment_start sl.spatial_len dst_batch 0#usize
                    dst_local_len = ok (.Ok b) →
                  ∀ (src_s dst_s : Slice α),
                    src_s.length = sl.spatial_len.val → dst_s.length = (PD.layout c).localLen →
                    (∀ s < src_s.length, src_s.val[s]? = recvAfter[b.src_start.val + s]?) →
                    (∀ y < dst_s.length, dst_s.val[y]? =
                      (dstBuf j.castSucc)[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]?) →
                    ∀ c1 c2 dst',
                      copy_region inst peerInp.extent peerInp.outer_len true peerInp.start
                        peerInp.rs peerInp.stride peerInp.sc false peerInp.start
                        peerInp.rs peerInp.stride peerInp.dc src_s dst_s =
                        ok (.Ok (), c1, c2, dst') →
                      ∀ y < (PD.layout c).localLen,
                        (dstBuf j.succ)[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]? = dst'.val[y]?)
          ∨
          (extra_count.val = 1 ∧
            (∀ x, (PD.layout c).localLen ≤ x → (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
            ∃ split, select_slab_split peerInp.extent peerInp.stride peerInp.start =
                ok (.Ok (some split)) ∧
            ∀ b, batch_block_bounds 0#usize sl.segment_start sl.spatial_len 0#usize 0#usize
              dst_local_len = ok (.Ok b) →
            ∀ pmax pstride, packed_walk_strides peerInp.extent peerInp.pstride_buf =
              ok (.Ok pmax, pstride) →
            ∀ (ax : Fin (n + 1)), split.axis.val = ax.val →
            ∃ slabs : List (ℕ × ℕ),
              CoversSlabs ((permuteRegion w (recvRegion PS PD t c j.val)).ext ax) slabs ∧
              (∀ x < (PD.layout c).localLen,
                x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
              ∀ (src_s dst_s : Slice α),
                src_s.length = sl.spatial_len.val → dst_s.length = (PD.layout c).localLen →
                (∀ s < src_s.length, src_s.val[s]? = recvAfter[b.src_start.val + s]?) →
                (∀ y < dst_s.length, dst_s.val[y]? = (dstBuf j.castSucc)[y]?) →
                ∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice α),
                  first.val = s.1 → count.val = s.2 →
                  base.val = split.dst_start.val + s.1 * split.slab.val →
                  part.length = s.2 * split.slab.val →
                  (∀ y < part.length, part.val[y]? = dst_s.val[base.val + y]?) →
                  ∀ ssum sext dsum dext c1 c2 part',
                    slab_walk peerInp.extent pstride 0#usize peerInp.outer_len
                      peerInp.run_len 1#usize pmax split.axis first count 0#usize =
                      ok (.Ok ssum, sext) →
                    slab_walk peerInp.extent peerInp.stride peerInp.start peerInp.outer_len
                      peerInp.run_len peerInp.rs peerInp.max_off split.axis first count base =
                      ok (.Ok dsum, dext) →
                    copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride pstride
                      peerInp.sc false dsum.start dsum.run_stride peerInp.stride peerInp.dc src_s part =
                      ok (.Ok (), c1, c2, part') →
                    ∀ y < part.length, (dstBuf j.succ)[base.val + y]? = part'.val[y]?)))) :
    (∀ slot < (PD.layout c).localLen * extra_count.val,
      (dstBuf (Fin.last (PS.parts t)))[slot]? =
        some (skipSelfDstBuf PS PD t h extra_count.val src fallback c slot)) ∧
    (∀ x, (PD.layout c).localLen * extra_count.val ≤ x →
      (dstBuf (Fin.last (PS.parts t)))[x]? = dstBefore[x]?) := by
  obtain ⟨_, hdst, htail⟩ := p2p_views_end_to_end PS PD t h subSem w c hc extra_count
    src_local_len dst_local_len self_ranges peers selfCoord src before hstarts hends hszFit
    hsrcLoc hdstLoc hpeers hsendFit hsrcFit hdstFit hrecvFit srcBuf sendBufSeq sendSlices
    recvBefore recvAfter dstBefore dstAfterSelf dstBuf hsrcBufLen hsrcBufVal hsendBufLen
    hpackSteps hsliceSend hrecvLen hsliceRecv hrecvPres hdst0 hdstBeforeLen hdstBeforeVal
    hdstBufLen hselfZero hselfStep hunpackSteps
  refine ⟨fun slot hlt => ?_, htail⟩
  rw [hdst slot hlt]
  congr 1
  exact (unpackFrom_eq_all_four PS PD t h c hc extra_count.val src before fallback slot hlt).2.2.2

end PencilSpec.Impl.Array.Transpose.P2pExchange
