import Aeneas
import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Array.TransposeExchange
import PencilSpec.Algorithm.Array.TransposeExecution
import PencilSpec.Impl.Array.Transpose.PreflightCounts
import PencilSpec.Impl.Array.Transpose.ExchangeBuffers
import PencilSpec.Impl.Array.Transpose.ExecutionSteps

/-!
# Composed Alltoallv transpose exchange under `MpiSemantics` (#445, 10d1)

Bridges `fill_exchange_counts` (`chk = true`, zeroing self send/receive counts), `pack_source`
(`ExchangeBuffers.pack_loop_refines`), `MpiSemantics.alltoallv` (pairwise count matching
`sendCounts s r = recvCounts r s`, allowing uneven per-rank totals), and `unpack_views`
(`ExchangeBuffers.unpack_index_final`, `ExecutionSteps.unpack_from_views_final`) on the 1-D
subcommunicator along changed axis `t`:

- `fill_exchange_counts_alltoallv_values`: exact `sc', sd', rc', rd'` slices written by
  `fill_exchange_counts` for Alltoallv (`chk = true`), including self-count zeroing.
- `alltoallv_exchange_wire_bridge`: connects `MpiSemantics.alltoallv` with `wireSendEquiv` and
  `wireRecvEquiv` under arbitrary wire axis permutation `w`, preserving both the skipped
  self-receive segment and the receive-buffer tail.
- `exchangedBuffer_final`, `unpackSlot_final`, `skipSelfDstBuf_final`, `distributedDstBuf_final`:
  the four `TransposeExchange` coverage finals for `AllToAllvTransposePlan::execute_views`,
  covering both `Serial`/multi-batch `Region::blocks` and single-batch parallel `Exec::copy`
  slab-split.
-/

namespace PencilSpec.Impl.Array.Transpose.AlltoallvExchange

open Aeneas Aeneas.Std Result
open PencilSpec.Algorithm
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.TransposeKernel
open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
open PencilSpec.Algorithm.Array.TransposeBuffer
open PencilSpec.Algorithm.Array.TransposeDistributed
open PencilSpec.Algorithm.Array.TransposeExchange
open PencilSpec.Algorithm.Array.TransposeExecution
open PencilSpec.Algorithm.Array.TransposePreflight
open PencilSpec.Algorithm.Array.RegionWalk.Core
open PencilSpec.Algorithm.Array.RegionWalk.Distributed
open PencilSpec.Impl.Array.Transpose.PreflightCounts
open PencilSpec.Impl.Array.Transpose.Regions
open PencilSpec.Impl.Array.Transpose.Shared
open PencilSpec.Impl.Array.Transpose.TransferBounds
open PencilSpec.Impl.Array.Transpose.SlabCopy
open PencilSpec.Impl.Array.Transpose.ExchangeBuffers
open PencilSpec.Impl.Array.Transpose.ExecutionSteps

/-! ## Exact count and displacement slices from `fill_exchange_counts` (`AllToAllv`) -/

private lemma ivals_get_val (s : Slice Std.I32) (k : ℕ) (hk : k < s.length) :
    (ivals s)[k]! = (s.val[k]!).val := by
  unfold ivals
  have hk' : k < s.val.length := hk
  rw [List.getElem!_eq_getElem?_getD, List.getElem?_map, List.getElem?_eq_getElem hk']
  rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hk']
  rfl

private lemma slice_set_get_eq (s : Slice Std.I32) (idx : Std.Usize) (v : Std.I32) (k : ℕ)
    (hk : k < s.length) :
    ((s.set idx v).val[k]!).val = if k = idx.val then v.val else (s.val[k]!).val := by
  have hlen : (s.set idx v).length = s.length := by simp [Slice.length]
  rw [← ivals_get_val (s.set idx v) k (by omega), ← ivals_get_val s k hk, ivals_set]
  simp only [List.getElem!_eq_getElem?_getD, List.getElem?_set]
  have hk' : k < (ivals s).length := by simpa [ivals, Slice.length] using hk
  by_cases h1 : k = idx.val
  · subst h1
    have hlt : idx.val < s.val.length := hk
    simp [hlt]
  · have hne : idx.val ≠ k := Ne.symm h1
    simp [hne, h1, List.getElem?_eq_getElem hk']

/-- On a successful Alltoallv (`chk = true`) call of `fill_exchange_counts`, the output slices
`sc', sd', rc', rd'` have length `segs.length`, zero the self peer's send and receive counts, and
store every other peer's scaled counts and every peer's scaled displacements at `seg.rank`. -/
theorem fill_exchange_counts_alltoallv_values (segs : Slice PeerSegment) (key : ExchangeKey)
    (extent cmax sreq rreq selfIndex : Std.Usize) (sc sd rc rd : Slice Std.I32)
    (hsc : sc.length = segs.length) (hrc : rc.length = segs.length)
    (hsd : sd.length = segs.length) (hrd : rd.length = segs.length)
    (hself : selfIndex.val < segs.length)
    (hcmax : cmax.val ≤ 2147483647) (hnodup : (segs.val.map (·.rank.val)).Nodup)
    (sc' sd' rc' rd' : Slice Std.I32)
    (hrun : fill_exchange_counts segs key extent true cmax sreq rreq selfIndex sc sd rc rd =
      ok (.Ok (), sc', sd', rc', rd')) :
    sc'.length = segs.length ∧ sd'.length = segs.length ∧
    rc'.length = segs.length ∧ rd'.length = segs.length ∧
    ∀ j (hj : j < segs.length),
      let rk := (segs.val[j]'hj).rank.val
      rk < segs.length ∧
      (sc'.val[rk]!).val =
        (if rk = (segs.val[selfIndex.val]'hself).rank.val then 0
         else ((segs.val[j]'hj).send_len.val * key.extra_count.val : ℤ)) ∧
      (rc'.val[rk]!).val =
        (if rk = (segs.val[selfIndex.val]'hself).rank.val then 0
         else ((segs.val[j]'hj).receive_len.val * key.extra_count.val : ℤ)) ∧
      (sd'.val[rk]!).val = ((segs.val[j]'hj).send_displacement.val * key.extra_count.val : ℤ) ∧
      (rd'.val[rk]!).val = ((segs.val[j]'hj).receive_displacement.val * key.extra_count.val : ℤ) := by
  obtain ⟨res, sc1, sd1, rc1, rd1, hw, hl1, hl2, hl3, hl4, hmodel, hcounts⟩ :=
    write_peer_counts_spec segs key.extra_count extent cmax sreq rreq true sc sd rc rd
      hsc hrc hsd hrd hcmax hnodup
  unfold fill_exchange_counts at hrun
  simp only [ite_true] at hrun hl3 hl4
  have hlenSc : (Slice.len sc != Slice.len segs) = false := by
    rw [bne_eq_false_iff_eq]; exact UScalar.eq_of_val_eq (by simpa [Slice.length] using hsc)
  have hlenRc : (Slice.len rc != Slice.len segs) = false := by
    rw [bne_eq_false_iff_eq]; exact UScalar.eq_of_val_eq (by simpa [Slice.length] using hrc)
  have hlenSd : (Slice.len sd != Slice.len segs) = false := by
    rw [bne_eq_false_iff_eq]; exact UScalar.eq_of_val_eq (by simpa [Slice.length] using hsd)
  have hlenRd : (Slice.len rd != Slice.len segs) = false := by
    rw [bne_eq_false_iff_eq]; exact UScalar.eq_of_val_eq (by simpa [Slice.length] using hrd)
  have hselfGe : ¬ selfIndex >= Slice.len segs := by
    simp [Slice.length] at hself ⊢; omega
  simp only [hlenSc, hlenRc, hlenSd, hlenRd, hselfGe, Bool.false_eq_true, ite_false,
    bind_ok, hw] at hrun
  cases res with
  | Err e =>
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at hrun
  | Ok u =>
    have hnone : firstFailure segs.val (fun s => peerChecks Usize.max cmax.val (modeOf true)
        extent.val key.extra_count.val segs.length (sreq.val, rreq.val) (peerModel false s)) =
        none := by
      cases h : firstFailure segs.val (fun s => peerChecks Usize.max cmax.val (modeOf true)
          extent.val key.extra_count.val segs.length (sreq.val, rreq.val) (peerModel false s)) with
      | none => rfl
      | some _ => rw [h] at hmodel; simp [resModel] at hmodel
    have hall : ∀ s ∈ segs.val, peerChecks Usize.max cmax.val (modeOf true) extent.val
        key.extra_count.val segs.length (sreq.val, rreq.val) (peerModel false s) = .ok () := by
      intro s hs
      have := List.findSome?_eq_none_iff.mp hnone s hs
      cases h : peerChecks Usize.max cmax.val (modeOf true) extent.val key.extra_count.val
        segs.length (sreq.val, rreq.val) (peerModel false s) <;> simp_all
    have hrank : ∀ j (hj : j < segs.length), (segs.val[j]'hj).rank.val < segs.length := by
      intro j hj
      have := hall _ (List.getElem_mem hj)
      by_contra hr
      unfold peerChecks at this
      simp [peerModel, show (segs.val[j]'hj).rank.val ≥ segs.length by omega] at this
    have hc := hcounts rfl
    obtain ⟨st, hst, _⟩ := counts_total_spec sc1 key.source_len
    obtain ⟨rt, hrt, _⟩ := counts_total_spec rc1 key.destination_len
    simp [core.result.Result.Insts.CoreOpsTry.branch, usize_bne_iff, ne_eq] at hrun
    by_cases hsreq : sreq.val = key.source_len.val
    · by_cases hrreq : rreq.val = key.destination_len.val
      · simp [hsreq, hrreq, hst, hrt] at hrun
        rcases st with _ | stv <;> rcases rt with _ | rtv
        · simp at hrun
        · simp at hrun
        · simp at hrun
        · by_cases hstEq : stv.val = key.source_len.val
          · by_cases hrtEq : rtv.val = key.destination_len.val
            · have hsr : (segs.val[selfIndex.val]'hself).rank.val < sc1.length := by
                rw [hl1]; exact hrank _ hself
              have hrr : (segs.val[selfIndex.val]'hself).rank.val < rc1.length := by
                rw [hl2]; exact hrank _ hself
              simp [hstEq, hrtEq, usize_eq_iff, slice_index_ok segs selfIndex hself,
                slice_update_ok sc1 _ _ hsr, slice_update_ok rc1 _ _ hrr] at hrun
              rcases hrun with ⟨hscEq, hsdEq, hrcEq, hrdEq⟩
              subst hscEq hsdEq hrcEq hrdEq
              refine ⟨by simp [Slice.length, hl1], hl3, by simp [Slice.length, hl2], hl4,
                fun j hj => ?_⟩
              have hrk : (segs.val[j]'hj).rank.val < segs.length := hrank j hj
              obtain ⟨c1, c2, c3⟩ := hc j hj hj
              obtain ⟨c3a, c3b⟩ := c3 rfl
              refine ⟨hrk, ?_, ?_, ?_, ?_⟩
              · rw [slice_set_get_eq sc1 _ 0#i32 _ (by omega)]
                split_ifs with heqR
                · rfl
                · rw [← ivals_get_val sc1 _ (by omega)]; exact c1
              · rw [slice_set_get_eq rc1 _ 0#i32 _ (by omega)]
                split_ifs with heqR
                · rfl
                · rw [← ivals_get_val rc1 _ (by omega)]; exact c2
              · rw [← ivals_get_val sd1 _ (by omega)]; exact c3a
              · rw [← ivals_get_val rd1 _ (by omega)]; exact c3b
            · simp [hstEq, hrtEq, usize_eq_iff] at hrun
          · simp [hstEq, usize_eq_iff] at hrun
      · simp [hsreq, hrreq] at hrun
    · simp [hsreq] at hrun

/-! ## Subcommunicator wire bridge (`MpiSemantics.alltoallv`) -/

section SubcommBridge

variable {n M : ℕ} {α : Type} (PS PD : Pencil (n + 1) M) (t : Fin M)

/-- Coordinates of subcommunicator rank `r` along changed axis `t`, fixing off-axis `c₀`. -/
def subCoord (c₀ : Fin M → ℕ) (r : Fin (PS.parts t)) : Fin M → ℕ :=
  Function.update c₀ t r.val

/-- Alltoallv send counts (self zeroed) for subcommunicator rank `r` to peer `p`. -/
def a2aSendCounts (c₀ : Fin M → ℕ) (extra : ℕ) (r p : Fin (PS.parts t)) : ℕ :=
  if p = r then 0 else sendSize PS PD t (subCoord PS t c₀ r) p.val * extra

/-- Alltoallv send displacements for subcommunicator rank `r` to peer `p`. -/
def a2aSendDisps (c₀ : Fin M → ℕ) (extra : ℕ) (r p : Fin (PS.parts t)) : ℕ :=
  sendDisp PS PD t (subCoord PS t c₀ r) p.val * extra

/-- Alltoallv receive counts (self zeroed) for subcommunicator rank `r` from peer `p`. -/
def a2aRecvCounts (c₀ : Fin M → ℕ) (extra : ℕ) (r p : Fin (PS.parts t)) : ℕ :=
  if p = r then 0 else recvSize PS PD t (subCoord PS t c₀ r) p.val * extra

/-- Alltoallv receive displacements for subcommunicator rank `r` from peer `p`. -/
def a2aRecvDisps (c₀ : Fin M → ℕ) (extra : ℕ) (r p : Fin (PS.parts t)) : ℕ :=
  recvDisp PS PD t (subCoord PS t c₀ r) p.val * extra

lemma sendRegion_subCoord_eq_recvRegion (c₀ : Fin M → ℕ) (r s : Fin (PS.parts t)) :
    sendRegion PS PD t (subCoord PS t c₀ s) r.val =
      recvRegion PS PD t (subCoord PS t c₀ r) s.val := by
  have h := sendRegion_of_recv PS PD t (subCoord PS t c₀ r) s.val
  simpa [subCoord, Function.update_idem] using h

private lemma recvDisp_mono_step (c : Fin M → ℕ) {a b : ℕ} (hab : a < b) :
    recvDisp PS PD t c a + recvSize PS PD t c a ≤ recvDisp PS PD t c b := by
  unfold recvDisp
  have hsplit : ∑ i ∈ Finset.range (a + 1), recvSize PS PD t c i ≤
      ∑ i ∈ Finset.range b, recvSize PS PD t c i :=
    Finset.sum_le_sum_of_subset (Finset.range_mono (Nat.succ_le_of_lt hab))
  rw [Finset.sum_range_succ] at hsplit
  exact hsplit

private lemma recv_seg_peer_disjoint (c : Fin M → ℕ) (extra : ℕ)
    {s₁ s₂ : Fin (PS.parts t)} (hne : s₁ ≠ s₂) {x : ℕ}
    (h1 : recvDisp PS PD t c s₁.val * extra ≤ x ∧
      x < recvDisp PS PD t c s₁.val * extra + recvSize PS PD t c s₁.val * extra)
    (h2 : recvDisp PS PD t c s₂.val * extra ≤ x ∧
      x < recvDisp PS PD t c s₂.val * extra + recvSize PS PD t c s₂.val * extra) : False := by
  rcases Nat.lt_or_gt_of_ne (fun h => hne (Fin.ext h)) with hlt | hgt
  · have hm := Nat.mul_le_mul_right extra (recvDisp_mono_step PS PD t c hlt)
    rw [Nat.add_mul] at hm; omega
  · have hm := Nat.mul_le_mul_right extra (recvDisp_mono_step PS PD t c hgt)
    rw [Nat.add_mul] at hm; omega

/-- Pairwise count matching (`sendCounts s r = recvCounts r s`), holding for arbitrary uneven
per-rank totals. -/
theorem a2a_counts_match (c₀ : Fin M → ℕ) (extra : ℕ) (s r : Fin (PS.parts t)) :
    a2aSendCounts PS PD t c₀ extra s r = a2aRecvCounts PS PD t c₀ extra r s := by
  unfold a2aSendCounts a2aRecvCounts
  by_cases hEq : r = s
  · subst hEq; simp
  · have hNe : s ≠ r := Ne.symm hEq
    simp only [hEq, hNe, ite_false]
    unfold sendSize recvSize
    rw [sendRegion_subCoord_eq_recvRegion]

/-- Receive segments of distinct senders are pairwise disjoint. -/
theorem a2a_recv_disjoint (c₀ : Fin M → ℕ) (extra : ℕ) (r s₁ s₂ : Fin (PS.parts t))
    (hne : s₁ ≠ s₂) (i₁ : ℕ) (hi₁ : i₁ < a2aRecvCounts PS PD t c₀ extra r s₁)
    (i₂ : ℕ) (hi₂ : i₂ < a2aRecvCounts PS PD t c₀ extra r s₂) :
    a2aRecvDisps PS PD t c₀ extra r s₁ + i₁ ≠ a2aRecvDisps PS PD t c₀ extra r s₂ + i₂ := by
  have hlt1 : i₁ < recvSize PS PD t (subCoord PS t c₀ r) s₁.val * extra := by
    unfold a2aRecvCounts at hi₁; split_ifs at hi₁ <;> omega
  have hlt2 : i₂ < recvSize PS PD t (subCoord PS t c₀ r) s₂.val * extra := by
    unfold a2aRecvCounts at hi₂; split_ifs at hi₂ <;> omega
  intro heq
  exact recv_seg_peer_disjoint PS PD t (subCoord PS t c₀ r) extra hne
    (x := a2aRecvDisps PS PD t c₀ extra r s₁ + i₁)
    ⟨Nat.le_add_right _ _, by unfold a2aRecvDisps; omega⟩
    ⟨by rw [heq]; exact Nat.le_add_right _ _, by rw [heq]; unfold a2aRecvDisps; omega⟩

lemma wireRecvEquiv_peerEquiv (w : Equiv.Perm (Fin (n + 1))) (c : Fin M → ℕ) (extra : ℕ)
    (k : Fin (PS.parts t)) (e : Fin extra) (s : Fin (recvSize PS PD t c k)) :
    (wireRecvEquiv PS PD t w c extra
      (PeerSlot.peerEquiv (PS.parts t) extra (recvSize PS PD t c) ⟨k, e, s⟩)).val =
      recvSegStart PS PD t c extra k.val e.val +
        (wireSlot w (recvRegion PS PD t c k.val)
          (Nat.lt_of_le_of_lt (Nat.zero_le _) s.isLt) s).val := by
  unfold wireRecvEquiv wireBufEquiv
  change ((PeerSlot.peerEquiv (PS.parts t) extra (fun k => (recvRegion PS PD t c k).size))
    (wirePeerSlotEquiv w (PS.parts t) extra (recvRegion PS PD t c)
      ((PeerSlot.peerEquiv (PS.parts t) extra (fun k => (recvRegion PS PD t c k).size)).symm
        ((PeerSlot.peerEquiv (PS.parts t) extra (fun k => (recvRegion PS PD t c k).size))
          ⟨k, e, s⟩)))).val = _
  rw [Equiv.symm_apply_apply]
  exact recvIndex_seg PS PD t c extra k e _

lemma wireSlot_congr_region (w : Equiv.Perm (Fin (n + 1))) {r₁ r₂ : Region (n + 1)}
    (hr : r₁ = r₂) (hpos₁ : 0 < r₁.size) (hpos₂ : 0 < r₂.size)
    (s₁ : Fin r₁.size) (s₂ : Fin r₂.size) (hs : s₁.val = s₂.val) :
    (wireSlot w r₁ hpos₁ s₁).val = (wireSlot w r₂ hpos₂ s₂).val := by
  subst hr
  have : s₁ = s₂ := Fin.ext hs
  subst this; rfl

/-- **Alltoallv wire bridge.** Under `MpiSemantics.alltoallv` on the 1-D subcommunicator of
`PS.parts t` ranks (with pairwise count matching and self counts zeroed), every rank's post-exchange
receive buffer:
1. preserves length,
2. holds `exchangedBuffer` under `wireRecvEquiv` at every non-self slot,
3. preserves `recvBefore r` at every self-receive slot, and
4. preserves `recvBefore r` at every tail slot `≥ recvLen`. -/
theorem alltoallv_exchange_wire_bridge [NeZero (PS.parts t)]
    (semSub : MpiSemantics (PS.parts t))
    (w : Equiv.Perm (Fin (n + 1))) (c₀ : Fin M → ℕ) (extra : ℕ)
    (src : (Fin M → ℕ) → ℕ → α)
    (sendBuf recvBefore : Fin (PS.parts t) → List α)
    (hsendLen : ∀ s : Fin (PS.parts t),
      sendLen PS PD t (subCoord PS t c₀ s) extra ≤ (sendBuf s).length)
    (hsendVal : ∀ (s : Fin (PS.parts t))
      (i : Fin (sendLen PS PD t (subCoord PS t c₀ s) extra)),
      ((PeerSlot.peerEquiv (PS.parts t) extra
        (sendSize PS PD t (subCoord PS t c₀ s))).symm i).1 ≠ s →
      (sendBuf s)[(wireSendEquiv PS PD t w (subCoord PS t c₀ s) extra i).val]? =
        some (sendBuffer PS PD t (subCoord PS t c₀ s) extra src i))
    (hrecvLen : ∀ r : Fin (PS.parts t),
      recvLen PS PD t (subCoord PS t c₀ r) extra ≤ (recvBefore r).length) :
    let recvAfter := semSub.alltoallv sendBuf
      (a2aSendCounts PS PD t c₀ extra) (a2aSendDisps PS PD t c₀ extra)
      (a2aRecvCounts PS PD t c₀ extra) (a2aRecvDisps PS PD t c₀ extra) recvBefore
    ∀ r : Fin (PS.parts t),
      (recvAfter r).length = (recvBefore r).length ∧
      (∀ i : Fin (recvLen PS PD t (subCoord PS t c₀ r) extra),
        ((PeerSlot.peerEquiv (PS.parts t) extra
          (recvSize PS PD t (subCoord PS t c₀ r))).symm i).1 ≠ r →
        (recvAfter r)[(wireRecvEquiv PS PD t w (subCoord PS t c₀ r) extra i).val]? =
          some (exchangedBuffer PS PD t (subCoord PS t c₀ r)
            (by simpa [subCoord] using r.isLt) extra src i)) ∧
      (∀ i : Fin (recvLen PS PD t (subCoord PS t c₀ r) extra),
        ((PeerSlot.peerEquiv (PS.parts t) extra
          (recvSize PS PD t (subCoord PS t c₀ r))).symm i).1 = r →
        (recvAfter r)[(wireRecvEquiv PS PD t w (subCoord PS t c₀ r) extra i).val]? =
          (recvBefore r)[(wireRecvEquiv PS PD t w (subCoord PS t c₀ r) extra i).val]?) ∧
      (∀ idx, recvLen PS PD t (subCoord PS t c₀ r) extra ≤ idx →
        idx < (recvBefore r).length →
        (recvAfter r)[idx]? = (recvBefore r)[idx]?) := by
  intro recvAfter r
  have hsendBnd : ∀ s p : Fin (PS.parts t), 0 < a2aSendCounts PS PD t c₀ extra s p →
      a2aSendDisps PS PD t c₀ extra s p + a2aSendCounts PS PD t c₀ extra s p ≤
        (sendBuf s).length := by
    intro s p hpos
    have hle := send_peer_seg_le_sendLen PS PD t (subCoord PS t c₀ s) extra p
    have hbuf := hsendLen s
    unfold a2aSendDisps a2aSendCounts at hpos ⊢
    split_ifs at hpos ⊢ <;> omega
  have hrecvBnd : ∀ r' s : Fin (PS.parts t), 0 < a2aRecvCounts PS PD t c₀ extra r' s →
      a2aRecvDisps PS PD t c₀ extra r' s + a2aRecvCounts PS PD t c₀ extra r' s ≤
        (recvBefore r').length := by
    intro r' s hpos
    have hle := recv_peer_seg_le_recvLen PS PD t (subCoord PS t c₀ r') extra s
    have hbuf := hrecvLen r'
    unfold a2aRecvDisps a2aRecvCounts at hpos ⊢
    split_ifs at hpos ⊢ <;> omega
  refine ⟨semSub.alltoallv_length _ _ _ _ _ _ r, fun i hne => ?_, fun i hself => ?_,
    fun idx hge hlt => ?_⟩
  · set slot := (PeerSlot.peerEquiv (PS.parts t) extra
      (recvSize PS PD t (subCoord PS t c₀ r))).symm i
    set s : Fin (PS.parts t) := slot.1
    set e : Fin extra := slot.2.1
    set p : Fin (recvSize PS PD t (subCoord PS t c₀ r) s) := slot.2.2
    have hiEq : i = PeerSlot.peerEquiv (PS.parts t) extra
        (recvSize PS PD t (subCoord PS t c₀ r)) ⟨s, e, p⟩ :=
      (Equiv.apply_symm_apply _ i).symm
    have hposR : 0 < (recvRegion PS PD t (subCoord PS t c₀ r) s.val).size :=
      Nat.lt_of_le_of_lt (Nat.zero_le _) p.isLt
    have hregEq : sendRegion PS PD t (subCoord PS t c₀ s) r.val =
        recvRegion PS PD t (subCoord PS t c₀ r) s.val :=
      sendRegion_subCoord_eq_recvRegion PS PD t c₀ r s
    have hposS : 0 < (sendRegion PS PD t (subCoord PS t c₀ s) r.val).size := by
      rw [hregEq]; exact hposR
    let wrIdx : ℕ := (wireSlot w (recvRegion PS PD t (subCoord PS t c₀ r) s.val) hposR p).val
    let off : ℕ := e.val * recvSize PS PD t (subCoord PS t c₀ r) s.val + wrIdx
    have hoffLt : off < a2aRecvCounts PS PD t c₀ extra r s := by
      unfold a2aRecvCounts
      rw [ite_eq_right hne]
      have hwrLt : wrIdx < recvSize PS PD t (subCoord PS t c₀ r) s.val :=
        (wireSlot _ _ _ _).isLt
      have hmul : (e.val + 1) * recvSize PS PD t (subCoord PS t c₀ r) s.val ≤
          extra * recvSize PS PD t (subCoord PS t c₀ r) s.val :=
        Nat.mul_le_mul_right _ (Nat.succ_le_of_lt e.isLt)
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm extra] at hmul
      omega
    have hrecvIdxEq : (wireRecvEquiv PS PD t w (subCoord PS t c₀ r) extra i).val =
        a2aRecvDisps PS PD t c₀ extra r s + off := by
      rw [hiEq, wireRecvEquiv_peerEquiv]
      unfold recvSegStart a2aRecvDisps off wrIdx
      omega
    have hAll := semSub.alltoallv_recv sendBuf
      (a2aSendCounts PS PD t c₀ extra) (a2aSendDisps PS PD t c₀ extra)
      (a2aRecvCounts PS PD t c₀ extra) (a2aRecvDisps PS PD t c₀ extra) recvBefore
      (a2a_counts_match PS PD t c₀ extra) hsendBnd hrecvBnd
      (a2a_recv_disjoint PS PD t c₀ extra) r s off hoffLt
    rw [hrecvIdxEq, hAll]
    have hct : subCoord PS t c₀ r t < PS.parts t := by simpa [subCoord] using r.isLt
    let pS : Fin (sendSize PS PD t (subCoord PS t c₀ s) r.val) :=
      ⟨p.val, by change p.val < (sendRegion PS PD t (subCoord PS t c₀ s) r.val).size
                 rw [hregEq]; exact p.isLt⟩
    let jS : Fin (sendLen PS PD t (subCoord PS t c₀ s) extra) :=
      PeerSlot.peerEquiv (PS.parts t) extra (sendSize PS PD t (subCoord PS t c₀ s)) ⟨r, e, pS⟩
    have hsendIdxEq : (wireSendEquiv PS PD t w (subCoord PS t c₀ s) extra jS).val =
        a2aSendDisps PS PD t c₀ extra s r + off := by
      dsimp only [jS]
      rw [wireSendEquiv_peerEquiv]
      unfold sendSegStart a2aSendDisps off wrIdx
      have hszEq : sendSize PS PD t (subCoord PS t c₀ s) r.val =
          recvSize PS PD t (subCoord PS t c₀ r) s.val := by
        unfold sendSize recvSize; rw [hregEq]
      have hwsEq : (wireSlot w (sendRegion PS PD t (subCoord PS t c₀ s) r.val) hposS pS).val =
          (wireSlot w (recvRegion PS PD t (subCoord PS t c₀ r) s.val) hposR p).val :=
        wireSlot_congr_region w hregEq hposS hposR pS p rfl
      rw [hwsEq, hszEq]
      omega
    rw [← hsendIdxEq]
    have hneS : ((PeerSlot.peerEquiv (PS.parts t) extra
        (sendSize PS PD t (subCoord PS t c₀ s))).symm jS).1 ≠ s := by
      dsimp only [jS]
      rw [Equiv.symm_apply_apply]
      exact Ne.symm hne
    rw [hsendVal s jS hneS]
    congr 1
    dsimp only [jS]
    rw [sendBuffer_peerEquiv]
    have hexch := exchangedBuffer_index PS PD t (subCoord PS t c₀ r) hct extra src ⟨s, e, p⟩
    have hiIdx : i = ⟨PeerSlot.index (⟨s, e, p⟩ : PeerSlot (PS.parts t) extra
        (recvSize PS PD t (subCoord PS t c₀ r))), PeerSlot.index_lt_len _⟩ := by
      rw [hiEq]; rfl
    rw [hiIdx, hexch, sendBuffer_peerEquiv]
    have hupd : Function.update (subCoord PS t c₀ r) t s.val = subCoord PS t c₀ s := by
      simp [subCoord, Function.update_idem]
    have hcoord : subCoord PS t c₀ r t = r.val := by simp [subCoord]
    unfold packValue
    simp only [hupd, hcoord, exchangeSlot, pS]
  · have hlt : (wireRecvEquiv PS PD t w (subCoord PS t c₀ r) extra i).val < (recvBefore r).length :=
      Nat.lt_of_lt_of_le (Fin.isLt _) (hrecvLen r)
    refine semSub.alltoallv_frame _ _ _ _ _ _ r _ hlt fun s hmem => ?_
    set slot := (PeerSlot.peerEquiv (PS.parts t) extra
      (recvSize PS PD t (subCoord PS t c₀ r))).symm i
    have hiEq : i = PeerSlot.peerEquiv (PS.parts t) extra
        (recvSize PS PD t (subCoord PS t c₀ r)) slot :=
      (Equiv.apply_symm_apply _ i).symm
    have hseg_lo : recvDisp PS PD t (subCoord PS t c₀ r) slot.1.val * extra ≤
        (wireRecvEquiv PS PD t w (subCoord PS t c₀ r) extra i).val := by
      rw [hiEq]
      have hwr := wireRecvEquiv_peerEquiv PS PD t w (subCoord PS t c₀ r) extra slot.1 slot.2.1
        slot.2.2
      rw [hwr]; unfold recvSegStart; omega
    have hseg_hi : (wireRecvEquiv PS PD t w (subCoord PS t c₀ r) extra i).val <
        recvDisp PS PD t (subCoord PS t c₀ r) slot.1.val * extra +
          recvSize PS PD t (subCoord PS t c₀ r) slot.1.val * extra := by
      rw [hiEq]
      have hwr := wireRecvEquiv_peerEquiv PS PD t w (subCoord PS t c₀ r) extra slot.1 slot.2.1
        slot.2.2
      rw [hwr]; unfold recvSegStart
      have hws_lt : (wireSlot w (recvRegion PS PD t (subCoord PS t c₀ r) slot.1.val)
          (Nat.lt_of_le_of_lt (Nat.zero_le _) slot.2.2.isLt) slot.2.2).val <
          recvSize PS PD t (subCoord PS t c₀ r) slot.1.val := (wireSlot _ _ _ _).isLt
      have hmul : (slot.2.1.val + 1) * recvSize PS PD t (subCoord PS t c₀ r) slot.1.val ≤
          extra * recvSize PS PD t (subCoord PS t c₀ r) slot.1.val :=
        Nat.mul_le_mul_right _ (Nat.succ_le_of_lt slot.2.1.isLt)
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm extra] at hmul
      omega
    by_cases hsr : s = r
    · subst hsr
      unfold a2aRecvCounts at hmem
      simp only [ite_true, Nat.add_zero] at hmem
      omega
    · have hne : s ≠ slot.1 := by rw [hself]; exact hsr
      unfold a2aRecvDisps a2aRecvCounts at hmem
      rw [ite_eq_right hsr] at hmem
      exact recv_seg_peer_disjoint PS PD t (subCoord PS t c₀ r) extra hne hmem ⟨hseg_lo, hseg_hi⟩
  · refine semSub.alltoallv_frame _ _ _ _ _ _ r idx hlt fun s hmem => ?_
    have hle := recv_peer_seg_le_recvLen PS PD t (subCoord PS t c₀ r) extra s
    unfold a2aRecvDisps a2aRecvCounts at hmem
    split_ifs at hmem <;> omega

end SubcommBridge

/-! ## `skipSelfDstBuf = distributedDstBuf` equivalence -/

/-- `skipSelfDstBuf` and `distributedDstBuf` denote the exact same destination values everywhere
(on the self peer, `unpackSlot` reads `Function.update cd t (cd t) = cd`, equal to
`selfCopyValue`). -/
theorem skipSelfDstBuf_eq_distributedDstBuf {N M : ℕ} {α : Type}
    (PS PD : Pencil N M) (t : Fin M) (h : DecompChange PS PD t) (extra : ℕ)
    (src : (Fin M → ℕ) → ℕ → α) (fallback : α) (cd : Fin M → ℕ) (slot : ℕ) :
    skipSelfDstBuf PS PD t h extra src fallback cd slot =
      distributedDstBuf PS PD t h extra src fallback cd slot := by
  unfold skipSelfDstBuf distributedDstBuf
  by_cases hc : PD.Valid cd
  · rw [dite_eq_left hc, dite_eq_left hc]
    by_cases hlt : slot < (PD.layout cd).localLen * extra
    · rw [dite_eq_left hlt, dite_eq_left hlt]
      unfold skipSelfAt
      by_cases hself : (unpackWriter PS PD t h cd hc extra slot hlt).1.val = cd t
      · rw [ite_eq_left hself, unpackSlot_value, hself, Function.update_eq_self]
        rfl
      · rw [ite_eq_right hself]
    · rw [dite_eq_right hlt, dite_eq_right hlt]
  · rw [dite_eq_right hc, dite_eq_right hc]

/-! ## `TransposeExchange` coverage finals (#445, 10d1) -/

section CoverageFinals

variable {n M : ℕ} {T : Type} {inst : core.marker.Copy T}

/-- Contents and lengths of the four count/displacement vectors installed for one peer table. -/
def CountLayout (PS PD : Pencil (n + 1) M) (t : Fin M) (c : Fin M → ℕ) (batch : ℕ)
    (s : Fin (PS.parts t)) (sc sd rc rd : Slice Std.I32) : Prop :=
  sc.length = PS.parts t ∧ sd.length = PS.parts t ∧
    rc.length = PS.parts t ∧ rd.length = PS.parts t ∧
    ∀ p : Fin (PS.parts t),
      (sc.val[p.val]!).val = (a2aSendCounts PS PD t c batch s p : ℤ) ∧
      (sd.val[p.val]!).val = (a2aSendDisps PS PD t c batch s p : ℤ) ∧
      (rc.val[p.val]!).val = (a2aRecvCounts PS PD t c batch s p : ℤ) ∧
      (rd.val[p.val]!).val = (a2aRecvDisps PS PD t c batch s p : ℤ)

/-- **`TransposeExchange.exchangedBuffer`** (`AllToAllvTransposePlan::execute_views`):
On the 1-D subcommunicator along changed axis `t`, for every rank `s` whose `fill_exchange_counts`
(`chk = true`) produces the Alltoallv count/displacement slices (zeroing self counts) and whose
`pack_source` (`peer_transfer_slice` + `batch_block_bounds` + `copy_region`) packs all non-self
peer segments into `sendBuf s`, `MpiSemantics.alltoallv` delivers `exchangedBuffer` (under
`wireRecvEquiv`) at every non-self slot while preserving the self-receive segment and receive tail
of `recvBefore r`. -/
theorem exchangedBuffer_final (PS PD : Pencil (n + 1) M) (t : Fin M)
    [NeZero (PS.parts t)] (semSub : MpiSemantics (PS.parts t))
    (w : Equiv.Perm (Fin (n + 1))) (c₀ : Fin M → ℕ)
    (extra_count : Std.Usize)
    (src : (Fin M → ℕ) → ℕ → T)
    (segs : Fin (PS.parts t) → Slice PeerSegment)
    (keys : Fin (PS.parts t) → ExchangeKey)
    (cached : Fin (PS.parts t) → Option ExchangeKey)
    (extent cmax : Std.Usize)
    (sreq rreq selfIndex local_len : Fin (PS.parts t) → Std.Usize)
    (sc sd rc rd : Fin (PS.parts t) → Slice Std.I32)
    (sc' sd' rc' rd' : Fin (PS.parts t) → Slice Std.I32)
    (hsegsLen : ∀ s, (segs s).length = PS.parts t)
    (hkeyExtra : ∀ s, (keys s).extra_count = extra_count)
    (hscLen : ∀ s, (sc s).length = PS.parts t)
    (hrcLen : ∀ s, (rc s).length = PS.parts t)
    (hsdLen : ∀ s, (sd s).length = PS.parts t)
    (hrdLen : ∀ s, (rd s).length = PS.parts t)
    (hselfIdx : ∀ s, (selfIndex s).val = s.val)
    (hcmax : cmax.val ≤ 2147483647)
    (hsegFields : ∀ (s p : Fin (PS.parts t)),
      let seg := (segs s).val[p.val]'(by simpa [Slice.length, hsegsLen s] using p.isLt)
      seg.rank.val = p.val ∧
      seg.coordinate.val = p.val ∧
      seg.send_len.val = sendSize PS PD t (subCoord PS t c₀ s) p.val ∧
      seg.receive_len.val = recvSize PS PD t (subCoord PS t c₀ s) p.val ∧
      seg.send_displacement.val = sendDisp PS PD t (subCoord PS t c₀ s) p.val ∧
      seg.receive_displacement.val = recvDisp PS PD t (subCoord PS t c₀ s) p.val)
    (hfill : ∀ s : Fin (PS.parts t),
      if (cached s).map keyModel = some (keyModel (keys s)) then
        CountLayout PS PD t c₀ extra_count.val s (sc' s) (sd' s) (rc' s) (rd' s)
      else fill_exchange_counts (segs s) (keys s) extent true cmax (sreq s) (rreq s) (selfIndex s)
        (sc s) (sd s) (rc s) (rd s) = ok (.Ok (), sc' s, sd' s, rc' s, rd' s))
    (hloc : ∀ s, (local_len s).val = (PS.layout (subCoord PS t c₀ s)).localLen)
    (hsendFit : ∀ s, sendLen PS PD t (subCoord PS t c₀ s) extra_count.val ≤ Usize.max)
    (hsrcFit : ∀ s, (PS.layout (subCoord PS t c₀ s)).localLen * extra_count.val ≤ Usize.max) :
    -- 1. `fill_exchange_counts` writes the exact pairwise-matched Alltoallv counts/displacements
    (∀ s p : Fin (PS.parts t),
      ((sc' s).val[p.val]!).val = (a2aSendCounts PS PD t c₀ extra_count.val s p : ℤ) ∧
      ((rc' s).val[p.val]!).val = (a2aRecvCounts PS PD t c₀ extra_count.val s p : ℤ) ∧
      ((sd' s).val[p.val]!).val = (a2aSendDisps PS PD t c₀ extra_count.val s p : ℤ) ∧
      ((rd' s).val[p.val]!).val = (a2aRecvDisps PS PD t c₀ extra_count.val s p : ℤ)) ∧
    -- 2. Packing (`pack_source` with `skip_self = true`) + `MpiSemantics.alltoallv`
    (∀ (src_buf : Fin (PS.parts t) → List T)
       (sendSteps : Fin (PS.parts t) → Fin (PS.parts t + 1) → List T)
       (recvBefore : Fin (PS.parts t) → List T),
      (∀ s, (PS.layout (subCoord PS t c₀ s)).localLen * extra_count.val ≤ (src_buf s).length) →
      (∀ s i, i < (PS.layout (subCoord PS t c₀ s)).localLen * extra_count.val →
        (src_buf s)[i]? = some (src (subCoord PS t c₀ s) i)) →
      (∀ s p : Fin (PS.parts t),
        sendLen PS PD t (subCoord PS t c₀ s) extra_count.val ≤ (sendSteps s p.castSucc).length) →
      (∀ s, sendLen PS PD t (subCoord PS t c₀ s) extra_count.val ≤
        (sendSteps s (Fin.last (PS.parts t))).length) →
      (∀ s p : Fin (PS.parts t),
        let seg := (segs s).val[p.val]'(by simpa [Slice.length, hsegsLen s] using p.isLt)
        let selfCoord := ((segs s).val[s.val]'(by simpa [Slice.length, hsegsLen s] using s.isLt)).coordinate
        (peer_transfer_slice seg true (some selfCoord) none extra_count = ok (.Ok none) →
          sendSteps s p.succ = sendSteps s p.castSucc) ∧
        (∀ sl, peer_transfer_slice seg true (some selfCoord) none extra_count = ok (.Ok (some sl)) →
          ∃ (inp : PackPeerInputs n), inp.Valid PS PD t w (subCoord PS t c₀ s) p ∧
            (∀ x, x < sl.segment_start.val ∨ sl.segment_end.val ≤ x →
              (sendSteps s p.succ)[x]? = (sendSteps s p.castSucc)[x]?) ∧
            ∀ (batch : Std.Usize), batch.val < extra_count.val →
              ∀ b, batch_block_bounds batch 0#usize (local_len s) batch sl.segment_start
                  sl.spatial_len = ok (.Ok b) →
              ∀ (src_s dst_s : Slice T),
                src_s.length = (PS.layout (subCoord PS t c₀ s)).localLen →
                dst_s.length = sl.spatial_len.val →
                (∀ i < src_s.length, src_s.val[i]? = (src_buf s)[b.src_start.val + i]?) →
                (∀ i < dst_s.length, dst_s.val[i]? = (sendSteps s p.castSucc)[b.dst_start.val + i]?) →
                ∀ c1 c2 dst',
                  copy_region inst inp.extent inp.outer_len false inp.start
                    inp.rs inp.stride inp.sc true 0#usize 1#usize
                    inp.stride inp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                  ∀ i < sl.spatial_len.val, (sendSteps s p.succ)[b.dst_start.val + i]? = dst'.val[i]?)) →
      (∀ r, recvLen PS PD t (subCoord PS t c₀ r) extra_count.val ≤ (recvBefore r).length) →
      let sendFinal := fun s => sendSteps s (Fin.last (PS.parts t))
      let recvAfter := semSub.alltoallv sendFinal
        (fun s p => ((sc' s).val[p.val]!).val.toNat) (fun s p => ((sd' s).val[p.val]!).val.toNat)
        (fun s p => ((rc' s).val[p.val]!).val.toNat) (fun s p => ((rd' s).val[p.val]!).val.toNat)
        recvBefore
      ∀ r : Fin (PS.parts t),
        (recvAfter r).length = (recvBefore r).length ∧
        (∀ i : Fin (recvLen PS PD t (subCoord PS t c₀ r) extra_count.val),
          ((PeerSlot.peerEquiv (PS.parts t) extra_count.val
            (recvSize PS PD t (subCoord PS t c₀ r))).symm i).1 ≠ r →
          (recvAfter r)[(wireRecvEquiv PS PD t w (subCoord PS t c₀ r) extra_count.val i).val]? =
            some (exchangedBuffer PS PD t (subCoord PS t c₀ r)
              (by simpa [subCoord] using r.isLt) extra_count.val src i)) ∧
        (∀ i : Fin (recvLen PS PD t (subCoord PS t c₀ r) extra_count.val),
          ((PeerSlot.peerEquiv (PS.parts t) extra_count.val
            (recvSize PS PD t (subCoord PS t c₀ r))).symm i).1 = r →
          (recvAfter r)[(wireRecvEquiv PS PD t w (subCoord PS t c₀ r) extra_count.val i).val]? =
            (recvBefore r)[(wireRecvEquiv PS PD t w (subCoord PS t c₀ r) extra_count.val i).val]?) ∧
        (∀ idx, recvLen PS PD t (subCoord PS t c₀ r) extra_count.val ≤ idx →
          idx < (recvBefore r).length →
          (recvAfter r)[idx]? = (recvBefore r)[idx]?)) := by
  have hnodup : ∀ s, ((segs s).val.map (·.rank.val)).Nodup := fun s => by
    rw [List.nodup_iff_injective_getElem]
    intro i j hij
    have hi : i.val < PS.parts t := by
      have := i.isLt; simp [Slice.length, hsegsLen s] at this; exact this
    have hj : j.val < PS.parts t := by
      have := j.isLt; simp [Slice.length, hsegsLen s] at this; exact this
    have h1 := (hsegFields s ⟨i.val, hi⟩).1
    have h2 := (hsegFields s ⟨j.val, hj⟩).1
    dsimp only at h1 h2
    simp only [List.getElem_map] at hij
    exact Fin.ext (by omega)
  have hcounts : ∀ s p : Fin (PS.parts t),
      ((sc' s).val[p.val]!).val = (a2aSendCounts PS PD t c₀ extra_count.val s p : ℤ) ∧
      ((rc' s).val[p.val]!).val = (a2aRecvCounts PS PD t c₀ extra_count.val s p : ℤ) ∧
      ((sd' s).val[p.val]!).val = (a2aSendDisps PS PD t c₀ extra_count.val s p : ℤ) ∧
      ((rd' s).val[p.val]!).val = (a2aRecvDisps PS PD t c₀ extra_count.val s p : ℤ) := by
    intro s p
    have hcounts := hfill s
    by_cases hh : (cached s).map keyModel = some (keyModel (keys s))
    · rw [ite_eq_left hh] at hcounts
      obtain ⟨hsc, hsd, hrc, hrd⟩ := hcounts.2.2.2.2 p
      exact ⟨hsc, hrc, hsd, hrd⟩
    rw [ite_eq_right hh] at hcounts
    have hselfLt : (selfIndex s).val < (segs s).length := by rw [hsegsLen s, hselfIdx s]; exact s.isLt
    obtain ⟨_, _, _, _, hvals⟩ := fill_exchange_counts_alltoallv_values (segs s) (keys s) extent
      cmax (sreq s) (rreq s) (selfIndex s) (sc s) (sd s) (rc s) (rd s)
      (by rw [hscLen s, hsegsLen s]) (by rw [hrcLen s, hsegsLen s])
      (by rw [hsdLen s, hsegsLen s]) (by rw [hrdLen s, hsegsLen s])
      hselfLt hcmax (hnodup s) (sc' s) (sd' s) (rc' s) (rd' s) hcounts
    obtain ⟨_, hscV, hrcV, hsdV, hrdV⟩ := hvals p.val (by simpa [Slice.length, hsegsLen s] using p.isLt)
    have hpF := hsegFields s p
    have hsF := hsegFields s s
    have hselfEq : ((segs s).val[(selfIndex s).val]'hselfLt).rank.val = s.val := by
      have : (selfIndex s).val = s.val := hselfIdx s
      simpa [this] using hsF.1
    rw [hpF.1, hselfEq, hkeyExtra s, hpF.2.2.1] at hscV
    rw [hpF.1, hselfEq, hkeyExtra s, hpF.2.2.2.1] at hrcV
    rw [hpF.1, hkeyExtra s, hpF.2.2.2.2.1] at hsdV
    rw [hpF.1, hkeyExtra s, hpF.2.2.2.2.2] at hrdV
    refine ⟨?_, ?_, hsdV, hrdV⟩
    · rw [hscV]; unfold a2aSendCounts
      by_cases hps : p = s
      · subst hps; simp
      · have hne : p.val ≠ s.val := fun h => hps (Fin.ext h)
        simp [hps, hne]
    · rw [hrcV]; unfold a2aRecvCounts
      by_cases hps : p = s
      · subst hps; simp
      · have hne : p.val ≠ s.val := fun h => hps (Fin.ext h)
        simp [hps, hne]
  refine ⟨hcounts, fun src_buf sendSteps recvBefore hsrcLen hsrcVal hstepLen hfinalLen hsteps hrecvLen => ?_⟩
  have hsendPacked : ∀ (s : Fin (PS.parts t))
      (i : Fin (sendLen PS PD t (subCoord PS t c₀ s) extra_count.val)),
      ((PeerSlot.peerEquiv (PS.parts t) extra_count.val
        (sendSize PS PD t (subCoord PS t c₀ s))).symm i).1 ≠ s →
      (sendSteps s (Fin.last (PS.parts t)))[(wireSendEquiv PS PD t w (subCoord PS t c₀ s) extra_count.val i).val]? =
        some (sendBuffer PS PD t (subCoord PS t c₀ s) extra_count.val src i) := by
    intro s i hne
    let peers : Fin (PS.parts t) → PeerSegment :=
      fun p => (segs s).val[p.val]'(by simpa [Slice.length, hsegsLen s] using p.isLt)
    let selfCoord : Std.Usize := (peers s).coordinate
    have hpack := pack_loop_refines (inst := inst) PS PD t w (subCoord PS t c₀ s) peers
      (some selfCoord) extra_count (local_len s) src
      (fun p => ⟨(hsegFields s p).2.2.1, (hsegFields s p).2.2.2.2.1⟩)
      (hloc s) (hsendFit s) (hsrcFit s)
    obtain ⟨hpackVal, _⟩ := hpack.2 (src_buf s) (sendSteps s)
      (hsrcLen s) (hsrcVal s) (hstepLen s) (hsteps s)
    have h := hpackVal i
    have hnotSelf : some selfCoord ≠ some (peers ((PeerSlot.peerEquiv (PS.parts t) extra_count.val
        (sendSize PS PD t (subCoord PS t c₀ s))).symm i).1).coordinate := by
      intro heq
      have hcoordEq : selfCoord.val = (peers ((PeerSlot.peerEquiv (PS.parts t) extra_count.val
          (sendSize PS PD t (subCoord PS t c₀ s))).symm i).1).coordinate.val :=
        congrArg (·.val) (Option.some.inj heq)
      have h1 := (hsegFields s s).2.1
      have h2 := (hsegFields s ((PeerSlot.peerEquiv (PS.parts t) extra_count.val
          (sendSize PS PD t (subCoord PS t c₀ s))).symm i).1).2.1
      dsimp only [peers, selfCoord] at hcoordEq h1 h2
      exact hne (Fin.ext (by omega))
    simpa [hnotSelf] using h
  have hSendCounts : (fun s (p : Fin (PS.parts t)) => ((sc' s).val[p.val]!).val.toNat) =
      a2aSendCounts PS PD t c₀ extra_count.val := by
    funext s p
    rw [(hcounts s p).1, Int.toNat_natCast]
  have hSendDisps : (fun s (p : Fin (PS.parts t)) => ((sd' s).val[p.val]!).val.toNat) =
      a2aSendDisps PS PD t c₀ extra_count.val := by
    funext s p
    rw [(hcounts s p).2.2.1, Int.toNat_natCast]
  have hRecvCounts : (fun s (p : Fin (PS.parts t)) => ((rc' s).val[p.val]!).val.toNat) =
      a2aRecvCounts PS PD t c₀ extra_count.val := by
    funext s p
    rw [(hcounts s p).2.1, Int.toNat_natCast]
  have hRecvDisps : (fun s (p : Fin (PS.parts t)) => ((rd' s).val[p.val]!).val.toNat) =
      a2aRecvDisps PS PD t c₀ extra_count.val := by
    funext s p
    rw [(hcounts s p).2.2.2, Int.toNat_natCast]
  simp only [hSendCounts, hSendDisps, hRecvCounts, hRecvDisps]
  exact alltoallv_exchange_wire_bridge PS PD t semSub w c₀ extra_count.val src
    (fun s => sendSteps s (Fin.last (PS.parts t))) recvBefore hfinalLen hsendPacked hrecvLen

/-- **`TransposeExchange.unpackSlot`** (`AllToAllvTransposePlan::execute_views`):
Composes `exchangedBuffer_final` (`fill_exchange_counts` + `pack_source` + `MpiSemantics.alltoallv`)
with `transfer_region_regions` (`peer_transfer_slice` skipping self, `batch_block_bounds` +
`copy_region` on `Serial`/multi-batch, and `select_slab_split` + `packed_walk_strides` +
`slab_walk` + `copy_region` on single-batch parallel `Exec::copy`), proving that every non-self
writer `(j, e, g)` unpacks `unpackSlot` into `dstSlot`. -/
theorem unpackSlot_final (PS PD : Pencil (n + 1) M) (t : Fin M)
    [NeZero (PS.parts t)] (semSub : MpiSemantics (PS.parts t))
    (w : Equiv.Perm (Fin (n + 1))) (c₀ : Fin M → ℕ)
    (extra_count : Std.Usize)
    (src : (Fin M → ℕ) → ℕ → T)
    (segs : Fin (PS.parts t) → Slice PeerSegment)
    (keys : Fin (PS.parts t) → ExchangeKey)
    (cached : Fin (PS.parts t) → Option ExchangeKey)
    (extent cmax : Std.Usize)
    (sreq rreq selfIndex src_local_len dst_local_len : Fin (PS.parts t) → Std.Usize)
    (sc sd rc rd : Fin (PS.parts t) → Slice Std.I32)
    (sc' sd' rc' rd' : Fin (PS.parts t) → Slice Std.I32)
    (hsegsLen : ∀ s, (segs s).length = PS.parts t)
    (hkeyExtra : ∀ s, (keys s).extra_count = extra_count)
    (hscLen : ∀ s, (sc s).length = PS.parts t)
    (hrcLen : ∀ s, (rc s).length = PS.parts t)
    (hsdLen : ∀ s, (sd s).length = PS.parts t)
    (hrdLen : ∀ s, (rd s).length = PS.parts t)
    (hselfIdx : ∀ s, (selfIndex s).val = s.val)
    (hcmax : cmax.val ≤ 2147483647)
    (hsegFields : ∀ (s p : Fin (PS.parts t)),
      let seg := (segs s).val[p.val]'(by simpa [Slice.length, hsegsLen s] using p.isLt)
      seg.rank.val = p.val ∧
      seg.coordinate.val = p.val ∧
      seg.send_len.val = sendSize PS PD t (subCoord PS t c₀ s) p.val ∧
      seg.receive_len.val = recvSize PS PD t (subCoord PS t c₀ s) p.val ∧
      seg.send_displacement.val = sendDisp PS PD t (subCoord PS t c₀ s) p.val ∧
      seg.receive_displacement.val = recvDisp PS PD t (subCoord PS t c₀ s) p.val)
    (hfill : ∀ s : Fin (PS.parts t),
      if (cached s).map keyModel = some (keyModel (keys s)) then
        CountLayout PS PD t c₀ extra_count.val s (sc' s) (sd' s) (rc' s) (rd' s)
      else fill_exchange_counts (segs s) (keys s) extent true cmax (sreq s) (rreq s) (selfIndex s)
        (sc s) (sd s) (rc s) (rd s) = ok (.Ok (), sc' s, sd' s, rc' s, rd' s))
    (hsrcLoc : ∀ s, (src_local_len s).val = (PS.layout (subCoord PS t c₀ s)).localLen)
    (hdstLoc : ∀ r, (dst_local_len r).val = (PD.layout (subCoord PS t c₀ r)).localLen)
    (hsendFit : ∀ s, sendLen PS PD t (subCoord PS t c₀ s) extra_count.val ≤ Usize.max)
    (hsrcFit : ∀ s, (PS.layout (subCoord PS t c₀ s)).localLen * extra_count.val ≤ Usize.max)
    (hrecvFit : ∀ r, recvLen PS PD t (subCoord PS t c₀ r) extra_count.val ≤ Usize.max) :
    ∀ (src_buf : Fin (PS.parts t) → List T)
      (sendSteps : Fin (PS.parts t) → Fin (PS.parts t + 1) → List T)
      (recvBefore : Fin (PS.parts t) → List T),
      (∀ s, (PS.layout (subCoord PS t c₀ s)).localLen * extra_count.val ≤ (src_buf s).length) →
      (∀ s i, i < (PS.layout (subCoord PS t c₀ s)).localLen * extra_count.val →
        (src_buf s)[i]? = some (src (subCoord PS t c₀ s) i)) →
      (∀ s p : Fin (PS.parts t),
        sendLen PS PD t (subCoord PS t c₀ s) extra_count.val ≤ (sendSteps s p.castSucc).length) →
      (∀ s, sendLen PS PD t (subCoord PS t c₀ s) extra_count.val ≤
        (sendSteps s (Fin.last (PS.parts t))).length) →
      (∀ s p : Fin (PS.parts t),
        let seg := (segs s).val[p.val]'(by simpa [Slice.length, hsegsLen s] using p.isLt)
        let selfCoord := ((segs s).val[s.val]'(by simpa [Slice.length, hsegsLen s] using s.isLt)).coordinate
        (peer_transfer_slice seg true (some selfCoord) none extra_count = ok (.Ok none) →
          sendSteps s p.succ = sendSteps s p.castSucc) ∧
        (∀ sl, peer_transfer_slice seg true (some selfCoord) none extra_count = ok (.Ok (some sl)) →
          ∃ (inp : PackPeerInputs n), inp.Valid PS PD t w (subCoord PS t c₀ s) p ∧
            (∀ x, x < sl.segment_start.val ∨ sl.segment_end.val ≤ x →
              (sendSteps s p.succ)[x]? = (sendSteps s p.castSucc)[x]?) ∧
            ∀ (batch : Std.Usize), batch.val < extra_count.val →
              ∀ b, batch_block_bounds batch 0#usize (src_local_len s) batch sl.segment_start
                  sl.spatial_len = ok (.Ok b) →
              ∀ (src_s dst_s : Slice T),
                src_s.length = (PS.layout (subCoord PS t c₀ s)).localLen →
                dst_s.length = sl.spatial_len.val →
                (∀ i < src_s.length, src_s.val[i]? = (src_buf s)[b.src_start.val + i]?) →
                (∀ i < dst_s.length, dst_s.val[i]? = (sendSteps s p.castSucc)[b.dst_start.val + i]?) →
                ∀ c1 c2 dst',
                  copy_region inst inp.extent inp.outer_len false inp.start
                    inp.rs inp.stride inp.sc true 0#usize 1#usize
                    inp.stride inp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                  ∀ i < sl.spatial_len.val, (sendSteps s p.succ)[b.dst_start.val + i]? = dst'.val[i]?)) →
      (∀ r, recvLen PS PD t (subCoord PS t c₀ r) extra_count.val ≤ (recvBefore r).length) →
      let sendFinal := fun s => sendSteps s (Fin.last (PS.parts t))
      let recvAfter := semSub.alltoallv sendFinal
        (fun s p => ((sc' s).val[p.val]!).val.toNat) (fun s p => ((sd' s).val[p.val]!).val.toNat)
        (fun s p => ((rc' s).val[p.val]!).val.toNat) (fun s p => ((rd' s).val[p.val]!).val.toNat)
        recvBefore
      ∀ (r j : Fin (PS.parts t)) (hne : j ≠ r) (e : Fin extra_count.val)
        (g : Fin (n + 1) → ℕ) (hg : g ∈ (recvRegion PS PD t (subCoord PS t c₀ r) j.val).toSet),
        (PD.layout (subCoord PS t c₀ r)).localLen ≤ Usize.max →
        let seg := (segs r).val[j.val]'(by simpa [Slice.length, hsegsLen r] using j.isLt)
        let selfCoord := ((segs r).val[r.val]'(by simpa [Slice.length, hsegsLen r] using r.isLt)).coordinate
        ∃ sl, peer_transfer_slice seg false (some selfCoord) none extra_count = ok (.Ok (some sl)) ∧
          sl.use_send_source = false ∧
          ∀ (peerInp : UnpackPeerInputs n), peerInp.Valid PS PD t w (subCoord PS t c₀ r) j →
            -- Serial / multi-batch `Region::blocks`
            (∀ (first : ℕ) (src_batch dst_batch : Std.Usize) (src_block_s dst_block_s : Slice T),
              src_batch.val = e.val → src_batch.val = first + dst_batch.val →
              dst_batch.val * (dst_local_len r).val + (dst_local_len r).val ≤ Usize.max →
              recvSize PS PD t (subCoord PS t c₀ r) j.val ≤ src_block_s.length →
              (PD.layout (subCoord PS t c₀ r)).localLen ≤ dst_block_s.length →
              (∀ s < recvSize PS PD t (subCoord PS t c₀ r) j.val,
                src_block_s.val[s]? = (recvAfter r)[sl.segment_start.val +
                  src_batch.val * sl.spatial_len.val + s]?) →
              ∃ b c1 c2 dst',
                batch_block_bounds src_batch sl.segment_start sl.spatial_len
                  dst_batch 0#usize (dst_local_len r) = ok (.Ok b) ∧
                copy_region inst peerInp.extent peerInp.outer_len true peerInp.start peerInp.rs
                  peerInp.stride peerInp.sc false peerInp.start peerInp.rs peerInp.stride
                  peerInp.dc src_block_s dst_block_s = ok (.Ok (), c1, c2, dst') ∧
                first * (PD.layout (subCoord PS t c₀ r)).localLen + b.dst_start.val +
                  (PD.layout (subCoord PS t c₀ r)).off g =
                    dstSlot PD (subCoord PS t c₀ r) e.val g ∧
                dst'.val[(PD.layout (subCoord PS t c₀ r)).off g]? =
                  some (unpackSlot PS PD t (subCoord PS t c₀ r)
                    (by simpa [subCoord] using r.isLt) extra_count.val src j e g hg)) ∧
            -- Single-batch parallel `Exec::copy` slab-split
            (extra_count.val = 1 →
              ∀ (src_block_s dst_block_s : Slice T),
                recvSize PS PD t (subCoord PS t c₀ r) j.val ≤ src_block_s.length →
                (PD.layout (subCoord PS t c₀ r)).localLen ≤ dst_block_s.length →
                (∀ s < recvSize PS PD t (subCoord PS t c₀ r) j.val,
                  src_block_s.val[s]? = (recvAfter r)[sl.segment_start.val + s]?) →
                ∃ b, batch_block_bounds 0#usize sl.segment_start sl.spatial_len
                    0#usize 0#usize (dst_local_len r) = ok (.Ok b) ∧
                  ∃ splitOpt, select_slab_split peerInp.extent peerInp.stride peerInp.start =
                      ok (.Ok splitOpt) ∧
                    ∀ split, splitOpt = some split →
                      ∃ pmax pstride, packed_walk_strides peerInp.extent peerInp.pstride_buf =
                          ok (.Ok pmax, pstride) ∧
                        ∃ (ax : Fin (n + 1)), split.axis.val = ax.val ∧
                          ∀ (slabs : List (ℕ × ℕ)) (dstFinal : List T),
                            CoversSlabs ((permuteRegion w (recvRegion PS PD t
                              (subCoord PS t c₀ r) j.val)).ext ax) slabs →
                            (∀ x, x < split.dst_start.val ∨
                              split.dst_start.val + split.dst_len.val ≤ x →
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
                                slab_walk peerInp.extent peerInp.stride peerInp.start
                                  peerInp.outer_len peerInp.run_len peerInp.rs
                                  peerInp.max_off split.axis first count base =
                                  ok (.Ok dsum, dext) →
                                copy_region inst sext ssum.outer_len false ssum.start
                                  ssum.run_stride pstride peerInp.sc false dsum.start
                                  dsum.run_stride peerInp.stride peerInp.dc src_block_s part =
                                  ok (.Ok (), c1, c2, part') →
                                ∀ y < part.length, dstFinal[base.val + y]? = part'.val[y]?) →
                            dstFinal[dstSlot PD (subCoord PS t c₀ r) e.val g]? =
                              some (unpackSlot PS PD t (subCoord PS t c₀ r)
                                (by simpa [subCoord] using r.isLt) extra_count.val src j e g hg)) := by
  intro src_buf sendSteps recvBefore hsrcLen hsrcVal hstepLen hfinalLen hsteps hrecvLen
    sendFinal recvAfter r j hne e g hg hdstMax seg selfCoord
  have hexch := (exchangedBuffer_final (inst := inst) PS PD t semSub w c₀ extra_count src
    segs keys cached extent cmax sreq rreq selfIndex src_local_len sc sd rc rd sc' sd' rc' rd'
    hsegsLen hkeyExtra hscLen hrcLen hsdLen hrdLen hselfIdx hcmax hsegFields hfill hsrcLoc
    hsendFit hsrcFit).2 src_buf sendSteps recvBefore hsrcLen hsrcVal hstepLen hfinalLen hsteps
    hrecvLen r
  have hnotSkip : some selfCoord ≠ some seg.coordinate := by
    intro heq
    have h1 := (hsegFields r r).2.1
    have h2 := (hsegFields r j).2.1
    have hc : selfCoord.val = seg.coordinate.val := congrArg (·.val) (Option.some.inj heq)
    dsimp only [seg, selfCoord] at hc h1 h2
    exact hne (Fin.ext (by omega))
  have hposSz : 0 < recvSize PS PD t (subCoord PS t c₀ r) j.val :=
    Nat.lt_of_le_of_lt (Nat.zero_le _) (Region.payload_lt _ g hg)
  have hposEx : 0 < extra_count.val := Nat.lt_of_le_of_lt (Nat.zero_le _) e.isLt
  have hfit : recvDisp PS PD t (subCoord PS t c₀ r) j.val * extra_count.val +
      recvSize PS PD t (subCoord PS t c₀ r) j.val * extra_count.val ≤ Usize.max :=
    le_trans (recv_peer_seg_le_recvLen PS PD t (subCoord PS t c₀ r) extra_count.val j) (hrecvFit r)
  have hu := unpack_index_final (inst := inst) PS PD t w (subCoord PS t c₀ r) j seg
    (some selfCoord) none extra_count (dst_local_len r)
    (hsegFields r j).2.2.2.1 (hsegFields r j).2.2.2.2.2 (by simp) (hdstLoc r)
  dsimp only at hu
  have hCond1 : ¬ (extra_count.val = 0 ∨ recvSize PS PD t (subCoord PS t c₀ r) j.val = 0 ∨
      some selfCoord = some seg.coordinate) := by
    push Not; exact ⟨by omega, by omega, hnotSkip⟩
  rw [ite_eq_right hCond1, ite_eq_left hfit] at hu
  obtain ⟨sl, hslOk, huseSend, hslLen, hslStart, _, hbody⟩ := hu
  refine ⟨sl, hslOk, huseSend, fun peerInp hpeer => ?_⟩
  obtain ⟨he, hs, hpb, hst, hrs, hol, hrl, hm, hcS, hcD, hzS, hzD⟩ := hpeer
  obtain ⟨hser, hpar⟩ := hbody hposSz peerInp.extent peerInp.stride peerInp.pstride_buf
    peerInp.sc peerInp.dc peerInp.outer_len peerInp.run_len peerInp.start peerInp.rs peerInp.max_off
    hdstMax he hs hpb hst hrs hol hrl hm hcS hcD hzS hzD
  have huIdx := hexch.2.1 (unpackIndex PS PD t (subCoord PS t c₀ r) extra_count.val j e g hg) (by
    rw [unpackIndex_eq]
    change ((PeerSlot.peerEquiv (PS.parts t) extra_count.val
      (recvSize PS PD t (subCoord PS t c₀ r))).symm
        ⟨PeerSlot.index _, PeerSlot.index_lt_len _⟩).1 ≠ r
    rw [PeerSlot.peerEquiv_symm_index]; exact hne)
  refine ⟨fun first src_batch dst_batch src_block_s dst_block_s hsb hfb hdbFit hsrcB hdstB hsrcRead => ?_,
    fun hex1 src_block_s dst_block_s hsrcB hdstB hsrcRead => ?_⟩
  · have hbe : src_batch.val < extra_count.val := by omega
    obtain ⟨b, c1, c2, dst', hbb, hcopy, hslotAll, -⟩ :=
      hser first src_batch dst_batch (recvAfter r) src_block_s dst_block_s hfb hbe hdbFit hsrcB hdstB hsrcRead
    obtain ⟨hdstEq, -, hvalEq⟩ := hslotAll g hg
    refine ⟨b, c1, c2, dst', hbb, hcopy, ?_, ?_⟩
    · simpa [hsb] using hdstEq
    · have hfin : (⟨src_batch.val, hbe⟩ : Fin extra_count.val) = e := Fin.ext hsb
      rw [hvalEq, hfin, huIdx]; rfl
  · obtain ⟨b, hbb, splitOpt, hsplit, hsome⟩ :=
      hpar hex1 (recvAfter r) src_block_s dst_block_s hsrcB hdstB hsrcRead
    refine ⟨b, hbb, splitOpt, hsplit, fun split hsp => ?_⟩
    obtain ⟨-, pmax, pstride, hpst, ax, hax, -, hslabFn⟩ := hsome split hsp
    refine ⟨pmax, pstride, hpst, ax, hax, fun slabs dstFinal hcov hframe hstep => ?_⟩
    have he0 : e = ⟨0, by omega⟩ := Fin.ext (by omega)
    subst he0
    have hres := ((hslabFn slabs dstFinal hcov hframe hstep).1 g hg).2
    rw [hres, huIdx]; rfl

/-- **`TransposeExchange.skipSelfDstBuf`** (`AllToAllvTransposePlan::execute_views`):
Composes `exchangedBuffer_final` (`fill_exchange_counts` + `pack_source` + `MpiSemantics.alltoallv`)
with `ExecutionSteps.unpack_from_views_final` (`copy_self_region_regions` +
`transfer_region_regions` skipping self, covering both `Serial`/multi-batch `Region::blocks` and
single-batch parallel `Exec::copy` slab-split), proving that every rank's final destination buffer
matches `skipSelfDstBuf` at every active slot and preserves excess tail slots. -/
theorem skipSelfDstBuf_final (PS PD : Pencil (n + 1) M) (t : Fin M) (h : DecompChange PS PD t)
    [NeZero (PS.parts t)] (semSub : MpiSemantics (PS.parts t))
    (w : Equiv.Perm (Fin (n + 1))) (c₀ : Fin M → ℕ)
    (hvalid : ∀ r : Fin (PS.parts t), PD.Valid (subCoord PS t c₀ r))
    (extra_count : Std.Usize)
    (src : (Fin M → ℕ) → ℕ → T) (fallback : T)
    (segs : Fin (PS.parts t) → Slice PeerSegment)
    (keys : Fin (PS.parts t) → ExchangeKey)
    (cached : Fin (PS.parts t) → Option ExchangeKey)
    (extent cmax : Std.Usize)
    (sreq rreq selfIndex src_local_len dst_local_len : Fin (PS.parts t) → Std.Usize)
    (self_ranges : Fin (PS.parts t) → Slice AxisRange)
    (sc sd rc rd : Fin (PS.parts t) → Slice Std.I32)
    (sc' sd' rc' rd' : Fin (PS.parts t) → Slice Std.I32)
    (hsegsLen : ∀ s, (segs s).length = PS.parts t)
    (hkeyExtra : ∀ s, (keys s).extra_count = extra_count)
    (hscLen : ∀ s, (sc s).length = PS.parts t)
    (hrcLen : ∀ s, (rc s).length = PS.parts t)
    (hsdLen : ∀ s, (sd s).length = PS.parts t)
    (hrdLen : ∀ s, (rd s).length = PS.parts t)
    (hselfIdx : ∀ s, (selfIndex s).val = s.val)
    (hcmax : cmax.val ≤ 2147483647)
    (hsegFields : ∀ (s p : Fin (PS.parts t)),
      let seg := (segs s).val[p.val]'(by simpa [Slice.length, hsegsLen s] using p.isLt)
      seg.rank.val = p.val ∧
      seg.coordinate.val = p.val ∧
      seg.send_len.val = sendSize PS PD t (subCoord PS t c₀ s) p.val ∧
      seg.receive_len.val = recvSize PS PD t (subCoord PS t c₀ s) p.val ∧
      seg.send_displacement.val = sendDisp PS PD t (subCoord PS t c₀ s) p.val ∧
      seg.receive_displacement.val = recvDisp PS PD t (subCoord PS t c₀ s) p.val)
    (hfill : ∀ s : Fin (PS.parts t),
      if (cached s).map keyModel = some (keyModel (keys s)) then
        CountLayout PS PD t c₀ extra_count.val s (sc' s) (sd' s) (rc' s) (rd' s)
      else fill_exchange_counts (segs s) (keys s) extent true cmax (sreq s) (rreq s) (selfIndex s)
        (sc s) (sd s) (rc s) (rd s) = ok (.Ok (), sc' s, sd' s, rc' s, rd' s))
    (hstarts : ∀ r, starts (self_ranges r) =
      List.ofFn (sendRegion PS PD t (subCoord PS t c₀ r) (subCoord PS t c₀ r t)).lo)
    (hends : ∀ r, ends (self_ranges r) =
      List.ofFn (sendRegion PS PD t (subCoord PS t c₀ r) (subCoord PS t c₀ r t)).hi)
    (hszFit : ∀ r, (sendRegion PS PD t (subCoord PS t c₀ r) (subCoord PS t c₀ r t)).size ≤ Usize.max)
    (hsrcLoc : ∀ s, (src_local_len s).val = (PS.layout (subCoord PS t c₀ s)).localLen)
    (hdstLoc : ∀ r, (dst_local_len r).val = (PD.layout (subCoord PS t c₀ r)).localLen)
    (hsendFit : ∀ s, sendLen PS PD t (subCoord PS t c₀ s) extra_count.val ≤ Usize.max)
    (hsrcFit : ∀ s, (PS.layout (subCoord PS t c₀ s)).localLen * extra_count.val ≤ Usize.max)
    (hdstFit : ∀ r, (PD.layout (subCoord PS t c₀ r)).localLen * extra_count.val ≤ Usize.max)
    (hrecvFit : ∀ r, recvLen PS PD t (subCoord PS t c₀ r) extra_count.val ≤ Usize.max) :
    ∀ (src_buf : Fin (PS.parts t) → List T)
      (sendSteps : Fin (PS.parts t) → Fin (PS.parts t + 1) → List T)
      (recvBefore : Fin (PS.parts t) → List T),
      (∀ s, (PS.layout (subCoord PS t c₀ s)).localLen * extra_count.val ≤ (src_buf s).length) →
      (∀ s i, i < (PS.layout (subCoord PS t c₀ s)).localLen * extra_count.val →
        (src_buf s)[i]? = some (src (subCoord PS t c₀ s) i)) →
      (∀ s p : Fin (PS.parts t),
        sendLen PS PD t (subCoord PS t c₀ s) extra_count.val ≤ (sendSteps s p.castSucc).length) →
      (∀ s, sendLen PS PD t (subCoord PS t c₀ s) extra_count.val ≤
        (sendSteps s (Fin.last (PS.parts t))).length) →
      (∀ s p : Fin (PS.parts t),
        let seg := (segs s).val[p.val]'(by simpa [Slice.length, hsegsLen s] using p.isLt)
        let selfCoord := ((segs s).val[s.val]'(by simpa [Slice.length, hsegsLen s] using s.isLt)).coordinate
        (peer_transfer_slice seg true (some selfCoord) none extra_count = ok (.Ok none) →
          sendSteps s p.succ = sendSteps s p.castSucc) ∧
        (∀ sl, peer_transfer_slice seg true (some selfCoord) none extra_count = ok (.Ok (some sl)) →
          ∃ (inp : PackPeerInputs n), inp.Valid PS PD t w (subCoord PS t c₀ s) p ∧
            (∀ x, x < sl.segment_start.val ∨ sl.segment_end.val ≤ x →
              (sendSteps s p.succ)[x]? = (sendSteps s p.castSucc)[x]?) ∧
            ∀ (batch : Std.Usize), batch.val < extra_count.val →
              ∀ b, batch_block_bounds batch 0#usize (src_local_len s) batch sl.segment_start
                  sl.spatial_len = ok (.Ok b) →
              ∀ (src_s dst_s : Slice T),
                src_s.length = (PS.layout (subCoord PS t c₀ s)).localLen →
                dst_s.length = sl.spatial_len.val →
                (∀ i < src_s.length, src_s.val[i]? = (src_buf s)[b.src_start.val + i]?) →
                (∀ i < dst_s.length, dst_s.val[i]? = (sendSteps s p.castSucc)[b.dst_start.val + i]?) →
                ∀ c1 c2 dst',
                  copy_region inst inp.extent inp.outer_len false inp.start
                    inp.rs inp.stride inp.sc true 0#usize 1#usize
                    inp.stride inp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                  ∀ i < sl.spatial_len.val, (sendSteps s p.succ)[b.dst_start.val + i]? = dst'.val[i]?)) →
      (∀ r, recvLen PS PD t (subCoord PS t c₀ r) extra_count.val ≤ (recvBefore r).length) →
      let sendFinal := fun s => sendSteps s (Fin.last (PS.parts t))
      let recvAfter := semSub.alltoallv sendFinal
        (fun s p => ((sc' s).val[p.val]!).val.toNat) (fun s p => ((sd' s).val[p.val]!).val.toNat)
        (fun s p => ((rc' s).val[p.val]!).val.toNat) (fun s p => ((rd' s).val[p.val]!).val.toNat)
        recvBefore
      ∀ (r : Fin (PS.parts t)) (dstBefore dstAfterSelf : List T)
        (dstBuf : Fin (PS.parts t + 1) → List T),
        let peers : Fin (PS.parts t) → PeerSegment :=
          fun p => (segs r).val[p.val]'(by simpa [Slice.length, hsegsLen r] using p.isLt)
        let selfCoord := (peers r).coordinate
        dstBuf 0 = dstAfterSelf →
        (PD.layout (subCoord PS t c₀ r)).localLen * extra_count.val ≤ dstBefore.length →
        (∀ j : Fin (PS.parts t),
          (PD.layout (subCoord PS t c₀ r)).localLen * extra_count.val ≤ (dstBuf j.castSucc).length) →
        (extra_count.val = 0 → dstAfterSelf = dstBefore) →
        (∀ spU, 0 < extra_count.val → region_spatial_len (self_ranges r) = ok (.Ok spU) →
          (spU.val = 0 → dstAfterSelf = dstBefore) ∧
          (0 < spU.val →
            ∃ (selfInp : SelfCopyInputs n), selfInp.Valid PS PD t (subCoord PS t c₀ r) ∧
              (((∀ x, (PD.layout (subCoord PS t c₀ r)).localLen * extra_count.val ≤ x →
                  dstAfterSelf[x]? = dstBefore[x]?) ∧
                ∃ chunks : List (ℕ × ℕ),
                  CoversSlabs extra_count.val chunks ∧
                  ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                    ∀ (src_batch dst_batch : Std.Usize),
                      src_batch.val = ch.1 + i → dst_batch.val = i →
                      ∀ b, batch_block_bounds src_batch 0#usize (src_local_len r)
                          dst_batch 0#usize (dst_local_len r) = ok (.Ok b) →
                        ∀ (src_s dst_s : Slice T),
                          src_s.length = (PS.layout (subCoord PS t c₀ r)).localLen →
                          dst_s.length = (PD.layout (subCoord PS t c₀ r)).localLen →
                          (∀ y < src_s.length, src_s.val[y]? = (src_buf r)[b.src_start.val + y]?) →
                          (∀ y < dst_s.length, dst_s.val[y]? =
                            dstBefore[ch.1 * (PD.layout (subCoord PS t c₀ r)).localLen +
                              b.dst_start.val + y]?) →
                          ∀ c1 c2 dst',
                            copy_region inst selfInp.extent selfInp.outer_len false selfInp.sstart
                              selfInp.srs selfInp.sstride selfInp.sc false selfInp.dstart
                              selfInp.drs selfInp.dstride selfInp.dc src_s dst_s =
                                ok (.Ok (), c1, c2, dst') →
                            ∀ y < (PD.layout (subCoord PS t c₀ r)).localLen,
                              dstAfterSelf[ch.1 * (PD.layout (subCoord PS t c₀ r)).localLen +
                                b.dst_start.val + y]? = dst'.val[y]?) ∨
               (extra_count.val = 1 ∧
                (∀ x, (PD.layout (subCoord PS t c₀ r)).localLen ≤ x →
                  dstAfterSelf[x]? = dstBefore[x]?) ∧
                ∃ split, select_slab_split selfInp.extent selfInp.dstride selfInp.dstart =
                    ok (.Ok (some split)) ∧
                  ∀ b, batch_block_bounds 0#usize 0#usize (src_local_len r) 0#usize 0#usize
                      (dst_local_len r) = ok (.Ok b) →
                  ∀ ax : Fin (n + 1), split.axis.val = ax.val →
                  ∃ slabs : List (ℕ × ℕ),
                    CoversSlabs ((sendRegion PS PD t (subCoord PS t c₀ r)
                      (subCoord PS t c₀ r t)).ext ax) slabs ∧
                    (∀ x < (PD.layout (subCoord PS t c₀ r)).localLen,
                      x < split.dst_start.val ∨
                        split.dst_start.val + split.dst_len.val ≤ x →
                      dstAfterSelf[x]? = dstBefore[x]?) ∧
                    ∀ (src_s dst_s : Slice T),
                      src_s.length = (PS.layout (subCoord PS t c₀ r)).localLen →
                      dst_s.length = (PD.layout (subCoord PS t c₀ r)).localLen →
                      (∀ i < src_s.length, src_s.val[i]? = (src_buf r)[i]?) →
                      (∀ y < dst_s.length, dst_s.val[y]? = dstBefore[y]?) →
                      ∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice T),
                        first.val = s.1 → count.val = s.2 →
                        base.val = split.dst_start.val + s.1 * split.slab.val →
                        part.length = s.2 * split.slab.val →
                        (∀ y < part.length, part.val[y]? = dst_s.val[base.val + y]?) →
                        ∀ ssum sext dsum dext c1 c2 part',
                          slab_walk selfInp.extent selfInp.sstride selfInp.sstart
                            selfInp.outer_len selfInp.run_len selfInp.srs selfInp.smax
                            split.axis first count 0#usize = ok (.Ok ssum, sext) →
                          slab_walk selfInp.extent selfInp.dstride selfInp.dstart
                            selfInp.outer_len selfInp.run_len selfInp.drs selfInp.dmax
                            split.axis first count base = ok (.Ok dsum, dext) →
                          copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride
                            selfInp.sstride selfInp.sc false dsum.start dsum.run_stride
                            selfInp.dstride selfInp.dc src_s part = ok (.Ok (), c1, c2, part') →
                          ∀ y < part.length, dstAfterSelf[base.val + y]? = part'.val[y]?)))) →
        -- Non-self unpack steps (`transfer_region_regions` with `skip_coord = some selfCoord`)
        (∀ j : Fin (PS.parts t),
          (peer_transfer_slice (peers j) false (some selfCoord) none extra_count = ok (.Ok none) →
            dstBuf j.succ = dstBuf j.castSucc) ∧
          (∀ sl, peer_transfer_slice (peers j) false (some selfCoord) none extra_count =
              ok (.Ok (some sl)) →
            ∃ (peerInp : UnpackPeerInputs n), peerInp.Valid PS PD t w (subCoord PS t c₀ r) j ∧
              (((∀ x, (PD.layout (subCoord PS t c₀ r)).localLen * extra_count.val ≤ x →
                  (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
                ∃ chunks : List (ℕ × ℕ),
                  CoversSlabs extra_count.val chunks ∧
                  ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                    ∀ (src_batch dst_batch : Std.Usize),
                      src_batch.val = ch.1 + i → dst_batch.val = i →
                      ∀ b, batch_block_bounds src_batch sl.segment_start sl.spatial_len
                          dst_batch 0#usize (dst_local_len r) = ok (.Ok b) →
                        ∀ (src_s dst_s : Slice T),
                          src_s.length = sl.spatial_len.val →
                          dst_s.length = (PD.layout (subCoord PS t c₀ r)).localLen →
                          (∀ y < src_s.length, src_s.val[y]? = (recvAfter r)[b.src_start.val + y]?) →
                          (∀ y < dst_s.length, dst_s.val[y]? =
                            (dstBuf j.castSucc)[ch.1 * (PD.layout (subCoord PS t c₀ r)).localLen +
                              b.dst_start.val + y]?) →
                          ∀ c1 c2 dst',
                            copy_region inst peerInp.extent peerInp.outer_len true peerInp.start
                              peerInp.rs peerInp.stride peerInp.sc false peerInp.start peerInp.rs
                              peerInp.stride peerInp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                            ∀ y < (PD.layout (subCoord PS t c₀ r)).localLen,
                              (dstBuf j.succ)[ch.1 * (PD.layout (subCoord PS t c₀ r)).localLen +
                                b.dst_start.val + y]? = dst'.val[y]?) ∨
               (extra_count.val = 1 ∧
                (∀ x, (PD.layout (subCoord PS t c₀ r)).localLen ≤ x →
                  (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
                ∃ split, select_slab_split peerInp.extent peerInp.stride peerInp.start =
                    ok (.Ok (some split)) ∧
                  ∀ b, batch_block_bounds 0#usize sl.segment_start sl.spatial_len 0#usize 0#usize
                      (dst_local_len r) = ok (.Ok b) →
                  ∀ pmax pstride, packed_walk_strides peerInp.extent peerInp.pstride_buf =
                      ok (.Ok pmax, pstride) →
                  ∀ ax : Fin (n + 1), split.axis.val = ax.val →
                  ∃ slabs : List (ℕ × ℕ),
                    CoversSlabs ((permuteRegion w (recvRegion PS PD t
                      (subCoord PS t c₀ r) j.val)).ext ax) slabs ∧
                    (∀ x < (PD.layout (subCoord PS t c₀ r)).localLen,
                      x < split.dst_start.val ∨
                        split.dst_start.val + split.dst_len.val ≤ x →
                      (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
                    ∀ (src_s dst_s : Slice T),
                      src_s.length = sl.spatial_len.val →
                      dst_s.length = (PD.layout (subCoord PS t c₀ r)).localLen →
                      (∀ y < src_s.length, src_s.val[y]? = (recvAfter r)[b.src_start.val + y]?) →
                      (∀ y < dst_s.length, dst_s.val[y]? = (dstBuf j.castSucc)[y]?) →
                      ∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice T),
                        first.val = s.1 → count.val = s.2 →
                        base.val = split.dst_start.val + s.1 * split.slab.val →
                        part.length = s.2 * split.slab.val →
                        (∀ y < part.length, part.val[y]? = dst_s.val[base.val + y]?) →
                        ∀ ssum sext dsum dext c1 c2 part',
                          slab_walk peerInp.extent pstride 0#usize peerInp.outer_len
                            peerInp.run_len 1#usize pmax split.axis first count 0#usize =
                            ok (.Ok ssum, sext) →
                          slab_walk peerInp.extent peerInp.stride peerInp.start
                            peerInp.outer_len peerInp.run_len peerInp.rs
                            peerInp.max_off split.axis first count base =
                            ok (.Ok dsum, dext) →
                          copy_region inst sext ssum.outer_len false ssum.start
                            ssum.run_stride pstride peerInp.sc false dsum.start
                            dsum.run_stride peerInp.stride peerInp.dc src_s part =
                            ok (.Ok (), c1, c2, part') →
                          ∀ y < part.length,
                            (dstBuf j.succ)[base.val + y]? = part'.val[y]?)))) →
        (∀ slot < (PD.layout (subCoord PS t c₀ r)).localLen * extra_count.val,
          (dstBuf (Fin.last (PS.parts t)))[slot]? =
            some (skipSelfDstBuf PS PD t h extra_count.val src fallback
              (subCoord PS t c₀ r) slot)) ∧
        (∀ slot, (PD.layout (subCoord PS t c₀ r)).localLen * extra_count.val ≤ slot →
          (dstBuf (Fin.last (PS.parts t)))[slot]? = dstBefore[slot]?) := by
  intro src_buf sendSteps recvBefore hsrcLen hsrcVal hstepLen hfinalLen hsteps hrecvLen
    sendFinal recvAfter r dstBefore dstAfterSelf dstBuf peers selfCoord hd0 hdstB hbufLen hex0
    hselfStep hpeerSteps
  have hexch := (exchangedBuffer_final (inst := inst) PS PD t semSub w c₀ extra_count src
    segs keys cached extent cmax sreq rreq selfIndex src_local_len sc sd rc rd sc' sd' rc' rd'
    hsegsLen hkeyExtra hscLen hrcLen hsdLen hrdLen hselfIdx hcmax hsegFields hfill hsrcLoc
    hsendFit hsrcFit).2 src_buf sendSteps recvBefore hsrcLen hsrcVal hstepLen hfinalLen hsteps
    hrecvLen r
  have hpeers : ∀ j : Fin (PS.parts t),
      (peers j).receive_len.val = recvSize PS PD t (subCoord PS t c₀ r) j.val ∧
      (peers j).receive_displacement.val = recvDisp PS PD t (subCoord PS t c₀ r) j.val ∧
      ((peers j).coordinate = selfCoord ↔ j.val = subCoord PS t c₀ r t) := fun j => by
    refine ⟨(hsegFields r j).2.2.2.1, (hsegFields r j).2.2.2.2.2, ?_⟩
    have h1 : (peers j).coordinate.val = j.val := (hsegFields r j).2.1
    have h2 : selfCoord.val = r.val := (hsegFields r r).2.1
    simp only [subCoord, Function.update_self]
    constructor
    · intro heq; have := congrArg (·.val) heq; omega
    · intro hv; exact UScalar.eq_of_val_eq (by omega)
  have hct : subCoord PS t c₀ r t < PS.parts t := by simp [subCoord]
  have hup := unpack_from_views_final (inst := inst) PS PD t h w (subCoord PS t c₀ r) (hvalid r)
    extra_count (src_local_len r) (dst_local_len r) (self_ranges r) selfCoord peers
    src
    (fun i => exchangedBuffer PS PD t (subCoord PS t c₀ r) hct extra_count.val src i)
    (fun x => (dstBefore[x]?).getD fallback)
    (hstarts r) (hends r) (hszFit r) (hsrcLoc r) (hdstLoc r) hpeers
    (hsrcFit r) (hdstFit r) (hrecvFit r)
  obtain ⟨hvals, htail⟩ := hup.2.2 (src_buf r)
    (semSub.alltoallv (fun s => sendSteps s (Fin.last (PS.parts t)))
      (fun s p => ((sc' s).val[p.val]!).val.toNat) (fun s p => ((sd' s).val[p.val]!).val.toNat)
      (fun s p => ((rc' s).val[p.val]!).val.toNat) (fun s p => ((rd' s).val[p.val]!).val.toNat)
      recvBefore r)
    dstBefore dstAfterSelf dstBuf hd0 (hsrcLen r) (hsrcVal r)
    (by rw [hexch.1]; exact hrecvLen r)
    (fun i hne => hexch.2.1 i (fun heq => by
      have hv : ((PeerSlot.peerEquiv (PS.parts t) extra_count.val
        (recvSize PS PD t (subCoord PS t c₀ r))).symm i).1.val = r.val := congrArg Fin.val heq
      have hsub : subCoord PS t c₀ r t = r.val := by simp [subCoord]
      exact hne (by omega)))
    hdstB
    (fun x hx => by simp [List.getElem?_eq_getElem hx])
    hbufLen hex0 hselfStep hpeerSteps
  refine ⟨fun slot hslot => ?_, htail⟩
  have hltB : slot < dstBefore.length := Nat.lt_of_lt_of_le hslot hdstB
  rw [hvals slot hltB]
  congr 1
  unfold skipSelfDstBuf
  rw [dite_eq_left (hvalid r), dite_eq_left hslot]
  unfold unpackFrom skipSelfAt
  rw [dite_eq_left hslot]
  by_cases hself : (unpackWriter PS PD t h (subCoord PS t c₀ r) (hvalid r) extra_count.val
      slot hslot).1.val = subCoord PS t c₀ r t
  · rw [ite_eq_left hself, ite_eq_left hself]; rfl
  · rw [ite_eq_right hself, ite_eq_right hself]; rfl

/-- **`TransposeExchange.distributedDstBuf`** (`AllToAllvTransposePlan::execute_views`):
Since `skipSelfDstBuf = distributedDstBuf` identically on every valid coordinate and active slot,
the same Alltoallv views exchange-and-unpack pipeline (`fill_exchange_counts` + `pack_source` +
`MpiSemantics.alltoallv` + `unpack_views`) refines `distributedDstBuf` on both `Serial`/multi-batch
and single-batch parallel `Exec::copy` slab-split while preserving excess tail slots. -/
theorem distributedDstBuf_final (PS PD : Pencil (n + 1) M) (t : Fin M) (h : DecompChange PS PD t)
    [NeZero (PS.parts t)] (semSub : MpiSemantics (PS.parts t))
    (w : Equiv.Perm (Fin (n + 1))) (c₀ : Fin M → ℕ)
    (hvalid : ∀ r : Fin (PS.parts t), PD.Valid (subCoord PS t c₀ r))
    (extra_count : Std.Usize)
    (src : (Fin M → ℕ) → ℕ → T) (fallback : T)
    (segs : Fin (PS.parts t) → Slice PeerSegment)
    (keys : Fin (PS.parts t) → ExchangeKey)
    (cached : Fin (PS.parts t) → Option ExchangeKey)
    (extent cmax : Std.Usize)
    (sreq rreq selfIndex src_local_len dst_local_len : Fin (PS.parts t) → Std.Usize)
    (self_ranges : Fin (PS.parts t) → Slice AxisRange)
    (sc sd rc rd : Fin (PS.parts t) → Slice Std.I32)
    (sc' sd' rc' rd' : Fin (PS.parts t) → Slice Std.I32)
    (hsegsLen : ∀ s, (segs s).length = PS.parts t)
    (hkeyExtra : ∀ s, (keys s).extra_count = extra_count)
    (hscLen : ∀ s, (sc s).length = PS.parts t)
    (hrcLen : ∀ s, (rc s).length = PS.parts t)
    (hsdLen : ∀ s, (sd s).length = PS.parts t)
    (hrdLen : ∀ s, (rd s).length = PS.parts t)
    (hselfIdx : ∀ s, (selfIndex s).val = s.val)
    (hcmax : cmax.val ≤ 2147483647)
    (hsegFields : ∀ (s p : Fin (PS.parts t)),
      let seg := (segs s).val[p.val]'(by simpa [Slice.length, hsegsLen s] using p.isLt)
      seg.rank.val = p.val ∧
      seg.coordinate.val = p.val ∧
      seg.send_len.val = sendSize PS PD t (subCoord PS t c₀ s) p.val ∧
      seg.receive_len.val = recvSize PS PD t (subCoord PS t c₀ s) p.val ∧
      seg.send_displacement.val = sendDisp PS PD t (subCoord PS t c₀ s) p.val ∧
      seg.receive_displacement.val = recvDisp PS PD t (subCoord PS t c₀ s) p.val)
    (hfill : ∀ s : Fin (PS.parts t),
      if (cached s).map keyModel = some (keyModel (keys s)) then
        CountLayout PS PD t c₀ extra_count.val s (sc' s) (sd' s) (rc' s) (rd' s)
      else fill_exchange_counts (segs s) (keys s) extent true cmax (sreq s) (rreq s) (selfIndex s)
        (sc s) (sd s) (rc s) (rd s) = ok (.Ok (), sc' s, sd' s, rc' s, rd' s))
    (hstarts : ∀ r, starts (self_ranges r) =
      List.ofFn (sendRegion PS PD t (subCoord PS t c₀ r) (subCoord PS t c₀ r t)).lo)
    (hends : ∀ r, ends (self_ranges r) =
      List.ofFn (sendRegion PS PD t (subCoord PS t c₀ r) (subCoord PS t c₀ r t)).hi)
    (hszFit : ∀ r, (sendRegion PS PD t (subCoord PS t c₀ r) (subCoord PS t c₀ r t)).size ≤ Usize.max)
    (hsrcLoc : ∀ s, (src_local_len s).val = (PS.layout (subCoord PS t c₀ s)).localLen)
    (hdstLoc : ∀ r, (dst_local_len r).val = (PD.layout (subCoord PS t c₀ r)).localLen)
    (hsendFit : ∀ s, sendLen PS PD t (subCoord PS t c₀ s) extra_count.val ≤ Usize.max)
    (hsrcFit : ∀ s, (PS.layout (subCoord PS t c₀ s)).localLen * extra_count.val ≤ Usize.max)
    (hdstFit : ∀ r, (PD.layout (subCoord PS t c₀ r)).localLen * extra_count.val ≤ Usize.max)
    (hrecvFit : ∀ r, recvLen PS PD t (subCoord PS t c₀ r) extra_count.val ≤ Usize.max) :
    ∀ (src_buf : Fin (PS.parts t) → List T)
      (sendSteps : Fin (PS.parts t) → Fin (PS.parts t + 1) → List T)
      (recvBefore : Fin (PS.parts t) → List T),
      (∀ s, (PS.layout (subCoord PS t c₀ s)).localLen * extra_count.val ≤ (src_buf s).length) →
      (∀ s i, i < (PS.layout (subCoord PS t c₀ s)).localLen * extra_count.val →
        (src_buf s)[i]? = some (src (subCoord PS t c₀ s) i)) →
      (∀ s p : Fin (PS.parts t),
        sendLen PS PD t (subCoord PS t c₀ s) extra_count.val ≤ (sendSteps s p.castSucc).length) →
      (∀ s, sendLen PS PD t (subCoord PS t c₀ s) extra_count.val ≤
        (sendSteps s (Fin.last (PS.parts t))).length) →
      (∀ s p : Fin (PS.parts t),
        let seg := (segs s).val[p.val]'(by simpa [Slice.length, hsegsLen s] using p.isLt)
        let selfCoord := ((segs s).val[s.val]'(by simpa [Slice.length, hsegsLen s] using s.isLt)).coordinate
        (peer_transfer_slice seg true (some selfCoord) none extra_count = ok (.Ok none) →
          sendSteps s p.succ = sendSteps s p.castSucc) ∧
        (∀ sl, peer_transfer_slice seg true (some selfCoord) none extra_count = ok (.Ok (some sl)) →
          ∃ (inp : PackPeerInputs n), inp.Valid PS PD t w (subCoord PS t c₀ s) p ∧
            (∀ x, x < sl.segment_start.val ∨ sl.segment_end.val ≤ x →
              (sendSteps s p.succ)[x]? = (sendSteps s p.castSucc)[x]?) ∧
            ∀ (batch : Std.Usize), batch.val < extra_count.val →
              ∀ b, batch_block_bounds batch 0#usize (src_local_len s) batch sl.segment_start
                  sl.spatial_len = ok (.Ok b) →
              ∀ (src_s dst_s : Slice T),
                src_s.length = (PS.layout (subCoord PS t c₀ s)).localLen →
                dst_s.length = sl.spatial_len.val →
                (∀ i < src_s.length, src_s.val[i]? = (src_buf s)[b.src_start.val + i]?) →
                (∀ i < dst_s.length, dst_s.val[i]? = (sendSteps s p.castSucc)[b.dst_start.val + i]?) →
                ∀ c1 c2 dst',
                  copy_region inst inp.extent inp.outer_len false inp.start
                    inp.rs inp.stride inp.sc true 0#usize 1#usize
                    inp.stride inp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                  ∀ i < sl.spatial_len.val, (sendSteps s p.succ)[b.dst_start.val + i]? = dst'.val[i]?)) →
      (∀ r, recvLen PS PD t (subCoord PS t c₀ r) extra_count.val ≤ (recvBefore r).length) →
      let sendFinal := fun s => sendSteps s (Fin.last (PS.parts t))
      let recvAfter := semSub.alltoallv sendFinal
        (fun s p => ((sc' s).val[p.val]!).val.toNat) (fun s p => ((sd' s).val[p.val]!).val.toNat)
        (fun s p => ((rc' s).val[p.val]!).val.toNat) (fun s p => ((rd' s).val[p.val]!).val.toNat)
        recvBefore
      ∀ (r : Fin (PS.parts t)) (dstBefore dstAfterSelf : List T)
        (dstBuf : Fin (PS.parts t + 1) → List T),
        let peers : Fin (PS.parts t) → PeerSegment :=
          fun p => (segs r).val[p.val]'(by simpa [Slice.length, hsegsLen r] using p.isLt)
        let selfCoord := (peers r).coordinate
        dstBuf 0 = dstAfterSelf →
        (PD.layout (subCoord PS t c₀ r)).localLen * extra_count.val ≤ dstBefore.length →
        (∀ j : Fin (PS.parts t),
          (PD.layout (subCoord PS t c₀ r)).localLen * extra_count.val ≤ (dstBuf j.castSucc).length) →
        (extra_count.val = 0 → dstAfterSelf = dstBefore) →
        (∀ spU, 0 < extra_count.val → region_spatial_len (self_ranges r) = ok (.Ok spU) →
          (spU.val = 0 → dstAfterSelf = dstBefore) ∧
          (0 < spU.val →
            ∃ (selfInp : SelfCopyInputs n), selfInp.Valid PS PD t (subCoord PS t c₀ r) ∧
              (((∀ x, (PD.layout (subCoord PS t c₀ r)).localLen * extra_count.val ≤ x →
                  dstAfterSelf[x]? = dstBefore[x]?) ∧
                ∃ chunks : List (ℕ × ℕ),
                  CoversSlabs extra_count.val chunks ∧
                  ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                    ∀ (src_batch dst_batch : Std.Usize),
                      src_batch.val = ch.1 + i → dst_batch.val = i →
                      ∀ b, batch_block_bounds src_batch 0#usize (src_local_len r)
                          dst_batch 0#usize (dst_local_len r) = ok (.Ok b) →
                        ∀ (src_s dst_s : Slice T),
                          src_s.length = (PS.layout (subCoord PS t c₀ r)).localLen →
                          dst_s.length = (PD.layout (subCoord PS t c₀ r)).localLen →
                          (∀ y < src_s.length, src_s.val[y]? = (src_buf r)[b.src_start.val + y]?) →
                          (∀ y < dst_s.length, dst_s.val[y]? =
                            dstBefore[ch.1 * (PD.layout (subCoord PS t c₀ r)).localLen +
                              b.dst_start.val + y]?) →
                          ∀ c1 c2 dst',
                            copy_region inst selfInp.extent selfInp.outer_len false selfInp.sstart
                              selfInp.srs selfInp.sstride selfInp.sc false selfInp.dstart
                              selfInp.drs selfInp.dstride selfInp.dc src_s dst_s =
                                ok (.Ok (), c1, c2, dst') →
                            ∀ y < (PD.layout (subCoord PS t c₀ r)).localLen,
                              dstAfterSelf[ch.1 * (PD.layout (subCoord PS t c₀ r)).localLen +
                                b.dst_start.val + y]? = dst'.val[y]?) ∨
               (extra_count.val = 1 ∧
                (∀ x, (PD.layout (subCoord PS t c₀ r)).localLen ≤ x →
                  dstAfterSelf[x]? = dstBefore[x]?) ∧
                ∃ split, select_slab_split selfInp.extent selfInp.dstride selfInp.dstart =
                    ok (.Ok (some split)) ∧
                  ∀ b, batch_block_bounds 0#usize 0#usize (src_local_len r) 0#usize 0#usize
                      (dst_local_len r) = ok (.Ok b) →
                  ∀ ax : Fin (n + 1), split.axis.val = ax.val →
                  ∃ slabs : List (ℕ × ℕ),
                    CoversSlabs ((sendRegion PS PD t (subCoord PS t c₀ r)
                      (subCoord PS t c₀ r t)).ext ax) slabs ∧
                    (∀ x < (PD.layout (subCoord PS t c₀ r)).localLen,
                      x < split.dst_start.val ∨
                        split.dst_start.val + split.dst_len.val ≤ x →
                      dstAfterSelf[x]? = dstBefore[x]?) ∧
                    ∀ (src_s dst_s : Slice T),
                      src_s.length = (PS.layout (subCoord PS t c₀ r)).localLen →
                      dst_s.length = (PD.layout (subCoord PS t c₀ r)).localLen →
                      (∀ i < src_s.length, src_s.val[i]? = (src_buf r)[i]?) →
                      (∀ y < dst_s.length, dst_s.val[y]? = dstBefore[y]?) →
                      ∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice T),
                        first.val = s.1 → count.val = s.2 →
                        base.val = split.dst_start.val + s.1 * split.slab.val →
                        part.length = s.2 * split.slab.val →
                        (∀ y < part.length, part.val[y]? = dst_s.val[base.val + y]?) →
                        ∀ ssum sext dsum dext c1 c2 part',
                          slab_walk selfInp.extent selfInp.sstride selfInp.sstart
                            selfInp.outer_len selfInp.run_len selfInp.srs selfInp.smax
                            split.axis first count 0#usize = ok (.Ok ssum, sext) →
                          slab_walk selfInp.extent selfInp.dstride selfInp.dstart
                            selfInp.outer_len selfInp.run_len selfInp.drs selfInp.dmax
                            split.axis first count base = ok (.Ok dsum, dext) →
                          copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride
                            selfInp.sstride selfInp.sc false dsum.start dsum.run_stride
                            selfInp.dstride selfInp.dc src_s part = ok (.Ok (), c1, c2, part') →
                          ∀ y < part.length, dstAfterSelf[base.val + y]? = part'.val[y]?)))) →
        (∀ j : Fin (PS.parts t),
          (peer_transfer_slice (peers j) false (some selfCoord) none extra_count = ok (.Ok none) →
            dstBuf j.succ = dstBuf j.castSucc) ∧
          (∀ sl, peer_transfer_slice (peers j) false (some selfCoord) none extra_count =
              ok (.Ok (some sl)) →
            ∃ (peerInp : UnpackPeerInputs n), peerInp.Valid PS PD t w (subCoord PS t c₀ r) j ∧
              (((∀ x, (PD.layout (subCoord PS t c₀ r)).localLen * extra_count.val ≤ x →
                  (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
                ∃ chunks : List (ℕ × ℕ),
                  CoversSlabs extra_count.val chunks ∧
                  ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                    ∀ (src_batch dst_batch : Std.Usize),
                      src_batch.val = ch.1 + i → dst_batch.val = i →
                      ∀ b, batch_block_bounds src_batch sl.segment_start sl.spatial_len
                          dst_batch 0#usize (dst_local_len r) = ok (.Ok b) →
                        ∀ (src_s dst_s : Slice T),
                          src_s.length = sl.spatial_len.val →
                          dst_s.length = (PD.layout (subCoord PS t c₀ r)).localLen →
                          (∀ y < src_s.length, src_s.val[y]? = (recvAfter r)[b.src_start.val + y]?) →
                          (∀ y < dst_s.length, dst_s.val[y]? =
                            (dstBuf j.castSucc)[ch.1 * (PD.layout (subCoord PS t c₀ r)).localLen +
                              b.dst_start.val + y]?) →
                          ∀ c1 c2 dst',
                            copy_region inst peerInp.extent peerInp.outer_len true peerInp.start
                              peerInp.rs peerInp.stride peerInp.sc false peerInp.start peerInp.rs
                              peerInp.stride peerInp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                            ∀ y < (PD.layout (subCoord PS t c₀ r)).localLen,
                              (dstBuf j.succ)[ch.1 * (PD.layout (subCoord PS t c₀ r)).localLen +
                                b.dst_start.val + y]? = dst'.val[y]?) ∨
               (extra_count.val = 1 ∧
                (∀ x, (PD.layout (subCoord PS t c₀ r)).localLen ≤ x →
                  (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
                ∃ split, select_slab_split peerInp.extent peerInp.stride peerInp.start =
                    ok (.Ok (some split)) ∧
                  ∀ b, batch_block_bounds 0#usize sl.segment_start sl.spatial_len 0#usize 0#usize
                      (dst_local_len r) = ok (.Ok b) →
                  ∀ pmax pstride, packed_walk_strides peerInp.extent peerInp.pstride_buf =
                      ok (.Ok pmax, pstride) →
                  ∀ ax : Fin (n + 1), split.axis.val = ax.val →
                  ∃ slabs : List (ℕ × ℕ),
                    CoversSlabs ((permuteRegion w (recvRegion PS PD t
                      (subCoord PS t c₀ r) j.val)).ext ax) slabs ∧
                    (∀ x < (PD.layout (subCoord PS t c₀ r)).localLen,
                      x < split.dst_start.val ∨
                        split.dst_start.val + split.dst_len.val ≤ x →
                      (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
                    ∀ (src_s dst_s : Slice T),
                      src_s.length = sl.spatial_len.val →
                      dst_s.length = (PD.layout (subCoord PS t c₀ r)).localLen →
                      (∀ y < src_s.length, src_s.val[y]? = (recvAfter r)[b.src_start.val + y]?) →
                      (∀ y < dst_s.length, dst_s.val[y]? = (dstBuf j.castSucc)[y]?) →
                      ∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice T),
                        first.val = s.1 → count.val = s.2 →
                        base.val = split.dst_start.val + s.1 * split.slab.val →
                        part.length = s.2 * split.slab.val →
                        (∀ y < part.length, part.val[y]? = dst_s.val[base.val + y]?) →
                        ∀ ssum sext dsum dext c1 c2 part',
                          slab_walk peerInp.extent pstride 0#usize peerInp.outer_len
                            peerInp.run_len 1#usize pmax split.axis first count 0#usize =
                            ok (.Ok ssum, sext) →
                          slab_walk peerInp.extent peerInp.stride peerInp.start
                            peerInp.outer_len peerInp.run_len peerInp.rs
                            peerInp.max_off split.axis first count base =
                            ok (.Ok dsum, dext) →
                          copy_region inst sext ssum.outer_len false ssum.start
                            ssum.run_stride pstride peerInp.sc false dsum.start
                            dsum.run_stride peerInp.stride peerInp.dc src_s part =
                            ok (.Ok (), c1, c2, part') →
                          ∀ y < part.length,
                            (dstBuf j.succ)[base.val + y]? = part'.val[y]?)))) →
        (∀ slot < (PD.layout (subCoord PS t c₀ r)).localLen * extra_count.val,
          (dstBuf (Fin.last (PS.parts t)))[slot]? =
            some (distributedDstBuf PS PD t h extra_count.val src fallback
              (subCoord PS t c₀ r) slot)) ∧
        (∀ slot, (PD.layout (subCoord PS t c₀ r)).localLen * extra_count.val ≤ slot →
          (dstBuf (Fin.last (PS.parts t)))[slot]? = dstBefore[slot]?) := by
  intro src_buf sendSteps recvBefore hsrcLen hsrcVal hstepLen hfinalLen hsteps hrecvLen
    sendFinal recvAfter r dstBefore dstAfterSelf dstBuf peers selfCoord hd0 hdstB hbufLen hex0
    hselfStep hpeerSteps
  obtain ⟨hvals, htail⟩ := skipSelfDstBuf_final (inst := inst) PS PD t h semSub w c₀ hvalid
    extra_count src fallback segs keys cached extent cmax sreq rreq selfIndex src_local_len dst_local_len
    self_ranges sc sd rc rd sc' sd' rc' rd' hsegsLen hkeyExtra hscLen hrcLen hsdLen hrdLen
    hselfIdx hcmax hsegFields hfill hstarts hends hszFit hsrcLoc hdstLoc hsendFit hsrcFit
    hdstFit hrecvFit src_buf sendSteps recvBefore hsrcLen hsrcVal hstepLen hfinalLen hsteps
    hrecvLen r dstBefore dstAfterSelf dstBuf hd0 hdstB hbufLen hex0 hselfStep hpeerSteps
  refine ⟨fun slot hslot => ?_, htail⟩
  rw [hvals slot hslot, skipSelfDstBuf_eq_distributedDstBuf]

end CoverageFinals

end PencilSpec.Impl.Array.Transpose.AlltoallvExchange
