import Aeneas
import PencilSpec.Algorithm.Fft.DistributedFftRoute.StorageRun
import PencilSpec.Algorithm.Fft.DistributedFftRoute.StorageRoute
import PencilSpec.Algorithm.Fft.FftCollectionProtocol.Values
import PencilSpec.Impl.FftRouteKernel
import PencilSpec.Impl.TransposeKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Array.Transpose.LocalTranspose
import PencilSpec.Impl.Array.Transpose.ExecutionSteps
import PencilSpec.Impl.Fft.FftRoute.Route
import PencilSpec.Impl.Fft.FftRoute.Run
import PencilSpec.Impl.Fft.FftRoute.MoveLocal
import PencilSpec.Impl.Fft.FftRoute.Steps

/-! Genuine step-by-step refinement of `StorageRun.{moveBuf, runActions}`,
`StorageRoute.{forwardInto, inverseInto}`, and `FftCollectionProtocol.Values.Built.result` across
`run_transition`, `execute_into`, `run_in_place`, `execute_real`, and
`{real,same_type}::MpiFftPlan::{forward_into, inverse_into}`.

Every destination buffer is derived inductively from the extracted route selectors
(`run_action`, `boundary_stage`, `fft_stage_op`, `effective_kind`), the folded-stage kernels
(`fold_len` empty-fold no-write branch and `fold_strides` non-empty views), and the 6b2b2
local/distributed transpose kernels (`fused_copy`, `fused_copy_block`, `region_spatial_len`,
`peer_transfer_slice`, `batch_block_bounds`, `copy_region`, `select_slab_split`,
`packed_walk_strides`, `slab_walk`) — composing `ExchangeBuffers.pack_loop_refines` with native
MPI delivery before unpack, modeling C2R pre-boundary agreement as a two-phase exit before any
destination write, and exposing every value-computing kernel syntactically in each composed final
theorem type. -/
namespace PencilSpec.Impl.Fft.FftRoute.Execution

open Aeneas Aeneas.Std Result
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Impl.TransposeKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.Array.Transpose.LocalCopy (CloneFromValid)
open PencilSpec.Impl.Array.Transpose.LocalTranspose (FusedPlanOf)
open PencilSpec.Impl.Array.Transpose.ExecutionSteps (unpack_from_in_place_final)
open PencilSpec.Impl.Array.Transpose.ExchangeBuffers (PackPeerInputs UnpackPeerInputs)
open PencilSpec.Impl.Array.Transpose.SlabCopy (CoversSlabs)
open PencilSpec.Impl.Array.Transpose.TransferBounds (wireSendEquiv wireRecvEquiv)
open PencilSpec.Impl.Fft.FftRoute.Run (realOrientation toStageOp toMathDir fftScaleOf run_action_spec
  boundary_stage_spec execute_real_stageFor_final)
open PencilSpec.Impl.Fft.FftRoute.MoveLocal (mkUsize fused_copy_chunks_localTransposeAt
  fused_copy_block_slabs_localTransposeAt)
open PencilSpec.Impl.Fft.FftRoute.Steps (MoveInPlaceKernels MoveOutOfPlaceKernels StageRealKernels
  StageSameTypeKernels unpackFrom_selfPacked_exchanged_eq_distributedDstBuf
  decompChange_unique_axis bufFn peerSendSlot sendBuffer_peerSendSlot_eq_exchangedBuffer
  distributedDstBuf_congr DistPackExec distPackExec_refines MoveTarget MoveStepInPlace MoveStep
  moveStepInPlace_eq_moveBuf moveStep_eq_moveBuf StageStepSameType StageStepReal StageStepRealRank
  stageStepSameType_eq_foldStage stageStepReal_eq_foldStage)
open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal (Layout SameBox)
open PencilSpec.Algorithm.Array.TransposeDistributed (Pencil DecompChange sendSize sendDisp
  recvSize recvDisp sendLen recvLen recvRegion)
open PencilSpec.Algorithm.Array.TransposeExchange (sendBuffer exchangedBuffer valid_of_change)
open PencilSpec.Algorithm.Array.TransposeBuffer (PeerSlot)
open PencilSpec.Algorithm.Array.RegionWalk.Distributed (permuteRegion)
open PencilSpec.Spec.Fft.Dft (R2rKind)
open PencilSpec.Spec.Fft.FftApi (FftNorm)
open PencilSpec.Spec.Fft.DistributedFft (ApiDir Field Coord Plan globalTransform)
open PencilSpec.Algorithm.Fft.DistributedFftRoute
open PencilSpec.Algorithm.Fft.DistributedFftRoute.StageRoute (StageLayout)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.UnifiedBuildRoute (RouteParts)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteExecution (ExecStage stageFor
  executeStages planRoute executeRoute orientationOf bindKinds)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.StorageRun (Holds Moves moveBuf foldStage
  lineOp RankOp runActions finalPencil stagesOf ActionsOk runActions_holds rankLen)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.StorageRoute (onGrid Leg LegChain LegOk RouteOk
  forwardActions inverseActions legsOf forwardInto inverseInto outputPencil layoutOf route_exists)
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.Values (Built result_eq_slice)

/-! ## `StorageRun.moveBuf` (`run_transition`) -/

/-- **`StorageRun.moveBuf`** (`run_transition` -> `run_target` -> `execute_transition_timed`):
covers every reachable branch of `run_transition`:
1. `P = Q` (`Transition::Identity`): leaves the buffer unchanged (`moveBuf E P Q b c slot = b c slot`).
2. `P ≠ Q` with equal shape, parts and decomposition (`Transition::Local`,
   `LocalTransposePlan::execute_in_place_with_exec` -> `FusedPlan::copy_with_exec`):
   covers empty active slices, whole-slice / multi-batch `fused_copy` chunks over
   `CoversSlabs E chunks` (serial, `rank ≤ 1`, and parallel `E > 1`), and single-batch parallel
   outer-axis slabs via `FusedPlan::copy_single` -> `fused_copy_block` over
   `CoversSlabs ((vals ext')[rank - 1]!) slabs` (`E = 1`, `2 ≤ rank`, `0 < localLen`).
3. Different decomposition with `DecompChange P Q t` (`Transition::{AllToAllv, PointToPoint}`):
   derives every row peer's packed send buffer via `DistPackExec false` (`pack_source` with
   `skip_self = false` -> `ExchangeBuffers.pack_loop_refines`), transfers non-self wire slots via
   native MPI delivery into `recv_buf`, and composes `unpack_from_in_place_final` (reading self
   from rank `c`'s own packed `sendBufs c`).
4. `¬ Moves P Q`: `moveBuf` returns `0`. -/
theorem run_transition_moveBuf_final {N M : ℕ} (E : ℕ) (P Q : Pencil N M)
    (b : (Fin M → ℕ) → ℕ → ℂ) (c : Fin M → ℕ) :
    (P = Q → ∀ slot, moveBuf E P Q b c slot = b c slot) ∧
    (P ≠ Q → P.globalShape = Q.globalShape ∧ P.parts = Q.parts ∧ P.dec = Q.dec →
      ∀ (instClone : core.clone.Clone ℂ), CloneFromValid instClone →
        ∀ (srcBuf dstBefore dstFinal : List ℂ),
          (P.layout c).localLen * E ≤ srcBuf.length →
          (∀ i < (P.layout c).localLen * E, srcBuf[i]? = some (b c i)) →
          (Q.layout c).localLen * E ≤ dstFinal.length →
          (∀ x, (Q.layout c).localLen * E ≤ x → dstFinal[x]? = dstBefore[x]?) →
          ((P.layout c).localLen * E = 0 ∨
           ∃ (_ : (P.layout c).localLen * E ≤ Usize.max)
             (local_len : Std.Usize) (_ : local_len.val = (P.layout c).localLen)
             (summary : FusedPlanSummary) (ext' ss' ds' : Slice Std.Usize)
             (_ : FusedPlanOf (P.layout c) (Q.layout c) summary ext' ss' ds'),
             (0 < E ∧ ∃ chunks : List (ℕ × ℕ), CoversSlabs E chunks ∧
               ∀ ch ∈ chunks,
                 ∀ (counter : Slice Std.Usize), counter.length = N →
                   (∀ p < counter.length, (vals counter)[p]! = 0) →
                 ∀ (src_s dst_s : Slice ℂ) (req_ch : Std.Usize),
                   req_ch.val = (P.layout c).localLen * ch.2 →
                   req_ch.val ≤ src_s.length → dst_s.length = req_ch.val →
                   (∀ i < req_ch.val, src_s.val[i]? = srcBuf[ch.1 * (P.layout c).localLen + i]?) →
                 ∀ counter' dst_s',
                   fused_copy instClone local_len summary.rank ext' ss' ds' summary.src_unit_axis
                     counter src_s dst_s req_ch = ok (counter', dst_s') →
                   ∀ y < req_ch.val, dstFinal[ch.1 * (P.layout c).localLen + y]? = dst_s'.val[y]?)
             ∨
             (E = 1 ∧ 2 ≤ summary.rank.val ∧ 0 < (P.layout c).localLen ∧
               ∃ slabs : List (ℕ × ℕ), CoversSlabs ((vals ext')[summary.rank.val - 1]!) slabs ∧
               ∀ s ∈ slabs,
                 let outer := summary.rank.val - 1
                 let slab_len := (vals ds')[outer]!
                 let outer_ss := (vals ss')[outer]!
                 ∀ (ext_slab counter : Slice Std.Usize),
                   ext_slab.length = N →
                   (∀ p < N, (vals ext_slab)[p]! = if p = outer then s.2 else (vals ext')[p]!) →
                   counter.length = N →
                   (∀ p < counter.length, (vals counter)[p]! = 0) →
                 ∀ (src_s dst_s : Slice ℂ),
                   (P.layout c).localLen - s.1 * outer_ss ≤ src_s.length →
                   dst_s.length = s.2 * slab_len →
                   (∀ i < (P.layout c).localLen - s.1 * outer_ss,
                     src_s.val[i]? = srcBuf[s.1 * outer_ss + i]?) →
                 ∀ counter' dst_s',
                   fused_copy_block instClone summary.rank ext_slab ss' ds' summary.src_unit_axis
                     counter src_s dst_s 0#usize = ok (counter', dst_s') →
                   ∀ y < s.2 * slab_len, dstFinal[s.1 * slab_len + y]? = dst_s'.val[y]?)) →
          (∀ slot < (Q.layout c).localLen * E,
            dstFinal[slot]? = some (moveBuf E P Q b c slot)) ∧
          (∀ slot, (Q.layout c).localLen * E ≤ slot → dstFinal[slot]? = dstBefore[slot]?)) ∧
    (P ≠ Q → ¬(P.globalShape = Q.globalShape ∧ P.parts = Q.parts ∧ P.dec = Q.dec) →
      ∀ (instCopy : core.marker.Copy ℂ) (n : ℕ) (hN : N = n + 1),
        let P' : Pencil (n + 1) M := hN ▸ P
        let Q' : Pencil (n + 1) M := hN ▸ Q
        ∀ (t : Fin M) (hch : DecompChange P' Q' t) (hc : Q'.Valid c)
          (w : Equiv.Perm (Fin (n + 1))) (extra_count dst_local_len selfCoord : Std.Usize)
          (peers : Fin (P'.parts t) → PeerSegment) (before : ℕ → ℂ),
          extra_count.val = E →
          dst_local_len.val = (Q'.layout c).localLen →
          (∀ j : Fin (P'.parts t),
            (peers j).send_len.val = sendSize P' Q' t c j.val ∧
            (peers j).send_displacement.val = sendDisp P' Q' t c j.val ∧
            (peers j).receive_len.val = recvSize P' Q' t c j.val ∧
            (peers j).receive_displacement.val = recvDisp P' Q' t c j.val ∧
            ((peers j).coordinate = selfCoord ↔ j.val = c t)) →
          (Q'.layout c).localLen * E ≤ Usize.max →
          sendLen P' Q' t c E ≤ Usize.max →
          recvLen P' Q' t c E ≤ Usize.max →
          (∀ j : Fin (P'.parts t),
            if E = 0 ∨ recvSize P' Q' t c j.val = 0 then
              peer_transfer_slice (peers j) false none (some selfCoord) extra_count = ok (.Ok none)
            else
              ∃ sl, peer_transfer_slice (peers j) false none (some selfCoord) extra_count =
                  ok (.Ok (some sl)) ∧
                sl.use_send_source = decide (j.val = c t) ∧
                sl.spatial_len.val = recvSize P' Q' t c j.val ∧
                sl.segment_start.val =
                  (if j.val = c t then sendDisp P' Q' t c j.val else recvDisp P' Q' t c j.val) * E) ∧
          (∀ (srcBufs sendBufs : (Fin M → ℕ) → List ℂ) (recv_buf : List ℂ)
              (dstBuf : Fin (P'.parts t + 1) → List ℂ),
            (∀ p : Fin (P'.parts t),
              let cp := Function.update c t p.val
              (P'.layout cp).localLen * E ≤ (srcBufs cp).length ∧
              (∀ i < (P'.layout cp).localLen * E, (srcBufs cp)[i]? = some (b cp i)) ∧
              DistPackExec
                ⟨fused_copy, fused_copy_block, peer_transfer_slice, batch_block_bounds, copy_region,
                 select_slab_split, packed_walk_strides, slab_walk⟩
                false E P' Q' t w cp instCopy extra_count (srcBufs cp) (sendBufs cp)) →
            recvLen P' Q' t c E ≤ recv_buf.length →
            (∀ i : Fin (recvLen P' Q' t c E),
              let u := (PeerSlot.peerEquiv (P'.parts t) E (recvSize P' Q' t c)).symm i
              u.1.val ≠ c t →
              let cp := Function.update c t u.1.val
              recv_buf[(wireRecvEquiv P' Q' t w c E i).val]? =
                (sendBufs cp)[(wireSendEquiv P' Q' t w cp E
                  (peerSendSlot P' Q' t c (valid_of_change hch hc t) E i)).val]?) →
            (∀ x < (dstBuf 0).length, (dstBuf 0)[x]? = some (before x)) →
            (∀ j : Fin (P'.parts t), (Q'.layout c).localLen * E ≤ (dstBuf j.castSucc).length) →
            (∀ j : Fin (P'.parts t),
              (peer_transfer_slice (peers j) false none (some selfCoord) extra_count = ok (.Ok none) →
                dstBuf j.succ = dstBuf j.castSucc) ∧
              (∀ sl, peer_transfer_slice (peers j) false none (some selfCoord) extra_count =
                  ok (.Ok (some sl)) →
                let src_eff := if sl.use_send_source then sendBufs c else recv_buf
                ∃ (peerInp : UnpackPeerInputs n), peerInp.Valid P' Q' t w c j ∧
                  (((∀ x, (Q'.layout c).localLen * E ≤ x →
                      (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
                    ∃ chunks : List (ℕ × ℕ),
                      CoversSlabs E chunks ∧
                      ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                        ∀ (src_batch dst_batch : Std.Usize),
                          src_batch.val = ch.1 + i → dst_batch.val = i →
                          ∀ b, batch_block_bounds src_batch sl.segment_start sl.spatial_len dst_batch
                            0#usize dst_local_len = ok (.Ok b) →
                          ∀ (src_s dst_s : Slice ℂ),
                            src_s.length = sl.spatial_len.val → dst_s.length = (Q'.layout c).localLen →
                            (∀ s < src_s.length, src_s.val[s]? = src_eff[b.src_start.val + s]?) →
                            (∀ y < dst_s.length, dst_s.val[y]? =
                              (dstBuf j.castSucc)[ch.1 * (Q'.layout c).localLen + b.dst_start.val + y]?) →
                            ∀ c1 c2 dst',
                              copy_region instCopy peerInp.extent peerInp.outer_len true peerInp.start
                                peerInp.rs peerInp.stride peerInp.sc false peerInp.start
                                peerInp.rs peerInp.stride peerInp.dc src_s dst_s =
                                ok (.Ok (), c1, c2, dst') →
                              ∀ y < (Q'.layout c).localLen,
                                (dstBuf j.succ)[ch.1 * (Q'.layout c).localLen + b.dst_start.val + y]? =
                                  dst'.val[y]?)
                  ∨
                  (E = 1 ∧
                    (∀ x, (Q'.layout c).localLen ≤ x → (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
                    ∃ split, select_slab_split peerInp.extent peerInp.stride peerInp.start =
                        ok (.Ok (some split)) ∧
                    ∀ b, batch_block_bounds 0#usize sl.segment_start sl.spatial_len 0#usize 0#usize
                      dst_local_len = ok (.Ok b) →
                    ∀ pmax pstride, packed_walk_strides peerInp.extent peerInp.pstride_buf =
                      ok (.Ok pmax, pstride) →
                    ∀ (ax : Fin (n + 1)), split.axis.val = ax.val →
                    ∃ slabs : List (ℕ × ℕ),
                      CoversSlabs ((permuteRegion w (recvRegion P' Q' t c j.val)).ext ax) slabs ∧
                      (∀ x < (Q'.layout c).localLen,
                        x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                        (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
                      ∀ (src_s dst_s : Slice ℂ),
                        src_s.length = sl.spatial_len.val → dst_s.length = (Q'.layout c).localLen →
                        (∀ s < src_s.length, src_s.val[s]? = src_eff[b.src_start.val + s]?) →
                        (∀ y < dst_s.length, dst_s.val[y]? = (dstBuf j.castSucc)[y]?) →
                        ∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice ℂ),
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
                              peerInp.max_off split.axis first count base = ok (.Ok dsum, dext) →
                            copy_region instCopy sext ssum.outer_len false ssum.start ssum.run_stride
                              pstride peerInp.sc false dsum.start dsum.run_stride peerInp.stride
                              peerInp.dc src_s part = ok (.Ok (), c1, c2, part') →
                            ∀ y < part.length, (dstBuf j.succ)[base.val + y]? = part'.val[y]?)))) →
            (∀ slot < (Q'.layout c).localLen * E,
              (dstBuf (Fin.last (P'.parts t)))[slot]? =
                some (moveBuf E P' Q' b c slot)) ∧
            (∀ slot, (Q'.layout c).localLen * E ≤ slot →
              (dstBuf (Fin.last (P'.parts t)))[slot]? = (dstBuf 0)[slot]?))) ∧
    (¬ Moves P Q → ∀ slot, moveBuf E P Q b c slot = 0) := by
  classical
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro heq slot; unfold moveBuf; rw [ite_eq_left heq]
  · intro hne hsame instClone hclone srcBuf dstBefore dstFinal hsrcLen hf hdstLen htail hloc
    have hbox : SameBox (P.layout c) (Q.layout c) := by
      refine ⟨fun a => ?_, fun a => ?_⟩ <;>
        simp [Pencil.layout, PencilSpec.Algorithm.Array.TransposeDistributed.Region.layout,
          Pencil.box, Pencil.axisParts, Pencil.axisCoord, hsame.1, hsame.2.1, hsame.2.2]
    have hLL := hbox.localLen_eq
    refine ⟨fun slot hlt => ?_, htail⟩
    rcases hloc with h0 | ⟨hfit, local_len, hlen, summary, ext', ss', ds', hplan, hcases⟩
    · rw [hLL] at h0; omega
    · rcases hcases with ⟨hEpos, chunks, hcov, hchunks⟩ | ⟨hE1, h2, hpos, slabs, hcov, hslabs⟩
      · obtain ⟨hact, -⟩ := fused_copy_chunks_localTransposeAt (inst := instClone) hclone
          (P.layout c) (Q.layout c) hbox E hEpos hfit local_len hlen summary ext' ss' ds' hplan
          srcBuf dstBefore dstFinal (b c) hsrcLen hf hdstLen htail chunks hcov hchunks
        rw [hact slot hlt]
        unfold moveBuf; rw [ite_eq_right hne, dite_eq_left hsame, dite_eq_left hlt]
      · subst hE1
        have hmax : (P.layout c).localLen ≤ Usize.max := by simpa using hfit
        obtain ⟨hact, -⟩ := fused_copy_block_slabs_localTransposeAt (inst := instClone) hclone
          (P.layout c) (Q.layout c) hbox hpos hmax summary ext' ss' ds' hplan h2 srcBuf
          dstBefore dstFinal (b c) (by simpa using hsrcLen) (by simpa using hf)
          (by simpa using hdstLen) (by simpa using htail) slabs hcov hslabs
        rw [hact slot hlt]
        unfold moveBuf; rw [ite_eq_right hne, dite_eq_left hsame, dite_eq_left hlt]
  · intro hne hnsame instCopy n hN
    subst hN
    intro P' Q' t hch hc w extra_count dst_local_len selfCoord peers before hex hdstLoc hpeers
      hdstFit hsendFit hrecvFit
    have hE : extra_count.val = E := hex; subst hE
    have hct : c t < P.parts t := valid_of_change hch hc t
    have hUnpack := unpack_from_in_place_final (inst := instCopy) P Q t hch w c hc extra_count
      dst_local_len selfCoord peers b (exchangedBuffer P Q t c hct extra_count.val b)
      before hdstLoc hpeers hdstFit hsendFit hrecvFit
    refine ⟨hUnpack.1, fun srcBufs sendBufs recv_buf dstBuf hpacks hrLen hmpi h0 hbLen hsteps => ?_⟩
    have hbuf_row : ∀ p : Fin (P.parts t),
        let cp := Function.update c t p.val
        ∀ i < (P.layout cp).localLen * extra_count.val, bufFn srcBufs cp i = b cp i := by
      intro p cp i hi
      have h := (hpacks p).2.1 i hi
      dsimp only [cp] at h ⊢
      rw [bufFn, h]; rfl
    have hcSelf : Function.update c t (c t) = c := Function.update_eq_self t c
    have hpackSelf := hpacks ⟨c t, hct⟩
    simp only [hcSelf] at hpackSelf
    obtain ⟨hsLen, hsValAll⟩ := distPackExec_refines false extra_count.val P Q t w c instCopy
      extra_count srcBufs (sendBufs c) hpackSelf.1 hpackSelf.2.2
    have hsVal : ∀ i : Fin (sendLen P Q t c extra_count.val),
        (sendBufs c)[(wireSendEquiv P Q t w c extra_count.val i).val]? =
          some (sendBuffer P Q t c extra_count.val b i) := by
      intro i
      rw [hsValAll i (Or.inl rfl)]
      congr 1
      exact PencilSpec.Impl.Fft.FftRoute.Steps.sendBuffer_congr P Q t c extra_count.val
        (bufFn srcBufs) b (fun k hk => by
          have h := hbuf_row ⟨c t, hct⟩ k (by simpa [hcSelf] using hk)
          simpa [hcSelf] using h) i
    have hrVal : ∀ i : Fin (recvLen P Q t c extra_count.val),
        ((PeerSlot.peerEquiv (P.parts t) extra_count.val (recvSize P Q t c)).symm i).1.val ≠ c t →
        recv_buf[(wireRecvEquiv P Q t w c extra_count.val i).val]? =
          some (exchangedBuffer P Q t c hct extra_count.val b i) := by
      intro i hne_p
      set u := (PeerSlot.peerEquiv (P.parts t) extra_count.val (recvSize P Q t c)).symm i
      set cp := Function.update c t u.1.val
      obtain ⟨-, hcpSend⟩ := distPackExec_refines false extra_count.val P Q t w cp instCopy
        extra_count srcBufs (sendBufs cp) (hpacks u.1).1 (hpacks u.1).2.2
      rw [hmpi i hne_p, hcpSend (peerSendSlot P Q t c hct extra_count.val i) (Or.inl rfl)]
      congr 1
      rw [PencilSpec.Impl.Fft.FftRoute.Steps.sendBuffer_congr P Q t cp extra_count.val
        (bufFn srcBufs) b (hbuf_row u.1), sendBuffer_peerSendSlot_eq_exchangedBuffer]
    obtain ⟨hact, htail⟩ := hUnpack.2 (sendBufs c) recv_buf dstBuf hsLen hsVal hrLen hrVal h0 hbLen
      hsteps
    refine ⟨fun slot hlt => ?_, htail⟩
    have hle0 : (Q.layout c).localLen * extra_count.val ≤ (dstBuf 0).length :=
      hbLen ⟨0, P.parts_pos t⟩
    rw [hact slot (lt_of_lt_of_le hlt hle0),
      unpackFrom_selfPacked_exchanged_eq_distributedDstBuf P Q t hch extra_count.val b 0 before c
        hc slot hlt]
    congr 1
    unfold moveBuf
    have hexist : ∃ t', DecompChange P Q t' := ⟨t, hch⟩
    rw [ite_eq_right hne, dite_eq_right hnsame, dite_eq_left hexist]
    have ht_eq : hexist.choose = t := decompChange_unique_axis hexist.choose_spec hch
    subst ht_eq; rfl
  · intro hnm slot
    unfold moveBuf
    have h1 : P ≠ Q := fun h => hnm (.inl h)
    have h2 : ¬(P.globalShape = Q.globalShape ∧ P.parts = Q.parts ∧ P.dec = Q.dec) :=
      fun h => hnm (.inr (.inl h))
    have h3 : ¬∃ t, DecompChange P Q t := fun h => hnm (.inr (.inr h))
    rw [ite_eq_right h1, dite_eq_right h2, dite_eq_right h3]

/-! ## Route action decoding and staged execution traces -/

/-- Decodes one `FftRouteKernel.RunAction` in direction `d` against the route's `legs` into the
corresponding `StorageRun.RankOp` (or `none` if out of bounds). -/
noncomputable def decodeRankOp {N M : ℕ} (P : Pencil N M) (op : Fin N → ExecStage N)
    (legs : List (Leg N M)) (d : ApiDir) : RunAction → Option (RankOp N M)
  | .Move tr bwd =>
    match legs[tr.val]? with
    | none => none
    | some l => some (.move (onGrid P (if bwd then l.source else l.before)))
  | .Stage st =>
    match legs[st.val]? with
    | none => none
    | some l => some (.stage (onGrid P (match d with | .forward => l.after | .inverse => l.before))
        (op l.axis))

/-- The `List (RankOp N M)` for direction `d` over `legs`: `forwardActions` for `.forward`,
`inverseActions` for `.inverse`. -/
noncomputable def dirActions {N M : ℕ} (P : Pencil N M) (op : Fin N → ExecStage N)
    (legs : List (Leg N M)) (d : ApiDir) : List (RankOp N M) :=
  match d with
  | .forward => forwardActions P op legs
  | .inverse => inverseActions P op legs

lemma dirActions_length {N M : ℕ} (P : Pencil N M) (op : Fin N → ExecStage N)
    (legs : List (Leg N M)) (d : ApiDir) :
    (dirActions P op legs d).length = 2 * legs.length := by
  cases d with
  | forward =>
    unfold dirActions forwardActions
    induction legs with
    | nil => rfl
    | cons l rest ih => simp [List.flatMap_cons, ih]; omega
  | inverse =>
    unfold dirActions inverseActions
    have : ∀ ls : List (Leg N M),
        (ls.flatMap fun l => [RankOp.stage (onGrid P l.before) (op l.axis),
          RankOp.move (onGrid P l.source)]).length = 2 * ls.length := by
      intro ls
      induction ls with
      | nil => rfl
      | cons l rest ih => simp [List.flatMap_cons, ih]; omega
    rw [this, List.length_reverse]

private lemma flatMap_pair_getElem {α β : Type} (f g : α → β) (l : List α) (s : ℕ)
    (hs : s < 2 * l.length) :
    (l.flatMap fun x => [f x, g x])[s]'(by
      have hl : (l.flatMap fun x => [f x, g x]).length = 2 * l.length := by
        induction l with
        | nil => rfl
        | cons a t _ih => simp [List.flatMap_cons]; omega
      omega) =
      if s % 2 = 0 then f (l[s / 2]'(by omega)) else g (l[s / 2]'(by omega)) := by
  induction l generalizing s with
  | nil => simp at hs
  | cons a t ih =>
    rcases s with _ | _ | s'
    · simp [List.flatMap_cons]
    · simp [List.flatMap_cons]
    · have hs' : s' < 2 * t.length := by simp at hs; omega
      have hdiv : (s' + 2) / 2 = s' / 2 + 1 := by omega
      have hmod : (s' + 2) % 2 = s' % 2 := by omega
      simpa only [List.flatMap_cons, List.cons_append, List.nil_append, List.getElem_cons_succ,
        hdiv, hmod] using ih s' hs'

/-- Every valid step `step < 2 * legs.length` of `run_action` decodes to the exact `step`-th
`RankOp` in `dirActions`. -/
lemma run_action_step_matches_dirActions {N M : ℕ} (P : Pencil N M) (op : Fin N → ExecStage N)
    (legs : List (Leg N M)) (d : ApiDir) (stage_count : Std.Usize)
    (hlen : stage_count.val = legs.length) (step : Std.Usize) (hstep : step.val < 2 * legs.length) :
    ∃ act, run_action stage_count (decide (d = .inverse)) step = ok (.Ok act) ∧
      decodeRankOp P op legs d act =
        some ((dirActions P op legs d)[step.val]'(by rw [dirActions_length]; exact hstep)) := by
  have hpos : stage_count.val ≠ 0 := by omega
  have hlt : step.val / 2 < stage_count.val := by omega
  obtain ⟨r, hr, hspec⟩ := run_action_spec stage_count (decide (d = .inverse)) step
  rw [ite_eq_right hpos, ite_eq_right (Nat.not_le.mpr hlt)] at hspec
  cases d with
  | forward =>
    have hinv : (!decide (ApiDir.forward = ApiDir.inverse)) = true := rfl
    rw [ite_eq_left hinv] at hspec
    have hget := flatMap_pair_getElem
      (fun l : Leg N M => RankOp.move (onGrid P l.before))
      (fun l : Leg N M => RankOp.stage (onGrid P l.after) (op l.axis)) legs step.val hstep
    by_cases heven : step.val % 2 = 0
    · rw [ite_eq_left heven] at hspec hget
      obtain ⟨tr, rfl, htr⟩ := hspec
      refine ⟨.Move tr false, hr, ?_⟩
      simp only [decodeRankOp, htr, List.getElem?_eq_getElem (show step.val / 2 < legs.length by omega),
        Bool.false_eq_true, ↓reduceIte]
      exact congrArg some hget.symm
    · rw [ite_eq_right heven] at hspec hget
      obtain ⟨st, rfl, hst⟩ := hspec
      refine ⟨.Stage st, hr, ?_⟩
      simp only [decodeRankOp, hst, List.getElem?_eq_getElem (show step.val / 2 < legs.length by omega)]
      exact congrArg some hget.symm
  | inverse =>
    rw [ite_eq_right (by simp)] at hspec
    have hlen_rev : legs.reverse.length = legs.length := List.length_reverse
    have hget := flatMap_pair_getElem
      (fun l : Leg N M => RankOp.stage (onGrid P l.before) (op l.axis))
      (fun l : Leg N M => RankOp.move (onGrid P l.source)) legs.reverse step.val
      (by rw [hlen_rev]; exact hstep)
    have hidx : legs.length - 1 - step.val / 2 < legs.length := by omega
    have hrev : legs.reverse[step.val / 2]'(by rw [hlen_rev]; omega) =
        legs[legs.length - 1 - step.val / 2]'hidx := by
      rw [List.getElem_reverse]
    by_cases heven : step.val % 2 = 0
    · rw [ite_eq_left heven] at hspec hget
      obtain ⟨st, rfl, hst⟩ := hspec
      refine ⟨.Stage st, hr, ?_⟩
      simp only [decodeRankOp, hst, hlen, List.getElem?_eq_getElem hidx, ← hrev]
      exact congrArg some hget.symm
    · rw [ite_eq_right heven] at hspec hget
      obtain ⟨tr, rfl, htr⟩ := hspec
      refine ⟨.Move tr true, hr, ?_⟩
      simp only [decodeRankOp, htr, hlen, List.getElem?_eq_getElem hidx, ← hrev, ↓reduceIte]
      exact congrArg some hget.symm

/-- One executed in-place kernel action (`run_in_place`): uses `MoveStepInPlace` and
`StageStepSameType`. -/
noncomputable def ActionExecInPlace (mk : MoveInPlaceKernels) (sk : StageSameTypeKernels)
    {N M : ℕ} (p : Plan N) (bound : Fin N → Option R2rKind) (P : Pencil N M)
    (legs : List (Leg N M)) (d : ApiDir) (act : RunAction)
    (beforeBufs afterBufs : (Fin M → ℕ) → List ℂ) : Prop :=
  match act with
  | .Move tr bwd =>
    ∃ (l : Leg N M),
      legs[tr.val]? = some l ∧
      MoveStepInPlace mk p.extra.prod
        (onGrid P (if bwd then l.before else l.source))
        (onGrid P (if bwd then l.source else l.before))
        beforeBufs afterBufs
  | .Stage st =>
    ∃ (l : Leg N M),
      legs[st.val]? = some l ∧
      StageStepSameType sk p bound d l.axis p.extra.prod
        (onGrid P (match d with | .forward => l.before | .inverse => l.after))
        (onGrid P (match d with | .forward => l.after | .inverse => l.before))
        beforeBufs beforeBufs afterBufs

/-- One executed out-of-place same-type kernel action (`execute_into` / `forward_into` /
`inverse_into`). -/
noncomputable def ActionExecSameType (mk : MoveOutOfPlaceKernels) (sk : StageSameTypeKernels)
    {N M : ℕ} (p : Plan N) (bound : Fin N → Option R2rKind) (P : Pencil N M)
    (legs : List (Leg N M)) (d : ApiDir) (act : RunAction)
    (beforeBufs afterBufs : (Fin M → ℕ) → List ℂ) : Prop :=
  match act with
  | .Move tr bwd =>
    ∃ (l : Leg N M) (target : MoveTarget),
      legs[tr.val]? = some l ∧
      MoveStep mk target p.extra.prod
        (onGrid P (if bwd then l.before else l.source))
        (onGrid P (if bwd then l.source else l.before))
        beforeBufs afterBufs
  | .Stage st =>
    ∃ (l : Leg N M) (dstBefore : (Fin M → ℕ) → List ℂ),
      legs[st.val]? = some l ∧
      StageStepSameType sk p bound d l.axis p.extra.prod
        (onGrid P (match d with | .forward => l.before | .inverse => l.after))
        (onGrid P (match d with | .forward => l.after | .inverse => l.before))
        beforeBufs dstBefore afterBufs

/-- One executed real-plan kernel action (`execute_real` / `real::{forward,inverse}_into`),
using `StageStepReal` (no `effective_kind`). -/
noncomputable def ActionExecReal (mk : MoveOutOfPlaceKernels) (sk : StageRealKernels)
    {N M : ℕ} (p : Plan N) (P : Pencil N M) (legs : List (Leg N M)) (d : ApiDir)
    (act : RunAction) (beforeBufs afterBufs : (Fin M → ℕ) → List ℂ) : Prop :=
  match act with
  | .Move tr bwd =>
    ∃ (l : Leg N M) (target : MoveTarget),
      legs[tr.val]? = some l ∧
      MoveStep mk target p.extra.prod
        (onGrid P (if bwd then l.before else l.source))
        (onGrid P (if bwd then l.source else l.before))
        beforeBufs afterBufs
  | .Stage st =>
    ∃ (l : Leg N M) (dstBefore : (Fin M → ℕ) → List ℂ),
      legs[st.val]? = some l ∧
      StageStepReal sk p d l.axis p.extra.prod
        (onGrid P (match d with | .forward => l.before | .inverse => l.after))
        (onGrid P (match d with | .forward => l.after | .inverse => l.before))
        beforeBufs dstBefore afterBufs

/-- Generic `m`-step prefix driven by `FftRouteKernel.run_action` with step predicate `stepPred`. -/
noncomputable def StepPrefixExec {M : ℕ}
    (stepPred : RunAction → ((Fin M → ℕ) → List ℂ) → ((Fin M → ℕ) → List ℂ) → Prop)
    (d : ApiDir) (stage_count : Std.Usize) (m : ℕ)
    (srcBufs dstBufs : (Fin M → ℕ) → List ℂ) : Prop :=
  ∃ (bufs : Fin (m + 1) → (Fin M → ℕ) → List ℂ),
    bufs 0 = srcBufs ∧ bufs (Fin.last m) = dstBufs ∧
    ∀ (k : Fin m) (step : Std.Usize), step.val = k.val →
      ∃ act, run_action stage_count (decide (d = .inverse)) step = ok (.Ok act) ∧
        stepPred act (bufs k.castSucc) (bufs k.succ)

/-- **In-place same-type route execution** (`MpiFftPlan::run_in_place`, `same_type.rs:593-647`):
steps `run_action` across `0 .. 2 * legs.length`, executing every move in-place
(`MoveStepInPlace`) and every stage via `StageStepSameType`. -/
noncomputable def InPlaceRouteExec (mk : MoveInPlaceKernels) (sk : StageSameTypeKernels)
    {N M : ℕ} (p : Plan N) (bound : Fin N → Option R2rKind) (P : Pencil N M)
    (legs : List (Leg N M)) (d : ApiDir) (stage_count : Std.Usize)
    (srcBufs dstBufs : (Fin M → ℕ) → List ℂ) : Prop :=
  StepPrefixExec (ActionExecInPlace mk sk p bound P legs d) d stage_count (2 * legs.length)
    srcBufs dstBufs

/-- **Out-of-place same-type route execution** (`MpiFftPlan::execute_into`, `run_forward_tail`,
`run_reverse_out_of_place`, `run_transition_into`, `run_transition_and_stage`):
1. Direct one-stage return (`same_type.rs:478-488`, `unified.rs:1017-1020`): when `legs = [l]` and
   `onGrid P l.source = onGrid P l.before` (identity initial transition), runs `run_action` and
   executes `StageStepSameType` directly from `srcBufs` into `dstBufs` (starting from `dstBefore`,
   supporting the empty-fold no-write branch).
2. Multi-step / non-identity pipeline: `StepPrefixExec` over `ActionExecSameType`. -/
noncomputable def OutOfPlaceRouteExec (mk : MoveOutOfPlaceKernels) (sk : StageSameTypeKernels)
    {N M : ℕ} (p : Plan N) (bound : Fin N → Option R2rKind) (P : Pencil N M)
    (legs : List (Leg N M)) (d : ApiDir) (stage_count : Std.Usize)
    (dstBefore srcBufs dstBufs : (Fin M → ℕ) → List ℂ) : Prop :=
  (∃ l : Leg N M, legs = [l] ∧ onGrid P l.source = onGrid P l.before ∧
    (match d with
     | .forward =>
       run_action stage_count false 0#usize = ok (.Ok (.Move 0#usize false)) ∧
       ∃ st, run_action stage_count false 1#usize = ok (.Ok (.Stage st)) ∧ st.val = 0 ∧
         StageStepSameType sk p bound .forward l.axis p.extra.prod
           (onGrid P l.before) (onGrid P l.after) srcBufs dstBefore dstBufs
     | .inverse =>
       ∃ st, run_action stage_count true 0#usize = ok (.Ok (.Stage st)) ∧ st.val = 0 ∧
         StageStepSameType sk p bound .inverse l.axis p.extra.prod
           (onGrid P l.after) (onGrid P l.before) srcBufs dstBefore dstBufs))
  ∨
  StepPrefixExec (ActionExecSameType mk sk p bound P legs d) d stage_count (2 * legs.length)
    srcBufs dstBufs

/-- Out-of-place R2C-direction execution (`real.rs::UnifiedCore::run_r2c`), using `StageStepReal`. -/
noncomputable def OutOfPlaceRouteExecReal (mk : MoveOutOfPlaceKernels) (sk : StageRealKernels)
    {N M : ℕ} (p : Plan N) (P : Pencil N M) (legs : List (Leg N M)) (d : ApiDir)
    (stage_count : Std.Usize) (dstBefore srcBufs dstBufs : (Fin M → ℕ) → List ℂ) : Prop :=
  (∃ l : Leg N M, legs = [l] ∧ onGrid P l.source = onGrid P l.before ∧
    (match d with
     | .forward =>
       run_action stage_count false 0#usize = ok (.Ok (.Move 0#usize false)) ∧
       ∃ st, run_action stage_count false 1#usize = ok (.Ok (.Stage st)) ∧ st.val = 0 ∧
         StageStepReal sk p .forward l.axis p.extra.prod
           (onGrid P l.before) (onGrid P l.after) srcBufs dstBefore dstBufs
     | .inverse =>
       ∃ st, run_action stage_count true 0#usize = ok (.Ok (.Stage st)) ∧ st.val = 0 ∧
         StageStepReal sk p .inverse l.axis p.extra.prod
           (onGrid P l.after) (onGrid P l.before) srcBufs dstBefore dstBufs))
  ∨
  StepPrefixExec (ActionExecReal mk sk p P legs d) d stage_count (2 * legs.length) srcBufs dstBufs

/-- Whether `(orientation, direction)` executes the complex-to-real (`run_c2r`) path. -/
def isC2rDir : UnifiedBuildRoute.Orientation → ApiDir → Bool
  | .r2c, .inverse | .c2r, .forward => true
  | _, _ => false

/-- Runtime state `(mid, dst, localOk)` during a C2R route (`real.rs::UnifiedCore::run_c2r`):
pre-boundary transverse steps update `mid` (`ws.intermediate`) and record per-rank local stage
status in `localOk` (`outcome.first_error.is_none()`), never touching `dst`. -/
structure C2rBufState (M : ℕ) where
  mid : (Fin M → ℕ) → List ℂ
  dst : (Fin M → ℕ) → List ℂ
  localOk : (Fin M → ℕ) → Bool

/-- One executed pre-boundary C2R action (`unified.rs:1597-1616,1684-1741`; `real.rs:389-494`):
- Collective `.Move`: executes `MoveStep` on `mid` across all ranks, preserving `localOk`.
- Local `.Stage`: on every valid rank `c`:
  1. if `okBefore c = false`, `outcome.stage` skips the local stage (`okAfter c = false`,
     `midAfter c = midBefore c`);
  2. if `okBefore c = true` and the stage fails locally, `outcome.stage` records the first error
     (`okAfter c = false`) while committing the output layout so later transitions still run;
  3. if `okBefore c = true` and the stage succeeds, `okAfter c = true` and `StageStepRealRank`
     writes rank `c`'s transformed lines into `midAfter c`. -/
noncomputable def ActionExecRealC2r (mk : MoveOutOfPlaceKernels) (sk : StageRealKernels)
    {N M : ℕ} (p : Plan N) (P : Pencil N M) (legs : List (Leg N M)) (d : ApiDir)
    (act : RunAction) (midBefore : (Fin M → ℕ) → List ℂ) (okBefore : (Fin M → ℕ) → Bool)
    (midAfter : (Fin M → ℕ) → List ℂ) (okAfter : (Fin M → ℕ) → Bool) : Prop :=
  match act with
  | .Move tr bwd =>
    ∃ (l : Leg N M) (target : MoveTarget),
      legs[tr.val]? = some l ∧
      okAfter = okBefore ∧
      MoveStep mk target p.extra.prod
        (onGrid P (if bwd then l.before else l.source))
        (onGrid P (if bwd then l.source else l.before))
        midBefore midAfter
  | .Stage st =>
    ∃ (l : Leg N M) (dstBefore : (Fin M → ℕ) → List ℂ),
      legs[st.val]? = some l ∧
      let P_in_s := onGrid P (match d with | .forward => l.before | .inverse => l.after)
      let P_out_s := onGrid P (match d with | .forward => l.after | .inverse => l.before)
      ∀ c, P_out_s.Valid c →
        (okBefore c = false ∧ okAfter c = false ∧ midAfter c = midBefore c) ∨
        (okBefore c = true ∧ okAfter c = false) ∨
        (okBefore c = true ∧ okAfter c = true ∧
          StageStepRealRank sk p d l.axis p.extra.prod P_in_s P_out_s midBefore dstBefore midAfter c)

/-- Pre-boundary transverse execution (`real.rs:384-494`) of `m` actions driven by `run_action`:
every step updates `(st.mid, st.localOk)` via `ActionExecRealC2r` and never touches `st.dst`. -/
inductive C2rPreSteps (mk : MoveOutOfPlaceKernels) (sk : StageRealKernels) {N M : ℕ}
    (p : Plan N) (P : Pencil N M) (legs : List (Leg N M)) (d : ApiDir)
    (stage_count : Std.Usize) : ℕ → C2rBufState M → C2rBufState M → Prop where
  | zero (st : C2rBufState M) : C2rPreSteps mk sk p P legs d stage_count 0 st st
  | step {k : ℕ} {st₀ : C2rBufState M} {mid₁ mid₂ dst₁ : (Fin M → ℕ) → List ℂ}
      {ok₁ ok₂ : (Fin M → ℕ) → Bool}
      (hprev : C2rPreSteps mk sk p P legs d stage_count k st₀ ⟨mid₁, dst₁, ok₁⟩)
      (hact : ∀ step : Std.Usize, step.val = k →
        ∃ act, run_action stage_count (decide (d = .inverse)) step = ok (.Ok act) ∧
          ActionExecRealC2r mk sk p P legs d act mid₁ ok₁ mid₂ ok₂) :
      C2rPreSteps mk sk p P legs d stage_count (k + 1) st₀ ⟨mid₂, dst₁, ok₂⟩

/-- Structural preservation: no pre-boundary transverse step writes `dst`. -/
lemma c2rPreSteps_dst {mk sk N M} {p : Plan N} {P : Pencil N M} {legs : List (Leg N M)}
    {d : ApiDir} {stage_count : Std.Usize} {m : ℕ} {st₀ st₁ : C2rBufState M}
    (h : C2rPreSteps mk sk p P legs d stage_count m st₀ st₁) : st₁.dst = st₀.dst := by
  induction h with
  | zero _ => rfl
  | step _ _ ih => exact ih

/-- Initial pre-boundary state before `C2rPreSteps` (`real.rs:384-456`):
- `o = .r2c`: starts directly with `⟨srcBufs, dstBefore, fun _ => true⟩` (`outcome.first_error = None`).
- `o = .c2r`: runs `outcome.local(|| copy_into(intermediate, ..., src))`, which on each valid rank
  either succeeds (`localOk c = true ∧ mid c = srcBufs c`) or records a local failure
  (`localOk c = false`), leaving `dst = dstBefore` untouched. -/
def C2rInitState {N M : ℕ} (P_in : Pencil N M) (o : UnifiedBuildRoute.Orientation)
    (srcBufs dstBefore : (Fin M → ℕ) → List ℂ) (st₀ : C2rBufState M) : Prop :=
  match o with
  | .r2c => st₀ = ⟨srcBufs, dstBefore, fun _ => true⟩
  | .c2r => st₀.dst = dstBefore ∧
      ∀ c, P_in.Valid c →
        (st₀.localOk c = true ∧ st₀.mid c = srcBufs c) ∨ st₀.localOk c = false

/-- Post-loop intermediate view check before `outcome.agree` (`real.rs:495-512`):
when `o = .r2c ∧ stageLen = 1` (`direct_src = true`), `real.rs` skips `intermediate.active_view()`
so `okGate = okBefore`; otherwise `intermediate.active_view()` can only record a new local failure
on a previously ok rank (`okGate c = true → okBefore c = true`). -/
def C2rViewCheck {N M : ℕ} (P_in : Pencil N M) (o : UnifiedBuildRoute.Orientation)
    (stageLen : ℕ) (okBefore okGate : (Fin M → ℕ) → Bool) : Prop :=
  match o, stageLen with
  | .r2c, 1 => okGate = okBefore
  | _, _ => ∀ c, P_in.Valid c → okGate c = true → okBefore c = true

/-- Outcome of a real route execution (`execute_real` -> `run_r2c` / `run_c2r`): either C2R
pre-boundary collective agreement exited before any destination write (`.rejected okGate dst`,
carrying the per-rank gate status derived from `C2rPreSteps` + `C2rViewCheck`), or the route
completed (`.completed dst`). -/
inductive RealExecOutcome (M : ℕ) where
  | rejected (localOk : (Fin M → ℕ) → Bool) (dst : (Fin M → ℕ) → List ℂ)
  | completed (dst : (Fin M → ℕ) → List ℂ)

/-- Post-agreement C2R boundary write (`real.rs:515-555`):
- `o = .r2c`, direct (`staging = None`, `onGrid P l.before = onGrid P l.source`): `irfft_folded`
  (`StageStepReal`) writes directly into caller `dst` (`dstBefore -> dstAfter`).
- `o = .r2c`, staged (`staging = Some staging`, `onGrid P l.before ≠ onGrid P l.source`):
  `irfft_folded` (`StageStepReal`) writes into `staging.intermediate` with its own scratch pre-state
  `scratchBefore -> postBoundary`, and then `run_transition_into` (`MoveStep .views`) moves
  `postBoundary` into caller `dstAfter`.
- `o = .c2r` (`staging = None`): `irfft_folded` (`StageStepReal`) writes directly into caller `dst`
  (`dstBefore -> dstAfter`). -/
noncomputable def C2rBoundaryWrite (mk : MoveOutOfPlaceKernels) (sk : StageRealKernels)
    {N M : ℕ} (p : Plan N) (P : Pencil N M) (legs : List (Leg N M))
    (o : UnifiedBuildRoute.Orientation) (stage_count bidx : Std.Usize)
    (midBufs dstBefore dstAfter : (Fin M → ℕ) → List ℂ) : Prop :=
  match o with
  | .r2c =>
    ∃ (l : Leg N M),
      legs[bidx.val]? = some l ∧
      (∀ step : Std.Usize, step.val = 2 * legs.length - 2 →
        run_action stage_count true step = ok (.Ok (.Stage bidx))) ∧
      ((onGrid P l.before = onGrid P l.source ∧
          StageStepReal sk p .inverse l.axis p.extra.prod
            (onGrid P l.after) (onGrid P l.before) midBufs dstBefore dstAfter) ∨
       (onGrid P l.before ≠ onGrid P l.source ∧
        ∃ (scratchBefore postBoundary : (Fin M → ℕ) → List ℂ),
          StageStepReal sk p .inverse l.axis p.extra.prod
            (onGrid P l.after) (onGrid P l.before) midBufs scratchBefore postBoundary ∧
          (∀ step : Std.Usize, step.val = 2 * legs.length - 1 →
            run_action stage_count true step = ok (.Ok (.Move 0#usize true))) ∧
          MoveStep mk .views p.extra.prod
            (onGrid P l.before) (onGrid P l.source) postBoundary dstAfter))
  | .c2r =>
    ∃ (l : Leg N M),
      legs[bidx.val]? = some l ∧
      (∀ step : Std.Usize, step.val = 2 * legs.length - 1 →
        run_action stage_count false step = ok (.Ok (.Stage bidx))) ∧
      StageStepReal sk p .forward l.axis p.extra.prod
        (onGrid P l.before) (onGrid P l.after) midBufs dstBefore dstAfter

/-- Two-phase C2R execution (`real.rs::UnifiedCore::run_c2r`):
1. Initializes `st₀` via `C2rInitState` (`dst = dstBefore`), runs `C2rPreSteps` (carrying per-rank
   `localOk` across failed/skipped local stages and collective transitions while never writing
   `dst`) to `st₁`, and runs `C2rViewCheck` to derive the agreement gate input `okGate`.
2. Evaluates pre-boundary collective agreement (`outcome.agree(communicator)?` over `okGate`):
   - `preAgreeReject`: some valid rank failed (`∃ c, P_in.Valid c ∧ okGate c = false`), so the gate
     exits immediately as `.rejected okGate st₁.dst` without entering `C2rBoundaryWrite`;
   - `boundaryComplete`: all valid ranks succeeded (`∀ c, P_in.Valid c → okGate c = true`), so every
     pre-boundary stage succeeded on every valid rank, the route runs `C2rBoundaryWrite`, and it
     returns `.completed dstAfter`. -/
inductive C2rRun (mk : MoveOutOfPlaceKernels) (sk : StageRealKernels) {N M : ℕ}
    (p : Plan N) (P P_in : Pencil N M) (legs : List (Leg N M))
    (o : UnifiedBuildRoute.Orientation) (stage_count bidx : Std.Usize)
    (srcBufs dstBefore : (Fin M → ℕ) → List ℂ) :
    RealExecOutcome M → Prop where
  | preAgreeReject {st₀ st₁ : C2rBufState M} {okGate : (Fin M → ℕ) → Bool}
      (hinit : C2rInitState P_in o srcBufs dstBefore st₀)
      (hpre : match o with
        | .r2c => C2rPreSteps mk sk p P legs .inverse stage_count (2 * legs.length - 2) st₀ st₁
        | .c2r => C2rPreSteps mk sk p P legs .forward stage_count (2 * legs.length - 1) st₀ st₁)
      (hview : C2rViewCheck P_in o legs.length st₁.localOk okGate)
      (hfail : ∃ c, P_in.Valid c ∧ okGate c = false) :
      C2rRun mk sk p P P_in legs o stage_count bidx srcBufs dstBefore (.rejected okGate st₁.dst)
  | boundaryComplete {st₀ st₁ : C2rBufState M} {okGate : (Fin M → ℕ) → Bool}
      {dstAfter : (Fin M → ℕ) → List ℂ}
      (hinit : C2rInitState P_in o srcBufs dstBefore st₀)
      (hpre : match o with
        | .r2c => C2rPreSteps mk sk p P legs .inverse stage_count (2 * legs.length - 2) st₀ st₁
        | .c2r => C2rPreSteps mk sk p P legs .forward stage_count (2 * legs.length - 1) st₀ st₁)
      (hview : C2rViewCheck P_in o legs.length st₁.localOk okGate)
      (hok : ∀ c, P_in.Valid c → okGate c = true)
      (hbnd : C2rBoundaryWrite mk sk p P legs o stage_count bidx st₁.mid st₁.dst dstAfter) :
      C2rRun mk sk p P P_in legs o stage_count bidx srcBufs dstBefore (.completed dstAfter)

/-- **Real route execution** (`real::execute_real` -> `run_r2c` / `run_c2r`, `real.rs:195-645`):
selects the boundary stage via `boundary_stage` and boundary operation via `sk.fftStageOp`:
- C2R direction (`isC2rDir o d = true`): runs two-phase `C2rRun` (`C2rInitState` -> `C2rPreSteps` ->
  `C2rViewCheck` -> `outcome.agree` gate -> either `.rejected okGate st₁.dst` before any write or
  `.completed dstAfter`).
- R2C direction (`isC2rDir o d = false`): runs `OutOfPlaceRouteExecReal` returning `.completed dst`. -/
noncomputable def RealRouteExec (mk : MoveOutOfPlaceKernels) (sk : StageRealKernels)
    {N M : ℕ} (p : Plan N) (P P_in : Pencil N M) (legs : List (Leg N M)) (d : ApiDir)
    (o : UnifiedBuildRoute.Orientation) (stage_count : Std.Usize)
    (dstBefore srcBufs : (Fin M → ℕ) → List ℂ) (out : RealExecOutcome M) : Prop :=
  ∃ bidx, boundary_stage (realOrientation o) stage_count = ok (.Ok bidx) ∧
    sk.fftStageOp (some (realOrientation o)) (decide (d = .inverse)) true =
      ok (if isC2rDir o d then .ComplexToReal else .RealToComplex) ∧
    if isC2rDir o d then
      C2rRun mk sk p P P_in legs o stage_count bidx srcBufs dstBefore out
    else
      ∃ dstBufs, out = .completed dstBufs ∧
        OutOfPlaceRouteExecReal mk sk p P legs d stage_count dstBefore srcBufs dstBufs

/-- Non-dependent starting layout selector for direction `d`. -/
def startLayout {N M : ℕ} (cur last : StageLayout N M) : ApiDir → StageLayout N M
  | .forward => cur
  | .inverse => last

@[simp] lemma startLayout_forward {N M : ℕ} (cur last : StageLayout N M) :
    startLayout cur last .forward = cur := rfl

@[simp] lemma startLayout_inverse {N M : ℕ} (cur last : StageLayout N M) :
    startLayout cur last .inverse = last := rfl

/-- Non-dependent boundary stage index for real orientation `o`. -/
def boundaryIdx : UnifiedBuildRoute.Orientation → ℕ → ℕ
  | .r2c, _ => 0
  | .c2r, n => n - 1

@[simp] lemma boundaryIdx_r2c (n : ℕ) : boundaryIdx .r2c n = 0 := rfl
@[simp] lemma boundaryIdx_c2r (n : ℕ) : boundaryIdx .c2r n = n - 1 := rfl

/-! ## Inductive derivation of `runActions` from staged kernel execution -/

private lemma legChain_getElem {N M : ℕ} (cur last : StageLayout N M) (legs : List (Leg N M))
    (hch : LegChain cur legs last) :
    (legs = [] → cur = last) ∧
    (∀ hne : 0 < legs.length, (legs[0]'hne).source = cur) ∧
    (∀ i (hi : i + 1 < legs.length), (legs[i + 1]'hi).source = (legs[i]'(by omega)).after) ∧
    (∀ hne : 0 < legs.length, (legs[legs.length - 1]'(by omega)).after = last) := by
  induction legs generalizing cur with
  | nil => exact ⟨fun _ => hch, fun h => absurd h (by simp), fun _ h => absurd h (by simp),
      fun h => absurd h (by simp)⟩
  | cons l rest ih =>
    obtain ⟨rfl, hrest⟩ := hch
    obtain ⟨hnil, h0, hstep, hlast⟩ := ih l.after hrest
    refine ⟨fun h => absurd h (List.cons_ne_nil _ _), fun _ => rfl, fun i hi => ?_, fun _ => ?_⟩
    · cases i with
      | zero =>
        have hpos : 0 < rest.length := by simp at hi; omega
        simpa using h0 hpos
      | succ i' =>
        have hi' : i' + 1 < rest.length := by simp at hi; omega
        simpa using hstep i' hi'
    · cases rest with
      | nil => simpa using hnil rfl
      | cons r' rs =>
        have hpos : 0 < (r' :: rs).length := by simp
        simpa using hlast hpos

private lemma finalPencil_append {N M : ℕ} (P : Pencil N M) (xs ys : List (RankOp N M)) :
    finalPencil P (xs ++ ys) = finalPencil (finalPencil P xs) ys := by
  induction xs generalizing P with
  | nil => rfl
  | cons x xs ih => cases x <;> simpa [finalPencil] using ih _

private lemma runActions_append {N M : ℕ} (full : Coord N) (E : ℕ) (P : Pencil N M)
    (xs ys : List (RankOp N M)) (b : (Fin M → ℕ) → ℕ → ℂ) :
    runActions full E P (xs ++ ys) b =
      runActions full E (finalPencil P xs) ys (runActions full E P xs b) := by
  induction xs generalizing P b with
  | nil => rfl
  | cons x xs ih => cases x <;> simpa [runActions, finalPencil] using ih _ _

private lemma finalPencil_take_dirActions {N M : ℕ} (P : Pencil N M) (op : Fin N → ExecStage N)
    (cur last : StageLayout N M) (legs : List (Leg N M)) (hch : LegChain cur legs last)
    (d : ApiDir) (k : ℕ) (hk : k < 2 * legs.length) :
    let P0 := onGrid P (startLayout cur last d)
    let acts := dirActions P op legs d
    match d with
    | .forward =>
      if k % 2 = 0 then
        finalPencil P0 (acts.take k) = onGrid P (legs[k / 2]'(by omega)).source ∧
        acts[k]'(by rw [dirActions_length]; exact hk) = .move (onGrid P (legs[k / 2]'(by omega)).before)
      else
        finalPencil P0 (acts.take k) = onGrid P (legs[k / 2]'(by omega)).before ∧
        acts[k]'(by rw [dirActions_length]; exact hk) =
          .stage (onGrid P (legs[k / 2]'(by omega)).after) (op (legs[k / 2]'(by omega)).axis)
    | .inverse =>
      if k % 2 = 0 then
        finalPencil P0 (acts.take k) = onGrid P (legs[legs.length - 1 - k / 2]'(by omega)).after ∧
        acts[k]'(by rw [dirActions_length]; exact hk) =
          .stage (onGrid P (legs[legs.length - 1 - k / 2]'(by omega)).before)
            (op (legs[legs.length - 1 - k / 2]'(by omega)).axis)
      else
        finalPencil P0 (acts.take k) = onGrid P (legs[legs.length - 1 - k / 2]'(by omega)).before ∧
        acts[k]'(by rw [dirActions_length]; exact hk) =
          .move (onGrid P (legs[legs.length - 1 - k / 2]'(by omega)).source) := by
  obtain ⟨-, h0, hstep, hlast⟩ := legChain_getElem cur last legs hch
  have hget_fwd : ∀ s (hs : s < 2 * legs.length),
      (dirActions P op legs .forward)[s]'(by rw [dirActions_length]; exact hs) =
        if s % 2 = 0 then .move (onGrid P (legs[s / 2]'(by omega)).before)
        else .stage (onGrid P (legs[s / 2]'(by omega)).after) (op (legs[s / 2]'(by omega)).axis) :=
    fun s hs => flatMap_pair_getElem _ _ legs s hs
  have hget_inv : ∀ s (hs : s < 2 * legs.length),
      (dirActions P op legs .inverse)[s]'(by rw [dirActions_length]; exact hs) =
        if s % 2 = 0 then
          .stage (onGrid P (legs[legs.length - 1 - s / 2]'(by omega)).before)
            (op (legs[legs.length - 1 - s / 2]'(by omega)).axis)
        else .move (onGrid P (legs[legs.length - 1 - s / 2]'(by omega)).source) := fun s hs => by
    have hlen_rev : legs.reverse.length = legs.length := List.length_reverse
    have hg := flatMap_pair_getElem
      (fun l : Leg N M => RankOp.stage (onGrid P l.before) (op l.axis))
      (fun l : Leg N M => RankOp.move (onGrid P l.source)) legs.reverse s (by rw [hlen_rev]; exact hs)
    have hrev : legs.reverse[s / 2]'(by rw [hlen_rev]; omega) =
        legs[legs.length - 1 - s / 2]'(by omega) := by simp [List.getElem_reverse]
    simpa only [dirActions, inverseActions, hrev] using hg
  have hfinal_take : ∀ (actions : List (RankOp N M)) (P0 : Pencil N M) (s : ℕ) (hs : s < actions.length),
      finalPencil P0 (actions.take (s + 1)) =
        match actions[s]'hs with | .move Q => Q | .stage Q _ => Q := by
    intro actions P0 s hs
    rw [List.take_add_one, List.getElem?_eq_getElem hs, Option.toList_some, finalPencil_append]
    cases actions[s]'hs <;> rfl
  cases d with
  | forward =>
    dsimp only
    rw [hget_fwd k hk]
    by_cases heven : k % 2 = 0
    · rw [ite_eq_left heven, ite_eq_left heven]
      refine ⟨?_, rfl⟩
      cases k with
      | zero => simp [finalPencil, h0 (show 0 < legs.length by omega)]
      | succ k' =>
        have hk' : k' < (dirActions P op legs .forward).length := by rw [dirActions_length]; omega
        rw [hfinal_take _ _ k' hk', hget_fwd k' (by omega), ite_eq_right (by omega)]
        have hidx : k' / 2 + 1 = (k' + 1) / 2 := by omega
        have hlink := hstep (k' / 2) (by omega)
        simp only [hidx] at hlink
        rw [hlink]
    · rw [ite_eq_right heven, ite_eq_right heven]
      refine ⟨?_, rfl⟩
      cases k with
      | zero => omega
      | succ k' =>
        have hk' : k' < (dirActions P op legs .forward).length := by rw [dirActions_length]; omega
        rw [hfinal_take _ _ k' hk', hget_fwd k' (by omega), ite_eq_left (by omega)]
        have hdiv : k' / 2 = (k' + 1) / 2 := by omega
        simp only [hdiv]
  | inverse =>
    dsimp only
    rw [hget_inv k hk]
    by_cases heven : k % 2 = 0
    · rw [ite_eq_left heven, ite_eq_left heven]
      refine ⟨?_, rfl⟩
      cases k with
      | zero => simp [finalPencil, hlast (show 0 < legs.length by omega)]
      | succ k' =>
        have hk' : k' < (dirActions P op legs .inverse).length := by rw [dirActions_length]; omega
        rw [hfinal_take _ _ k' hk', hget_inv k' (by omega), ite_eq_right (by omega)]
        have hidx : legs.length - 1 - (k' + 1) / 2 + 1 = legs.length - 1 - k' / 2 := by omega
        have hlink := hstep (legs.length - 1 - (k' + 1) / 2) (by omega)
        simp only [hidx] at hlink
        rw [hlink]
    · rw [ite_eq_right heven, ite_eq_right heven]
      refine ⟨?_, rfl⟩
      cases k with
      | zero => omega
      | succ k' =>
        have hk' : k' < (dirActions P op legs .inverse).length := by rw [dirActions_length]; omega
        rw [hfinal_take _ _ k' hk', hget_inv k' (by omega), ite_eq_left (by omega)]
        have hdiv : k' / 2 = (k' + 1) / 2 := by omega
        simp only [hdiv]

private lemma finalPencil_dirActions {N M : ℕ} (P : Pencil N M) (op : Fin N → ExecStage N)
    (cur last : StageLayout N M) (legs : List (Leg N M)) (hch : LegChain cur legs last)
    (d : ApiDir) :
    finalPencil (onGrid P (startLayout cur last d))
      (dirActions P op legs d) =
      onGrid P (startLayout last cur d) := by
  cases d with
  | forward =>
    induction legs generalizing cur with
    | nil => cases hch; rfl
    | cons l rest ih =>
      obtain ⟨rfl, hrest⟩ := hch
      simpa [dirActions, forwardActions, finalPencil, List.flatMap_cons] using ih l.after hrest
  | inverse =>
    induction legs generalizing cur with
    | nil => cases hch; rfl
    | cons l rest ih =>
      obtain ⟨rfl, hrest⟩ := hch
      have hsplit : dirActions P op (l :: rest) .inverse =
          dirActions P op rest .inverse ++
            [.stage (onGrid P l.before) (op l.axis), .move (onGrid P l.source)] := by
        simp [dirActions, inverseActions]
      rw [hsplit, finalPencil_append]
      simp only [startLayout_inverse, finalPencil]

private lemma dirActions_ok {N M : ℕ} (P : Pencil N M) (full : Coord N)
    (fwdOp invOp : Fin N → ExecStage N) (cur last : StageLayout N M) (legs : List (Leg N M))
    (hch : LegChain cur legs last) (hok : ∀ l ∈ legs, LegOk P full fwdOp invOp l) (d : ApiDir) :
    ActionsOk full (onGrid P (startLayout cur last d))
      (dirActions P (match d with | .forward => fwdOp | .inverse => invOp) legs d) := by
  cases d with
  | forward =>
    induction legs generalizing cur with
    | nil => cases hch; trivial
    | cons l rest ih =>
      obtain ⟨rfl, hrest⟩ := hch
      have hl := hok l (by simp)
      refine ⟨hl.move, ?_, ?_, ih l.after hrest (fun l' hl' => hok l' (by simp [hl']))⟩
      · rw [hl.fwdAxis]; exact hl.line
      · rw [hl.fwdAxis]; exact hl.fwdLens
  | inverse =>
    induction legs generalizing cur with
    | nil => cases hch; trivial
    | cons l rest ih =>
      obtain ⟨rfl, hrest⟩ := hch
      have hl := hok l (by simp)
      have hsplit : dirActions P invOp (l :: rest) .inverse =
          dirActions P invOp rest .inverse ++
            [.stage (onGrid P l.before) (invOp l.axis), .move (onGrid P l.source)] := by
        simp [dirActions, inverseActions]
      rw [hsplit]
      have hok_rest := ih l.after hrest (fun l' hl' => hok l' (by simp [hl']))
      have hfp_rest : finalPencil (onGrid P last) (dirActions P invOp rest .inverse) =
          onGrid P l.after := finalPencil_dirActions P invOp l.after last rest hrest .inverse
      have hok_append : ∀ (P0 : Pencil N M) (xs ys : List (RankOp N M)),
          ActionsOk full P0 xs → ActionsOk full (finalPencil P0 xs) ys →
          ActionsOk full P0 (xs ++ ys) := by
        intro P0 xs ys hx hy
        induction xs generalizing P0 with
        | nil => exact hy
        | cons x xs' ihx =>
          cases x with
          | move Q => exact ⟨hx.1, ihx Q hx.2 hy⟩
          | stage Q s => exact ⟨hx.1, hx.2.1, ihx Q hx.2.2 hy⟩
      refine hok_append _ _ _ hok_rest ?_
      simp only [startLayout_inverse]
      rw [hfp_rest]
      refine ⟨?_, ?_, hl.move.symm, trivial⟩
      · rw [hl.invAxis]; exact hl.line.symm
      · rw [hl.invAxis]; exact hl.invLens

/-- Generic single-step soundness for `run_action` + `stepPred`: if `stepPred` refines `.Move` via
`moveBuf` and `.Stage` via `foldStage`, then any `m`-step `StepPrefixExec` derives `runActions` on
`(dirActions ...).take m`. -/
private lemma stepPrefixExec_gen_eq_runActions {N M : ℕ} (p : Plan N)
    (bound : Fin N → Option R2rKind) (P : Pencil N M) (cur last : StageLayout N M)
    (legs : List (Leg N M)) (hch : LegChain cur legs last)
    (hok : ∀ l ∈ legs, LegOk P p.full (stageFor p bound .forward) (stageFor p bound .inverse) l)
    (d : ApiDir) (stage_count : Std.Usize) (hlen : stage_count.val = legs.length)
    (hfit : 2 * legs.length ≤ Usize.max)
    (stepPred : RunAction → ((Fin M → ℕ) → List ℂ) → ((Fin M → ℕ) → List ℂ) → Prop)
    (hMoveOk : ∀ (tr : Std.Usize) (bwd : Bool) (l : Leg N M) (beforeBufs afterBufs : (Fin M → ℕ) → List ℂ)
      (b : (Fin M → ℕ) → ℕ → ℂ),
      legs[tr.val]? = some l →
      let P1 := onGrid P (if bwd then l.before else l.source)
      let P2 := onGrid P (if bwd then l.source else l.before)
      (∀ c, P1.Valid c → (P1.layout c).localLen * p.extra.prod ≤ (beforeBufs c).length ∧
        ∀ slot < (P1.layout c).localLen * p.extra.prod, (beforeBufs c)[slot]? = some (b c slot)) →
      stepPred (.Move tr bwd) beforeBufs afterBufs →
      ∀ c, P2.Valid c → (P2.layout c).localLen * p.extra.prod ≤ (afterBufs c).length ∧
        ∀ slot < (P2.layout c).localLen * p.extra.prod,
          (afterBufs c)[slot]? = some (moveBuf p.extra.prod P1 P2 b c slot))
    (hStageOk : ∀ (st : Std.Usize) (l : Leg N M) (beforeBufs afterBufs : (Fin M → ℕ) → List ℂ)
      (b : (Fin M → ℕ) → ℕ → ℂ),
      legs[st.val]? = some l →
      l ∈ legs →
      let P1 := onGrid P (match d with | .forward => l.before | .inverse => l.after)
      let P2 := onGrid P (match d with | .forward => l.after | .inverse => l.before)
      (∀ c, P1.Valid c → (P1.layout c).localLen * p.extra.prod ≤ (beforeBufs c).length ∧
        ∀ slot < (P1.layout c).localLen * p.extra.prod, (beforeBufs c)[slot]? = some (b c slot)) →
      stepPred (.Stage st) beforeBufs afterBufs →
      ∀ c, P2.Valid c → (P2.layout c).localLen * p.extra.prod ≤ (afterBufs c).length ∧
        ∀ slot < (P2.layout c).localLen * p.extra.prod,
          (afterBufs c)[slot]? = some (let d_f :=
            PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold.stageFold (P2.layout c) l.axis p.extra.prod
            foldStage d_f.1 (P1.globalShape l.axis) d_f.2.1
              (lineOp (p.full l.axis) (stageFor p bound d l.axis).op (stageFor p bound d l.axis).scale)
              (b c) slot))
    (m : ℕ) (hm : m ≤ 2 * legs.length)
    (srcBufs dstBufs : (Fin M → ℕ) → List ℂ) (b : (Fin M → ℕ) → ℕ → ℂ)
    (hsrc : let P0 := onGrid P (startLayout cur last d)
      ∀ c, P0.Valid c → (P0.layout c).localLen * p.extra.prod ≤ (srcBufs c).length ∧
        ∀ slot < (P0.layout c).localLen * p.extra.prod, (srcBufs c)[slot]? = some (b c slot))
    (hexec : StepPrefixExec stepPred d stage_count m srcBufs dstBufs) :
    let P0 := onGrid P (startLayout cur last d)
    let acts := (dirActions P (stageFor p bound d) legs d).take m
    let Pm := finalPencil P0 acts
    ∀ c, Pm.Valid c → (Pm.layout c).localLen * p.extra.prod ≤ (dstBufs c).length ∧
      ∀ slot < (Pm.layout c).localLen * p.extra.prod,
        (dstBufs c)[slot]? = some (runActions p.full p.extra.prod P0 acts b c slot) := by
  obtain ⟨bufs, hbuf0, hbuflast, hsteps⟩ := hexec
  set P0 := onGrid P (startLayout cur last d) with hP0_def
  set allActs := dirActions P (stageFor p bound d) legs d with hall_def
  have hinv : ∀ (j : ℕ) (hj : j ≤ m),
      let acts := allActs.take j
      let Pj := finalPencil P0 acts
      ∀ c, Pj.Valid c → (Pj.layout c).localLen * p.extra.prod ≤ (bufs ⟨j, by omega⟩ c).length ∧
        ∀ slot < (Pj.layout c).localLen * p.extra.prod,
          (bufs ⟨j, by omega⟩ c)[slot]? = some (runActions p.full p.extra.prod P0 acts b c slot) := by
    intro j
    induction j with
    | zero =>
      intro _; dsimp only; intro c hc
      simpa [hbuf0, finalPencil, runActions] using hsrc c hc
    | succ j ih =>
      intro hj
      have hj_lt : j < 2 * legs.length := by omega
      have hj_acts : j < allActs.length := by rw [hall_def, dirActions_length]; exact hj_lt
      have hprev := ih (by omega)
      let stepU : Std.Usize := mkUsize j (by omega)
      obtain ⟨act, hact_call, hact_exec⟩ := hsteps ⟨j, by omega⟩ stepU rfl
      obtain ⟨r, hr_call, hr_spec⟩ := run_action_spec stage_count (decide (d = .inverse)) stepU
      obtain rfl : r = .Ok act := by simpa using hr_call.symm.trans hact_call
      have hpos : stage_count.val ≠ 0 := by omega
      have hlt_sc : stepU.val / 2 < stage_count.val := by simp [stepU]; omega
      rw [ite_eq_right hpos, ite_eq_right (Nat.not_le.mpr hlt_sc)] at hr_spec
      have htake_succ : allActs.take (j + 1) = allActs.take j ++ [allActs[j]'hj_acts] := by
        rw [List.take_add_one, List.getElem?_eq_getElem hj_acts, Option.toList_some]
      have hfp_step := finalPencil_take_dirActions P (stageFor p bound d) cur last legs hch d j hj_lt
      cases d with
      | forward =>
        have hinv_b : (!decide (ApiDir.forward = ApiDir.inverse)) = true := rfl
        rw [ite_eq_left hinv_b] at hr_spec
        dsimp only at hfp_step
        by_cases heven : j % 2 = 0
        · rw [ite_eq_left (show stepU.val % 2 = 0 from heven)] at hr_spec
          rw [ite_eq_left heven] at hfp_step
          obtain ⟨tr, htr_eq, htr_val⟩ := hr_spec
          cases htr_eq
          have htr_j : tr.val = j / 2 := htr_val
          have hl_get : legs[tr.val]? = some (legs[j / 2]'(by omega)) := by
            rw [htr_j, List.getElem?_eq_getElem (by omega)]
          have hP_eq : finalPencil P0 (allActs.take j) = onGrid P (legs[j / 2]'(by omega)).source :=
            hfp_step.1
          have hprev' : ∀ c, (onGrid P (legs[j / 2]'(by omega)).source).Valid c →
              ((onGrid P (legs[j / 2]'(by omega)).source).layout c).localLen * p.extra.prod ≤
                (bufs ⟨j, by omega⟩ c).length ∧
              ∀ slot < ((onGrid P (legs[j / 2]'(by omega)).source).layout c).localLen * p.extra.prod,
                (bufs ⟨j, by omega⟩ c)[slot]? =
                  some (runActions p.full p.extra.prod P0 (allActs.take j) b c slot) := by
            simpa only [← hP_eq] using hprev
          have hres := hMoveOk tr false (legs[j / 2]'(by omega)) (bufs ⟨j, by omega⟩)
            (bufs ⟨j + 1, by omega⟩) (runActions p.full p.extra.prod P0 (allActs.take j) b)
            hl_get hprev' hact_exec
          simp only [Bool.false_eq_true, ↓reduceIte] at hres
          dsimp only
          intro c hc
          have hfinal_eq : finalPencil P0 (allActs.take (j + 1)) =
              onGrid P (legs[j / 2]'(by omega)).before := by
            rw [htake_succ, finalPencil_append, hfp_step.2]; rfl
          have hrun_eq : runActions p.full p.extra.prod P0 (allActs.take (j + 1)) b =
              moveBuf p.extra.prod (onGrid P (legs[j / 2]'(by omega)).source)
                (onGrid P (legs[j / 2]'(by omega)).before)
                (runActions p.full p.extra.prod P0 (allActs.take j) b) := by
            rw [htake_succ, runActions_append, hP_eq, hfp_step.2]; rfl
          simpa only [hfinal_eq, hrun_eq] using hres c (hfinal_eq ▸ hc)
        · rw [ite_eq_right (show ¬ stepU.val % 2 = 0 from heven)] at hr_spec
          rw [ite_eq_right heven] at hfp_step
          obtain ⟨st, hst_eq, hst_val⟩ := hr_spec
          cases hst_eq
          have hst_j : st.val = j / 2 := hst_val
          have hl_get : legs[st.val]? = some (legs[j / 2]'(by omega)) := by
            rw [hst_j, List.getElem?_eq_getElem (by omega)]
          have hleg_ok := hok (legs[j / 2]'(by omega)) (List.getElem_mem _)
          have hP_eq : finalPencil P0 (allActs.take j) = onGrid P (legs[j / 2]'(by omega)).before :=
            hfp_step.1
          have hprev' : ∀ c, (onGrid P (legs[j / 2]'(by omega)).before).Valid c →
              ((onGrid P (legs[j / 2]'(by omega)).before).layout c).localLen * p.extra.prod ≤
                (bufs ⟨j, by omega⟩ c).length ∧
              ∀ slot < ((onGrid P (legs[j / 2]'(by omega)).before).layout c).localLen * p.extra.prod,
                (bufs ⟨j, by omega⟩ c)[slot]? =
                  some (runActions p.full p.extra.prod P0 (allActs.take j) b c slot) := by
            simpa only [← hP_eq] using hprev
          have hres := hStageOk st (legs[j / 2]'(by omega)) (bufs ⟨j, by omega⟩)
            (bufs ⟨j + 1, by omega⟩) (runActions p.full p.extra.prod P0 (allActs.take j) b)
            hl_get (List.getElem_mem _) hprev' hact_exec
          dsimp only
          intro c hc
          have hfinal_eq : finalPencil P0 (allActs.take (j + 1)) =
              onGrid P (legs[j / 2]'(by omega)).after := by
            rw [htake_succ, finalPencil_append, hfp_step.2]; rfl
          have hrun_eq : runActions p.full p.extra.prod P0 (allActs.take (j + 1)) b =
              fun c =>
                let df := PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold.stageFold
                  ((onGrid P (legs[j / 2]'(by omega)).after).layout c)
                  (legs[j / 2]'(by omega)).axis p.extra.prod
                foldStage df.1 ((onGrid P (legs[j / 2]'(by omega)).before).globalShape
                  (legs[j / 2]'(by omega)).axis) df.2.1
                  (lineOp (p.full (legs[j / 2]'(by omega)).axis)
                    (stageFor p bound .forward (legs[j / 2]'(by omega)).axis).op
                    (stageFor p bound .forward (legs[j / 2]'(by omega)).axis).scale)
                  (runActions p.full p.extra.prod P0 (allActs.take j) b c) := by
            rw [htake_succ, runActions_append, hP_eq, hfp_step.2]
            simp only [runActions, hleg_ok.fwdAxis]
          simpa only [hfinal_eq, hrun_eq] using hres c (hfinal_eq ▸ hc)
      | inverse =>
        rw [ite_eq_right (by simp)] at hr_spec
        dsimp only at hfp_step
        by_cases heven : j % 2 = 0
        · rw [ite_eq_left (show stepU.val % 2 = 0 from heven)] at hr_spec
          rw [ite_eq_left heven] at hfp_step
          obtain ⟨st, hst_eq, hst_val⟩ := hr_spec
          cases hst_eq
          have hst_j : st.val = legs.length - 1 - j / 2 := by rw [← hlen]; exact hst_val
          have hl_get : legs[st.val]? = some (legs[legs.length - 1 - j / 2]'(by omega)) := by
            rw [hst_j, List.getElem?_eq_getElem (by omega)]
          have hleg_ok := hok (legs[legs.length - 1 - j / 2]'(by omega)) (List.getElem_mem _)
          have hP_eq : finalPencil P0 (allActs.take j) =
              onGrid P (legs[legs.length - 1 - j / 2]'(by omega)).after := hfp_step.1
          have hprev' : ∀ c, (onGrid P (legs[legs.length - 1 - j / 2]'(by omega)).after).Valid c →
              ((onGrid P (legs[legs.length - 1 - j / 2]'(by omega)).after).layout c).localLen *
                  p.extra.prod ≤ (bufs ⟨j, by omega⟩ c).length ∧
              ∀ slot < ((onGrid P (legs[legs.length - 1 - j / 2]'(by omega)).after).layout c).localLen *
                  p.extra.prod,
                (bufs ⟨j, by omega⟩ c)[slot]? =
                  some (runActions p.full p.extra.prod P0 (allActs.take j) b c slot) := by
            simpa only [← hP_eq] using hprev
          have hres := hStageOk st (legs[legs.length - 1 - j / 2]'(by omega)) (bufs ⟨j, by omega⟩)
            (bufs ⟨j + 1, by omega⟩) (runActions p.full p.extra.prod P0 (allActs.take j) b)
            hl_get (List.getElem_mem _) hprev' hact_exec
          dsimp only
          intro c hc
          have hfinal_eq : finalPencil P0 (allActs.take (j + 1)) =
              onGrid P (legs[legs.length - 1 - j / 2]'(by omega)).before := by
            rw [htake_succ, finalPencil_append, hfp_step.2]; rfl
          have hrun_eq : runActions p.full p.extra.prod P0 (allActs.take (j + 1)) b =
              fun c =>
                let df := PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold.stageFold
                  ((onGrid P (legs[legs.length - 1 - j / 2]'(by omega)).before).layout c)
                  (legs[legs.length - 1 - j / 2]'(by omega)).axis p.extra.prod
                foldStage df.1 ((onGrid P (legs[legs.length - 1 - j / 2]'(by omega)).after).globalShape
                  (legs[legs.length - 1 - j / 2]'(by omega)).axis) df.2.1
                  (lineOp (p.full (legs[legs.length - 1 - j / 2]'(by omega)).axis)
                    (stageFor p bound .inverse (legs[legs.length - 1 - j / 2]'(by omega)).axis).op
                    (stageFor p bound .inverse (legs[legs.length - 1 - j / 2]'(by omega)).axis).scale)
                  (runActions p.full p.extra.prod P0 (allActs.take j) b c) := by
            rw [htake_succ, runActions_append, hP_eq, hfp_step.2]
            simp only [runActions, hleg_ok.invAxis]
          simpa only [hfinal_eq, hrun_eq] using hres c (hfinal_eq ▸ hc)
        · rw [ite_eq_right (show ¬ stepU.val % 2 = 0 from heven)] at hr_spec
          rw [ite_eq_right heven] at hfp_step
          obtain ⟨tr, htr_eq, htr_val⟩ := hr_spec
          cases htr_eq
          have htr_j : tr.val = legs.length - 1 - j / 2 := by rw [← hlen]; exact htr_val
          have hl_get : legs[tr.val]? = some (legs[legs.length - 1 - j / 2]'(by omega)) := by
            rw [htr_j, List.getElem?_eq_getElem (by omega)]
          have hP_eq : finalPencil P0 (allActs.take j) =
              onGrid P (legs[legs.length - 1 - j / 2]'(by omega)).before := hfp_step.1
          have hprev' : ∀ c, (onGrid P (legs[legs.length - 1 - j / 2]'(by omega)).before).Valid c →
              ((onGrid P (legs[legs.length - 1 - j / 2]'(by omega)).before).layout c).localLen *
                  p.extra.prod ≤ (bufs ⟨j, by omega⟩ c).length ∧
              ∀ slot < ((onGrid P (legs[legs.length - 1 - j / 2]'(by omega)).before).layout c).localLen *
                  p.extra.prod,
                (bufs ⟨j, by omega⟩ c)[slot]? =
                  some (runActions p.full p.extra.prod P0 (allActs.take j) b c slot) := by
            simpa only [← hP_eq] using hprev
          have hres := hMoveOk tr true (legs[legs.length - 1 - j / 2]'(by omega))
            (bufs ⟨j, by omega⟩) (bufs ⟨j + 1, by omega⟩)
            (runActions p.full p.extra.prod P0 (allActs.take j) b) hl_get hprev' hact_exec
          simp only [↓reduceIte] at hres
          dsimp only
          intro c hc
          have hfinal_eq : finalPencil P0 (allActs.take (j + 1)) =
              onGrid P (legs[legs.length - 1 - j / 2]'(by omega)).source := by
            rw [htake_succ, finalPencil_append, hfp_step.2]; rfl
          have hrun_eq : runActions p.full p.extra.prod P0 (allActs.take (j + 1)) b =
              moveBuf p.extra.prod (onGrid P (legs[legs.length - 1 - j / 2]'(by omega)).before)
                (onGrid P (legs[legs.length - 1 - j / 2]'(by omega)).source)
                (runActions p.full p.extra.prod P0 (allActs.take j) b) := by
            rw [htake_succ, runActions_append, hP_eq, hfp_step.2]; rfl
          simpa only [hfinal_eq, hrun_eq] using hres c (hfinal_eq ▸ hc)
  have hlast := hinv m le_rfl
  have hbuflast' : bufs ⟨m, by omega⟩ = dstBufs := hbuflast
  simpa only [hbuflast', hP0_def, hall_def] using hlast

private lemma onGrid_parts {N M : ℕ} (P : Pencil N M) (l : StageLayout N M) :
    (onGrid P l).parts = P.parts := by
  unfold onGrid; split_ifs <;> rfl

private lemma onGrid_valid_iff {N M : ℕ} (P : Pencil N M) (l : StageLayout N M) (c : Fin M → ℕ) :
    (onGrid P l).Valid c ↔ P.Valid c := by
  show (∀ t, c t < (onGrid P l).parts t) ↔ (∀ t, c t < P.parts t)
  rw [onGrid_parts]

private lemma actionExecRealC2r_mono {mk sk N M} {p : Plan N} {P : Pencil N M}
    {legs : List (Leg N M)} {d : ApiDir} {act : RunAction}
    {mid₁ mid₂ : (Fin M → ℕ) → List ℂ} {ok₁ ok₂ : (Fin M → ℕ) → Bool}
    (hact : ActionExecRealC2r mk sk p P legs d act mid₁ ok₁ mid₂ ok₂) :
    ∀ c, P.Valid c → ok₂ c = true → ok₁ c = true := by
  cases act with
  | Move tr bwd =>
    obtain ⟨_, _, _, rfl, -⟩ := hact
    intro _ _ h; exact h
  | Stage st =>
    obtain ⟨l, _, _, hper⟩ := hact
    intro c hc hok2
    rcases hper c ((onGrid_valid_iff P _ c).mpr hc) with ⟨_, hf, _⟩ | ⟨_, hf⟩ | ⟨hok1, _, _⟩
    · rw [hf] at hok2; cases hok2
    · rw [hf] at hok2; cases hok2
    · exact hok1

private lemma actionExecRealC2r_allOk_to_real {mk sk N M} {p : Plan N} {P : Pencil N M}
    {legs : List (Leg N M)} {d : ApiDir} {act : RunAction}
    {mid₁ mid₂ : (Fin M → ℕ) → List ℂ} {ok₁ ok₂ : (Fin M → ℕ) → Bool}
    (hact : ActionExecRealC2r mk sk p P legs d act mid₁ ok₁ mid₂ ok₂)
    (hok2 : ∀ c, P.Valid c → ok₂ c = true) :
    ActionExecReal mk sk p P legs d act mid₁ mid₂ := by
  cases act with
  | Move tr bwd =>
    obtain ⟨l, tgt, hl, -, hmove⟩ := hact
    exact ⟨l, tgt, hl, hmove⟩
  | Stage st =>
    obtain ⟨l, dstB, hl, hper⟩ := hact
    refine ⟨l, dstB, hl, fun c hc => ?_⟩
    have hcP : P.Valid c := (onGrid_valid_iff P _ c).mp hc
    have h2 : ok₂ c = true := hok2 c hcP
    rcases hper c hc with ⟨_, hf, _⟩ | ⟨_, hf⟩ | ⟨_, _, hsr⟩
    · rw [hf] at h2; cases h2
    · rw [hf] at h2; cases h2
    · exact hsr

/-- When every valid rank ends `C2rPreSteps` with `localOk = true`, every valid rank also started
with `localOk = true` and every step satisfied full `ActionExecReal` (`StepPrefixExec`). -/
private lemma c2rPreSteps_allOk {mk sk N M} {p : Plan N} {P : Pencil N M}
    {legs : List (Leg N M)} {d : ApiDir} {stage_count : Std.Usize} {m : ℕ}
    {st₀ st₁ : C2rBufState M}
    (h : C2rPreSteps mk sk p P legs d stage_count m st₀ st₁) (hm : m ≤ Usize.max)
    (hall : ∀ c, P.Valid c → st₁.localOk c = true) :
    (∀ c, P.Valid c → st₀.localOk c = true) ∧
    StepPrefixExec (ActionExecReal mk sk p P legs d) d stage_count m st₀.mid st₁.mid := by
  induction h with
  | zero st =>
    exact ⟨hall, fun _ => st.mid, rfl, rfl, fun k => Fin.elim0 k⟩
  | @step k st₀ mid₁ mid₂ dst₁ ok₁ ok₂ _ hact ih =>
    have hk_le : k ≤ Usize.max := by omega
    obtain ⟨act0, _, hact0⟩ := hact (mkUsize k hk_le) (by simp [mkUsize])
    have hok1 : ∀ c, P.Valid c → ok₁ c = true := fun c hc =>
      actionExecRealC2r_mono hact0 c hc (hall c hc)
    obtain ⟨hok0, bufs, h0, hlast, hsteps⟩ := ih hk_le hok1
    let bufs' : Fin (k + 2) → (Fin M → ℕ) → List ℂ := fun i =>
      if hi : i.val ≤ k then bufs ⟨i.val, by omega⟩ else mid₂
    refine ⟨hok0, bufs', ?_, ?_, fun j step hstep => ?_⟩
    · simp [bufs', h0]
    · simp [bufs']
    · by_cases hj : j.val < k
      · have h1 : bufs' j.castSucc = bufs ⟨j.val, by omega⟩ := by
          simp only [bufs', Fin.val_castSucc, show j.val ≤ k by omega, ↓reduceDIte]
        have h2 : bufs' j.succ = bufs ⟨j.val + 1, by omega⟩ := by
          simp only [bufs', Fin.val_succ, show j.val + 1 ≤ k by omega, ↓reduceDIte]
        rw [h1, h2]
        exact hsteps ⟨j.val, hj⟩ step hstep
      · have hjk : j.val = k := by omega
        have h1 : bufs' j.castSucc = mid₁ := by
          simp only [bufs', Fin.val_castSucc, show j.val ≤ k by omega, ↓reduceDIte]
          have : (⟨j.val, by omega⟩ : Fin (k + 1)) = Fin.last k := Fin.ext hjk
          rw [this, hlast]
        have h2 : bufs' j.succ = mid₂ := by
          simp only [bufs', Fin.val_succ, show ¬ j.val + 1 ≤ k by omega, ↓reduceDIte]
        rw [h1, h2]
        obtain ⟨act, hrun, hac2r⟩ := hact step (by omega)
        exact ⟨act, hrun, actionExecRealC2r_allOk_to_real hac2r hall⟩

/-- Full `OutOfPlaceRouteExec` (direct one-stage return or multi-step pipeline) derives
`runActions` on `dirActions`. -/
theorem outOfPlaceRouteExec_eq_runActions {N M : ℕ} (p : Plan N) (bound : Fin N → Option R2rKind)
    (P : Pencil N M) (cur last : StageLayout N M) (legs : List (Leg N M))
    (hch : LegChain cur legs last)
    (hok : ∀ l ∈ legs, LegOk P p.full (stageFor p bound .forward) (stageFor p bound .inverse) l)
    (d : ApiDir) (stage_count : Std.Usize) (hlen : stage_count.val = legs.length)
    (hfit : 2 * legs.length ≤ Usize.max)
    (dstBefore srcBufs dstBufs : (Fin M → ℕ) → List ℂ) (b : (Fin M → ℕ) → ℕ → ℂ)
    (hsrc : let P0 := onGrid P (startLayout cur last d)
      ∀ c, P0.Valid c → (P0.layout c).localLen * p.extra.prod ≤ (srcBufs c).length ∧
        ∀ slot < (P0.layout c).localLen * p.extra.prod, (srcBufs c)[slot]? = some (b c slot))
    (hexec : OutOfPlaceRouteExec
      ⟨⟨fused_copy, fused_copy_block, peer_transfer_slice, batch_block_bounds, copy_region,
        select_slab_split, packed_walk_strides, slab_walk⟩, region_spatial_len⟩
      ⟨⟨fold_len, fold_is_empty, fold_strides, fft_stage_op⟩, effective_kind⟩
      p bound P legs d stage_count dstBefore srcBufs dstBufs) :
    let P0 := onGrid P (startLayout cur last d)
    let Pend := finalPencil P0 (dirActions P (stageFor p bound d) legs d)
    ∀ c, Pend.Valid c → (Pend.layout c).localLen * p.extra.prod ≤ (dstBufs c).length ∧
      ∀ slot < (Pend.layout c).localLen * p.extra.prod,
        (dstBufs c)[slot]? =
          some (runActions p.full p.extra.prod P0 (dirActions P (stageFor p bound d) legs d) b c slot) := by
  rcases hexec with ⟨l, rfl, hid, hdir⟩ | hstep
  · obtain ⟨rfl, rfl⟩ : l.source = cur ∧ l.after = last := hch
    have hl := hok l (by simp)
    cases d with
    | forward =>
      obtain ⟨-, st, -, -, hstage⟩ := hdir
      have hsrc' : ∀ c, (onGrid P l.before).Valid c →
          ((onGrid P l.before).layout c).localLen * p.extra.prod ≤ (srcBufs c).length ∧
          ∀ slot < ((onGrid P l.before).layout c).localLen * p.extra.prod,
            (srcBufs c)[slot]? = some (b c slot) := by simpa [← hid] using hsrc
      have hres := stageStepSameType_eq_foldStage p bound .forward l.axis p.extra.prod
        (onGrid P l.before) (onGrid P l.after) hl.line hl.fwdLens srcBufs dstBefore dstBufs b
        hsrc' hstage
      dsimp only
      intro c hc
      have hmove_id : moveBuf p.extra.prod (onGrid P l.source) (onGrid P l.before) b = b := by
        unfold moveBuf; rw [ite_eq_left hid]
      have hfinal : finalPencil (onGrid P (startLayout l.source l.after .forward))
          (dirActions P (stageFor p bound .forward) [l] .forward) = onGrid P l.after := rfl
      have hrun : runActions p.full p.extra.prod (onGrid P (startLayout l.source l.after .forward))
          (dirActions P (stageFor p bound .forward) [l] .forward) b =
          fun c =>
            let df := PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold.stageFold
              ((onGrid P l.after).layout c) l.axis p.extra.prod
            foldStage df.1 ((onGrid P l.before).globalShape l.axis) df.2.1
              (lineOp (p.full l.axis) (stageFor p bound .forward l.axis).op
                (stageFor p bound .forward l.axis).scale) (b c) := by
        simp only [startLayout_forward, dirActions, forwardActions, List.flatMap_cons,
          List.flatMap_nil, List.append_nil, runActions, hmove_id, hl.fwdAxis]
      simpa only [hfinal, hrun] using hres c (hfinal ▸ hc)
    | inverse =>
      obtain ⟨st, -, -, hstage⟩ := hdir
      have hres := stageStepSameType_eq_foldStage p bound .inverse l.axis p.extra.prod
        (onGrid P l.after) (onGrid P l.before) hl.line.symm hl.invLens srcBufs dstBefore dstBufs b
        hsrc hstage
      dsimp only
      intro c hc
      have hmove_id : ∀ b', moveBuf p.extra.prod (onGrid P l.before) (onGrid P l.source) b' = b' := by
        intro b'; unfold moveBuf; rw [ite_eq_left hid.symm]
      have hfinal : finalPencil (onGrid P (startLayout l.source l.after .inverse))
          (dirActions P (stageFor p bound .inverse) [l] .inverse) = onGrid P l.before := by
        simpa [startLayout_inverse, dirActions, inverseActions, finalPencil] using hid
      have hrun : runActions p.full p.extra.prod (onGrid P (startLayout l.source l.after .inverse))
          (dirActions P (stageFor p bound .inverse) [l] .inverse) b =
          fun c =>
            let df := PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold.stageFold
              ((onGrid P l.before).layout c) l.axis p.extra.prod
            foldStage df.1 ((onGrid P l.after).globalShape l.axis) df.2.1
              (lineOp (p.full l.axis) (stageFor p bound .inverse l.axis).op
                (stageFor p bound .inverse l.axis).scale) (b c) := by
        simp only [startLayout_inverse, dirActions, inverseActions, List.reverse_cons,
          List.reverse_nil, List.nil_append, List.flatMap_cons, List.flatMap_nil, List.append_nil,
          runActions, hmove_id, hl.invAxis]
      simpa only [hfinal, hrun] using hres c (hfinal ▸ hc)
  · have hfull := stepPrefixExec_gen_eq_runActions p bound P cur last legs hch hok d stage_count
      hlen hfit (ActionExecSameType _ _ p bound P legs d)
      (fun tr bwd l beforeBufs afterBufs b' hl hprev hact => by
        obtain ⟨l', tgt, hl', hmove⟩ := hact
        obtain rfl : l' = l := Option.some.inj (hl'.symm.trans hl)
        exact moveStep_eq_moveBuf tgt p.extra.prod _ _ beforeBufs afterBufs b' hprev hmove)
      (fun st l beforeBufs afterBufs b' hl hmem hprev hact => by
        obtain ⟨l', dstB, hl', hstage⟩ := hact
        have heql : l' = l := Option.some.inj (hl'.symm.trans hl)
        subst heql
        have hlo := hok l' hmem
        cases d with
        | forward =>
          exact stageStepSameType_eq_foldStage p bound .forward l'.axis p.extra.prod
            (onGrid P l'.before) (onGrid P l'.after) hlo.line hlo.fwdLens beforeBufs dstB afterBufs b'
            hprev hstage
        | inverse =>
          exact stageStepSameType_eq_foldStage p bound .inverse l'.axis p.extra.prod
            (onGrid P l'.after) (onGrid P l'.before) hlo.line.symm hlo.invLens beforeBufs dstB
            afterBufs b' hprev hstage)
      (2 * legs.length) le_rfl srcBufs dstBufs b hsrc hstep
    have htake : (dirActions P (stageFor p bound d) legs d).take (2 * legs.length) =
        dirActions P (stageFor p bound d) legs d :=
      List.take_of_length_le (by rw [dirActions_length])
    simpa only [htake] using hfull

private lemma outOfPlaceRouteExecReal_eq_runActions {N M : ℕ} (p : Plan N)
    (bound : Fin N → Option R2rKind) (P : Pencil N M) (cur last : StageLayout N M)
    (legs : List (Leg N M)) (hch : LegChain cur legs last)
    (hok : ∀ l ∈ legs, LegOk P p.full (stageFor p bound .forward) (stageFor p bound .inverse) l)
    (d : ApiDir) (stage_count : Std.Usize) (hlen : stage_count.val = legs.length)
    (hfit : 2 * legs.length ≤ Usize.max)
    (dstBefore srcBufs dstBufs : (Fin M → ℕ) → List ℂ) (b : (Fin M → ℕ) → ℕ → ℂ)
    (hsrc : let P0 := onGrid P (startLayout cur last d)
      ∀ c, P0.Valid c → (P0.layout c).localLen * p.extra.prod ≤ (srcBufs c).length ∧
        ∀ slot < (P0.layout c).localLen * p.extra.prod, (srcBufs c)[slot]? = some (b c slot))
    (hexec : OutOfPlaceRouteExecReal
      ⟨⟨fused_copy, fused_copy_block, peer_transfer_slice, batch_block_bounds, copy_region,
        select_slab_split, packed_walk_strides, slab_walk⟩, region_spatial_len⟩
      ⟨fold_len, fold_is_empty, fold_strides, fft_stage_op⟩
      p P legs d stage_count dstBefore srcBufs dstBufs) :
    let P0 := onGrid P (startLayout cur last d)
    let Pend := finalPencil P0 (dirActions P (stageFor p bound d) legs d)
    ∀ c, Pend.Valid c → (Pend.layout c).localLen * p.extra.prod ≤ (dstBufs c).length ∧
      ∀ slot < (Pend.layout c).localLen * p.extra.prod,
        (dstBufs c)[slot]? =
          some (runActions p.full p.extra.prod P0 (dirActions P (stageFor p bound d) legs d) b c slot) := by
  rcases hexec with ⟨l, rfl, hid, hdir⟩ | hstep
  · obtain ⟨rfl, rfl⟩ : l.source = cur ∧ l.after = last := hch
    have hl := hok l (by simp)
    cases d with
    | forward =>
      obtain ⟨-, st, -, -, hstage⟩ := hdir
      have hsrc' : ∀ c, (onGrid P l.before).Valid c →
          ((onGrid P l.before).layout c).localLen * p.extra.prod ≤ (srcBufs c).length ∧
          ∀ slot < ((onGrid P l.before).layout c).localLen * p.extra.prod,
            (srcBufs c)[slot]? = some (b c slot) := by simpa [← hid] using hsrc
      have hres := stageStepReal_eq_foldStage p bound .forward l.axis p.extra.prod
        (onGrid P l.before) (onGrid P l.after) hl.line hl.fwdLens srcBufs dstBefore dstBufs b
        hsrc' hstage
      dsimp only
      intro c hc
      have hmove_id : moveBuf p.extra.prod (onGrid P l.source) (onGrid P l.before) b = b := by
        unfold moveBuf; rw [ite_eq_left hid]
      have hfinal : finalPencil (onGrid P (startLayout l.source l.after .forward))
          (dirActions P (stageFor p bound .forward) [l] .forward) = onGrid P l.after := rfl
      have hrun : runActions p.full p.extra.prod (onGrid P (startLayout l.source l.after .forward))
          (dirActions P (stageFor p bound .forward) [l] .forward) b =
          fun c =>
            let df := PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold.stageFold
              ((onGrid P l.after).layout c) l.axis p.extra.prod
            foldStage df.1 ((onGrid P l.before).globalShape l.axis) df.2.1
              (lineOp (p.full l.axis) (stageFor p bound .forward l.axis).op
                (stageFor p bound .forward l.axis).scale) (b c) := by
        simp only [startLayout_forward, dirActions, forwardActions, List.flatMap_cons,
          List.flatMap_nil, List.append_nil, runActions, hmove_id, hl.fwdAxis]
      simpa only [hfinal, hrun] using hres c (hfinal ▸ hc)
    | inverse =>
      obtain ⟨st, -, -, hstage⟩ := hdir
      have hres := stageStepReal_eq_foldStage p bound .inverse l.axis p.extra.prod
        (onGrid P l.after) (onGrid P l.before) hl.line.symm hl.invLens srcBufs dstBefore dstBufs b
        hsrc hstage
      dsimp only
      intro c hc
      have hmove_id : ∀ b', moveBuf p.extra.prod (onGrid P l.before) (onGrid P l.source) b' = b' := by
        intro b'; unfold moveBuf; rw [ite_eq_left hid.symm]
      have hfinal : finalPencil (onGrid P (startLayout l.source l.after .inverse))
          (dirActions P (stageFor p bound .inverse) [l] .inverse) = onGrid P l.before := by
        simpa [startLayout_inverse, dirActions, inverseActions, finalPencil] using hid
      have hrun : runActions p.full p.extra.prod (onGrid P (startLayout l.source l.after .inverse))
          (dirActions P (stageFor p bound .inverse) [l] .inverse) b =
          fun c =>
            let df := PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold.stageFold
              ((onGrid P l.before).layout c) l.axis p.extra.prod
            foldStage df.1 ((onGrid P l.after).globalShape l.axis) df.2.1
              (lineOp (p.full l.axis) (stageFor p bound .inverse l.axis).op
                (stageFor p bound .inverse l.axis).scale) (b c) := by
        simp only [startLayout_inverse, dirActions, inverseActions, List.reverse_cons,
          List.reverse_nil, List.nil_append, List.flatMap_cons, List.flatMap_nil, List.append_nil,
          runActions, hmove_id, hl.invAxis]
      simpa only [hfinal, hrun] using hres c (hfinal ▸ hc)
  · have hfull := stepPrefixExec_gen_eq_runActions p bound P cur last legs hch hok d stage_count
      hlen hfit (ActionExecReal _ _ p P legs d)
      (fun tr bwd l beforeBufs afterBufs b' hl hprev hact => by
        obtain ⟨l', tgt, hl', hmove⟩ := hact
        obtain rfl : l' = l := Option.some.inj (hl'.symm.trans hl)
        exact moveStep_eq_moveBuf tgt p.extra.prod _ _ beforeBufs afterBufs b' hprev hmove)
      (fun st l beforeBufs afterBufs b' hl hmem hprev hact => by
        obtain ⟨l', dstB, hl', hstage⟩ := hact
        have heql : l' = l := Option.some.inj (hl'.symm.trans hl)
        subst heql
        have hlo := hok l' hmem
        cases d with
        | forward =>
          exact stageStepReal_eq_foldStage p bound .forward l'.axis p.extra.prod
            (onGrid P l'.before) (onGrid P l'.after) hlo.line hlo.fwdLens beforeBufs dstB afterBufs b'
            hprev hstage
        | inverse =>
          exact stageStepReal_eq_foldStage p bound .inverse l'.axis p.extra.prod
            (onGrid P l'.after) (onGrid P l'.before) hlo.line.symm hlo.invLens beforeBufs dstB
            afterBufs b' hprev hstage)
      (2 * legs.length) le_rfl srcBufs dstBufs b hsrc hstep
    have htake : (dirActions P (stageFor p bound d) legs d).take (2 * legs.length) =
        dirActions P (stageFor p bound d) legs d :=
      List.take_of_length_le (by rw [dirActions_length])
    simpa only [htake] using hfull

/-- Full `RealRouteExec` genuinely derives destination preservation `dst = dstBefore` from
`c2rPreSteps_dst` and `C2rInitState` when C2R pre-boundary agreement rejects
(`out = .rejected okGate dst`, where `okGate` is derived from `C2rPreSteps` + `C2rViewCheck`), and
genuinely derives `runActions` when the run completes (`out = .completed dst`), including staged
C2R with an empty local rank (`scratchBefore -> postBoundary -> dstAfter`). -/
theorem realRouteExec_eq_runActions {N M : ℕ} (p : Plan N) (bound : Fin N → Option R2rKind)
    (P : Pencil N M) (cur last : StageLayout N M) (legs : List (Leg N M))
    (hch : LegChain cur legs last)
    (hok : ∀ l ∈ legs, LegOk P p.full (stageFor p bound .forward) (stageFor p bound .inverse) l)
    (d : ApiDir) (o : UnifiedBuildRoute.Orientation) (stage_count : Std.Usize)
    (hlen : stage_count.val = legs.length) (hpos : 0 < legs.length)
    (hfit : 2 * legs.length ≤ Usize.max)
    (dstBefore srcBufs : (Fin M → ℕ) → List ℂ)
    (out : RealExecOutcome M) (b : (Fin M → ℕ) → ℕ → ℂ)
    (hsrc : let P0 := onGrid P (startLayout cur last d)
      ∀ c, P0.Valid c → (P0.layout c).localLen * p.extra.prod ≤ (srcBufs c).length ∧
        ∀ slot < (P0.layout c).localLen * p.extra.prod, (srcBufs c)[slot]? = some (b c slot))
    (hexec : RealRouteExec
      ⟨⟨fused_copy, fused_copy_block, peer_transfer_slice, batch_block_bounds, copy_region,
        select_slab_split, packed_walk_strides, slab_walk⟩, region_spatial_len⟩
      ⟨fold_len, fold_is_empty, fold_strides, fft_stage_op⟩
      p P (onGrid P (startLayout cur last d)) legs d o stage_count dstBefore srcBufs out) :
    let P0 := onGrid P (startLayout cur last d)
    let Pend := finalPencil P0 (dirActions P (stageFor p bound d) legs d)
    match out with
    | .rejected okGate dst =>
      isC2rDir o d = true ∧ (∃ c, P0.Valid c ∧ okGate c = false) ∧ dst = dstBefore
    | .completed dst =>
      ∀ c, Pend.Valid c → (Pend.layout c).localLen * p.extra.prod ≤ (dst c).length ∧
        ∀ slot < (Pend.layout c).localLen * p.extra.prod,
          (dst c)[slot]? =
            some (runActions p.full p.extra.prod P0
              (dirActions P (stageFor p bound d) legs d) b c slot) := by
  obtain ⟨bidx, hb_call, -, hbody⟩ := hexec
  have hsc_ne : stage_count.val ≠ 0 := by omega
  obtain ⟨rb, hrb, hrb_spec⟩ := boundary_stage_spec (realOrientation o) stage_count
  obtain rfl : rb = .Ok bidx := by simpa using hrb.symm.trans hb_call
  rw [ite_eq_right hsc_ne] at hrb_spec
  obtain ⟨idx', hidx_eq, hb_val⟩ := hrb_spec
  cases hidx_eq
  by_cases hcd : isC2rDir o d
  · rw [ite_eq_left hcd] at hbody
    cases hbody with
    | @preAgreeReject st₀ st₁ okGate hinit hpre hview hfail =>
      refine ⟨hcd, hfail, ?_⟩
      cases o with
      | r2c =>
        have hdst := c2rPreSteps_dst hpre
        rw [hinit] at hdst
        exact hdst
      | c2r =>
        exact (c2rPreSteps_dst hpre).trans hinit.1
    | @boundaryComplete st₀ st₁ okGate dstAfter hinit hpre hview hokAll hbnd =>
      have hst1_ok : ∀ c, P.Valid c → st₁.localOk c = true := by
        intro c hcP
        have hc0 : (onGrid P (startLayout cur last d)).Valid c := (onGrid_valid_iff P _ c).mpr hcP
        have hgate : okGate c = true := hokAll c hc0
        cases o with
        | r2c =>
          cases hlen1 : legs.length with
          | zero => omega
          | succ m =>
            cases m with
            | zero =>
              simp only [C2rViewCheck, hlen1] at hview
              rw [hview] at hgate; exact hgate
            | succ m' =>
              simp only [C2rViewCheck, hlen1] at hview
              exact hview c hc0 hgate
        | c2r =>
          simp only [C2rViewCheck] at hview
          exact hview c hc0 hgate
      have hStepReal : ∀ (d' : ApiDir) (m : ℕ) (hm : m ≤ 2 * legs.length)
          (hsrc' : ∀ c, (onGrid P (startLayout cur last d')).Valid c →
            ((onGrid P (startLayout cur last d')).layout c).localLen * p.extra.prod ≤ (st₀.mid c).length ∧
            ∀ slot < ((onGrid P (startLayout cur last d')).layout c).localLen * p.extra.prod,
              (st₀.mid c)[slot]? = some (b c slot))
          (hpre' : C2rPreSteps
            ⟨⟨fused_copy, fused_copy_block, peer_transfer_slice, batch_block_bounds, copy_region,
              select_slab_split, packed_walk_strides, slab_walk⟩, region_spatial_len⟩
            ⟨fold_len, fold_is_empty, fold_strides, fft_stage_op⟩
            p P legs d' stage_count m st₀ st₁),
          let P0' := onGrid P (startLayout cur last d')
          let acts' := (dirActions P (stageFor p bound d') legs d').take m
          let Pm' := finalPencil P0' acts'
          (∀ c, P.Valid c → st₀.localOk c = true) ∧
          (∀ c, Pm'.Valid c → (Pm'.layout c).localLen * p.extra.prod ≤ (st₁.mid c).length ∧
            ∀ slot < (Pm'.layout c).localLen * p.extra.prod,
              (st₁.mid c)[slot]? = some (runActions p.full p.extra.prod P0' acts' b c slot)) := by
        intro d' m hm hsrc' hpre'
        obtain ⟨hok0, hsp⟩ := c2rPreSteps_allOk hpre' (by omega) hst1_ok
        refine ⟨hok0, stepPrefixExec_gen_eq_runActions p bound P cur last legs hch hok d' stage_count hlen
          hfit (ActionExecReal _ _ p P legs d')
          (fun tr bwd l beforeBufs afterBufs b' hl hprev hact => by
            obtain ⟨l', tgt, hl', hmove⟩ := hact
            obtain rfl : l' = l := Option.some.inj (hl'.symm.trans hl)
            exact moveStep_eq_moveBuf tgt p.extra.prod _ _ beforeBufs afterBufs b' hprev hmove)
          (fun st l beforeBufs afterBufs b' hl hmem hprev hact => by
            obtain ⟨l', dstB, hl', hstage⟩ := hact
            have heql : l' = l := Option.some.inj (hl'.symm.trans hl)
            subst heql
            have hlo := hok l' hmem
            cases d' with
            | forward =>
              exact stageStepReal_eq_foldStage p bound .forward l'.axis p.extra.prod
                (onGrid P l'.before) (onGrid P l'.after) hlo.line hlo.fwdLens beforeBufs dstB afterBufs
                b' hprev hstage
            | inverse =>
              exact stageStepReal_eq_foldStage p bound .inverse l'.axis p.extra.prod
                (onGrid P l'.after) (onGrid P l'.before) hlo.line.symm hlo.invLens beforeBufs dstB
                afterBufs b' hprev hstage)
          m hm st₀.mid st₁.mid b hsrc' hsp⟩
      cases o with
      | r2c =>
        have hd : d = .inverse := by cases d <;> simp [isC2rDir] at hcd ⊢
        subst hd
        have hb0 : bidx.val = 0 := by simpa [realOrientation] using hb_val
        have hst0_mid : st₀.mid = srcBufs := by rw [hinit]
        obtain ⟨l, hl_get, -, htrail⟩ := hbnd
        have hl_eq : l = legs[0]'hpos := by
          rw [hb0, List.getElem?_eq_getElem hpos] at hl_get
          exact Option.some.inj hl_get.symm
        subst hl_eq
        have hleg_ok := hok (legs[0]'hpos) (List.getElem_mem _)
        set P0 := onGrid P last with hP0_def
        set allActs := dirActions P (stageFor p bound .inverse) legs .inverse with hall_def
        have hlen_all : allActs.length = 2 * legs.length := dirActions_length ..
        have hfp_b := finalPencil_take_dirActions P (stageFor p bound .inverse) cur last legs hch
          .inverse (2 * legs.length - 2) (by omega)
        dsimp only at hfp_b
        simp only [startLayout_inverse] at hfp_b
        have hmod_b : (2 * legs.length - 2) % 2 = 0 := by omega
        have hdiv_b : legs.length - 1 - (2 * legs.length - 2) / 2 = 0 := by omega
        rw [ite_eq_left hmod_b] at hfp_b
        simp only [hdiv_b] at hfp_b
        have hmid := (hStepReal .inverse (2 * legs.length - 2) (by omega)
          (by simpa only [hst0_mid] using hsrc) hpre).2
        have hmid' : ∀ c, (onGrid P (legs[0]'hpos).after).Valid c →
            ((onGrid P (legs[0]'hpos).after).layout c).localLen * p.extra.prod ≤ (st₁.mid c).length ∧
            ∀ slot < ((onGrid P (legs[0]'hpos).after).layout c).localLen * p.extra.prod,
              (st₁.mid c)[slot]? =
                some (runActions p.full p.extra.prod P0 (allActs.take (2 * legs.length - 2)) b c slot) := by
          simpa only [startLayout_inverse, hfp_b.1] using hmid
        have hfp_m := finalPencil_take_dirActions P (stageFor p bound .inverse) cur last legs hch
          .inverse (2 * legs.length - 1) (by omega)
        dsimp only at hfp_m
        simp only [startLayout_inverse] at hfp_m
        have hmod_m : ¬ (2 * legs.length - 1) % 2 = 0 := by omega
        have hdiv_m : legs.length - 1 - (2 * legs.length - 1) / 2 = 0 := by omega
        rw [ite_eq_right hmod_m] at hfp_m
        simp only [hdiv_m] at hfp_m
        have hsplit : allActs = allActs.take (2 * legs.length - 2) ++
            [allActs[2 * legs.length - 2]'(by omega), allActs[2 * legs.length - 1]'(by omega)] := by
          have h1 : allActs = allActs.take (2 * legs.length) :=
            (List.take_of_length_le (by omega)).symm
          have h2 : 2 * legs.length = (2 * legs.length - 2) + 1 + 1 := by omega
          conv_lhs => rw [h1, h2]
          rw [List.take_add_one, List.getElem?_eq_getElem (by omega), Option.toList_some,
            List.take_add_one, List.getElem?_eq_getElem (by omega), Option.toList_some,
            List.append_assoc]
          have hsub1 : 2 * legs.length - 2 + 1 = 2 * legs.length - 1 := by omega
          simp only [List.singleton_append, hsub1]
        have hfinal_all : finalPencil P0 allActs = onGrid P (legs[0]'hpos).source := by
          rw [hsplit, finalPencil_append, hfp_b.2, hfp_m.2]; rfl
        have hrun_all : runActions p.full p.extra.prod P0 allActs b =
            moveBuf p.extra.prod (onGrid P (legs[0]'hpos).before) (onGrid P (legs[0]'hpos).source)
              (fun c =>
                let df := PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold.stageFold
                  ((onGrid P (legs[0]'hpos).before).layout c) (legs[0]'hpos).axis p.extra.prod
                foldStage df.1 ((onGrid P (legs[0]'hpos).after).globalShape (legs[0]'hpos).axis)
                  df.2.1 (lineOp (p.full (legs[0]'hpos).axis)
                    (stageFor p bound .inverse (legs[0]'hpos).axis).op
                    (stageFor p bound .inverse (legs[0]'hpos).axis).scale)
                  (runActions p.full p.extra.prod P0 (allActs.take (2 * legs.length - 2)) b c)) := by
          conv_lhs => rw [hsplit]
          rw [runActions_append, hfp_b.1, hfp_b.2, hfp_m.2]
          simp only [runActions, hleg_ok.invAxis]
        rcases htrail with ⟨hid, hstage⟩ | ⟨-, scratchBefore, postBoundary, hstage, -, hmove⟩
        · have hpost := stageStepReal_eq_foldStage p bound .inverse (legs[0]'hpos).axis p.extra.prod
            (onGrid P (legs[0]'hpos).after) (onGrid P (legs[0]'hpos).before)
            hleg_ok.line.symm hleg_ok.invLens st₁.mid st₁.dst dstAfter
            (runActions p.full p.extra.prod P0 (allActs.take (2 * legs.length - 2)) b) hmid' hstage
          dsimp only
          intro c hc
          have hmove_id : ∀ b', moveBuf p.extra.prod (onGrid P (legs[0]'hpos).before)
              (onGrid P (legs[0]'hpos).source) b' = b' := fun b' => by
            unfold moveBuf; rw [ite_eq_left hid]
          have hfinal_b : finalPencil P0 allActs = onGrid P (legs[0]'hpos).before :=
            hfinal_all.trans hid.symm
          simpa only [startLayout_inverse, ← hP0_def, ← hall_def, hfinal_b, hrun_all, hmove_id] using
            hpost c (by simpa only [startLayout_inverse, ← hP0_def, ← hall_def, hfinal_b] using hc)
        · have hpost := stageStepReal_eq_foldStage p bound .inverse (legs[0]'hpos).axis p.extra.prod
            (onGrid P (legs[0]'hpos).after) (onGrid P (legs[0]'hpos).before)
            hleg_ok.line.symm hleg_ok.invLens st₁.mid scratchBefore postBoundary
            (runActions p.full p.extra.prod P0 (allActs.take (2 * legs.length - 2)) b) hmid' hstage
          have hres := moveStep_eq_moveBuf .views p.extra.prod _ _ postBoundary dstAfter _ hpost
            hmove
          dsimp only
          intro c hc
          simpa only [startLayout_inverse, ← hP0_def, ← hall_def, hfinal_all, hrun_all] using
            hres c (by simpa only [startLayout_inverse, ← hP0_def, ← hall_def, hfinal_all] using hc)
      | c2r =>
        have hd : d = .forward := by cases d <;> simp [isC2rDir] at hcd ⊢
        subst hd
        have hbl : bidx.val = legs.length - 1 := by simpa [realOrientation, hlen] using hb_val
        obtain ⟨l, hl_get, -, hstage⟩ := hbnd
        have hl_eq : l = legs[legs.length - 1]'(by omega) := by
          rw [hbl, List.getElem?_eq_getElem (by omega)] at hl_get
          exact Option.some.inj hl_get.symm
        subst hl_eq
        have hleg_ok := hok (legs[legs.length - 1]'(by omega)) (List.getElem_mem _)
        set P0 := onGrid P cur with hP0_def
        set allActs := dirActions P (stageFor p bound .forward) legs .forward with hall_def
        have hlen_all : allActs.length = 2 * legs.length := dirActions_length ..
        have hfp_b := finalPencil_take_dirActions P (stageFor p bound .forward) cur last legs hch
          .forward (2 * legs.length - 1) (by omega)
        dsimp only at hfp_b
        simp only [startLayout_forward] at hfp_b
        have hmod_b : ¬ (2 * legs.length - 1) % 2 = 0 := by omega
        have hdiv_b : (2 * legs.length - 1) / 2 = legs.length - 1 := by omega
        rw [ite_eq_right hmod_b] at hfp_b
        simp only [hdiv_b] at hfp_b
        have hok0_c2r : ∀ c, P.Valid c → st₀.localOk c = true :=
          (c2rPreSteps_allOk hpre (by omega) hst1_ok).1
        have hsrc0 : ∀ c, (onGrid P (startLayout cur last .forward)).Valid c →
            ((onGrid P (startLayout cur last .forward)).layout c).localLen * p.extra.prod ≤
              (st₀.mid c).length ∧
            ∀ slot < ((onGrid P (startLayout cur last .forward)).layout c).localLen * p.extra.prod,
              (st₀.mid c)[slot]? = some (b c slot) := by
          intro c hc
          have hok0c := hok0_c2r c ((onGrid_valid_iff P _ c).mp hc)
          have hmid_eq : st₀.mid c = srcBufs c := by
            rcases hinit.2 c hc with ⟨_, hm⟩ | hf
            · exact hm
            · rw [hf] at hok0c; cases hok0c
          rw [hmid_eq]
          exact hsrc c hc
        have hmid := (hStepReal .forward (2 * legs.length - 1) (by omega) hsrc0 hpre).2
        have hmid' : ∀ c, (onGrid P (legs[legs.length - 1]'(by omega)).before).Valid c →
            ((onGrid P (legs[legs.length - 1]'(by omega)).before).layout c).localLen * p.extra.prod ≤
              (st₁.mid c).length ∧
            ∀ slot < ((onGrid P (legs[legs.length - 1]'(by omega)).before).layout c).localLen *
                p.extra.prod,
              (st₁.mid c)[slot]? =
                some (runActions p.full p.extra.prod P0 (allActs.take (2 * legs.length - 1)) b c slot) := by
          simpa only [startLayout_forward, hfp_b.1] using hmid
        have hres := stageStepReal_eq_foldStage p bound .forward (legs[legs.length - 1]'(by omega)).axis
          p.extra.prod (onGrid P (legs[legs.length - 1]'(by omega)).before)
          (onGrid P (legs[legs.length - 1]'(by omega)).after)
          hleg_ok.line hleg_ok.fwdLens st₁.mid st₁.dst dstAfter
          (runActions p.full p.extra.prod P0 (allActs.take (2 * legs.length - 1)) b) hmid' hstage
        have hsplit : allActs = allActs.take (2 * legs.length - 1) ++
            [allActs[2 * legs.length - 1]'(by omega)] := by
          have h1 : allActs = allActs.take (2 * legs.length) :=
            (List.take_of_length_le (by omega)).symm
          have h2 : 2 * legs.length = (2 * legs.length - 1) + 1 := by omega
          conv_lhs => rw [h1, h2]
          rw [List.take_add_one, List.getElem?_eq_getElem (by omega), Option.toList_some]
        have hfinal_all : finalPencil P0 allActs = onGrid P (legs[legs.length - 1]'(by omega)).after := by
          rw [hsplit, finalPencil_append, hfp_b.2]; rfl
        have hrun_all : runActions p.full p.extra.prod P0 allActs b =
            fun c =>
              let df := PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold.stageFold
                ((onGrid P (legs[legs.length - 1]'(by omega)).after).layout c)
                (legs[legs.length - 1]'(by omega)).axis p.extra.prod
              foldStage df.1 ((onGrid P (legs[legs.length - 1]'(by omega)).before).globalShape
                (legs[legs.length - 1]'(by omega)).axis) df.2.1
                (lineOp (p.full (legs[legs.length - 1]'(by omega)).axis)
                  (stageFor p bound .forward (legs[legs.length - 1]'(by omega)).axis).op
                  (stageFor p bound .forward (legs[legs.length - 1]'(by omega)).axis).scale)
                (runActions p.full p.extra.prod P0 (allActs.take (2 * legs.length - 1)) b c) := by
          conv_lhs => rw [hsplit]
          rw [runActions_append, hfp_b.1, hfp_b.2]
          simp only [runActions, hleg_ok.fwdAxis]
        dsimp only
        intro c hc
        simpa only [startLayout_forward, ← hP0_def, ← hall_def, hfinal_all, hrun_all] using
          hres c (by simpa only [startLayout_forward, ← hP0_def, ← hall_def, hfinal_all] using hc)
  · rw [ite_eq_right hcd] at hbody
    obtain ⟨dstBufs, rfl, hoop⟩ := hbody
    exact outOfPlaceRouteExecReal_eq_runActions p bound P cur last legs hch hok d stage_count hlen
      hfit dstBefore srcBufs dstBufs b hsrc hoop

/-! ## `StorageRun.runActions` (`execute_into`, `run_in_place`, `execute_real`) -/

private lemma run_action_errors {N M : ℕ} (P : Pencil N M) (op : Fin N → ExecStage N)
    (legs : List (Leg N M)) (d : ApiDir) (stage_count : Std.Usize) :
    (stage_count.val = 0 → ∀ step : Std.Usize,
      run_action stage_count (decide (d = .inverse)) step = ok (.Err .PreparationFailed)) ∧
    (stage_count.val = legs.length →
      (0 < stage_count.val → ∀ step : Std.Usize, stage_count.val ≤ step.val / 2 →
        run_action stage_count (decide (d = .inverse)) step = ok (.Err .LengthMismatch)) ∧
      (∀ (step : Std.Usize) (hstep : step.val < 2 * legs.length),
        ∃ act, run_action stage_count (decide (d = .inverse)) step = ok (.Ok act) ∧
          decodeRankOp P op legs d act =
            some ((dirActions P op legs d)[step.val]'(by rw [dirActions_length]; exact hstep)))) := by
  refine ⟨fun h0 step => ?_, fun hlen => ⟨fun hpos step hge => ?_, fun step hstep =>
    run_action_step_matches_dirActions P op legs d stage_count hlen step hstep⟩⟩
  · obtain ⟨r, hr, hspec⟩ := run_action_spec stage_count (decide (d = .inverse)) step
    rw [ite_eq_left h0] at hspec; exact hspec ▸ hr
  · obtain ⟨r, hr, hspec⟩ := run_action_spec stage_count (decide (d = .inverse)) step
    rw [ite_eq_right (Nat.ne_of_gt hpos), ite_eq_left hge] at hspec; exact hspec ▸ hr

/-- **`StorageRun.runActions`** (`MpiFftPlan::execute_into`): out-of-place same-type runs step
`run_action` through `OutOfPlaceRouteExec`, exposing every value-computing stage and transpose
kernel (`fold_len`, `fold_strides`, `fft_stage_op`, `effective_kind`, `fused_copy`,
`fused_copy_block`, `region_spatial_len`, `peer_transfer_slice`, `batch_block_bounds`,
`copy_region`, `select_slab_split`, `packed_walk_strides`, `slab_walk`) and deriving `runActions`
and `Holds`. -/
theorem execute_into_runActions_final {N M : ℕ} (p : Plan N) (bound : Fin N → Option R2rKind)
    (P : Pencil N M) (cur last : StageLayout N M) (legs : List (Leg N M))
    (hch : LegChain cur legs last)
    (hok : ∀ l ∈ legs, LegOk P p.full (stageFor p bound .forward) (stageFor p bound .inverse) l)
    (d : ApiDir) (stage_count : Std.Usize) (b : (Fin M → ℕ) → ℕ → ℂ) :
    (stage_count.val = 0 → ∀ step : Std.Usize,
      run_action stage_count (decide (d = .inverse)) step = ok (.Err .PreparationFailed)) ∧
    (stage_count.val = legs.length →
      (0 < stage_count.val → ∀ step : Std.Usize, stage_count.val ≤ step.val / 2 →
        run_action stage_count (decide (d = .inverse)) step = ok (.Err .LengthMismatch)) ∧
      (∀ (step : Std.Usize) (hstep : step.val < 2 * legs.length),
        ∃ act, run_action stage_count (decide (d = .inverse)) step = ok (.Ok act) ∧
          decodeRankOp P (stageFor p bound d) legs d act =
            some ((dirActions P (stageFor p bound d) legs d)[step.val]'(by
              rw [dirActions_length]; exact hstep))) ∧
      (2 * legs.length ≤ Usize.max →
        let P0 := onGrid P (startLayout cur last d)
        let Pend := finalPencil P0 (dirActions P (stageFor p bound d) legs d)
        ∀ (dstBefore srcBufs dstBufs : (Fin M → ℕ) → List ℂ),
          (∀ c, P0.Valid c → (P0.layout c).localLen * p.extra.prod ≤ (srcBufs c).length ∧
            ∀ slot < (P0.layout c).localLen * p.extra.prod, (srcBufs c)[slot]? = some (b c slot)) →
          OutOfPlaceRouteExec
            ⟨⟨fused_copy, fused_copy_block, peer_transfer_slice, batch_block_bounds, copy_region,
              select_slab_split, packed_walk_strides, slab_walk⟩, region_spatial_len⟩
            ⟨⟨fold_len, fold_is_empty, fold_strides, fft_stage_op⟩, effective_kind⟩
            p bound P legs d stage_count dstBefore srcBufs dstBufs →
          (∀ c, Pend.Valid c → (Pend.layout c).localLen * p.extra.prod ≤ (dstBufs c).length ∧
            ∀ slot < (Pend.layout c).localLen * p.extra.prod,
              (dstBufs c)[slot]? =
                some (runActions p.full p.extra.prod P0
                  (dirActions P (stageFor p bound d) legs d) b c slot)) ∧
          (∀ (x : ℕ → Field N), Holds P0 p.extra.prod b x →
            Holds Pend p.extra.prod
              (runActions p.full p.extra.prod P0 (dirActions P (stageFor p bound d) legs d) b)
              (fun e => executeStages p.full
                (stagesOf (dirActions P (stageFor p bound d) legs d)) (x e))))) := by
  have herr := run_action_errors P (stageFor p bound d) legs d stage_count
  refine ⟨herr.1, fun hlen => ⟨(herr.2 hlen).1, (herr.2 hlen).2,
    fun hfit dstBefore srcBufs dstBufs hsrc hexec => ⟨
      outOfPlaceRouteExec_eq_runActions p bound P cur last legs hch hok d stage_count hlen hfit
        dstBefore srcBufs dstBufs b hsrc hexec,
      fun x hb => runActions_holds p.full p.extra.prod _ _ (by
        have hokd := dirActions_ok P p.full (stageFor p bound .forward) (stageFor p bound .inverse)
          cur last legs hch hok d
        cases d <;> exact hokd) b x hb⟩⟩⟩

/-- **`StorageRun.runActions`** (`MpiFftPlan::run_in_place`): in-place same-type runs step
`run_action` through `0 .. 2 * legs.length`, exposing every in-place value-computing kernel
(`fold_len`, `fold_strides`, `fft_stage_op`, `effective_kind`, `fused_copy`, `fused_copy_block`,
`peer_transfer_slice`, `batch_block_bounds`, `copy_region`, `select_slab_split`,
`packed_walk_strides`, `slab_walk`) and deriving `runActions` and `Holds`. -/
theorem run_in_place_runActions_final {N M : ℕ} (p : Plan N) (bound : Fin N → Option R2rKind)
    (P : Pencil N M) (cur last : StageLayout N M) (legs : List (Leg N M))
    (hch : LegChain cur legs last)
    (hok : ∀ l ∈ legs, LegOk P p.full (stageFor p bound .forward) (stageFor p bound .inverse) l)
    (d : ApiDir) (stage_count : Std.Usize) (b : (Fin M → ℕ) → ℕ → ℂ) :
    (stage_count.val = 0 → ∀ step : Std.Usize,
      run_action stage_count (decide (d = .inverse)) step = ok (.Err .PreparationFailed)) ∧
    (stage_count.val = legs.length →
      (0 < stage_count.val → ∀ step : Std.Usize, stage_count.val ≤ step.val / 2 →
        run_action stage_count (decide (d = .inverse)) step = ok (.Err .LengthMismatch)) ∧
      (∀ (step : Std.Usize) (hstep : step.val < 2 * legs.length),
        ∃ act, run_action stage_count (decide (d = .inverse)) step = ok (.Ok act) ∧
          decodeRankOp P (stageFor p bound d) legs d act =
            some ((dirActions P (stageFor p bound d) legs d)[step.val]'(by
              rw [dirActions_length]; exact hstep))) ∧
      (2 * legs.length ≤ Usize.max →
        let P0 := onGrid P (startLayout cur last d)
        let Pend := finalPencil P0 (dirActions P (stageFor p bound d) legs d)
        ∀ (srcBufs dstBufs : (Fin M → ℕ) → List ℂ),
          (∀ c, P0.Valid c → (P0.layout c).localLen * p.extra.prod ≤ (srcBufs c).length ∧
            ∀ slot < (P0.layout c).localLen * p.extra.prod, (srcBufs c)[slot]? = some (b c slot)) →
          InPlaceRouteExec
            ⟨fused_copy, fused_copy_block, peer_transfer_slice, batch_block_bounds, copy_region,
             select_slab_split, packed_walk_strides, slab_walk⟩
            ⟨⟨fold_len, fold_is_empty, fold_strides, fft_stage_op⟩, effective_kind⟩
            p bound P legs d stage_count srcBufs dstBufs →
          (∀ c, Pend.Valid c → (Pend.layout c).localLen * p.extra.prod ≤ (dstBufs c).length ∧
            ∀ slot < (Pend.layout c).localLen * p.extra.prod,
              (dstBufs c)[slot]? =
                some (runActions p.full p.extra.prod P0
                  (dirActions P (stageFor p bound d) legs d) b c slot)) ∧
          (∀ (x : ℕ → Field N), Holds P0 p.extra.prod b x →
            Holds Pend p.extra.prod
              (runActions p.full p.extra.prod P0 (dirActions P (stageFor p bound d) legs d) b)
              (fun e => executeStages p.full
                (stagesOf (dirActions P (stageFor p bound d) legs d)) (x e))))) := by
  have herr := run_action_errors P (stageFor p bound d) legs d stage_count
  refine ⟨herr.1, fun hlen => ⟨(herr.2 hlen).1, (herr.2 hlen).2,
    fun hfit srcBufs dstBufs hsrc hexec => ?_⟩⟩
  have hfull := stepPrefixExec_gen_eq_runActions p bound P cur last legs hch hok d stage_count hlen
    hfit (ActionExecInPlace _ _ p bound P legs d)
    (fun tr bwd l beforeBufs afterBufs b' hl hprev hact => by
      obtain ⟨l', hl', hmove⟩ := hact
      obtain rfl : l' = l := Option.some.inj (hl'.symm.trans hl)
      exact moveStepInPlace_eq_moveBuf p.extra.prod _ _ beforeBufs afterBufs b' hprev hmove)
    (fun st l beforeBufs afterBufs b' hl hmem hprev hact => by
      obtain ⟨l', hl', hstage⟩ := hact
      have heql : l' = l := Option.some.inj (hl'.symm.trans hl)
      subst heql
      have hlo := hok l' hmem
      cases d with
      | forward =>
        exact stageStepSameType_eq_foldStage p bound .forward l'.axis p.extra.prod
          (onGrid P l'.before) (onGrid P l'.after) hlo.line hlo.fwdLens beforeBufs beforeBufs afterBufs
          b' hprev hstage
      | inverse =>
        exact stageStepSameType_eq_foldStage p bound .inverse l'.axis p.extra.prod
          (onGrid P l'.after) (onGrid P l'.before) hlo.line.symm hlo.invLens beforeBufs beforeBufs
          afterBufs b' hprev hstage)
    (2 * legs.length) le_rfl srcBufs dstBufs b hsrc hexec
  have htake : (dirActions P (stageFor p bound d) legs d).take (2 * legs.length) =
      dirActions P (stageFor p bound d) legs d :=
    List.take_of_length_le (by rw [dirActions_length])
  exact ⟨by simpa only [htake] using hfull,
    fun x hb => runActions_holds p.full p.extra.prod _ _ (by
      have hokd := dirActions_ok P p.full (stageFor p bound .forward) (stageFor p bound .inverse)
        cur last legs hch hok d
      cases d <;> exact hokd) b x hb⟩

/-- **`StorageRun.runActions`** (`real::execute_real`): real runs (`rfftn`, `irfftn`) select the
boundary stage index via `boundary_stage`, the operations via `fft_stage_op`, and every action via
`run_action`, exposing every real-route value kernel (`fold_len`, `fold_strides`, `fused_copy`,
`fused_copy_block`, `region_spatial_len`, `peer_transfer_slice`, `batch_block_bounds`,
`copy_region`, `select_slab_split`, `packed_walk_strides`, `slab_walk`). On C2R pre-boundary
rejection (`.rejected dst`), derives `dst = dstBefore` from `C2rPreSteps`; on completion
(`.completed dst`), derives `runActions` and `Holds`. -/
theorem execute_real_runActions_final {N M : ℕ} (p : Plan N) (bound : Fin N → Option R2rKind)
    (P : Pencil N M) (cur last : StageLayout N M) (legs : List (Leg N M))
    (hch : LegChain cur legs last)
    (hok : ∀ l ∈ legs, LegOk P p.full (stageFor p bound .forward) (stageFor p bound .inverse) l)
    (d : ApiDir) (o : UnifiedBuildRoute.Orientation) (r : Fin N) (norm : FftNorm)
    (ht : p.transform = match o with | .r2c => .r2c r norm | .c2r => .c2r r norm)
    (stage_count : Std.Usize) (b : (Fin M → ℕ) → ℕ → ℂ) :
    (stage_count.val = 0 →
      boundary_stage (realOrientation o) stage_count = ok (.Err .PreparationFailed) ∧
      ∀ step : Std.Usize,
        run_action stage_count (decide (d = .inverse)) step = ok (.Err .PreparationFailed)) ∧
    (stage_count.val = legs.length → 0 < stage_count.val →
      (∃ bidx, boundary_stage (realOrientation o) stage_count = ok (.Ok bidx) ∧
        bidx.val = boundaryIdx o stage_count.val) ∧
      (∀ a : Fin N, ∃ op,
        fft_stage_op (some (realOrientation o)) (decide (d = .inverse)) (decide (a = r)) = ok op ∧
        stageFor p bound d a = ⟨a, toStageOp p a op, fftScaleOf p norm (toMathDir op) a⟩) ∧
      (∀ step : Std.Usize, stage_count.val ≤ step.val / 2 →
        run_action stage_count (decide (d = .inverse)) step = ok (.Err .LengthMismatch)) ∧
      (∀ (step : Std.Usize) (hstep : step.val < 2 * legs.length),
        ∃ act, run_action stage_count (decide (d = .inverse)) step = ok (.Ok act) ∧
          decodeRankOp P (stageFor p bound d) legs d act =
            some ((dirActions P (stageFor p bound d) legs d)[step.val]'(by
              rw [dirActions_length]; exact hstep))) ∧
      (2 * legs.length ≤ Usize.max →
        let P0 := onGrid P (startLayout cur last d)
        let Pend := finalPencil P0 (dirActions P (stageFor p bound d) legs d)
        ∀ (dstBefore srcBufs : (Fin M → ℕ) → List ℂ) (out : RealExecOutcome M),
          (∀ c, P0.Valid c → (P0.layout c).localLen * p.extra.prod ≤ (srcBufs c).length ∧
            ∀ slot < (P0.layout c).localLen * p.extra.prod, (srcBufs c)[slot]? = some (b c slot)) →
          RealRouteExec
            ⟨⟨fused_copy, fused_copy_block, peer_transfer_slice, batch_block_bounds, copy_region,
              select_slab_split, packed_walk_strides, slab_walk⟩, region_spatial_len⟩
            ⟨fold_len, fold_is_empty, fold_strides, fft_stage_op⟩
            p P P0 legs d o stage_count dstBefore srcBufs out →
          match out with
          | .rejected okGate dst =>
            isC2rDir o d = true ∧ (∃ c, P0.Valid c ∧ okGate c = false) ∧ dst = dstBefore
          | .completed dst =>
            (∀ c, Pend.Valid c → (Pend.layout c).localLen * p.extra.prod ≤ (dst c).length ∧
              ∀ slot < (Pend.layout c).localLen * p.extra.prod,
                (dst c)[slot]? =
                  some (runActions p.full p.extra.prod P0
                    (dirActions P (stageFor p bound d) legs d) b c slot)) ∧
            (∀ (x : ℕ → Field N), Holds P0 p.extra.prod b x →
              Holds Pend p.extra.prod
                (runActions p.full p.extra.prod P0 (dirActions P (stageFor p bound d) legs d) b)
                (fun e => executeStages p.full
                  (stagesOf (dirActions P (stageFor p bound d) legs d)) (x e))))) := by
  have herr := run_action_errors P (stageFor p bound d) legs d stage_count
  obtain ⟨rb, hrb, hrb_spec⟩ := boundary_stage_spec (realOrientation o) stage_count
  refine ⟨fun h0 => ⟨by rw [ite_eq_left h0] at hrb_spec; exact hrb_spec ▸ hrb, herr.1 h0⟩,
    fun hlen hpos => ?_⟩
  rw [ite_eq_right (Nat.ne_of_gt hpos)] at hrb_spec
  obtain ⟨bidx, rfl, hbidx⟩ := hrb_spec
  refine ⟨⟨bidx, hrb, by cases o <;> simpa [realOrientation] using hbidx⟩, fun a => ?_,
    (herr.2 hlen).1 hpos, (herr.2 hlen).2, fun hfit dstBefore srcBufs out hsrc hexec => ?_⟩
  · obtain ⟨_, _, _, op, hop, -, hsf⟩ :=
      execute_real_stageFor_final p bound d a o r norm ht stage_count
    exact ⟨op, hop, hsf⟩
  · have hrun := realRouteExec_eq_runActions p bound P cur last legs hch hok d o stage_count hlen
      (by omega) hfit dstBefore srcBufs out b hsrc hexec
    cases out with
    | rejected okGate dst => exact hrun
    | completed dst =>
      exact ⟨hrun, fun x hb => runActions_holds p.full p.extra.prod _ _ (by
        have hokd := dirActions_ok P p.full (stageFor p bound .forward) (stageFor p bound .inverse)
          cur last legs hch hok d
        cases d <;> exact hokd) b x hb⟩

/-! ## `StorageRoute.{forwardInto, inverseInto}` -/

private lemma legsOf_length {N M : ℕ} (o : Option UnifiedBuildRoute.Orientation)
    (parts : RouteParts N M) :
    (legsOf o parts).length = parts.stages.length := by
  rcases parts with ⟨stages, init, real⟩
  cases o with
  | none => simp [legsOf]
  | some o =>
    cases o with
    | r2c => cases stages <;> simp [legsOf]
    | c2r =>
      cases h : stages.getLast? with
      | none =>
        have hnil : stages = [] := List.getLast?_eq_none_iff.mp h
        simp [legsOf, hnil]
      | some last =>
        have hne : stages ≠ [] := fun h0 => by simp [h0] at h
        have hpos : 0 < stages.length := List.length_pos_iff.mpr hne
        simp [legsOf, h]
        omega

private lemma onGrid_layoutOf_eq {N M : ℕ} (P : Pencil N M) :
    onGrid P (layoutOf P) = P := by
  unfold onGrid layoutOf
  rw [dite_eq_left P.dec_inj]

private lemma outputPencil_eq_onGrid_last {N M : ℕ} (p : Plan N) (P : Pencil N M)
    (parts : RouteParts N M) (last : StageLayout N M)
    (hch : LegChain (layoutOf P) (legsOf (orientationOf p.transform) parts) last) :
    outputPencil p P parts = onGrid P last := by
  unfold outputPencil
  congr 1
  generalize legsOf (orientationOf p.transform) parts = legs at hch ⊢
  generalize layoutOf P = cur at hch ⊢
  induction legs generalizing cur with
  | nil => exact hch
  | cons l rest ih => exact ih l.after hch.2

/-- **`StorageRoute.forwardInto`** (`same_type::MpiFftPlan::forward_into`): on every same-type
plan (`fftn`, `r2rn`, `dhtn`) with `RouteOk`, stepping `run_action` forward via
`OutOfPlaceRouteExec` (with all value kernels exposed) derives `forwardInto p kinds P parts b`. -/
theorem same_type_forward_into_forwardInto_final {N M : ℕ} [NeZero N]
    (p : Plan N) (kinds : List R2rKind) (P : Pencil N M) (parts : RouteParts N M)
    (last : StageLayout N M) (hrok : RouteOk p (bindKinds p.axes kinds) P parts last)
    (stage_count : Std.Usize) (b : (Fin M → ℕ) → ℕ → ℂ) :
    (stage_count.val = 0 → ∀ step : Std.Usize,
      run_action stage_count false step = ok (.Err .PreparationFailed)) ∧
    (stage_count.val = parts.stages.length →
      (0 < stage_count.val → ∀ step : Std.Usize, stage_count.val ≤ step.val / 2 →
        run_action stage_count false step = ok (.Err .LengthMismatch)) ∧
      (∀ (step : Std.Usize) (hstep : step.val < 2 * parts.stages.length),
        ∃ act, run_action stage_count false step = ok (.Ok act) ∧
          decodeRankOp P (stageFor p (bindKinds p.axes kinds) .forward)
              (legsOf (orientationOf p.transform) parts) .forward act =
            some ((forwardActions P (stageFor p (bindKinds p.axes kinds) .forward)
              (legsOf (orientationOf p.transform) parts))[step.val]'(by
                show step.val < (dirActions P _ _ .forward).length
                rw [dirActions_length, legsOf_length]; exact hstep))) ∧
      (2 * parts.stages.length ≤ Usize.max →
        let Q := outputPencil p P parts
        ∀ (dstBefore srcBufs dstBufs : (Fin M → ℕ) → List ℂ),
          (∀ c, P.Valid c → (P.layout c).localLen * p.extra.prod ≤ (srcBufs c).length ∧
            ∀ slot < (P.layout c).localLen * p.extra.prod, (srcBufs c)[slot]? = some (b c slot)) →
          OutOfPlaceRouteExec
            ⟨⟨fused_copy, fused_copy_block, peer_transfer_slice, batch_block_bounds, copy_region,
              select_slab_split, packed_walk_strides, slab_walk⟩, region_spatial_len⟩
            ⟨⟨fold_len, fold_is_empty, fold_strides, fft_stage_op⟩, effective_kind⟩
            p (bindKinds p.axes kinds) P (legsOf (orientationOf p.transform) parts) .forward
            stage_count dstBefore srcBufs dstBufs →
          ∀ c, Q.Valid c → (Q.layout c).localLen * p.extra.prod ≤ (dstBufs c).length ∧
            ∀ slot < (Q.layout c).localLen * p.extra.prod,
              (dstBufs c)[slot]? = some (forwardInto p kinds P parts b c slot))) := by
  have h := execute_into_runActions_final p (bindKinds p.axes kinds) P (layoutOf P) last
    (legsOf (orientationOf p.transform) parts) hrok.chain hrok.legs .forward stage_count b
  refine ⟨h.1, fun hlen => ?_⟩
  have hlen' : stage_count.val = (legsOf (orientationOf p.transform) parts).length := by
    rw [legsOf_length]; exact hlen
  obtain ⟨hoor, hstep, hderiv⟩ := h.2 hlen'
  refine ⟨hoor, fun step hst => hstep step (by rw [legsOf_length]; exact hst),
    fun hfit dstBefore srcBufs dstBufs hsrc hexec => ?_⟩
  have hfit' : 2 * (legsOf (orientationOf p.transform) parts).length ≤ Usize.max := by
    rw [legsOf_length]; exact hfit
  have hP0 : onGrid P (layoutOf P) = P := onGrid_layoutOf_eq P
  have hPend : finalPencil (onGrid P (layoutOf P))
      (dirActions P (stageFor p (bindKinds p.axes kinds) .forward)
        (legsOf (orientationOf p.transform) parts) .forward) = outputPencil p P parts := by
    have hfp := finalPencil_dirActions P (stageFor p (bindKinds p.axes kinds) .forward)
      (layoutOf P) last (legsOf (orientationOf p.transform) parts) hrok.chain .forward
    simpa only [startLayout_forward, ← outputPencil_eq_onGrid_last p P parts last hrok.chain] using hfp
  have hres := (hderiv hfit' dstBefore srcBufs dstBufs
    (by simpa only [startLayout_forward, hP0] using hsrc) hexec).1
  have hPend' : finalPencil P
      (forwardActions P (stageFor p (bindKinds p.axes kinds) .forward)
        (legsOf (orientationOf p.transform) parts)) = outputPencil p P parts := by
    simpa only [hP0, dirActions] using hPend
  simpa only [startLayout_forward, hP0, dirActions, hPend', forwardInto] using hres

/-- **`StorageRoute.inverseInto`** (`same_type::MpiFftPlan::inverse_into`): on every same-type
plan (`fftn`, `r2rn`, `dhtn`) with `RouteOk`, stepping `run_action` in reverse via
`OutOfPlaceRouteExec` (with all value kernels exposed) derives
`inverseInto p kinds P (outputPencil p P parts) parts b`. -/
theorem same_type_inverse_into_inverseInto_final {N M : ℕ} [NeZero N]
    (p : Plan N) (kinds : List R2rKind) (P : Pencil N M) (parts : RouteParts N M)
    (last : StageLayout N M) (hrok : RouteOk p (bindKinds p.axes kinds) P parts last)
    (stage_count : Std.Usize) (b : (Fin M → ℕ) → ℕ → ℂ) :
    (stage_count.val = 0 → ∀ step : Std.Usize,
      run_action stage_count true step = ok (.Err .PreparationFailed)) ∧
    (stage_count.val = parts.stages.length →
      (0 < stage_count.val → ∀ step : Std.Usize, stage_count.val ≤ step.val / 2 →
        run_action stage_count true step = ok (.Err .LengthMismatch)) ∧
      (∀ (step : Std.Usize) (hstep : step.val < 2 * parts.stages.length),
        ∃ act, run_action stage_count true step = ok (.Ok act) ∧
          decodeRankOp P (stageFor p (bindKinds p.axes kinds) .inverse)
              (legsOf (orientationOf p.transform) parts) .inverse act =
            some ((inverseActions P (stageFor p (bindKinds p.axes kinds) .inverse)
              (legsOf (orientationOf p.transform) parts))[step.val]'(by
                show step.val < (dirActions P _ _ .inverse).length
                rw [dirActions_length, legsOf_length]; exact hstep))) ∧
      (2 * parts.stages.length ≤ Usize.max →
        let Q := outputPencil p P parts
        ∀ (dstBefore srcBufs dstBufs : (Fin M → ℕ) → List ℂ),
          (∀ c, Q.Valid c → (Q.layout c).localLen * p.extra.prod ≤ (srcBufs c).length ∧
            ∀ slot < (Q.layout c).localLen * p.extra.prod, (srcBufs c)[slot]? = some (b c slot)) →
          OutOfPlaceRouteExec
            ⟨⟨fused_copy, fused_copy_block, peer_transfer_slice, batch_block_bounds, copy_region,
              select_slab_split, packed_walk_strides, slab_walk⟩, region_spatial_len⟩
            ⟨⟨fold_len, fold_is_empty, fold_strides, fft_stage_op⟩, effective_kind⟩
            p (bindKinds p.axes kinds) P (legsOf (orientationOf p.transform) parts) .inverse
            stage_count dstBefore srcBufs dstBufs →
          ∀ c, P.Valid c → (P.layout c).localLen * p.extra.prod ≤ (dstBufs c).length ∧
            ∀ slot < (P.layout c).localLen * p.extra.prod,
              (dstBufs c)[slot]? = some (inverseInto p kinds P Q parts b c slot))) := by
  have h := execute_into_runActions_final p (bindKinds p.axes kinds) P (layoutOf P) last
    (legsOf (orientationOf p.transform) parts) hrok.chain hrok.legs .inverse stage_count b
  refine ⟨h.1, fun hlen => ?_⟩
  have hlen' : stage_count.val = (legsOf (orientationOf p.transform) parts).length := by
    rw [legsOf_length]; exact hlen
  obtain ⟨hoor, hstep, hderiv⟩ := h.2 hlen'
  refine ⟨hoor, fun step hst => hstep step (by rw [legsOf_length]; exact hst),
    fun hfit dstBefore srcBufs dstBufs hsrc hexec => ?_⟩
  have hfit' : 2 * (legsOf (orientationOf p.transform) parts).length ≤ Usize.max := by
    rw [legsOf_length]; exact hfit
  have hQ : outputPencil p P parts = onGrid P last :=
    outputPencil_eq_onGrid_last p P parts last hrok.chain
  have hPend : finalPencil (onGrid P last)
      (dirActions P (stageFor p (bindKinds p.axes kinds) .inverse)
        (legsOf (orientationOf p.transform) parts) .inverse) = P := by
    have hfp := finalPencil_dirActions P (stageFor p (bindKinds p.axes kinds) .inverse)
      (layoutOf P) last (legsOf (orientationOf p.transform) parts) hrok.chain .inverse
    simpa only [startLayout_inverse, onGrid_layoutOf_eq] using hfp
  have hres := (hderiv hfit' dstBefore srcBufs dstBufs
    (by simpa only [startLayout_inverse, ← hQ] using hsrc) hexec).1
  have hPend' : finalPencil (outputPencil p P parts)
      (inverseActions P (stageFor p (bindKinds p.axes kinds) .inverse)
        (legsOf (orientationOf p.transform) parts)) = P := by
    simpa only [← hQ, dirActions] using hPend
  simpa only [startLayout_inverse, ← hQ, dirActions, hPend', inverseInto] using hres

/-- **`StorageRoute.forwardInto`** (`real::MpiFftPlan::forward_into`): on every real plan (`rfftn`
or `irfftn`) with `RouteOk`, `RealRouteExec` (with all real value kernels exposed) derives
destination preservation on C2R pre-boundary rejection (`.rejected dst`) and derives
`forwardInto p kinds P parts b` on completion (`.completed dst`). -/
theorem real_forward_into_forwardInto_final {N M : ℕ} [NeZero N]
    (p : Plan N) (kinds : List R2rKind) (P : Pencil N M) (parts : RouteParts N M)
    (last : StageLayout N M) (hrok : RouteOk p (bindKinds p.axes kinds) P parts last)
    (o : UnifiedBuildRoute.Orientation) (r : Fin N) (norm : FftNorm)
    (ht : p.transform = match o with | .r2c => .r2c r norm | .c2r => .c2r r norm)
    (stage_count : Std.Usize) (b : (Fin M → ℕ) → ℕ → ℂ) :
    (stage_count.val = 0 →
      boundary_stage (realOrientation o) stage_count = ok (.Err .PreparationFailed) ∧
      ∀ step : Std.Usize,
        run_action stage_count false step = ok (.Err .PreparationFailed)) ∧
    (stage_count.val = parts.stages.length → 0 < stage_count.val →
      (∃ bidx, boundary_stage (realOrientation o) stage_count = ok (.Ok bidx) ∧
        bidx.val = boundaryIdx o stage_count.val) ∧
      (∀ a : Fin N, ∃ op,
        fft_stage_op (some (realOrientation o)) false (decide (a = r)) = ok op ∧
        stageFor p (bindKinds p.axes kinds) .forward a =
          ⟨a, toStageOp p a op, fftScaleOf p norm (toMathDir op) a⟩) ∧
      (∀ step : Std.Usize, stage_count.val ≤ step.val / 2 →
        run_action stage_count false step = ok (.Err .LengthMismatch)) ∧
      (∀ (step : Std.Usize) (hstep : step.val < 2 * parts.stages.length),
        ∃ act, run_action stage_count false step = ok (.Ok act) ∧
          decodeRankOp P (stageFor p (bindKinds p.axes kinds) .forward)
              (legsOf (orientationOf p.transform) parts) .forward act =
            some ((forwardActions P (stageFor p (bindKinds p.axes kinds) .forward)
              (legsOf (orientationOf p.transform) parts))[step.val]'(by
                show step.val < (dirActions P _ _ .forward).length
                rw [dirActions_length, legsOf_length]; exact hstep))) ∧
      (2 * parts.stages.length ≤ Usize.max →
        let Q := outputPencil p P parts
        ∀ (dstBefore srcBufs : (Fin M → ℕ) → List ℂ) (out : RealExecOutcome M),
          (∀ c, P.Valid c → (P.layout c).localLen * p.extra.prod ≤ (srcBufs c).length ∧
            ∀ slot < (P.layout c).localLen * p.extra.prod, (srcBufs c)[slot]? = some (b c slot)) →
          RealRouteExec
            ⟨⟨fused_copy, fused_copy_block, peer_transfer_slice, batch_block_bounds, copy_region,
              select_slab_split, packed_walk_strides, slab_walk⟩, region_spatial_len⟩
            ⟨fold_len, fold_is_empty, fold_strides, fft_stage_op⟩
            p P P (legsOf (orientationOf p.transform) parts) .forward o stage_count
            dstBefore srcBufs out →
          match out with
          | .rejected okGate dst =>
            isC2rDir o .forward = true ∧ (∃ c, P.Valid c ∧ okGate c = false) ∧ dst = dstBefore
          | .completed dst =>
            ∀ c, Q.Valid c → (Q.layout c).localLen * p.extra.prod ≤ (dst c).length ∧
              ∀ slot < (Q.layout c).localLen * p.extra.prod,
                (dst c)[slot]? = some (forwardInto p kinds P parts b c slot))) := by
  have h := execute_real_runActions_final p (bindKinds p.axes kinds) P (layoutOf P) last
    (legsOf (orientationOf p.transform) parts) hrok.chain hrok.legs .forward o r norm ht stage_count b
  refine ⟨h.1, fun hlen hpos => ?_⟩
  have hlen' : stage_count.val = (legsOf (orientationOf p.transform) parts).length := by
    rw [legsOf_length]; exact hlen
  obtain ⟨hb, hop, hoor, hstep, hderiv⟩ := h.2 hlen' hpos
  refine ⟨hb, hop, hoor, fun step hst => hstep step (by rw [legsOf_length]; exact hst),
    fun hfit dstBefore srcBufs out hsrc hexec => ?_⟩
  have hfit' : 2 * (legsOf (orientationOf p.transform) parts).length ≤ Usize.max := by
    rw [legsOf_length]; exact hfit
  have hP0 : onGrid P (layoutOf P) = P := onGrid_layoutOf_eq P
  have hPend : finalPencil (onGrid P (layoutOf P))
      (dirActions P (stageFor p (bindKinds p.axes kinds) .forward)
        (legsOf (orientationOf p.transform) parts) .forward) = outputPencil p P parts := by
    have hfp := finalPencil_dirActions P (stageFor p (bindKinds p.axes kinds) .forward)
      (layoutOf P) last (legsOf (orientationOf p.transform) parts) hrok.chain .forward
    simpa only [startLayout_forward, ← outputPencil_eq_onGrid_last p P parts last hrok.chain] using hfp
  have hres := hderiv hfit' dstBefore srcBufs out
    (by simpa only [startLayout_forward, hP0] using hsrc)
    (by simpa only [startLayout_forward, hP0] using hexec)
  have hPend' : finalPencil P
      (forwardActions P (stageFor p (bindKinds p.axes kinds) .forward)
        (legsOf (orientationOf p.transform) parts)) = outputPencil p P parts := by
    simpa only [hP0, dirActions] using hPend
  cases out with
  | rejected okGate dst =>
    simpa only [startLayout_forward, hP0] using hres
  | completed dst =>
    simpa only [startLayout_forward, hP0, dirActions, hPend', forwardInto] using hres.1

/-- **`StorageRoute.inverseInto`** (`real::MpiFftPlan::inverse_into`): on every real plan (`rfftn`
or `irfftn`) with `RouteOk`, `RealRouteExec` (with all real value kernels exposed) derives
destination preservation on C2R pre-boundary rejection (`.rejected dst`) and derives
`inverseInto p kinds P (outputPencil p P parts) parts b` on completion (`.completed dst`). -/
theorem real_inverse_into_inverseInto_final {N M : ℕ} [NeZero N]
    (p : Plan N) (kinds : List R2rKind) (P : Pencil N M) (parts : RouteParts N M)
    (last : StageLayout N M) (hrok : RouteOk p (bindKinds p.axes kinds) P parts last)
    (o : UnifiedBuildRoute.Orientation) (r : Fin N) (norm : FftNorm)
    (ht : p.transform = match o with | .r2c => .r2c r norm | .c2r => .c2r r norm)
    (stage_count : Std.Usize) (b : (Fin M → ℕ) → ℕ → ℂ) :
    (stage_count.val = 0 →
      boundary_stage (realOrientation o) stage_count = ok (.Err .PreparationFailed) ∧
      ∀ step : Std.Usize,
        run_action stage_count true step = ok (.Err .PreparationFailed)) ∧
    (stage_count.val = parts.stages.length → 0 < stage_count.val →
      (∃ bidx, boundary_stage (realOrientation o) stage_count = ok (.Ok bidx) ∧
        bidx.val = boundaryIdx o stage_count.val) ∧
      (∀ a : Fin N, ∃ op,
        fft_stage_op (some (realOrientation o)) true (decide (a = r)) = ok op ∧
        stageFor p (bindKinds p.axes kinds) .inverse a =
          ⟨a, toStageOp p a op, fftScaleOf p norm (toMathDir op) a⟩) ∧
      (∀ step : Std.Usize, stage_count.val ≤ step.val / 2 →
        run_action stage_count true step = ok (.Err .LengthMismatch)) ∧
      (∀ (step : Std.Usize) (hstep : step.val < 2 * parts.stages.length),
        ∃ act, run_action stage_count true step = ok (.Ok act) ∧
          decodeRankOp P (stageFor p (bindKinds p.axes kinds) .inverse)
              (legsOf (orientationOf p.transform) parts) .inverse act =
            some ((inverseActions P (stageFor p (bindKinds p.axes kinds) .inverse)
              (legsOf (orientationOf p.transform) parts))[step.val]'(by
                show step.val < (dirActions P _ _ .inverse).length
                rw [dirActions_length, legsOf_length]; exact hstep))) ∧
      (2 * parts.stages.length ≤ Usize.max →
        let Q := outputPencil p P parts
        ∀ (dstBefore srcBufs : (Fin M → ℕ) → List ℂ) (out : RealExecOutcome M),
          (∀ c, Q.Valid c → (Q.layout c).localLen * p.extra.prod ≤ (srcBufs c).length ∧
            ∀ slot < (Q.layout c).localLen * p.extra.prod, (srcBufs c)[slot]? = some (b c slot)) →
          RealRouteExec
            ⟨⟨fused_copy, fused_copy_block, peer_transfer_slice, batch_block_bounds, copy_region,
              select_slab_split, packed_walk_strides, slab_walk⟩, region_spatial_len⟩
            ⟨fold_len, fold_is_empty, fold_strides, fft_stage_op⟩
            p P Q (legsOf (orientationOf p.transform) parts) .inverse o stage_count
            dstBefore srcBufs out →
          match out with
          | .rejected okGate dst =>
            isC2rDir o .inverse = true ∧ (∃ c, Q.Valid c ∧ okGate c = false) ∧ dst = dstBefore
          | .completed dst =>
            ∀ c, P.Valid c → (P.layout c).localLen * p.extra.prod ≤ (dst c).length ∧
              ∀ slot < (P.layout c).localLen * p.extra.prod,
                (dst c)[slot]? = some (inverseInto p kinds P Q parts b c slot))) := by
  have h := execute_real_runActions_final p (bindKinds p.axes kinds) P (layoutOf P) last
    (legsOf (orientationOf p.transform) parts) hrok.chain hrok.legs .inverse o r norm ht stage_count b
  refine ⟨h.1, fun hlen hpos => ?_⟩
  have hlen' : stage_count.val = (legsOf (orientationOf p.transform) parts).length := by
    rw [legsOf_length]; exact hlen
  obtain ⟨hb, hop, hoor, hstep, hderiv⟩ := h.2 hlen' hpos
  refine ⟨hb, hop, hoor, fun step hst => hstep step (by rw [legsOf_length]; exact hst),
    fun hfit dstBefore srcBufs out hsrc hexec => ?_⟩
  have hfit' : 2 * (legsOf (orientationOf p.transform) parts).length ≤ Usize.max := by
    rw [legsOf_length]; exact hfit
  have hQ : outputPencil p P parts = onGrid P last :=
    outputPencil_eq_onGrid_last p P parts last hrok.chain
  have hPend : finalPencil (onGrid P last)
      (dirActions P (stageFor p (bindKinds p.axes kinds) .inverse)
        (legsOf (orientationOf p.transform) parts) .inverse) = P := by
    have hfp := finalPencil_dirActions P (stageFor p (bindKinds p.axes kinds) .inverse)
      (layoutOf P) last (legsOf (orientationOf p.transform) parts) hrok.chain .inverse
    simpa only [startLayout_inverse, onGrid_layoutOf_eq] using hfp
  have hres := hderiv hfit' dstBefore srcBufs out
    (by simpa only [startLayout_inverse, ← hQ] using hsrc)
    (by simpa only [startLayout_inverse, ← hQ] using hexec)
  have hPend' : finalPencil (outputPencil p P parts)
      (inverseActions P (stageFor p (bindKinds p.axes kinds) .inverse)
        (legsOf (orientationOf p.transform) parts)) = P := by
    simpa only [← hQ, dirActions] using hPend
  cases out with
  | rejected okGate dst =>
    simpa only [startLayout_inverse, ← hQ] using hres
  | completed dst =>
    simpa only [startLayout_inverse, ← hQ, dirActions, hPend', inverseInto] using hres.1

/-! ## `FftCollectionProtocol.Values.Built.result` -/

private lemma built_routeOk {N M n : ℕ} [NeZero N] (v : Built N M n) :
    ∃ last, RouteOk v.plan (bindKinds v.plan.axes v.kinds) v.input v.parts last := by
  obtain ⟨parts, last, hrun, hrok⟩ := route_exists v.plan v.listed v.shape v.kinds v.request
    v.gridRank.2 v.input v.canonical v.inputShape v.permuteDims
  obtain rfl : v.parts = parts := Option.some.inj (v.built.symm.trans hrun)
  exact ⟨last, hrok⟩

private lemma built_pencil_valid {N M n : ℕ} [NeZero N] (v : Built N M n) (d : ApiDir)
    (r : Fin n) : (v.pencil d).Valid (v.rank r).val := by
  cases d with
  | forward => exact (v.rank r).property
  | inverse =>
    obtain ⟨last, hrok⟩ := built_routeOk v
    have hQ : v.pencil .inverse = onGrid v.input last :=
      outputPencil_eq_onGrid_last v.plan v.input v.parts last hrok.chain
    have hparts : (onGrid v.input last).parts = v.input.parts := by
      unfold onGrid; split_ifs <;> rfl
    intro t
    rw [hQ, hparts]
    exact (v.rank r).property t

private lemma built_rankLen_eq {N M n : ℕ} [NeZero N] (v : Built N M n) (d : ApiDir)
    (r : Fin n) : rankLen (v.pencil d) (v.rank r).val = ((v.pencil d).layout (v.rank r).val).localLen := by
  classical
  unfold rankLen
  rw [ite_eq_left (built_pencil_valid v d r)]

private lemma built_result_from_exec {N M n : ℕ} [NeZero N] (v : Built N M n) (d : ApiDir)
    (b : Fin n → ℕ → ℂ) (r : Fin n) (dst_buf : List ℂ)
    (hlen : rankLen (v.pencil d.flip) (v.rank r).val * v.plan.extra.prod ≤ dst_buf.length)
    (hvals : ∀ k < rankLen (v.pencil d.flip) (v.rank r).val * v.plan.extra.prod,
      dst_buf[k]? = some (v.exec d (v.gather b) (v.rank r).val k)) :
    let len := rankLen (v.pencil d.flip) (v.rank r).val * v.plan.extra.prod
    len ≤ dst_buf.length ∧
    (∀ k < len, dst_buf[k]? = some (v.result d b r k)) ∧
    (∀ k, len ≤ k → v.result d b r k = 0) ∧
    (∀ X, v.Stored d b X → ∀ k < len,
      dst_buf[k]? = some (v.slice d.flip r (fun e => globalTransform v.plan d (X e)) k)) := by
  refine ⟨hlen, fun k hk => ?_, fun k hk => ?_, fun X hX k hk => ?_⟩
  · rw [hvals k hk]; unfold Built.result; rw [ite_eq_left hk]
  · unfold Built.result; rw [ite_eq_right (Nat.not_lt.mpr hk)]
  · rw [hvals k hk, ← result_eq_slice v d b X hX r]; unfold Built.result; rw [ite_eq_left hk]

/-- **`Values.Built.result`** (`same_type::MpiFftPlan::forward_into`): on a built same-type plan,
`OutOfPlaceRouteExec` (with all value kernels exposed) derives rank `r`'s finite output slice
matching `v.result .forward b r` and `v.slice .inverse r (globalTransform v.plan .forward (X e))`. -/
theorem same_type_forward_into_built_result_final {N M n : ℕ} [NeZero N] (v : Built N M n)
    (stage_count : Std.Usize) (b : Fin n → ℕ → ℂ) (r : Fin n) :
    (stage_count.val = 0 → ∀ step : Std.Usize,
      run_action stage_count false step = ok (.Err .PreparationFailed)) ∧
    (stage_count.val = v.parts.stages.length →
      (0 < stage_count.val → ∀ step : Std.Usize, stage_count.val ≤ step.val / 2 →
        run_action stage_count false step = ok (.Err .LengthMismatch)) ∧
      (∀ (step : Std.Usize) (hstep : step.val < 2 * v.parts.stages.length),
        ∃ act, run_action stage_count false step = ok (.Ok act) ∧
          decodeRankOp v.input (stageFor v.plan (bindKinds v.plan.axes v.kinds) .forward)
              (legsOf (orientationOf v.plan.transform) v.parts) .forward act =
            some ((forwardActions v.input (stageFor v.plan (bindKinds v.plan.axes v.kinds) .forward)
              (legsOf (orientationOf v.plan.transform) v.parts))[step.val]'(by
                show step.val < (dirActions v.input _ _ .forward).length
                rw [dirActions_length, legsOf_length]; exact hstep))) ∧
      (2 * v.parts.stages.length ≤ Usize.max →
        ∀ (dstBefore srcBufs dstBufs : (Fin M → ℕ) → List ℂ),
          (∀ c, v.input.Valid c → (v.input.layout c).localLen * v.plan.extra.prod ≤ (srcBufs c).length ∧
            ∀ slot < (v.input.layout c).localLen * v.plan.extra.prod,
              (srcBufs c)[slot]? = some (v.gather b c slot)) →
          OutOfPlaceRouteExec
            ⟨⟨fused_copy, fused_copy_block, peer_transfer_slice, batch_block_bounds, copy_region,
              select_slab_split, packed_walk_strides, slab_walk⟩, region_spatial_len⟩
            ⟨⟨fold_len, fold_is_empty, fold_strides, fft_stage_op⟩, effective_kind⟩
            v.plan (bindKinds v.plan.axes v.kinds) v.input
            (legsOf (orientationOf v.plan.transform) v.parts) .forward stage_count
            dstBefore srcBufs dstBufs →
          let dst_buf := dstBufs (v.rank r).val
          let len := rankLen (v.pencil .inverse) (v.rank r).val * v.plan.extra.prod
          len ≤ dst_buf.length ∧
          (∀ k < len, dst_buf[k]? = some (v.result .forward b r k)) ∧
          (∀ k, len ≤ k → v.result .forward b r k = 0) ∧
          (∀ X, v.Stored .forward b X → ∀ k < len,
            dst_buf[k]? = some (v.slice .inverse r (fun e => globalTransform v.plan .forward (X e)) k)))) := by
  obtain ⟨last, hrok⟩ := built_routeOk v
  have hf := same_type_forward_into_forwardInto_final v.plan v.kinds v.input v.parts last hrok
    stage_count (v.gather b)
  refine ⟨hf.1, fun hlen => ?_⟩
  obtain ⟨hoor, hstep, hderiv⟩ := hf.2 hlen
  refine ⟨hoor, hstep, fun hfit dstBefore srcBufs dstBufs hsrc hexec => ?_⟩
  have hQ := hderiv hfit dstBefore srcBufs dstBufs hsrc hexec (v.rank r).val
    (built_pencil_valid v .inverse r)
  have hrl : rankLen (v.pencil .inverse) (v.rank r).val =
      ((outputPencil v.plan v.input v.parts).layout (v.rank r).val).localLen :=
    built_rankLen_eq v .inverse r
  exact built_result_from_exec v .forward b r (dstBufs (v.rank r).val)
    (by simpa only [ApiDir.flip, hrl] using hQ.1)
    (fun k hk => by
      simpa only [Built.exec, ApiDir.flip] using hQ.2 k (by simpa only [ApiDir.flip, hrl] using hk))

/-- **`Values.Built.result`** (`same_type::MpiFftPlan::inverse_into`): on a built same-type plan,
`OutOfPlaceRouteExec` (with all value kernels exposed) derives rank `r`'s finite output slice
matching `v.result .inverse b r` and `v.slice .forward r (globalTransform v.plan .inverse (X e))`. -/
theorem same_type_inverse_into_built_result_final {N M n : ℕ} [NeZero N] (v : Built N M n)
    (stage_count : Std.Usize) (b : Fin n → ℕ → ℂ) (r : Fin n) :
    (stage_count.val = 0 → ∀ step : Std.Usize,
      run_action stage_count true step = ok (.Err .PreparationFailed)) ∧
    (stage_count.val = v.parts.stages.length →
      (0 < stage_count.val → ∀ step : Std.Usize, stage_count.val ≤ step.val / 2 →
        run_action stage_count true step = ok (.Err .LengthMismatch)) ∧
      (∀ (step : Std.Usize) (hstep : step.val < 2 * v.parts.stages.length),
        ∃ act, run_action stage_count true step = ok (.Ok act) ∧
          decodeRankOp v.input (stageFor v.plan (bindKinds v.plan.axes v.kinds) .inverse)
              (legsOf (orientationOf v.plan.transform) v.parts) .inverse act =
            some ((inverseActions v.input (stageFor v.plan (bindKinds v.plan.axes v.kinds) .inverse)
              (legsOf (orientationOf v.plan.transform) v.parts))[step.val]'(by
                show step.val < (dirActions v.input _ _ .inverse).length
                rw [dirActions_length, legsOf_length]; exact hstep))) ∧
      (2 * v.parts.stages.length ≤ Usize.max →
        ∀ (dstBefore srcBufs dstBufs : (Fin M → ℕ) → List ℂ),
          (∀ c, (v.pencil .inverse).Valid c →
            ((v.pencil .inverse).layout c).localLen * v.plan.extra.prod ≤ (srcBufs c).length ∧
            ∀ slot < ((v.pencil .inverse).layout c).localLen * v.plan.extra.prod,
              (srcBufs c)[slot]? = some (v.gather b c slot)) →
          OutOfPlaceRouteExec
            ⟨⟨fused_copy, fused_copy_block, peer_transfer_slice, batch_block_bounds, copy_region,
              select_slab_split, packed_walk_strides, slab_walk⟩, region_spatial_len⟩
            ⟨⟨fold_len, fold_is_empty, fold_strides, fft_stage_op⟩, effective_kind⟩
            v.plan (bindKinds v.plan.axes v.kinds) v.input
            (legsOf (orientationOf v.plan.transform) v.parts) .inverse stage_count
            dstBefore srcBufs dstBufs →
          let dst_buf := dstBufs (v.rank r).val
          let len := rankLen (v.pencil .forward) (v.rank r).val * v.plan.extra.prod
          len ≤ dst_buf.length ∧
          (∀ k < len, dst_buf[k]? = some (v.result .inverse b r k)) ∧
          (∀ k, len ≤ k → v.result .inverse b r k = 0) ∧
          (∀ X, v.Stored .inverse b X → ∀ k < len,
            dst_buf[k]? = some (v.slice .forward r (fun e => globalTransform v.plan .inverse (X e)) k)))) := by
  obtain ⟨last, hrok⟩ := built_routeOk v
  have hf := same_type_inverse_into_inverseInto_final v.plan v.kinds v.input v.parts last hrok
    stage_count (v.gather b)
  refine ⟨hf.1, fun hlen => ?_⟩
  obtain ⟨hoor, hstep, hderiv⟩ := hf.2 hlen
  refine ⟨hoor, hstep, fun hfit dstBefore srcBufs dstBufs hsrc hexec => ?_⟩
  have hP := hderiv hfit dstBefore srcBufs dstBufs hsrc hexec (v.rank r).val (v.rank r).property
  have hrl : rankLen (v.pencil .forward) (v.rank r).val = (v.input.layout (v.rank r).val).localLen :=
    built_rankLen_eq v .forward r
  exact built_result_from_exec v .inverse b r (dstBufs (v.rank r).val)
    (by simpa only [ApiDir.flip, hrl] using hP.1)
    (fun k hk => by
      simpa only [Built.exec, Built.pencil, ApiDir.flip] using hP.2 k (by simpa only [ApiDir.flip, hrl] using hk))

/-- **`Values.Built.result`** (`real::MpiFftPlan::forward_into`): on a built real plan (`rfftn`
or `irfftn`), `RealRouteExec` (with all real value kernels exposed) derives destination
preservation on C2R pre-boundary rejection (`.rejected dst`) and derives rank `r`'s finite output
slice matching `v.result .forward b r` on completion (`.completed dst`). -/
theorem real_forward_into_built_result_final {N M n : ℕ} [NeZero N] (v : Built N M n)
    (o : UnifiedBuildRoute.Orientation) (ax : Fin N) (norm : FftNorm)
    (ht : v.plan.transform = match o with | .r2c => .r2c ax norm | .c2r => .c2r ax norm)
    (stage_count : Std.Usize) (b : Fin n → ℕ → ℂ) (r : Fin n) :
    (stage_count.val = 0 →
      boundary_stage (realOrientation o) stage_count = ok (.Err .PreparationFailed) ∧
      ∀ step : Std.Usize,
        run_action stage_count false step = ok (.Err .PreparationFailed)) ∧
    (stage_count.val = v.parts.stages.length → 0 < stage_count.val →
      (∃ bidx, boundary_stage (realOrientation o) stage_count = ok (.Ok bidx) ∧
        bidx.val = boundaryIdx o stage_count.val) ∧
      (∀ a : Fin N, ∃ op,
        fft_stage_op (some (realOrientation o)) false (decide (a = ax)) = ok op ∧
        stageFor v.plan (bindKinds v.plan.axes v.kinds) .forward a =
          ⟨a, toStageOp v.plan a op, fftScaleOf v.plan norm (toMathDir op) a⟩) ∧
      (∀ step : Std.Usize, stage_count.val ≤ step.val / 2 →
        run_action stage_count false step = ok (.Err .LengthMismatch)) ∧
      (∀ (step : Std.Usize) (hstep : step.val < 2 * v.parts.stages.length),
        ∃ act, run_action stage_count false step = ok (.Ok act) ∧
          decodeRankOp v.input (stageFor v.plan (bindKinds v.plan.axes v.kinds) .forward)
              (legsOf (orientationOf v.plan.transform) v.parts) .forward act =
            some ((forwardActions v.input (stageFor v.plan (bindKinds v.plan.axes v.kinds) .forward)
              (legsOf (orientationOf v.plan.transform) v.parts))[step.val]'(by
                show step.val < (dirActions v.input _ _ .forward).length
                rw [dirActions_length, legsOf_length]; exact hstep))) ∧
      (2 * v.parts.stages.length ≤ Usize.max →
        ∀ (dstBefore srcBufs : (Fin M → ℕ) → List ℂ) (out : RealExecOutcome M),
          (∀ c, v.input.Valid c → (v.input.layout c).localLen * v.plan.extra.prod ≤ (srcBufs c).length ∧
            ∀ slot < (v.input.layout c).localLen * v.plan.extra.prod,
              (srcBufs c)[slot]? = some (v.gather b c slot)) →
          RealRouteExec
            ⟨⟨fused_copy, fused_copy_block, peer_transfer_slice, batch_block_bounds, copy_region,
              select_slab_split, packed_walk_strides, slab_walk⟩, region_spatial_len⟩
            ⟨fold_len, fold_is_empty, fold_strides, fft_stage_op⟩
            v.plan v.input v.input (legsOf (orientationOf v.plan.transform) v.parts) .forward o
            stage_count dstBefore srcBufs out →
          match out with
          | .rejected okGate dst =>
            isC2rDir o .forward = true ∧ (∃ c, v.input.Valid c ∧ okGate c = false) ∧
              dst = dstBefore
          | .completed dst =>
            let dst_buf := dst (v.rank r).val
            let len := rankLen (v.pencil .inverse) (v.rank r).val * v.plan.extra.prod
            len ≤ dst_buf.length ∧
            (∀ k < len, dst_buf[k]? = some (v.result .forward b r k)) ∧
            (∀ k, len ≤ k → v.result .forward b r k = 0) ∧
            (∀ X, v.Stored .forward b X → ∀ k < len,
              dst_buf[k]? = some (v.slice .inverse r (fun e => globalTransform v.plan .forward (X e)) k)))) := by
  obtain ⟨last, hrok⟩ := built_routeOk v
  have hf := real_forward_into_forwardInto_final v.plan v.kinds v.input v.parts last hrok o ax norm
    ht stage_count (v.gather b)
  refine ⟨hf.1, fun hlen hpos => ?_⟩
  obtain ⟨hb, hop, hoor, hstep, hderiv⟩ := hf.2 hlen hpos
  refine ⟨hb, hop, hoor, hstep, fun hfit dstBefore srcBufs out hsrc hexec => ?_⟩
  have hres := hderiv hfit dstBefore srcBufs out hsrc hexec
  cases out with
  | rejected okGate dst => exact hres
  | completed dst =>
    have hQ := hres (v.rank r).val (built_pencil_valid v .inverse r)
    have hrl : rankLen (v.pencil .inverse) (v.rank r).val =
        ((outputPencil v.plan v.input v.parts).layout (v.rank r).val).localLen :=
      built_rankLen_eq v .inverse r
    exact built_result_from_exec v .forward b r (dst (v.rank r).val)
      (by simpa only [ApiDir.flip, hrl] using hQ.1)
      (fun k hk => by
        simpa only [Built.exec, ApiDir.flip] using hQ.2 k (by simpa only [ApiDir.flip, hrl] using hk))

/-- **`Values.Built.result`** (`real::MpiFftPlan::inverse_into`): on a built real plan (`rfftn`
or `irfftn`), `RealRouteExec` (with all real value kernels exposed) derives destination
preservation on C2R pre-boundary rejection (`.rejected okGate dst`) and derives rank `r`'s finite
output slice matching `v.result .inverse b r` on completion (`.completed dst`). -/
theorem real_inverse_into_built_result_final {N M n : ℕ} [NeZero N] (v : Built N M n)
    (o : UnifiedBuildRoute.Orientation) (ax : Fin N) (norm : FftNorm)
    (ht : v.plan.transform = match o with | .r2c => .r2c ax norm | .c2r => .c2r ax norm)
    (stage_count : Std.Usize) (b : Fin n → ℕ → ℂ) (r : Fin n) :
    (stage_count.val = 0 →
      boundary_stage (realOrientation o) stage_count = ok (.Err .PreparationFailed) ∧
      ∀ step : Std.Usize,
        run_action stage_count true step = ok (.Err .PreparationFailed)) ∧
    (stage_count.val = v.parts.stages.length → 0 < stage_count.val →
      (∃ bidx, boundary_stage (realOrientation o) stage_count = ok (.Ok bidx) ∧
        bidx.val = boundaryIdx o stage_count.val) ∧
      (∀ a : Fin N, ∃ op,
        fft_stage_op (some (realOrientation o)) true (decide (a = ax)) = ok op ∧
        stageFor v.plan (bindKinds v.plan.axes v.kinds) .inverse a =
          ⟨a, toStageOp v.plan a op, fftScaleOf v.plan norm (toMathDir op) a⟩) ∧
      (∀ step : Std.Usize, stage_count.val ≤ step.val / 2 →
        run_action stage_count true step = ok (.Err .LengthMismatch)) ∧
      (∀ (step : Std.Usize) (hstep : step.val < 2 * v.parts.stages.length),
        ∃ act, run_action stage_count true step = ok (.Ok act) ∧
          decodeRankOp v.input (stageFor v.plan (bindKinds v.plan.axes v.kinds) .inverse)
              (legsOf (orientationOf v.plan.transform) v.parts) .inverse act =
            some ((inverseActions v.input (stageFor v.plan (bindKinds v.plan.axes v.kinds) .inverse)
              (legsOf (orientationOf v.plan.transform) v.parts))[step.val]'(by
                show step.val < (dirActions v.input _ _ .inverse).length
                rw [dirActions_length, legsOf_length]; exact hstep))) ∧
      (2 * v.parts.stages.length ≤ Usize.max →
        ∀ (dstBefore srcBufs : (Fin M → ℕ) → List ℂ) (out : RealExecOutcome M),
          (∀ c, (v.pencil .inverse).Valid c →
            ((v.pencil .inverse).layout c).localLen * v.plan.extra.prod ≤ (srcBufs c).length ∧
            ∀ slot < ((v.pencil .inverse).layout c).localLen * v.plan.extra.prod,
              (srcBufs c)[slot]? = some (v.gather b c slot)) →
          RealRouteExec
            ⟨⟨fused_copy, fused_copy_block, peer_transfer_slice, batch_block_bounds, copy_region,
              select_slab_split, packed_walk_strides, slab_walk⟩, region_spatial_len⟩
            ⟨fold_len, fold_is_empty, fold_strides, fft_stage_op⟩
            v.plan v.input (v.pencil .inverse) (legsOf (orientationOf v.plan.transform) v.parts)
            .inverse o stage_count dstBefore srcBufs out →
          match out with
          | .rejected okGate dst =>
            isC2rDir o .inverse = true ∧ (∃ c, (v.pencil .inverse).Valid c ∧ okGate c = false) ∧
              dst = dstBefore
          | .completed dst =>
            let dst_buf := dst (v.rank r).val
            let len := rankLen (v.pencil .forward) (v.rank r).val * v.plan.extra.prod
            len ≤ dst_buf.length ∧
            (∀ k < len, dst_buf[k]? = some (v.result .inverse b r k)) ∧
            (∀ k, len ≤ k → v.result .inverse b r k = 0) ∧
            (∀ X, v.Stored .inverse b X → ∀ k < len,
              dst_buf[k]? = some (v.slice .forward r (fun e => globalTransform v.plan .inverse (X e)) k)))) := by
  obtain ⟨last, hrok⟩ := built_routeOk v
  have hf := real_inverse_into_inverseInto_final v.plan v.kinds v.input v.parts last hrok o ax norm
    ht stage_count (v.gather b)
  refine ⟨hf.1, fun hlen hpos => ?_⟩
  obtain ⟨hb, hop, hoor, hstep, hderiv⟩ := hf.2 hlen hpos
  refine ⟨hb, hop, hoor, hstep, fun hfit dstBefore srcBufs out hsrc hexec => ?_⟩
  have hres := hderiv hfit dstBefore srcBufs out hsrc hexec
  cases out with
  | rejected okGate dst => exact hres
  | completed dst =>
    have hP := hres (v.rank r).val (v.rank r).property
    have hrl : rankLen (v.pencil .forward) (v.rank r).val =
        (v.input.layout (v.rank r).val).localLen :=
      built_rankLen_eq v .forward r
    exact built_result_from_exec v .inverse b r (dst (v.rank r).val)
      (by simpa only [ApiDir.flip, hrl] using hP.1)
      (fun k hk => by
        simpa only [Built.exec, Built.pencil, ApiDir.flip] using hP.2 k (by simpa only [ApiDir.flip, hrl] using hk))

/-! ## Composed `RouteExecution.executeRoute` finals (`execute_into`, `run_in_place`, `execute_real`) -/

private lemma stagesOf_forwardActions {N M : ℕ} (P : Pencil N M) (op : Fin N → ExecStage N)
    (legs : List (Leg N M)) :
    stagesOf (forwardActions P op legs) = (legs.map Leg.axis).map op := by
  induction legs with
  | nil => rfl
  | cons l rest ih =>
    simp only [forwardActions, List.flatMap_cons, List.cons_append, List.nil_append, stagesOf,
      List.map_cons]
    exact congrArg (op l.axis :: ·) ih

private lemma stagesOf_append_local {N M : ℕ} (xs ys : List (RankOp N M)) :
    stagesOf (xs ++ ys) = stagesOf xs ++ stagesOf ys := by
  induction xs with
  | nil => rfl
  | cons x xs ih => cases x <;> simp [stagesOf, ih]

private lemma stagesOf_inverseActions {N M : ℕ} (P : Pencil N M) (op : Fin N → ExecStage N)
    (legs : List (Leg N M)) :
    stagesOf (inverseActions P op legs) = (legs.map Leg.axis).reverse.map op := by
  induction legs with
  | nil => rfl
  | cons l rest ih =>
    have hsplit : inverseActions P op (l :: rest) =
        inverseActions P op rest ++ [.stage (onGrid P l.before) (op l.axis), .move (onGrid P l.source)] := by
      simp [inverseActions]
    rw [hsplit, stagesOf_append_local, ih]
    simp [stagesOf]

private lemma stagesOf_dirActions_eq_executeRoute {N M : ℕ} (P : Pencil N M) (p : Plan N)
    (bound : Fin N → Option R2rKind) (legs : List (Leg N M)) (d : ApiDir)
    (haxes : legs.map Leg.axis = planRoute p) (x : Field N) :
    executeStages p.full (stagesOf (dirActions P (stageFor p bound d) legs d)) x =
      executeRoute p bound d x := by
  unfold executeRoute
  cases d with
  | forward =>
    simp only [dirActions, stagesOf_forwardActions, haxes]
  | inverse =>
    simp only [dirActions, stagesOf_inverseActions, haxes]

private lemma slot_lt_localLen_mul {N M : ℕ} (P : Pencil N M) (c : Fin M → ℕ) (g : Coord N)
    (e E : ℕ) (hown : P.Owns g c) (he : e < E) :
    e * (P.layout c).localLen + (P.layout c).off g < (P.layout c).localLen * E := by
  have hoff : (P.layout c).off g < (P.layout c).localLen :=
    Layout.off_lt_localLen (P.layout c) g hown.2
  have h1 : (e + 1) * (P.layout c).localLen ≤ E * (P.layout c).localLen :=
    Nat.mul_le_mul_right _ (Nat.succ_le_of_lt he)
  rw [Nat.add_mul, Nat.one_mul] at h1
  have hcomm : E * (P.layout c).localLen = (P.layout c).localLen * E := Nat.mul_comm _ _
  omega

/-- **`RouteExecution.executeRoute`** (`MpiFftPlan::execute_into`): out-of-place same-type runs
(`fftn`, `r2rn`, `dhtn`) compose `OutOfPlaceRouteExec` (`run_action`, `fold_len`, `fold_is_empty`,
`fold_strides`, `fft_stage_op`, `effective_kind`, and all 6b2b2 transpose kernels) to derive every
owned output buffer slot `(dstBufs c)[e * localLen + off g]? = some (executeRoute p bound d (x e) g)`
directly from the executed stage and move steps. -/
theorem execute_into_executeRoute_final {N M : ℕ} (p : Plan N) (bound : Fin N → Option R2rKind)
    (P : Pencil N M) (cur last : StageLayout N M) (legs : List (Leg N M))
    (hch : LegChain cur legs last)
    (hok : ∀ l ∈ legs, LegOk P p.full (stageFor p bound .forward) (stageFor p bound .inverse) l)
    (haxes : legs.map Leg.axis = planRoute p)
    (d : ApiDir) (stage_count : Std.Usize) (b : (Fin M → ℕ) → ℕ → ℂ) (x : ℕ → Field N) :
    (stage_count.val = 0 → ∀ step : Std.Usize,
      run_action stage_count (decide (d = .inverse)) step = ok (.Err .PreparationFailed)) ∧
    (stage_count.val = legs.length →
      (0 < stage_count.val → ∀ step : Std.Usize, stage_count.val ≤ step.val / 2 →
        run_action stage_count (decide (d = .inverse)) step = ok (.Err .LengthMismatch)) ∧
      (∀ (step : Std.Usize) (hstep : step.val < 2 * legs.length),
        ∃ act, run_action stage_count (decide (d = .inverse)) step = ok (.Ok act) ∧
          decodeRankOp P (stageFor p bound d) legs d act =
            some ((dirActions P (stageFor p bound d) legs d)[step.val]'(by
              rw [dirActions_length]; exact hstep))) ∧
      (2 * legs.length ≤ Usize.max →
        let P0 := onGrid P (startLayout cur last d)
        let Pend := finalPencil P0 (dirActions P (stageFor p bound d) legs d)
        ∀ (dstBefore srcBufs dstBufs : (Fin M → ℕ) → List ℂ),
          (∀ c, P0.Valid c → (P0.layout c).localLen * p.extra.prod ≤ (srcBufs c).length ∧
            ∀ slot < (P0.layout c).localLen * p.extra.prod, (srcBufs c)[slot]? = some (b c slot)) →
          Holds P0 p.extra.prod b x →
          OutOfPlaceRouteExec
            ⟨⟨fused_copy, fused_copy_block, peer_transfer_slice, batch_block_bounds, copy_region,
              select_slab_split, packed_walk_strides, slab_walk⟩, region_spatial_len⟩
            ⟨⟨fold_len, fold_is_empty, fold_strides, fft_stage_op⟩, effective_kind⟩
            p bound P legs d stage_count dstBefore srcBufs dstBufs →
          ∀ c g e, Pend.Owns g c → e < p.extra.prod →
            let slot := e * (Pend.layout c).localLen + (Pend.layout c).off g
            slot < (dstBufs c).length ∧
            (dstBufs c)[slot]? = some (executeRoute p bound d (x e) g))) := by
  have h := execute_into_runActions_final p bound P cur last legs hch hok d stage_count b
  refine ⟨h.1, fun hlen => ?_⟩
  obtain ⟨hoor, hstep, hderiv⟩ := h.2 hlen
  refine ⟨hoor, hstep, fun hfit dstBefore srcBufs dstBufs hsrc hholds hexec c g e hown he => ?_⟩
  obtain ⟨hbuf, hpost⟩ := hderiv hfit dstBefore srcBufs dstBufs hsrc hexec
  have hslot := slot_lt_localLen_mul _ c g e p.extra.prod hown he
  obtain ⟨hlen_c, hval_c⟩ := hbuf c hown.1
  have hhold_c := hpost x hholds c g e hown he
  dsimp only at hhold_c
  rw [stagesOf_dirActions_eq_executeRoute P p bound legs d haxes (x e)] at hhold_c
  exact ⟨lt_of_lt_of_le hslot hlen_c, (hval_c _ hslot).trans (congrArg some hhold_c)⟩

/-- **`RouteExecution.executeRoute`** (`MpiFftPlan::run_in_place`): in-place same-type runs
(`fftn`, `r2rn`, `dhtn`) compose `InPlaceRouteExec` (`run_action`, `fold_len`, `fold_is_empty`,
`fold_strides`, `fft_stage_op`, `effective_kind`, and all in-place 6b2b2 transpose kernels) to
derive every owned output buffer slot `(dstBufs c)[e * localLen + off g]? = some (executeRoute p bound d (x e) g)`
directly from the executed stage and move steps. -/
theorem run_in_place_executeRoute_final {N M : ℕ} (p : Plan N) (bound : Fin N → Option R2rKind)
    (P : Pencil N M) (cur last : StageLayout N M) (legs : List (Leg N M))
    (hch : LegChain cur legs last)
    (hok : ∀ l ∈ legs, LegOk P p.full (stageFor p bound .forward) (stageFor p bound .inverse) l)
    (haxes : legs.map Leg.axis = planRoute p)
    (d : ApiDir) (stage_count : Std.Usize) (b : (Fin M → ℕ) → ℕ → ℂ) (x : ℕ → Field N) :
    (stage_count.val = 0 → ∀ step : Std.Usize,
      run_action stage_count (decide (d = .inverse)) step = ok (.Err .PreparationFailed)) ∧
    (stage_count.val = legs.length →
      (0 < stage_count.val → ∀ step : Std.Usize, stage_count.val ≤ step.val / 2 →
        run_action stage_count (decide (d = .inverse)) step = ok (.Err .LengthMismatch)) ∧
      (∀ (step : Std.Usize) (hstep : step.val < 2 * legs.length),
        ∃ act, run_action stage_count (decide (d = .inverse)) step = ok (.Ok act) ∧
          decodeRankOp P (stageFor p bound d) legs d act =
            some ((dirActions P (stageFor p bound d) legs d)[step.val]'(by
              rw [dirActions_length]; exact hstep))) ∧
      (2 * legs.length ≤ Usize.max →
        let P0 := onGrid P (startLayout cur last d)
        let Pend := finalPencil P0 (dirActions P (stageFor p bound d) legs d)
        ∀ (srcBufs dstBufs : (Fin M → ℕ) → List ℂ),
          (∀ c, P0.Valid c → (P0.layout c).localLen * p.extra.prod ≤ (srcBufs c).length ∧
            ∀ slot < (P0.layout c).localLen * p.extra.prod, (srcBufs c)[slot]? = some (b c slot)) →
          Holds P0 p.extra.prod b x →
          InPlaceRouteExec
            ⟨fused_copy, fused_copy_block, peer_transfer_slice, batch_block_bounds, copy_region,
             select_slab_split, packed_walk_strides, slab_walk⟩
            ⟨⟨fold_len, fold_is_empty, fold_strides, fft_stage_op⟩, effective_kind⟩
            p bound P legs d stage_count srcBufs dstBufs →
          ∀ c g e, Pend.Owns g c → e < p.extra.prod →
            let slot := e * (Pend.layout c).localLen + (Pend.layout c).off g
            slot < (dstBufs c).length ∧
            (dstBufs c)[slot]? = some (executeRoute p bound d (x e) g))) := by
  have h := run_in_place_runActions_final p bound P cur last legs hch hok d stage_count b
  refine ⟨h.1, fun hlen => ?_⟩
  obtain ⟨hoor, hstep, hderiv⟩ := h.2 hlen
  refine ⟨hoor, hstep, fun hfit srcBufs dstBufs hsrc hholds hexec c g e hown he => ?_⟩
  obtain ⟨hbuf, hpost⟩ := hderiv hfit srcBufs dstBufs hsrc hexec
  have hslot := slot_lt_localLen_mul _ c g e p.extra.prod hown he
  obtain ⟨hlen_c, hval_c⟩ := hbuf c hown.1
  have hhold_c := hpost x hholds c g e hown he
  dsimp only at hhold_c
  rw [stagesOf_dirActions_eq_executeRoute P p bound legs d haxes (x e)] at hhold_c
  exact ⟨lt_of_lt_of_le hslot hlen_c, (hval_c _ hslot).trans (congrArg some hhold_c)⟩

/-- **`RouteExecution.executeRoute`** (`real::execute_real`): real plans (`rfftn`, `irfftn`)
compose `RealRouteExec` (`boundary_stage`, `fft_stage_op`, `run_action`, `fold_len`,
`fold_is_empty`, `fold_strides`, and all 6b2b2 transpose kernels) to derive destination
preservation `dst = dstBefore` on C2R pre-boundary rejection (`.rejected okGate dst`) and every
owned output buffer slot `(dst c)[e * localLen + off g]? = some (executeRoute p bound d (x e) g)`
directly from the executed stage and move steps on completion (`.completed dst`). -/
theorem execute_real_executeRoute_final {N M : ℕ} (p : Plan N) (bound : Fin N → Option R2rKind)
    (P : Pencil N M) (cur last : StageLayout N M) (legs : List (Leg N M))
    (hch : LegChain cur legs last)
    (hok : ∀ l ∈ legs, LegOk P p.full (stageFor p bound .forward) (stageFor p bound .inverse) l)
    (haxes : legs.map Leg.axis = planRoute p)
    (d : ApiDir) (o : UnifiedBuildRoute.Orientation) (r : Fin N) (norm : FftNorm)
    (ht : p.transform = match o with | .r2c => .r2c r norm | .c2r => .c2r r norm)
    (stage_count : Std.Usize) (b : (Fin M → ℕ) → ℕ → ℂ) (x : ℕ → Field N) :
    (stage_count.val = 0 →
      boundary_stage (realOrientation o) stage_count = ok (.Err .PreparationFailed) ∧
      ∀ step : Std.Usize,
        run_action stage_count (decide (d = .inverse)) step = ok (.Err .PreparationFailed)) ∧
    (stage_count.val = legs.length → 0 < stage_count.val →
      (∃ bidx, boundary_stage (realOrientation o) stage_count = ok (.Ok bidx) ∧
        bidx.val = boundaryIdx o stage_count.val) ∧
      (∀ a : Fin N, ∃ op,
        fft_stage_op (some (realOrientation o)) (decide (d = .inverse)) (decide (a = r)) = ok op ∧
        stageFor p bound d a = ⟨a, toStageOp p a op, fftScaleOf p norm (toMathDir op) a⟩) ∧
      (∀ step : Std.Usize, stage_count.val ≤ step.val / 2 →
        run_action stage_count (decide (d = .inverse)) step = ok (.Err .LengthMismatch)) ∧
      (∀ (step : Std.Usize) (hstep : step.val < 2 * legs.length),
        ∃ act, run_action stage_count (decide (d = .inverse)) step = ok (.Ok act) ∧
          decodeRankOp P (stageFor p bound d) legs d act =
            some ((dirActions P (stageFor p bound d) legs d)[step.val]'(by
              rw [dirActions_length]; exact hstep))) ∧
      (2 * legs.length ≤ Usize.max →
        let P0 := onGrid P (startLayout cur last d)
        let Pend := finalPencil P0 (dirActions P (stageFor p bound d) legs d)
        ∀ (dstBefore srcBufs : (Fin M → ℕ) → List ℂ) (out : RealExecOutcome M),
          (∀ c, P0.Valid c → (P0.layout c).localLen * p.extra.prod ≤ (srcBufs c).length ∧
            ∀ slot < (P0.layout c).localLen * p.extra.prod, (srcBufs c)[slot]? = some (b c slot)) →
          Holds P0 p.extra.prod b x →
          RealRouteExec
            ⟨⟨fused_copy, fused_copy_block, peer_transfer_slice, batch_block_bounds, copy_region,
              select_slab_split, packed_walk_strides, slab_walk⟩, region_spatial_len⟩
            ⟨fold_len, fold_is_empty, fold_strides, fft_stage_op⟩
            p P P0 legs d o stage_count dstBefore srcBufs out →
          match out with
          | .rejected okGate dst =>
            isC2rDir o d = true ∧ (∃ c, P0.Valid c ∧ okGate c = false) ∧ dst = dstBefore
          | .completed dst =>
            ∀ c g e, Pend.Owns g c → e < p.extra.prod →
              let slot := e * (Pend.layout c).localLen + (Pend.layout c).off g
              slot < (dst c).length ∧
              (dst c)[slot]? = some (executeRoute p bound d (x e) g))) := by
  have h := execute_real_runActions_final p bound P cur last legs hch hok d o r norm ht stage_count b
  refine ⟨h.1, fun hlen hpos => ?_⟩
  obtain ⟨hb, hop, hoor, hstep, hderiv⟩ := h.2 hlen hpos
  refine ⟨hb, hop, hoor, hstep, fun hfit dstBefore srcBufs out hsrc hholds hexec => ?_⟩
  have hres := hderiv hfit dstBefore srcBufs out hsrc hexec
  cases out with
  | rejected okGate dst => exact hres
  | completed dst =>
    intro c g e hown he
    obtain ⟨hbuf, hpost⟩ := hres
    have hslot := slot_lt_localLen_mul _ c g e p.extra.prod hown he
    obtain ⟨hlen_c, hval_c⟩ := hbuf c hown.1
    have hhold_c := hpost x hholds c g e hown he
    dsimp only at hhold_c
    rw [stagesOf_dirActions_eq_executeRoute P p bound legs d haxes (x e)] at hhold_c
    exact ⟨lt_of_lt_of_le hslot hlen_c, (hval_c _ hslot).trans (congrArg some hhold_c)⟩

end PencilSpec.Impl.Fft.FftRoute.Execution
