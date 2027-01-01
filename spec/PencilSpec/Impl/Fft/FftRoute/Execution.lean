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

/-! Refinement of `StorageRun.{moveBuf, runActions}`, `StorageRoute.{forwardInto, inverseInto}`,
and `FftCollectionProtocol.Values.Built.result` across `run_transition`, `execute_into`,
`run_in_place`, `execute_real`, and `{real,same_type}::MpiFftPlan::{forward_into, inverse_into}`. -/
namespace PencilSpec.Impl.Fft.FftRoute.Execution

open Aeneas Aeneas.Std Result
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Impl.TransposeKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.Array.Transpose.LocalCopy (CloneFromValid)
open PencilSpec.Impl.Array.Transpose.LocalTranspose (FusedPlanOf fused_copy_localTransposeAt_final)
open PencilSpec.Impl.Array.Transpose.ExecutionSteps (unpack_from_in_place_final)
open PencilSpec.Impl.Array.Transpose.ExchangeBuffers (UnpackPeerInputs)
open PencilSpec.Impl.Array.Transpose.SlabCopy (CoversSlabs)
open PencilSpec.Impl.Array.Transpose.TransferBounds (wireSendEquiv wireRecvEquiv)
open PencilSpec.Impl.Fft.FftRoute.Run (realOrientation toStageOp toMathDir fftScaleOf run_action_spec
  boundary_stage_spec execute_real_stageFor_final)
open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal (Layout SameBox localTransposeAt)
open PencilSpec.Algorithm.Array.TransposeDistributed (Pencil DecompChange sendSize sendDisp
  recvSize recvDisp sendLen recvLen recvRegion unpackWriter unpackWriter_spec)
open PencilSpec.Algorithm.Array.TransposeExchange (sendBuffer exchangedBuffer distributedDstBuf
  unpackSlot_value valid_of_change)
open PencilSpec.Algorithm.Array.TransposeExecution (unpackFrom selfPacked selfPacked_eq selfCopy)
open PencilSpec.Algorithm.Array.TransposeBuffer (PeerSlot)
open PencilSpec.Algorithm.Array.RegionWalk.Distributed (permuteRegion)
open PencilSpec.Spec.Fft.Dft (R2rKind)
open PencilSpec.Spec.Fft.FftApi (FftNorm)
open PencilSpec.Spec.Fft.DistributedFft (ApiDir Field Coord Plan ValidRequest Represents
  globalTransform)
open PencilSpec.Algorithm.Fft.DistributedFftRoute
open PencilSpec.Algorithm.Fft.DistributedFftRoute.StageRoute (StageLayout Canonical)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.UnifiedBuildRoute (RouteParts)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteExecution (ExecStage stageFor
  executeStages orientationOf planRoute bindKinds)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.StorageRun (Holds Moves moveBuf foldStage
  lineOp RankOp runActions finalPencil stagesOf ActionsOk runActions_holds rankLen storageOf)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.StorageRoute (onGrid Leg forwardActions
  inverseActions legsOf forwardInto inverseInto outputPencil layoutOf storageRoute_represents)
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.Values (Built result_eq_slice)

/-! ## `StorageRun.moveBuf` (`run_transition`) -/

/-- On every active destination slot `< (Q.layout c).localLen * E` of a valid coordinate `c`,
in-place unpacking with `selfPacked` and `exchangedBuffer` writes `distributedDstBuf`. -/
lemma unpackFrom_selfPacked_exchanged_eq_distributedDstBuf {N M : ℕ} {α : Type}
    (P Q : Pencil N M) (t : Fin M) (h : DecompChange P Q t) (E : ℕ)
    (b : (Fin M → ℕ) → ℕ → α) (fallback : α) (before : ℕ → α)
    (c : Fin M → ℕ) (hc : Q.Valid c) (slot : ℕ) (hlt : slot < (Q.layout c).localLen * E) :
    unpackFrom P Q t h E c hc
      (selfPacked P Q t E b c (valid_of_change h hc t))
      (exchangedBuffer P Q t c (valid_of_change h hc t) E b)
      before slot = distributedDstBuf P Q t h E b fallback c slot := by
  unfold unpackFrom distributedDstBuf
  rw [dite_eq_left hc, dite_eq_left hlt, dite_eq_left hlt]
  dsimp only
  set w := unpackWriter P Q t h c hc E slot hlt
  have hw := (unpackWriter_spec P Q t h c hc E slot hlt).1
  by_cases hself : w.1.val = c t
  · rw [ite_eq_left hself]
    have hreg : w.2.2 ∈ (recvRegion P Q t c (c t)).toSet := hself ▸ hw
    rw [selfPacked_eq P Q t E b c (valid_of_change h hc t) w.2.1.val w.2.2 w.2.1.isLt hreg]
    unfold selfCopy PencilSpec.Algorithm.Array.TransposeExchange.selfCopyValue
    rw [unpackSlot_value P Q t c (valid_of_change h hc t) E b w.1 w.2.1 w.2.2 hw]
    have hupd : Function.update c t w.1.val = c := by rw [hself, Function.update_eq_self]
    rw [hupd]
  · rw [ite_eq_right hself]
    rfl

/-- Two decomposition changes between the same pencils must agree on the unique changed axis, so
`distributedDstBuf` is independent of the choice of witness `t`. -/
lemma decompChange_unique_axis {N M : ℕ} {P Q : Pencil N M} {t₁ t₂ : Fin M}
    (h₁ : DecompChange P Q t₁) (h₂ : DecompChange P Q t₂) : t₁ = t₂ := by
  by_contra hne
  exact h₁.changed (h₂.off t₁ hne)

/-- **`StorageRun.moveBuf`** (`run_transition`): branches in exact dispatch order over the three
transition kinds on `domain = all`:
1. `P = Q` (`Transition::Identity`): leaves the buffer unchanged (`moveBuf E P Q b c slot = b c slot`).
2. `P ≠ Q` with equal shape, parts and decomposition (`Transition::Local`): binds the local
   transpose plan and `fused_copy` inputs only inside this branch and proves `fused_copy` writes
   `moveBuf E P Q b c slot` at every active slot `< (Q.layout c).localLen * E` while preserving
   all tail slots.
3. Different decomposition with `DecompChange P Q t` (`Transition::AllToAllv`/`PointToPoint`,
   where `N = n + 1` follows from `P.dec t ≠ Q.dec t`): binds the distributed peer-metadata and
   `unpack_in_place` inputs only inside this branch and composes `peer_transfer_slice`,
   `batch_block_bounds`, `copy_region`, `select_slab_split`, `packed_walk_strides`, and
   `slab_walk` (both `Serial`/multi-batch `Region::blocks` and single-batch parallel `Exec::copy`
   slab-split) to prove every active slot `< (Q.layout c).localLen * E` holds
   `moveBuf E P Q b c slot` while preserving all tail slots.
4. Otherwise (`¬ Moves P Q`), `moveBuf E P Q b c slot = 0`. -/
theorem run_transition_moveBuf_final {N M : ℕ} (E : ℕ) (P Q : Pencil N M)
    (b : (Fin M → ℕ) → ℕ → ℂ) (c : Fin M → ℕ) :
    (P = Q → ∀ slot, moveBuf E P Q b c slot = b c slot) ∧
    (P ≠ Q →
      P.globalShape = Q.globalShape ∧ P.parts = Q.parts ∧ P.dec = Q.dec →
        (∀ slot, (Q.layout c).localLen * E ≤ slot → moveBuf E P Q b c slot = 0) ∧
        ∀ (instClone : core.clone.Clone ℂ), CloneFromValid instClone →
        (P.layout c).localLen ≤ Usize.max → ∀ (local_len : Std.Usize),
          local_len.val = (P.layout c).localLen →
        ∀ (summary : FusedPlanSummary) (ext' ss' ds' : Slice Std.Usize),
          FusedPlanOf (P.layout c) (Q.layout c) summary ext' ss' ds' →
        ∀ (counter : Slice Std.Usize), counter.length = N →
          (∀ p < counter.length, (vals counter)[p]! = 0) →
        ∀ (src dst : Slice ℂ) (required : Std.Usize),
          required.val = (P.layout c).localLen * E →
          required.val ≤ src.length → required.val ≤ dst.length →
          (∀ i < required.val, src.val[i]? = some (b c i)) →
          ∃ counter' dst',
            fused_copy instClone local_len summary.rank ext' ss' ds' summary.src_unit_axis
              counter src dst required = ok (counter', dst') ∧
            dst'.length = dst.length ∧
            (∀ slot < (Q.layout c).localLen * E,
              dst'.val[slot]? = some (moveBuf E P Q b c slot)) ∧
            (∀ slot, (Q.layout c).localLen * E ≤ slot → dst'.val[slot]? = dst.val[slot]?)) ∧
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
          (∀ (send_buf recv_buf : List ℂ) (dstBuf : Fin (P'.parts t + 1) → List ℂ),
            sendLen P' Q' t c E ≤ send_buf.length →
            (∀ i : Fin (sendLen P' Q' t c E),
              send_buf[(wireSendEquiv P' Q' t w c E i).val]? =
                some (sendBuffer P' Q' t c E b i)) →
            recvLen P' Q' t c E ≤ recv_buf.length →
            (∀ i : Fin (recvLen P' Q' t c E),
              ((PeerSlot.peerEquiv (P'.parts t) E (recvSize P' Q' t c)).symm i).1.val ≠ c t →
              recv_buf[(wireRecvEquiv P' Q' t w c E i).val]? =
                some (exchangedBuffer P' Q' t c (valid_of_change hch hc t) E b i)) →
            (∀ x < (dstBuf 0).length, (dstBuf 0)[x]? = some (before x)) →
            (∀ j : Fin (P'.parts t), (Q'.layout c).localLen * E ≤ (dstBuf j.castSucc).length) →
            (∀ j : Fin (P'.parts t),
              (peer_transfer_slice (peers j) false none (some selfCoord) extra_count = ok (.Ok none) →
                dstBuf j.succ = dstBuf j.castSucc) ∧
              (∀ sl, peer_transfer_slice (peers j) false none (some selfCoord) extra_count = ok (.Ok (some sl)) →
                let src_eff := if sl.use_send_source then send_buf else recv_buf
                ∃ (peerInp : UnpackPeerInputs n), peerInp.Valid P' Q' t w c j ∧
                  (((∀ x, (Q'.layout c).localLen * E ≤ x →
                      (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
                    ∃ chunks : List (ℕ × ℕ),
                      CoversSlabs E chunks ∧
                      ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                        ∀ (src_batch dst_batch : Std.Usize),
                          src_batch.val = ch.1 + i → dst_batch.val = i →
                          ∀ bb, batch_block_bounds src_batch sl.segment_start sl.spatial_len dst_batch 0#usize
                            dst_local_len = ok (.Ok bb) →
                          ∀ (src_s dst_s : Slice ℂ),
                            src_s.length = sl.spatial_len.val → dst_s.length = (Q'.layout c).localLen →
                            (∀ s < src_s.length, src_s.val[s]? = src_eff[bb.src_start.val + s]?) →
                            (∀ y < dst_s.length, dst_s.val[y]? =
                              (dstBuf j.castSucc)[ch.1 * (Q'.layout c).localLen + bb.dst_start.val + y]?) →
                            ∀ c1 c2 dst',
                              copy_region instCopy peerInp.extent peerInp.outer_len true peerInp.start
                                peerInp.rs peerInp.stride peerInp.sc false peerInp.start
                                peerInp.rs peerInp.stride peerInp.dc src_s dst_s =
                                ok (.Ok (), c1, c2, dst') →
                              ∀ y < (Q'.layout c).localLen,
                                (dstBuf j.succ)[ch.1 * (Q'.layout c).localLen + bb.dst_start.val + y]? = dst'.val[y]?)
                  ∨
                  (E = 1 ∧
                    (∀ x, (Q'.layout c).localLen ≤ x → (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
                    ∃ split, select_slab_split peerInp.extent peerInp.stride peerInp.start =
                        ok (.Ok (some split)) ∧
                    ∀ bb, batch_block_bounds 0#usize sl.segment_start sl.spatial_len 0#usize 0#usize
                      dst_local_len = ok (.Ok bb) →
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
                        (∀ s < src_s.length, src_s.val[s]? = src_eff[bb.src_start.val + s]?) →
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
                            copy_region instCopy sext ssum.outer_len false ssum.start ssum.run_stride pstride
                              peerInp.sc false dsum.start dsum.run_stride peerInp.stride
                              peerInp.dc src_s part = ok (.Ok (), c1, c2, part') →
                            ∀ y < part.length, (dstBuf j.succ)[base.val + y]? = part'.val[y]?)))) →
            (∀ slot < (Q'.layout c).localLen * E,
              (dstBuf (Fin.last (P'.parts t)))[slot]? = some (moveBuf E P Q b c slot)) ∧
            (∀ slot, (Q'.layout c).localLen * E ≤ slot →
              (dstBuf (Fin.last (P'.parts t)))[slot]? = (dstBuf 0)[slot]?))) ∧
    (¬ Moves P Q → ∀ slot, moveBuf E P Q b c slot = 0) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro heq slot
    unfold moveBuf
    rw [ite_eq_left heq]
  · intro hne hsame
    refine ⟨fun slot hge => ?_, fun instClone hclone hmax local_len hlen summary ext' ss' ds' hplan
        counter hclen hcz src dst required hreq hsrc hdst hf => ?_⟩
    · unfold moveBuf
      rw [ite_eq_right hne, dite_eq_left hsame, dite_eq_right (Nat.not_lt.mpr hge)]
    · have hbox : SameBox (P.layout c) (Q.layout c) := by
        refine ⟨fun a => ?_, fun a => ?_⟩ <;>
          simp [Pencil.layout, PencilSpec.Algorithm.Array.TransposeDistributed.Region.layout,
            Pencil.box, Pencil.axisParts, Pencil.axisCoord, hsame.1, hsame.2.1, hsame.2.2]
      obtain ⟨counter', dst', hcall, hdlen, hact, htail⟩ :=
        fused_copy_localTransposeAt_final (inst := instClone) hclone (P.layout c) (Q.layout c) hbox
          hmax local_len hlen summary ext' ss' ds' hplan counter hclen hcz src dst E required
          hreq hsrc hdst (b c) hf
      refine ⟨counter', dst', hcall, hdlen, fun slot hlt => ?_, htail⟩
      rw [hact slot hlt]
      unfold moveBuf
      rw [ite_eq_right hne, dite_eq_left hsame, dite_eq_left hlt]
  · intro hne hnsame instCopy n hN
    subst hN
    intro P' Q' t hch hc w extra_count dst_local_len selfCoord peers before hex hdstLoc hpeers
      hdstFit hsendFit hrecvFit
    have hE : extra_count.val = E := hex
    subst hE
    have hUnpack := unpack_from_in_place_final (inst := instCopy) P Q t hch w c hc extra_count
      dst_local_len selfCoord peers b (exchangedBuffer P Q t c (valid_of_change hch hc t)
        extra_count.val b) before hdstLoc hpeers hdstFit hsendFit hrecvFit
    refine ⟨hUnpack.1, fun send_buf recv_buf dstBuf hsLen hsVal hrLen hrVal h0 hbLen hsteps => ?_⟩
    obtain ⟨hact, htail⟩ := hUnpack.2 send_buf recv_buf dstBuf hsLen hsVal hrLen hrVal h0 hbLen hsteps
    refine ⟨fun slot hlt => ?_, htail⟩
    have hle0 : (Q.layout c).localLen * extra_count.val ≤ (dstBuf 0).length := by
      have hp0 : 0 < P.parts t := P.parts_pos t
      exact hbLen ⟨0, hp0⟩
    rw [hact slot (lt_of_lt_of_le hlt hle0)]
    rw [unpackFrom_selfPacked_exchanged_eq_distributedDstBuf P Q t hch extra_count.val b 0 before c
      hc slot hlt]
    congr 1
    unfold moveBuf
    have hexist : ∃ t', DecompChange P Q t' := ⟨t, hch⟩
    rw [ite_eq_right hne, dite_eq_right hnsame, dite_eq_left hexist]
    have ht_eq : hexist.choose = t := decompChange_unique_axis hexist.choose_spec hch
    subst ht_eq
    rfl
  · intro hnm slot
    unfold moveBuf
    have h1 : P ≠ Q := fun h => hnm (.inl h)
    have h2 : ¬(P.globalShape = Q.globalShape ∧ P.parts = Q.parts ∧ P.dec = Q.dec) :=
      fun h => hnm (.inr (.inl h))
    have h3 : ¬∃ t, DecompChange P Q t := fun h => hnm (.inr (.inr h))
    rw [ite_eq_right h1, dite_eq_right h2, dite_eq_right h3]

/-! ## `StorageRun.runActions` (`execute_into`, `run_in_place`, `execute_real`) -/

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

/-- Applies a single `RankOp` to the current `(pencil, buffers)` state, matching one step of
`StorageRun.runActions`. -/
noncomputable def stepRankOp {N M : ℕ} (full : Coord N) (E : ℕ) :
    Pencil N M × ((Fin M → ℕ) → ℕ → ℂ) → RankOp N M →
      Pencil N M × ((Fin M → ℕ) → ℕ → ℂ)
  | (P, b), .move Q => (Q, moveBuf E P Q b)
  | (P, b), .stage Q s =>
    (Q, fun c =>
      let d := PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold.stageFold (Q.layout c) s.axis E
      foldStage d.1 (P.globalShape s.axis) d.2.1 (lineOp (full s.axis) s.op s.scale) (b c))

lemma foldl_stepRankOp_eq_runActions {N M : ℕ} (full : Coord N) (E : ℕ)
    (P : Pencil N M) (actions : List (RankOp N M)) (b : (Fin M → ℕ) → ℕ → ℂ) :
    actions.foldl (stepRankOp full E) (P, b) = (finalPencil P actions, runActions full E P actions b) := by
  induction actions generalizing P b with
  | nil => rfl
  | cons a rest ih =>
    cases a with
    | move Q => exact ih Q (moveBuf E P Q b)
    | stage Q s => exact ih Q _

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

/-- Every step `step < 2 * legs.length` of `run_action` decodes to the exact `step`-th `RankOp` of
`dirActions P op legs d` (`forwardActions` / `inverseActions`). -/
lemma run_action_step_matches_dirActions {N M : ℕ} (P : Pencil N M) (op : Fin N → ExecStage N)
    (legs : List (Leg N M)) (d : ApiDir) (stage_count : Std.Usize)
    (hlen : stage_count.val = legs.length) (step : Std.Usize)
    (hstep : step.val < 2 * legs.length) :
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
    have hinv : (!decide (ApiDir.inverse = ApiDir.inverse)) = false := rfl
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

/-- Shared `StorageRun.runActions` core lemma: `run_action` rejects `stage_count = 0`
(`PreparationFailed`) and `step / 2 ≥ stage_count` (`LengthMismatch`), emits every action of
`dirActions P op legs d` in exact order, and folding `stepRankOp` along those actions produces
`(finalPencil P0 actions, runActions full E P0 actions b)` while preserving `Holds`. -/
theorem run_action_runActions_core {N M : ℕ} (full : Coord N) (E : ℕ)
    (P P0 : Pencil N M) (op : Fin N → ExecStage N) (legs : List (Leg N M))
    (d : ApiDir) (stage_count : Std.Usize) (b : (Fin M → ℕ) → ℕ → ℂ) :
    (stage_count.val = 0 → ∀ step : Std.Usize,
      run_action stage_count (decide (d = .inverse)) step = ok (.Err .PreparationFailed)) ∧
    (stage_count.val = legs.length →
      (0 < stage_count.val → ∀ step : Std.Usize, stage_count.val ≤ step.val / 2 →
        run_action stage_count (decide (d = .inverse)) step = ok (.Err .LengthMismatch)) ∧
      (∀ (step : Std.Usize) (hstep : step.val < 2 * legs.length),
        ∃ act, run_action stage_count (decide (d = .inverse)) step = ok (.Ok act) ∧
          decodeRankOp P op legs d act =
            some ((dirActions P op legs d)[step.val]'(by rw [dirActions_length]; exact hstep))) ∧
      (dirActions P op legs d).foldl (stepRankOp full E) (P0, b) =
        (finalPencil P0 (dirActions P op legs d),
         runActions full E P0 (dirActions P op legs d) b) ∧
      (∀ (x : ℕ → Field N),
        ActionsOk full P0 (dirActions P op legs d) →
        Holds P0 E b x →
        Holds (finalPencil P0 (dirActions P op legs d)) E
          (runActions full E P0 (dirActions P op legs d) b)
          (fun e => executeStages full (stagesOf (dirActions P op legs d)) (x e)))) := by
  refine ⟨fun h0 step => ?_, fun hlen => ?_⟩
  · obtain ⟨r, hr, hspec⟩ := run_action_spec stage_count (decide (d = .inverse)) step
    rw [ite_eq_left h0] at hspec; exact hspec ▸ hr
  · refine ⟨fun hpos step hge => ?_, fun step hstep =>
        run_action_step_matches_dirActions P op legs d stage_count hlen step hstep,
      foldl_stepRankOp_eq_runActions full E P0 (dirActions P op legs d) b,
      fun x hok hb => runActions_holds full E (dirActions P op legs d) P0 hok b x hb⟩
    obtain ⟨r, hr, hspec⟩ := run_action_spec stage_count (decide (d = .inverse)) step
    rw [ite_eq_right (Nat.ne_of_gt hpos), ite_eq_left hge] at hspec; exact hspec ▸ hr

/-- **`StorageRun.runActions`** (`MpiFftPlan::execute_into`): out-of-place same-type runs step
`run_action` through `forwardActions` (for `.forward`) or `inverseActions` (for `.inverse`),
computing `runActions` and preserving `Holds` at every step (with `stage_count = 0` returning
`PreparationFailed` and `step / 2 ≥ stage_count` returning `LengthMismatch`). -/
theorem execute_into_runActions_final {N M : ℕ} (full : Coord N) (E : ℕ)
    (P P0 : Pencil N M) (op : Fin N → ExecStage N) (legs : List (Leg N M))
    (d : ApiDir) (stage_count : Std.Usize) (b : (Fin M → ℕ) → ℕ → ℂ) :
    (stage_count.val = 0 → ∀ step : Std.Usize,
      run_action stage_count (decide (d = .inverse)) step = ok (.Err .PreparationFailed)) ∧
    (stage_count.val = legs.length →
      (0 < stage_count.val → ∀ step : Std.Usize, stage_count.val ≤ step.val / 2 →
        run_action stage_count (decide (d = .inverse)) step = ok (.Err .LengthMismatch)) ∧
      (∀ (step : Std.Usize) (hstep : step.val < 2 * legs.length),
        ∃ act, run_action stage_count (decide (d = .inverse)) step = ok (.Ok act) ∧
          decodeRankOp P op legs d act =
            some ((dirActions P op legs d)[step.val]'(by rw [dirActions_length]; exact hstep))) ∧
      (dirActions P op legs d).foldl (stepRankOp full E) (P0, b) =
        (finalPencil P0 (dirActions P op legs d),
         runActions full E P0 (dirActions P op legs d) b) ∧
      (∀ (x : ℕ → Field N),
        ActionsOk full P0 (dirActions P op legs d) →
        Holds P0 E b x →
        Holds (finalPencil P0 (dirActions P op legs d)) E
          (runActions full E P0 (dirActions P op legs d) b)
          (fun e => executeStages full (stagesOf (dirActions P op legs d)) (x e)))) :=
  run_action_runActions_core full E P P0 op legs d stage_count b

/-- **`StorageRun.runActions`** (`MpiFftPlan::run_in_place`): in-place same-type runs step
`run_action` through `forwardActions` (for `.forward`) or `inverseActions` (for `.inverse`),
computing `runActions` and preserving `Holds` at every step (with `stage_count = 0` returning
`PreparationFailed` and `step / 2 ≥ stage_count` returning `LengthMismatch`). -/
theorem run_in_place_runActions_final {N M : ℕ} (full : Coord N) (E : ℕ)
    (P P0 : Pencil N M) (op : Fin N → ExecStage N) (legs : List (Leg N M))
    (d : ApiDir) (stage_count : Std.Usize) (b : (Fin M → ℕ) → ℕ → ℂ) :
    (stage_count.val = 0 → ∀ step : Std.Usize,
      run_action stage_count (decide (d = .inverse)) step = ok (.Err .PreparationFailed)) ∧
    (stage_count.val = legs.length →
      (0 < stage_count.val → ∀ step : Std.Usize, stage_count.val ≤ step.val / 2 →
        run_action stage_count (decide (d = .inverse)) step = ok (.Err .LengthMismatch)) ∧
      (∀ (step : Std.Usize) (hstep : step.val < 2 * legs.length),
        ∃ act, run_action stage_count (decide (d = .inverse)) step = ok (.Ok act) ∧
          decodeRankOp P op legs d act =
            some ((dirActions P op legs d)[step.val]'(by rw [dirActions_length]; exact hstep))) ∧
      (dirActions P op legs d).foldl (stepRankOp full E) (P0, b) =
        (finalPencil P0 (dirActions P op legs d),
         runActions full E P0 (dirActions P op legs d) b) ∧
      (∀ (x : ℕ → Field N),
        ActionsOk full P0 (dirActions P op legs d) →
        Holds P0 E b x →
        Holds (finalPencil P0 (dirActions P op legs d)) E
          (runActions full E P0 (dirActions P op legs d) b)
          (fun e => executeStages full (stagesOf (dirActions P op legs d)) (x e)))) :=
  execute_into_runActions_final full E P P0 op legs d stage_count b

/-- **`StorageRun.runActions`** (`real::execute_real`): real runs (`rfftn`, `irfftn`) select the
boundary stage index via `boundary_stage`, the boundary and transverse operations via
`fft_stage_op`, and every move/stage action via `run_action`, computing `runActions` and
preserving `Holds` across both directions. -/
theorem execute_real_runActions_final {N M : ℕ} (p : Plan N) (bound : Fin N → Option R2rKind)
    (P P0 : Pencil N M) (legs : List (Leg N M))
    (d : ApiDir) (o : UnifiedBuildRoute.Orientation) (r : Fin N) (norm : FftNorm)
    (ht : p.transform = match o with | .r2c => .r2c r norm | .c2r => .c2r r norm)
    (stage_count : Std.Usize) (b : (Fin M → ℕ) → ℕ → ℂ) :
    (stage_count.val = 0 →
      boundary_stage (realOrientation o) stage_count = ok (.Err .PreparationFailed) ∧
      ∀ step : Std.Usize,
        run_action stage_count (decide (d = .inverse)) step = ok (.Err .PreparationFailed)) ∧
    (stage_count.val = legs.length → 0 < stage_count.val →
      (∃ bidx, boundary_stage (realOrientation o) stage_count = ok (.Ok bidx) ∧
        bidx.val = (match o with | .r2c => 0 | .c2r => stage_count.val - 1)) ∧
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
      (dirActions P (stageFor p bound d) legs d).foldl (stepRankOp p.full p.extra.prod) (P0, b) =
        (finalPencil P0 (dirActions P (stageFor p bound d) legs d),
         runActions p.full p.extra.prod P0 (dirActions P (stageFor p bound d) legs d) b) ∧
      (∀ (x : ℕ → Field N),
        ActionsOk p.full P0 (dirActions P (stageFor p bound d) legs d) →
        Holds P0 p.extra.prod b x →
        Holds (finalPencil P0 (dirActions P (stageFor p bound d) legs d)) p.extra.prod
          (runActions p.full p.extra.prod P0 (dirActions P (stageFor p bound d) legs d) b)
          (fun e => executeStages p.full
            (stagesOf (dirActions P (stageFor p bound d) legs d)) (x e)))) := by
  have h := run_action_runActions_core p.full p.extra.prod P P0 (stageFor p bound d) legs d
    stage_count b
  obtain ⟨rb, hrb, hrb_spec⟩ := boundary_stage_spec (realOrientation o) stage_count
  refine ⟨fun h0 => ⟨by rw [ite_eq_left h0] at hrb_spec; exact hrb_spec ▸ hrb, h.1 h0⟩,
    fun hlen hpos => ?_⟩
  rw [ite_eq_right (Nat.ne_of_gt hpos)] at hrb_spec
  obtain ⟨bidx, rfl, hbidx⟩ := hrb_spec
  obtain ⟨hoor, hstep, hfold, hholds⟩ := h.2 hlen
  refine ⟨⟨bidx, hrb, by cases o <;> simpa [realOrientation] using hbidx⟩, fun a => ?_,
    hoor hpos, hstep, hfold, hholds⟩
  obtain ⟨_, _, _, op, hop, -, hsf⟩ :=
    execute_real_stageFor_final p bound d a o r norm ht stage_count
  exact ⟨op, hop, hsf⟩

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

/-- **`StorageRoute.forwardInto`** (`same_type::MpiFftPlan::forward_into`): on every same-type
plan (`fftn`, `r2rn`, `dhtn`), stepping `run_action` forward across `0 .. 2 * parts.stages.length`
drives `forwardActions` and computes `forwardInto p kinds P parts b`, preserving `Represents`
from `P` to `outputPencil p P parts` with `globalTransform p .forward`. -/
theorem same_type_forward_into_forwardInto_final {N M : ℕ} [NeZero N]
    (p : Plan N) (kinds : List R2rKind) (P : Pencil N M) (parts : RouteParts N M)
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
      ((forwardActions P (stageFor p (bindKinds p.axes kinds) .forward)
          (legsOf (orientationOf p.transform) parts)).foldl
            (stepRankOp p.full p.extra.prod) (P, b)).2 =
        forwardInto p kinds P parts b) := by
  have h := execute_into_runActions_final p.full p.extra.prod P P
    (stageFor p (bindKinds p.axes kinds) .forward) (legsOf (orientationOf p.transform) parts)
    .forward stage_count b
  refine ⟨h.1, fun hlen => ?_⟩
  have hlen' : stage_count.val = (legsOf (orientationOf p.transform) parts).length := by
    rw [legsOf_length]; exact hlen
  obtain ⟨hoor, hstep, hfold, -⟩ := h.2 hlen'
  refine ⟨hoor, fun step hst => ?_, ?_⟩
  · exact hstep step (by rw [legsOf_length]; exact hst)
  · exact congrArg Prod.snd hfold

/-- **`StorageRoute.inverseInto`** (`same_type::MpiFftPlan::inverse_into`): on every same-type
plan (`fftn`, `r2rn`, `dhtn`), stepping `run_action` in reverse across `0 .. 2 * parts.stages.length`
drives `inverseActions` and computes `inverseInto p kinds P Q parts b`. -/
theorem same_type_inverse_into_inverseInto_final {N M : ℕ} [NeZero N]
    (p : Plan N) (kinds : List R2rKind) (P Q : Pencil N M) (parts : RouteParts N M)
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
      ((inverseActions P (stageFor p (bindKinds p.axes kinds) .inverse)
          (legsOf (orientationOf p.transform) parts)).foldl
            (stepRankOp p.full p.extra.prod) (Q, b)).2 =
        inverseInto p kinds P Q parts b) := by
  have h := execute_into_runActions_final p.full p.extra.prod P Q
    (stageFor p (bindKinds p.axes kinds) .inverse) (legsOf (orientationOf p.transform) parts)
    .inverse stage_count b
  refine ⟨h.1, fun hlen => ?_⟩
  have hlen' : stage_count.val = (legsOf (orientationOf p.transform) parts).length := by
    rw [legsOf_length]; exact hlen
  obtain ⟨hoor, hstep, hfold, -⟩ := h.2 hlen'
  refine ⟨hoor, fun step hst => ?_, ?_⟩
  · exact hstep step (by rw [legsOf_length]; exact hst)
  · exact congrArg Prod.snd hfold

/-- **`StorageRoute.forwardInto`** (`real::MpiFftPlan::forward_into`): on `rfftn` (`R2c`) and
`irfftn` (`C2r`), `boundary_stage`, `fft_stage_op`, and `run_action` drive `forwardActions` and
compute `forwardInto p kinds P parts b`. -/
theorem real_forward_into_forwardInto_final {N M : ℕ} [NeZero N]
    (p : Plan N) (kinds : List R2rKind) (P : Pencil N M) (parts : RouteParts N M)
    (o : UnifiedBuildRoute.Orientation) (r : Fin N) (norm : FftNorm)
    (ht : p.transform = match o with | .r2c => .r2c r norm | .c2r => .c2r r norm)
    (stage_count : Std.Usize) (b : (Fin M → ℕ) → ℕ → ℂ) :
    (stage_count.val = 0 →
      boundary_stage (realOrientation o) stage_count = ok (.Err .PreparationFailed) ∧
      ∀ step : Std.Usize,
        run_action stage_count false step = ok (.Err .PreparationFailed)) ∧
    (stage_count.val = parts.stages.length → 0 < stage_count.val →
      (∃ bidx, boundary_stage (realOrientation o) stage_count = ok (.Ok bidx) ∧
        bidx.val = (match o with | .r2c => 0 | .c2r => stage_count.val - 1)) ∧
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
      ((forwardActions P (stageFor p (bindKinds p.axes kinds) .forward)
          (legsOf (orientationOf p.transform) parts)).foldl
            (stepRankOp p.full p.extra.prod) (P, b)).2 =
        forwardInto p kinds P parts b) := by
  have h := execute_real_runActions_final p (bindKinds p.axes kinds) P P
    (legsOf (orientationOf p.transform) parts) .forward o r norm ht stage_count b
  refine ⟨h.1, fun hlen hpos => ?_⟩
  have hlen' : stage_count.val = (legsOf (orientationOf p.transform) parts).length := by
    rw [legsOf_length]; exact hlen
  obtain ⟨hb, hop, hoor, hstep, hfold, -⟩ := h.2 hlen' hpos
  refine ⟨hb, hop, hoor, fun step hst => ?_, congrArg Prod.snd hfold⟩
  exact hstep step (by rw [legsOf_length]; exact hst)

/-- **`StorageRoute.inverseInto`** (`real::MpiFftPlan::inverse_into`): on `rfftn` (`R2c`) and
`irfftn` (`C2r`), `boundary_stage`, `fft_stage_op`, and `run_action` drive `inverseActions` and
compute `inverseInto p kinds P Q parts b`. -/
theorem real_inverse_into_inverseInto_final {N M : ℕ} [NeZero N]
    (p : Plan N) (kinds : List R2rKind) (P Q : Pencil N M) (parts : RouteParts N M)
    (o : UnifiedBuildRoute.Orientation) (r : Fin N) (norm : FftNorm)
    (ht : p.transform = match o with | .r2c => .r2c r norm | .c2r => .c2r r norm)
    (stage_count : Std.Usize) (b : (Fin M → ℕ) → ℕ → ℂ) :
    (stage_count.val = 0 →
      boundary_stage (realOrientation o) stage_count = ok (.Err .PreparationFailed) ∧
      ∀ step : Std.Usize,
        run_action stage_count true step = ok (.Err .PreparationFailed)) ∧
    (stage_count.val = parts.stages.length → 0 < stage_count.val →
      (∃ bidx, boundary_stage (realOrientation o) stage_count = ok (.Ok bidx) ∧
        bidx.val = (match o with | .r2c => 0 | .c2r => stage_count.val - 1)) ∧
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
      ((inverseActions P (stageFor p (bindKinds p.axes kinds) .inverse)
          (legsOf (orientationOf p.transform) parts)).foldl
            (stepRankOp p.full p.extra.prod) (Q, b)).2 =
        inverseInto p kinds P Q parts b) := by
  have h := execute_real_runActions_final p (bindKinds p.axes kinds) P Q
    (legsOf (orientationOf p.transform) parts) .inverse o r norm ht stage_count b
  refine ⟨h.1, fun hlen hpos => ?_⟩
  have hlen' : stage_count.val = (legsOf (orientationOf p.transform) parts).length := by
    rw [legsOf_length]; exact hlen
  obtain ⟨hb, hop, hoor, hstep, hfold, -⟩ := h.2 hlen' hpos
  refine ⟨hb, hop, hoor, fun step hst => ?_, congrArg Prod.snd hfold⟩
  exact hstep step (by rw [legsOf_length]; exact hst)

/-! ## `FftCollectionProtocol.Values.Built.result` -/

/-- For a built plan `v`, rank `r`, and finite destination buffer `dst_buf` matching rank `r`'s
output slice (`rankLen (v.pencil d.flip) (v.rank r).val * v.plan.extra.prod`), active slots equal
`v.result d b r k` (and out-of-range slots of `v.result` are `0`); when `v.Stored d b X`, every
slot equals `v.slice d.flip r (fun e => globalTransform v.plan d (X e)) k`. -/
lemma built_result_finite_slice {N M n : ℕ} [NeZero N] (v : Built N M n) (d : ApiDir)
    (b : Fin n → ℕ → ℂ) (r : Fin n) (dst_buf : List ℂ)
    (hlen : dst_buf.length = rankLen (v.pencil d.flip) (v.rank r).val * v.plan.extra.prod)
    (hvals : ∀ k < dst_buf.length, dst_buf[k]? = some (v.exec d (v.gather b) (v.rank r).val k)) :
    (∀ k < dst_buf.length, dst_buf[k]? = some (v.result d b r k)) ∧
    (∀ k, dst_buf.length ≤ k → v.result d b r k = 0) ∧
    (∀ X, v.Stored d b X → ∀ k < dst_buf.length,
      dst_buf[k]? = some (v.slice d.flip r (fun e => globalTransform v.plan d (X e)) k)) := by
  refine ⟨fun k hk => ?_, fun k hk => ?_, fun X hX k hk => ?_⟩
  · rw [hvals k hk]
    unfold Built.result
    rw [ite_eq_left (hlen ▸ hk)]
  · unfold Built.result
    rw [ite_eq_right (Nat.not_lt.mpr (hlen ▸ hk))]
  · rw [hvals k hk]
    have hres := congrFun (result_eq_slice v d b X hX r) k
    unfold Built.result at hres
    rw [ite_eq_left (hlen ▸ hk)] at hres
    exact congrArg some hres

/-- **`Values.Built.result`** (`same_type::MpiFftPlan::forward_into`): on a built same-type plan,
stepping `run_action` forward computes `forwardInto` on `v.gather b`, writing `v.result .forward
b r k` at every in-bounds slot of rank `r`'s finite output slice (and `0` past its length),
matching `v.slice .inverse r (fun e => globalTransform v.plan .forward (X e))` when stored. -/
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
      ∀ (dst_buf : List ℂ),
        dst_buf.length = rankLen (v.pencil .inverse) (v.rank r).val * v.plan.extra.prod →
        (∀ k < dst_buf.length,
          dst_buf[k]? = some (((forwardActions v.input
            (stageFor v.plan (bindKinds v.plan.axes v.kinds) .forward)
            (legsOf (orientationOf v.plan.transform) v.parts)).foldl
              (stepRankOp v.plan.full v.plan.extra.prod) (v.input, v.gather b)).2
                (v.rank r).val k)) →
        (∀ k < dst_buf.length, dst_buf[k]? = some (v.result .forward b r k)) ∧
        (∀ k, dst_buf.length ≤ k → v.result .forward b r k = 0) ∧
        (∀ X, v.Stored .forward b X → ∀ k < dst_buf.length,
          dst_buf[k]? = some (v.slice .inverse r (fun e => globalTransform v.plan .forward (X e)) k))) := by
  have hf := same_type_forward_into_forwardInto_final v.plan v.kinds v.input v.parts stage_count
    (v.gather b)
  refine ⟨hf.1, fun hlen => ?_⟩
  obtain ⟨hoor, hstep, hfold⟩ := hf.2 hlen
  refine ⟨hoor, hstep, fun dst_buf hdl hvals => ?_⟩
  exact built_result_finite_slice v .forward b r dst_buf hdl (fun k hk => by
    rw [hvals k hk, hfold]; rfl)

/-- **`Values.Built.result`** (`same_type::MpiFftPlan::inverse_into`): on a built same-type plan,
stepping `run_action` in reverse computes `inverseInto` on `v.gather b`, writing `v.result
.inverse b r k` at every in-bounds slot of rank `r`'s finite output slice (and `0` past its
length), matching `v.slice .forward r (fun e => globalTransform v.plan .inverse (X e))` when
stored. -/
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
      ∀ (dst_buf : List ℂ),
        dst_buf.length = rankLen (v.pencil .forward) (v.rank r).val * v.plan.extra.prod →
        (∀ k < dst_buf.length,
          dst_buf[k]? = some (((inverseActions v.input
            (stageFor v.plan (bindKinds v.plan.axes v.kinds) .inverse)
            (legsOf (orientationOf v.plan.transform) v.parts)).foldl
              (stepRankOp v.plan.full v.plan.extra.prod) (v.pencil .inverse, v.gather b)).2
                (v.rank r).val k)) →
        (∀ k < dst_buf.length, dst_buf[k]? = some (v.result .inverse b r k)) ∧
        (∀ k, dst_buf.length ≤ k → v.result .inverse b r k = 0) ∧
        (∀ X, v.Stored .inverse b X → ∀ k < dst_buf.length,
          dst_buf[k]? = some (v.slice .forward r (fun e => globalTransform v.plan .inverse (X e)) k))) := by
  have hf := same_type_inverse_into_inverseInto_final v.plan v.kinds v.input (v.pencil .inverse)
    v.parts stage_count (v.gather b)
  refine ⟨hf.1, fun hlen => ?_⟩
  obtain ⟨hoor, hstep, hfold⟩ := hf.2 hlen
  refine ⟨hoor, hstep, fun dst_buf hdl hvals => ?_⟩
  exact built_result_finite_slice v .inverse b r dst_buf hdl (fun k hk => by
    rw [hvals k hk, hfold]; rfl)

/-- **`Values.Built.result`** (`real::MpiFftPlan::forward_into`): on a built real plan (`rfftn`
or `irfftn`), `boundary_stage`, `fft_stage_op`, and `run_action` drive `forwardActions` to
produce `v.result .forward b r k` at every in-bounds slot of rank `r`'s finite output slice. -/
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
        bidx.val = (match o with | .r2c => 0 | .c2r => stage_count.val - 1)) ∧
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
      ∀ (dst_buf : List ℂ),
        dst_buf.length = rankLen (v.pencil .inverse) (v.rank r).val * v.plan.extra.prod →
        (∀ k < dst_buf.length,
          dst_buf[k]? = some (((forwardActions v.input
            (stageFor v.plan (bindKinds v.plan.axes v.kinds) .forward)
            (legsOf (orientationOf v.plan.transform) v.parts)).foldl
              (stepRankOp v.plan.full v.plan.extra.prod) (v.input, v.gather b)).2
                (v.rank r).val k)) →
        (∀ k < dst_buf.length, dst_buf[k]? = some (v.result .forward b r k)) ∧
        (∀ k, dst_buf.length ≤ k → v.result .forward b r k = 0) ∧
        (∀ X, v.Stored .forward b X → ∀ k < dst_buf.length,
          dst_buf[k]? = some (v.slice .inverse r (fun e => globalTransform v.plan .forward (X e)) k))) := by
  have hf := real_forward_into_forwardInto_final v.plan v.kinds v.input v.parts o ax norm ht
    stage_count (v.gather b)
  refine ⟨hf.1, fun hlen hpos => ?_⟩
  obtain ⟨hb, hop, hoor, hstep, hfold⟩ := hf.2 hlen hpos
  refine ⟨by cases o <;> exact hb, hop, hoor, hstep, fun dst_buf hdl hvals => ?_⟩
  exact built_result_finite_slice v .forward b r dst_buf hdl (fun k hk => by
    rw [hvals k hk, hfold]; rfl)

/-- **`Values.Built.result`** (`real::MpiFftPlan::inverse_into`): on a built real plan (`rfftn`
or `irfftn`), `boundary_stage`, `fft_stage_op`, and `run_action` drive `inverseActions` to
produce `v.result .inverse b r k` at every in-bounds slot of rank `r`'s finite output slice. -/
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
        bidx.val = (match o with | .r2c => 0 | .c2r => stage_count.val - 1)) ∧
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
      ∀ (dst_buf : List ℂ),
        dst_buf.length = rankLen (v.pencil .forward) (v.rank r).val * v.plan.extra.prod →
        (∀ k < dst_buf.length,
          dst_buf[k]? = some (((inverseActions v.input
            (stageFor v.plan (bindKinds v.plan.axes v.kinds) .inverse)
            (legsOf (orientationOf v.plan.transform) v.parts)).foldl
              (stepRankOp v.plan.full v.plan.extra.prod) (v.pencil .inverse, v.gather b)).2
                (v.rank r).val k)) →
        (∀ k < dst_buf.length, dst_buf[k]? = some (v.result .inverse b r k)) ∧
        (∀ k, dst_buf.length ≤ k → v.result .inverse b r k = 0) ∧
        (∀ X, v.Stored .inverse b X → ∀ k < dst_buf.length,
          dst_buf[k]? = some (v.slice .forward r (fun e => globalTransform v.plan .inverse (X e)) k))) := by
  have hf := real_inverse_into_inverseInto_final v.plan v.kinds v.input (v.pencil .inverse)
    v.parts o ax norm ht stage_count (v.gather b)
  refine ⟨hf.1, fun hlen hpos => ?_⟩
  obtain ⟨hb, hop, hoor, hstep, hfold⟩ := hf.2 hlen hpos
  refine ⟨by cases o <;> exact hb, hop, hoor, hstep, fun dst_buf hdl hvals => ?_⟩
  exact built_result_finite_slice v .inverse b r dst_buf hdl (fun k hk => by
    rw [hvals k hk, hfold]; rfl)

end PencilSpec.Impl.Fft.FftRoute.Execution
