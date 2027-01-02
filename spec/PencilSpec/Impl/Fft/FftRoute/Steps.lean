import Aeneas
import PencilSpec.Algorithm.Fft.DistributedFftRoute.StorageRun
import PencilSpec.Impl.FftRouteKernel
import PencilSpec.Impl.TransposeKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Array.Transpose.LocalTranspose
import PencilSpec.Impl.Array.Transpose.ExecutionSteps
import PencilSpec.Impl.Fft.FftRoute.Axis
import PencilSpec.Impl.Fft.FftRoute.Fold
import PencilSpec.Impl.Fft.FftRoute.Stage
import PencilSpec.Impl.Fft.FftRoute.Storage
import PencilSpec.Impl.Fft.FftRoute.Run
import PencilSpec.Impl.Fft.FftRoute.MoveLocal

/-! Staged kernel-effect predicates `MoveStep` (Identity, local parallel `fused_copy` chunks /
`fused_copy_block` outer slabs, distributed pack via `ExchangeBuffers.pack_loop_refines` + native
MPI wire delivery + in-place / overlap-callback / views unpack) and `StageStep` (`fold_len`
empty-fold no-write branch before view construction, and non-empty `fold_strides` +
`fft_stage_op`/`effective_kind` + 1-D strided-view transform), parameterized explicitly by the
extracted kernel functions so composed final theorems expose every value-computing kernel. -/
namespace PencilSpec.Impl.Fft.FftRoute.Steps

open Aeneas Aeneas.Std Result
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Impl.TransposeKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.Array.Transpose.Shared (starts ends)
open PencilSpec.Impl.Array.Transpose.LocalCopy (CloneFromValid)
open PencilSpec.Impl.Array.Transpose.LocalTranspose (FusedPlanOf)
open PencilSpec.Impl.Array.Transpose.ExecutionSteps (unpack_from_in_place_final
  unpack_from_views_final)
open PencilSpec.Impl.Array.Transpose.ExchangeBuffers (PackPeerInputs UnpackPeerInputs
  SelfCopyInputs pack_loop_refines)
open PencilSpec.Impl.Array.Transpose.SlabCopy (CoversSlabs)
open PencilSpec.Impl.Array.Transpose.TransferBounds (wireSendEquiv wireRecvEquiv)
open PencilSpec.Impl.Fft.FftRoute.Axis (avals)
open PencilSpec.Impl.Fft.FftRoute.Fold (fold_len_spec checkedProd_eq_prod
  fold_is_empty_foldEmpty_final)
open PencilSpec.Impl.Fft.FftRoute.Stage (r2r_stages_run_stageFor_final)
open PencilSpec.Impl.Fft.FftRoute.Storage (fold_strides_foldStage_final)
open PencilSpec.Impl.Fft.FftRoute.Run (realOrientation toStageOp toMathDir fftScaleOf
  run_c2c_stage_stageFor_final execute_real_stageFor_final)
open PencilSpec.Impl.Fft.FftRoute.MoveLocal (fused_copy_chunks_localTransposeAt
  fused_copy_block_slabs_localTransposeAt)
open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal (Layout SameBox localTransposeAt)
open PencilSpec.Algorithm.Array.TransposeDistributed (Pencil DecompChange sendSize sendDisp
  recvSize recvDisp sendLen recvLen sendRegion recvRegion unpackWriter unpackWriter_spec)
open PencilSpec.Algorithm.Array.TransposeExchange (sendBuffer exchangedBuffer distributedDstBuf
  exchangeSlot unpackSlot_value valid_of_change)
open PencilSpec.Algorithm.Array.TransposeExecution (unpackFrom selfPacked selfPacked_eq selfCopy)
open PencilSpec.Algorithm.Array.TransposeBuffer (PeerSlot)
open PencilSpec.Algorithm.Array.RegionWalk.Distributed (permuteRegion)
open PencilSpec.Spec.Fft.Dft (R2rKind r2rCoeff dftKernel)
open PencilSpec.Spec.Fft.FftApi (FftNorm)
open PencilSpec.Spec.Fft.DistributedFft (ApiDir Plan)
open PencilSpec.Algorithm.Fft.PlanBuild (kindWord)
open PencilSpec.Algorithm.Fft.DistributedFftRoute
open PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold (stageFold foldDims foldLen_eq
  maskBelow maskAbove)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteExecution (stageFor)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.StorageRun (moveBuf foldStage lineOp lineLens
  LineShape)

/-! ## Explicit value-kernel parameter bundles -/

/-- Value-computing transpose kernels used on in-place / overlap transitions (`run_transition`,
`run_in_place`). Passing this bundle inline exposes every kernel syntactically in final theorem
types without hiding them behind opaque definitions. -/
structure MoveInPlaceKernels where
  fusedCopy : core.clone.Clone ℂ → Std.Usize → Std.Usize → Slice Std.Usize → Slice Std.Usize →
    Slice Std.Usize → Option Std.Usize → Slice Std.Usize → Slice ℂ → Slice ℂ → Std.Usize →
    Result ((Slice Std.Usize) × (Slice ℂ))
  fusedCopyBlock : core.clone.Clone ℂ → Std.Usize → Slice Std.Usize → Slice Std.Usize →
    Slice Std.Usize → Option Std.Usize → Slice Std.Usize → Slice ℂ → Slice ℂ → Std.Usize →
    Result ((Slice Std.Usize) × (Slice ℂ))
  peerTransfer : PeerSegment → Bool → Option Std.Usize → Option Std.Usize → Std.Usize →
    Result (core.result.Result (Option PeerTransferSlice) TransposeKernelError)
  batchBounds : Std.Usize → Std.Usize → Std.Usize → Std.Usize → Std.Usize → Std.Usize →
    Result (core.result.Result BatchBlockBounds TransposeKernelError)
  copyRegion : core.marker.Copy ℂ → Slice Std.Usize → Std.Usize → Bool → Std.Usize → Std.Usize →
    Slice Std.Usize → Slice Std.Usize → Bool → Std.Usize → Std.Usize → Slice Std.Usize →
    Slice Std.Usize → Slice ℂ → Slice ℂ →
    Result ((core.result.Result Unit TransposeKernelError) × (Slice Std.Usize) × (Slice Std.Usize) ×
      (Slice ℂ))
  slabSplit : Slice Std.Usize → Slice Std.Usize → Std.Usize →
    Result (core.result.Result (Option SlabSplit) TransposeKernelError)
  packedStrides : Slice Std.Usize → Slice Std.Usize →
    Result ((core.result.Result Std.Usize TransposeKernelError) × (Slice Std.Usize))
  slabWalk : Slice Std.Usize → Slice Std.Usize → Std.Usize → Std.Usize → Std.Usize → Std.Usize →
    Std.Usize → Std.Usize → Std.Usize → Std.Usize → Std.Usize →
    Result ((core.result.Result RegionWalkSummary TransposeKernelError) × (Slice Std.Usize))

/-- Value-computing transpose kernels used on out-of-place routes (adds `region_spatial_len` for
`unpack_views` -> `copy_self_region_regions`). -/
structure MoveOutOfPlaceKernels extends MoveInPlaceKernels where
  regionSpatialLen : Slice AxisRange → Result (core.result.Result Std.Usize TransposeKernelError)

/-- Value-computing stage kernels used on real plans (`rfftn`, `irfftn`). -/
structure StageRealKernels where
  foldLen : Array Std.Usize 3#usize → Result (core.result.Result Std.Usize RouteKernelError)
  foldIsEmpty : Array Std.Usize 3#usize → Result Bool
  foldStrides : Array Std.Usize 3#usize →
    Result (core.result.Result (Array Std.Isize 3#usize) RouteKernelError)
  fftStageOp : Option FftRouteKernel.Orientation → Bool → Bool → Result FftStageOp

/-- Value-computing stage kernels used on same-type plans (`fftn`, `r2rn`, `dhtn`). -/
structure StageSameTypeKernels extends StageRealKernels where
  effectiveKind : Bool → Std.Usize → Result Std.Usize

/-! ## Distributed unpack agreement lemmas -/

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

/-- On every active destination slot `< (Q.layout c).localLen * E` of a valid coordinate `c`,
out-of-place views unpacking with direct `selfCopy` and `exchangedBuffer` writes
`distributedDstBuf`. -/
lemma unpackFrom_selfCopy_exchanged_eq_distributedDstBuf {N M : ℕ} {α : Type}
    (P Q : Pencil N M) (t : Fin M) (h : DecompChange P Q t) (E : ℕ)
    (b : (Fin M → ℕ) → ℕ → α) (fallback : α) (before : ℕ → α)
    (c : Fin M → ℕ) (hc : Q.Valid c) (slot : ℕ) (hlt : slot < (Q.layout c).localLen * E) :
    unpackFrom P Q t h E c hc
      (selfCopy P b c)
      (exchangedBuffer P Q t c (valid_of_change h hc t) E b)
      before slot = distributedDstBuf P Q t h E b fallback c slot := by
  unfold unpackFrom distributedDstBuf
  rw [dite_eq_left hc, dite_eq_left hlt, dite_eq_left hlt]
  dsimp only
  set w := unpackWriter P Q t h c hc E slot hlt
  have hw := (unpackWriter_spec P Q t h c hc E slot hlt).1
  by_cases hself : w.1.val = c t
  · rw [ite_eq_left hself]
    unfold selfCopy PencilSpec.Algorithm.Array.TransposeExchange.selfCopyValue
    rw [unpackSlot_value P Q t c (valid_of_change h hc t) E b w.1 w.2.1 w.2.2 hw]
    have hupd : Function.update c t w.1.val = c := by rw [hself, Function.update_eq_self]
    rw [hupd]
  · rw [ite_eq_right hself]
    rfl

/-- Two decomposition changes between the same pencils must agree on the unique changed axis. -/
lemma decompChange_unique_axis {N M : ℕ} {P Q : Pencil N M} {t₁ t₂ : Fin M}
    (h₁ : DecompChange P Q t₁) (h₂ : DecompChange P Q t₂) : t₁ = t₂ := by
  by_contra hne
  exact h₁.changed (h₂.off t₁ hne)

/-- Reading a finite per-rank buffer list as a total slot function (defaulting past length to `0`). -/
def bufFn {M : ℕ} (bufs : (Fin M → ℕ) → List ℂ) (c : Fin M → ℕ) (i : ℕ) : ℂ :=
  (bufs c)[i]?.getD 0

/-- For receiver `c` and receive slot `i : Fin (recvLen P Q t c E)`, the sender slot on peer
`Function.update c t u.1.val` that native MPI delivers into `i`. -/
noncomputable def peerSendSlot {N M : ℕ} (P Q : Pencil N M) (t : Fin M) (c : Fin M → ℕ)
    (hct : c t < P.parts t) (E : ℕ) (i : Fin (recvLen P Q t c E)) :
    Fin (sendLen P Q t (Function.update c t
      ((PeerSlot.peerEquiv (P.parts t) E (recvSize P Q t c)).symm i).1.val) E) :=
  let u := (PeerSlot.peerEquiv (P.parts t) E (recvSize P Q t c)).symm i
  PeerSlot.peerEquiv (P.parts t) E (sendSize P Q t (Function.update c t u.1.val))
    ⟨⟨c t, hct⟩, u.2.1, exchangeSlot P Q t c u.1 u.2.2⟩

lemma sendBuffer_peerSendSlot_eq_exchangedBuffer {N M : ℕ} {α : Type}
    (P Q : Pencil N M) (t : Fin M) (c : Fin M → ℕ) (hct : c t < P.parts t) (E : ℕ)
    (src : (Fin M → ℕ) → ℕ → α) (i : Fin (recvLen P Q t c E)) :
    sendBuffer P Q t (Function.update c t
      ((PeerSlot.peerEquiv (P.parts t) E (recvSize P Q t c)).symm i).1.val) E src
      (peerSendSlot P Q t c hct E i) =
      exchangedBuffer P Q t c hct E src i := rfl

lemma peerSendSlot_peer_val {N M : ℕ} (P Q : Pencil N M) (t : Fin M) (c : Fin M → ℕ)
    (hct : c t < P.parts t) (E : ℕ) (i : Fin (recvLen P Q t c E)) :
    ((PeerSlot.peerEquiv (P.parts t) E (sendSize P Q t (Function.update c t
      ((PeerSlot.peerEquiv (P.parts t) E (recvSize P Q t c)).symm i).1.val))).symm
      (peerSendSlot P Q t c hct E i)).1.val = c t := by
  unfold peerSendSlot
  rw [Equiv.symm_apply_apply]

lemma sendBuffer_congr {N M : ℕ} (P Q : Pencil N M) (t : Fin M) (c : Fin M → ℕ) (E : ℕ)
    (b₁ b₂ : (Fin M → ℕ) → ℕ → ℂ)
    (hb : ∀ i < (P.layout c).localLen * E, b₁ c i = b₂ c i)
    (i : Fin (sendLen P Q t c E)) :
    sendBuffer P Q t c E b₁ i = sendBuffer P Q t c E b₂ i := by
  unfold sendBuffer PencilSpec.Algorithm.Array.TransposeExchange.packValue
  set p := (PeerSlot.peerEquiv (P.parts t) E (sendSize P Q t c)).symm i
  apply hb
  have hpos : 0 < (sendRegion P Q t c p.1.val).size := Nat.lt_of_le_of_lt (Nat.zero_le _) p.2.2.isLt
  have hext : ∀ a, 0 < (sendRegion P Q t c p.1.val).ext a := fun a => by
    by_contra h0; push Not at h0
    have he0 : (sendRegion P Q t c p.1.val).ext a = 0 := by omega
    have hs0 : (sendRegion P Q t c p.1.val).size = 0 := by
      unfold PencilSpec.Algorithm.Array.TransposeDistributed.Region.size
      exact Finset.prod_eq_zero (Finset.mem_univ a) he0
    omega
  have hmem := PencilSpec.Algorithm.Array.TransposeDistributed.Region.payloadCoord_mem
    (sendRegion P Q t c p.1.val) hext p.2.2.val p.2.2.isLt
  have hsub : (P.layout c).inBox
      (PencilSpec.Algorithm.Array.TransposeDistributed.Region.payloadCoord
        (sendRegion P Q t c p.1.val) p.2.2.val) := fun a => by
    have ha := hmem a
    simp only [sendRegion, PencilSpec.Algorithm.Array.TransposeDistributed.Region.inter] at ha
    change (P.box c).lo a ≤ _ ∧ _ < (P.box c).hi a
    rcases ha with ⟨h1, h2⟩
    split_ifs at h2 with hm
    · exact ⟨le_trans (le_max_left _ _) h1, lt_of_lt_of_le h2 (min_le_left _ _)⟩
    · omega
  have hoff := PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal.Layout.off_lt_localLen
    (P.layout c) _ hsub
  have he : p.2.1.val < E := p.2.1.isLt
  have hmul : (p.2.1.val + 1) * (P.layout c).localLen ≤ E * (P.layout c).localLen :=
    Nat.mul_le_mul_right _ (Nat.succ_le_of_lt he)
  rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm E] at hmul
  omega

lemma distributedDstBuf_congr {N M : ℕ} (P Q : Pencil N M) (t : Fin M) (h : DecompChange P Q t)
    (E : ℕ) (b₁ b₂ : (Fin M → ℕ) → ℕ → ℂ) (fallback : ℂ) (c : Fin M → ℕ) (hc : Q.Valid c)
    (hb : ∀ c', P.Valid c' → ∀ i < (P.layout c').localLen * E, b₁ c' i = b₂ c' i)
    (slot : ℕ) (hlt : slot < (Q.layout c).localLen * E) :
    distributedDstBuf P Q t h E b₁ fallback c slot =
      distributedDstBuf P Q t h E b₂ fallback c slot := by
  unfold distributedDstBuf
  rw [dite_eq_left hc, dite_eq_left hlt, dite_eq_left hc, dite_eq_left hlt]
  dsimp only
  set w := unpackWriter P Q t h c hc E slot hlt
  have hw := (unpackWriter_spec P Q t h c hc E slot hlt).1
  rw [unpackSlot_value P Q t c (valid_of_change h hc t) E b₁ w.1 w.2.1 w.2.2 hw,
    unpackSlot_value P Q t c (valid_of_change h hc t) E b₂ w.1 w.2.1 w.2.2 hw]
  set cp := Function.update c t w.1.val
  have hval : P.Valid cp := by
    intro s
    by_cases hs : s = t
    · subst hs; simp [cp, w.1.isLt]
    · simp [cp, Function.update_of_ne hs, h.parts, hc s]
  apply hb cp hval
  have hsub : (P.layout cp).inBox w.2.2 := fun a => by
    have ha := hw a
    simp only [recvRegion, PencilSpec.Algorithm.Array.TransposeDistributed.Region.inter] at ha
    change (P.box cp).lo a ≤ _ ∧ _ < (P.box cp).hi a
    rcases ha with ⟨h1, h2⟩
    split_ifs at h2 with hm
    · exact ⟨le_trans (le_max_left _ _) h1, lt_of_lt_of_le h2 (min_le_left _ _)⟩
    · omega
  have hoff := PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal.Layout.off_lt_localLen
    (P.layout cp) _ hsub
  have he : w.2.1.val < E := w.2.1.isLt
  have hmul : (w.2.1.val + 1) * (P.layout cp).localLen ≤ E * (P.layout cp).localLen :=
    Nat.mul_le_mul_right _ (Nat.succ_le_of_lt he)
  rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm E] at hmul
  omega

/-! ## `MoveStep`: Identity, Local (`fused_copy` chunks / `fused_copy_block` slabs), and Distributed
(`pack_source` via `pack_loop_refines` + MPI wire delivery + `unpack_in_place` / `unpack_views`) -/

/-- Local transpose execution on rank `c` (`FusedPlan::copy_with_exec`): either empty active slice,
whole-slice / multi-batch `fused_copy` chunks over `CoversSlabs E chunks`, or single-batch parallel
outer-axis slabs via `fused_copy_block` over `CoversSlabs ((vals ext')[rank - 1]!) slabs`. -/
def LocalMoveExec (mk : MoveInPlaceKernels) {N M : ℕ} (E : ℕ) (P Q : Pencil N M) (c : Fin M → ℕ)
    (srcBuf dstBefore dstFinal : List ℂ) : Prop :=
  (Q.layout c).localLen * E ≤ dstFinal.length ∧
  (∀ x, (Q.layout c).localLen * E ≤ x → dstFinal[x]? = dstBefore[x]?) ∧
  ((P.layout c).localLen * E = 0 ∨
   ∃ (instClone : core.clone.Clone ℂ) (_ : CloneFromValid instClone)
     (_ : (P.layout c).localLen * E ≤ Usize.max)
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
           mk.fusedCopy instClone local_len summary.rank ext' ss' ds' summary.src_unit_axis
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
           (∀ i < (P.layout c).localLen - s.1 * outer_ss, src_s.val[i]? = srcBuf[s.1 * outer_ss + i]?) →
         ∀ counter' dst_s',
           mk.fusedCopyBlock instClone summary.rank ext_slab ss' ds' summary.src_unit_axis
             counter src_s dst_s 0#usize = ok (counter', dst_s') →
           ∀ y < s.2 * slab_len, dstFinal[s.1 * slab_len + y]? = dst_s'.val[y]?))

/-- Distributed pack execution on rank `cS` (`TransposePlanCore::pack_source`, composing
`peer_transfer_slice`, `batch_block_bounds`, and `copy_region` across all peers `0 .. P.parts t`).
When `skipSelf = false` (`inPlace` / `overlapCallback`), `skip_coord = none` so self IS packed into
`sendFinal`; when `skipSelf = true` (`views`), `skip_coord = some selfCoord` so self is skipped
and only non-self peers are packed into `sendFinal`. -/
def DistPackExec (mk : MoveInPlaceKernels) (skipSelf : Bool) {n M : ℕ} (E : ℕ)
    (P Q : Pencil (n + 1) M) (t : Fin M) (w : Equiv.Perm (Fin (n + 1))) (cS : Fin M → ℕ)
    (instCopy : core.marker.Copy ℂ) (extra_count : Std.Usize)
    (srcBuf sendFinal : List ℂ) : Prop :=
  ∃ (src_local_len selfCoord : Std.Usize)
    (peers : Fin (P.parts t) → PeerSegment)
    (packBuf : Fin (P.parts t + 1) → List ℂ),
    let skip_coord : Option Std.Usize := if skipSelf then some selfCoord else none
    extra_count.val = E ∧
    src_local_len.val = (P.layout cS).localLen ∧
    (∀ k : Fin (P.parts t),
      (peers k).send_len.val = sendSize P Q t cS k.val ∧
      (peers k).send_displacement.val = sendDisp P Q t cS k.val ∧
      ((peers k).coordinate = selfCoord ↔ k.val = cS t)) ∧
    sendLen P Q t cS E ≤ Usize.max ∧
    (P.layout cS).localLen * E ≤ Usize.max ∧
    (∀ k : Fin (P.parts t), sendLen P Q t cS E ≤ (packBuf k.castSucc).length) ∧
    (∀ k : Fin (P.parts t),
      (mk.peerTransfer (peers k) true skip_coord none extra_count = ok (.Ok none) →
        packBuf k.succ = packBuf k.castSucc) ∧
      (∀ sl, mk.peerTransfer (peers k) true skip_coord none extra_count = ok (.Ok (some sl)) →
        ∃ (inp : PackPeerInputs n), inp.Valid P Q t w cS k ∧
          (∀ x, x < sl.segment_start.val ∨ sl.segment_end.val ≤ x →
            (packBuf k.succ)[x]? = (packBuf k.castSucc)[x]?) ∧
          ∀ (batch : Std.Usize), batch.val < E →
            ∀ b, mk.batchBounds batch 0#usize src_local_len batch sl.segment_start
                sl.spatial_len = ok (.Ok b) →
            ∀ (src_s dst_s : Slice ℂ),
              src_s.length = (P.layout cS).localLen →
              dst_s.length = sl.spatial_len.val →
              (∀ i < src_s.length, src_s.val[i]? = srcBuf[b.src_start.val + i]?) →
              (∀ i < dst_s.length, dst_s.val[i]? = (packBuf k.castSucc)[b.dst_start.val + i]?) →
              ∀ c1 c2 dst',
                mk.copyRegion instCopy inp.extent inp.outer_len false inp.start
                  inp.rs inp.stride inp.sc true 0#usize 1#usize
                  inp.stride inp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                ∀ i < sl.spatial_len.val, (packBuf k.succ)[b.dst_start.val + i]? = dst'.val[i]?)) ∧
    sendFinal = packBuf (Fin.last (P.parts t)) ∧
    sendLen P Q t cS E ≤ sendFinal.length

/-- **`DistPackExec` genuinely derives `sendBuffer` via `ExchangeBuffers.pack_loop_refines`**:
on `skipSelf = false` (`inPlace` / `overlapCallback`) every slot (including self) equals
`sendBuffer`; on `skipSelf = true` (`views`) every non-self slot equals `sendBuffer`. -/
lemma distPackExec_refines {n M : ℕ} (skipSelf : Bool) (E : ℕ) (P Q : Pencil (n + 1) M)
    (t : Fin M) (w : Equiv.Perm (Fin (n + 1))) (cS : Fin M → ℕ)
    (instCopy : core.marker.Copy ℂ) (extra_count : Std.Usize)
    (srcBufs : (Fin M → ℕ) → List ℂ) (sendFinal : List ℂ)
    (hsrcLen : (P.layout cS).localLen * E ≤ (srcBufs cS).length)
    (hpack : DistPackExec
      ⟨fused_copy, fused_copy_block, peer_transfer_slice, batch_block_bounds, copy_region,
       select_slab_split, packed_walk_strides, slab_walk⟩
      skipSelf E P Q t w cS instCopy extra_count (srcBufs cS) sendFinal) :
    sendLen P Q t cS E ≤ sendFinal.length ∧
    (∀ i : Fin (sendLen P Q t cS E),
      (skipSelf = false ∨
        ((PeerSlot.peerEquiv (P.parts t) E (sendSize P Q t cS)).symm i).1.val ≠ cS t) →
      sendFinal[(wireSendEquiv P Q t w cS E i).val]? =
        some (sendBuffer P Q t cS E (bufFn srcBufs) i)) := by
  obtain ⟨src_local_len, selfCoord, peers, packBuf, hex, hsrcLoc, hpeers, hsendFit, hsrcFit,
    hpackLen, hpackSteps, hfin, hfinLen⟩ := hpack
  subst hex
  refine ⟨hfinLen, fun i hmode => ?_⟩
  let skip_coord : Option Std.Usize := if skipSelf then some selfCoord else none
  have hRef := (pack_loop_refines (inst := instCopy) P Q t w cS peers skip_coord extra_count
    src_local_len (bufFn srcBufs)
    (fun k => ⟨(hpeers k).1, (hpeers k).2.1⟩) hsrcLoc hsendFit hsrcFit).2
    (srcBufs cS) packBuf hsrcLen
    (fun idx hidx => by
      have hlt : idx < (srcBufs cS).length := lt_of_lt_of_le hidx hsrcLen
      simp [bufFn, List.getElem?_eq_getElem hlt])
    hpackLen hpackSteps
  have hi := hRef.1 i
  dsimp only at hi
  rw [hfin]
  have hneq : skip_coord ≠ some (peers ((PeerSlot.peerEquiv (P.parts t) extra_count.val
      (sendSize P Q t cS)).symm i).1).coordinate := by
    cases skipSelf with
    | false => simp [skip_coord]
    | true =>
      rcases hmode with hfalse | hne
      · cases hfalse
      · simp only [skip_coord, ↓reduceIte, ne_eq, Option.some.injEq]
        intro heq
        exact hne ((hpeers _).2.2.mp heq.symm)
  rwa [ite_eq_right hneq] at hi

/-- Distributed in-place / overlap-callback execution on rank `c` (`pack_source` with
`skip_self = false` across all row peers -> native MPI non-self wire delivery ->
`TransposePlanCore::unpack_in_place` taking self from rank `c`'s own packed `sendBufs c`). -/
def DistInPlaceMoveExec (mk : MoveInPlaceKernels) {n M : ℕ} (E : ℕ) (P Q : Pencil (n + 1) M)
    (t : Fin M) (hch : DecompChange P Q t) (c : Fin M → ℕ) (hc : Q.Valid c)
    (srcBufs : (Fin M → ℕ) → List ℂ) (dstFinal : List ℂ) : Prop :=
  ∃ (instCopy : core.marker.Copy ℂ) (w : Equiv.Perm (Fin (n + 1)))
    (extra_count dst_local_len selfCoord : Std.Usize)
    (peers : Fin (P.parts t) → PeerSegment) (before : ℕ → ℂ)
    (sendBufs : (Fin M → ℕ) → List ℂ) (recv_buf : List ℂ) (dstBuf : Fin (P.parts t + 1) → List ℂ),
    extra_count.val = E ∧
    dst_local_len.val = (Q.layout c).localLen ∧
    (∀ j : Fin (P.parts t),
      (peers j).send_len.val = sendSize P Q t c j.val ∧
      (peers j).send_displacement.val = sendDisp P Q t c j.val ∧
      (peers j).receive_len.val = recvSize P Q t c j.val ∧
      (peers j).receive_displacement.val = recvDisp P Q t c j.val ∧
      ((peers j).coordinate = selfCoord ↔ j.val = c t)) ∧
    (Q.layout c).localLen * E ≤ Usize.max ∧
    sendLen P Q t c E ≤ Usize.max ∧
    recvLen P Q t c E ≤ Usize.max ∧
    (∀ p : Fin (P.parts t),
      DistPackExec mk false E P Q t w (Function.update c t p.val) instCopy extra_count
        (srcBufs (Function.update c t p.val)) (sendBufs (Function.update c t p.val))) ∧
    recvLen P Q t c E ≤ recv_buf.length ∧
    (∀ i : Fin (recvLen P Q t c E),
      let u := (PeerSlot.peerEquiv (P.parts t) E (recvSize P Q t c)).symm i
      u.1.val ≠ c t →
      let cp := Function.update c t u.1.val
      recv_buf[(wireRecvEquiv P Q t w c E i).val]? =
        (sendBufs cp)[(wireSendEquiv P Q t w cp E
            (peerSendSlot P Q t c (valid_of_change hch hc t) E i)).val]?) ∧
    (∀ x < (dstBuf 0).length, (dstBuf 0)[x]? = some (before x)) ∧
    (∀ j : Fin (P.parts t), (Q.layout c).localLen * E ≤ (dstBuf j.castSucc).length) ∧
    (∀ j : Fin (P.parts t),
      (mk.peerTransfer (peers j) false none (some selfCoord) extra_count = ok (.Ok none) →
        dstBuf j.succ = dstBuf j.castSucc) ∧
      (∀ sl, mk.peerTransfer (peers j) false none (some selfCoord) extra_count =
          ok (.Ok (some sl)) →
        let src_eff := if sl.use_send_source then sendBufs c else recv_buf
        ∃ (peerInp : UnpackPeerInputs n), peerInp.Valid P Q t w c j ∧
          (((∀ x, (Q.layout c).localLen * E ≤ x → (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
            ∃ chunks : List (ℕ × ℕ),
              CoversSlabs E chunks ∧
              ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                ∀ (src_batch dst_batch : Std.Usize),
                  src_batch.val = ch.1 + i → dst_batch.val = i →
                  ∀ b, mk.batchBounds src_batch sl.segment_start sl.spatial_len dst_batch
                    0#usize dst_local_len = ok (.Ok b) →
                  ∀ (src_s dst_s : Slice ℂ),
                    src_s.length = sl.spatial_len.val → dst_s.length = (Q.layout c).localLen →
                    (∀ s < src_s.length, src_s.val[s]? = src_eff[b.src_start.val + s]?) →
                    (∀ y < dst_s.length, dst_s.val[y]? =
                      (dstBuf j.castSucc)[ch.1 * (Q.layout c).localLen + b.dst_start.val + y]?) →
                    ∀ c1 c2 dst',
                      mk.copyRegion instCopy peerInp.extent peerInp.outer_len true peerInp.start
                        peerInp.rs peerInp.stride peerInp.sc false peerInp.start
                        peerInp.rs peerInp.stride peerInp.dc src_s dst_s =
                        ok (.Ok (), c1, c2, dst') →
                      ∀ y < (Q.layout c).localLen,
                        (dstBuf j.succ)[ch.1 * (Q.layout c).localLen + b.dst_start.val + y]? =
                          dst'.val[y]?)
          ∨
          (E = 1 ∧
            (∀ x, (Q.layout c).localLen ≤ x → (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
            ∃ split, mk.slabSplit peerInp.extent peerInp.stride peerInp.start =
                ok (.Ok (some split)) ∧
            ∀ b, mk.batchBounds 0#usize sl.segment_start sl.spatial_len 0#usize 0#usize
              dst_local_len = ok (.Ok b) →
            ∀ pmax pstride, mk.packedStrides peerInp.extent peerInp.pstride_buf =
              ok (.Ok pmax, pstride) →
            ∀ (ax : Fin (n + 1)), split.axis.val = ax.val →
            ∃ slabs : List (ℕ × ℕ),
              CoversSlabs ((permuteRegion w (recvRegion P Q t c j.val)).ext ax) slabs ∧
              (∀ x < (Q.layout c).localLen,
                x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
              ∀ (src_s dst_s : Slice ℂ),
                src_s.length = sl.spatial_len.val → dst_s.length = (Q.layout c).localLen →
                (∀ s < src_s.length, src_s.val[s]? = src_eff[b.src_start.val + s]?) →
                (∀ y < dst_s.length, dst_s.val[y]? = (dstBuf j.castSucc)[y]?) →
                ∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice ℂ),
                  first.val = s.1 → count.val = s.2 →
                  base.val = split.dst_start.val + s.1 * split.slab.val →
                  part.length = s.2 * split.slab.val →
                  (∀ y < part.length, part.val[y]? = dst_s.val[base.val + y]?) →
                  ∀ ssum sext dsum dext c1 c2 part',
                    mk.slabWalk peerInp.extent pstride 0#usize peerInp.outer_len
                      peerInp.run_len 1#usize pmax split.axis first count 0#usize =
                      ok (.Ok ssum, sext) →
                    mk.slabWalk peerInp.extent peerInp.stride peerInp.start
                      peerInp.outer_len peerInp.run_len peerInp.rs
                      peerInp.max_off split.axis first count base = ok (.Ok dsum, dext) →
                    mk.copyRegion instCopy sext ssum.outer_len false ssum.start ssum.run_stride
                      pstride peerInp.sc false dsum.start dsum.run_stride peerInp.stride
                      peerInp.dc src_s part = ok (.Ok (), c1, c2, part') →
                    ∀ y < part.length, (dstBuf j.succ)[base.val + y]? = part'.val[y]?)))) ∧
    dstFinal = dstBuf (Fin.last (P.parts t)) ∧
    (Q.layout c).localLen * E ≤ dstFinal.length

/-- Distributed out-of-place views execution on rank `c` (`pack_source` with `skip_self = true`
across all row peers -> native MPI non-self wire delivery -> `TransposePlanCore::unpack_views`,
composing direct self-region copy via `region_spatial_len` + `copy_self_region_regions` and
non-self peer unpack via `transfer_region_regions`). -/
def DistViewsMoveExec (mk : MoveOutOfPlaceKernels) {n M : ℕ} (E : ℕ) (P Q : Pencil (n + 1) M)
    (t : Fin M) (hch : DecompChange P Q t) (c : Fin M → ℕ) (hc : Q.Valid c)
    (srcBufs : (Fin M → ℕ) → List ℂ) (dstFinal : List ℂ) : Prop :=
  ∃ (instCopy : core.marker.Copy ℂ) (w : Equiv.Perm (Fin (n + 1)))
    (extra_count src_local_len dst_local_len : Std.Usize)
    (self_ranges : Slice AxisRange) (selfCoord : Std.Usize)
    (peers : Fin (P.parts t) → PeerSegment) (before : ℕ → ℂ)
    (sendBufs : (Fin M → ℕ) → List ℂ)
    (recv_buf dstBefore dstAfterSelf : List ℂ) (dstBuf : Fin (P.parts t + 1) → List ℂ),
    extra_count.val = E ∧
    starts self_ranges = List.ofFn (sendRegion P Q t c (c t)).lo ∧
    ends self_ranges = List.ofFn (sendRegion P Q t c (c t)).hi ∧
    (sendRegion P Q t c (c t)).size ≤ Usize.max ∧
    src_local_len.val = (P.layout c).localLen ∧
    dst_local_len.val = (Q.layout c).localLen ∧
    (∀ j : Fin (P.parts t),
      (peers j).receive_len.val = recvSize P Q t c j.val ∧
      (peers j).receive_displacement.val = recvDisp P Q t c j.val ∧
      ((peers j).coordinate = selfCoord ↔ j.val = c t)) ∧
    (P.layout c).localLen * E ≤ Usize.max ∧
    (Q.layout c).localLen * E ≤ Usize.max ∧
    recvLen P Q t c E ≤ Usize.max ∧
    dstBuf 0 = dstAfterSelf ∧
    (∀ p : Fin (P.parts t),
      DistPackExec mk.toMoveInPlaceKernels true E P Q t w (Function.update c t p.val) instCopy
        extra_count (srcBufs (Function.update c t p.val)) (sendBufs (Function.update c t p.val))) ∧
    recvLen P Q t c E ≤ recv_buf.length ∧
    (∀ i : Fin (recvLen P Q t c E),
      let u := (PeerSlot.peerEquiv (P.parts t) E (recvSize P Q t c)).symm i
      u.1.val ≠ c t →
      let cp := Function.update c t u.1.val
      recv_buf[(wireRecvEquiv P Q t w c E i).val]? =
        (sendBufs cp)[(wireSendEquiv P Q t w cp E
            (peerSendSlot P Q t c (valid_of_change hch hc t) E i)).val]?) ∧
    (Q.layout c).localLen * E ≤ dstBefore.length ∧
    (∀ x < dstBefore.length, dstBefore[x]? = some (before x)) ∧
    (∀ j : Fin (P.parts t), (Q.layout c).localLen * E ≤ (dstBuf j.castSucc).length) ∧
    (E = 0 → dstAfterSelf = dstBefore) ∧
    (∀ spU, 0 < E → mk.regionSpatialLen self_ranges = ok (.Ok spU) →
      (spU.val = 0 → dstAfterSelf = dstBefore) ∧
      (0 < spU.val →
        ∃ (selfInp : SelfCopyInputs n), selfInp.Valid P Q t c ∧
          (((∀ x, (Q.layout c).localLen * E ≤ x → dstAfterSelf[x]? = dstBefore[x]?) ∧
            ∃ chunks : List (ℕ × ℕ),
              CoversSlabs E chunks ∧
              ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                ∀ (src_batch dst_batch : Std.Usize),
                  src_batch.val = ch.1 + i → dst_batch.val = i →
                  ∀ b, mk.batchBounds src_batch 0#usize src_local_len dst_batch 0#usize
                    dst_local_len = ok (.Ok b) →
                  ∀ (src_s dst_s : Slice ℂ),
                    src_s.length = (P.layout c).localLen → dst_s.length = (Q.layout c).localLen →
                    (∀ i < src_s.length, src_s.val[i]? = (srcBufs c)[b.src_start.val + i]?) →
                    (∀ y < dst_s.length, dst_s.val[y]? =
                      dstBefore[ch.1 * (Q.layout c).localLen + b.dst_start.val + y]?) →
                    ∀ c1 c2 dst',
                      mk.copyRegion instCopy selfInp.extent selfInp.outer_len false selfInp.sstart
                        selfInp.srs selfInp.sstride selfInp.sc false selfInp.dstart selfInp.drs
                        selfInp.dstride selfInp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                      ∀ y < (Q.layout c).localLen,
                        dstAfterSelf[ch.1 * (Q.layout c).localLen + b.dst_start.val + y]? =
                          dst'.val[y]?)
          ∨
          (E = 1 ∧
            (∀ x, (Q.layout c).localLen ≤ x → dstAfterSelf[x]? = dstBefore[x]?) ∧
            ∃ split, mk.slabSplit selfInp.extent selfInp.dstride selfInp.dstart =
                ok (.Ok (some split)) ∧
            ∀ b, mk.batchBounds 0#usize 0#usize src_local_len 0#usize 0#usize dst_local_len =
              ok (.Ok b) →
            ∀ (ax : Fin (n + 1)), split.axis.val = ax.val →
            ∃ slabs : List (ℕ × ℕ),
              CoversSlabs ((sendRegion P Q t c (c t)).ext ax) slabs ∧
              (∀ x < (Q.layout c).localLen,
                x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                dstAfterSelf[x]? = dstBefore[x]?) ∧
              ∀ (src_s dst_s : Slice ℂ),
                src_s.length = (P.layout c).localLen → dst_s.length = (Q.layout c).localLen →
                (∀ i < src_s.length, src_s.val[i]? = (srcBufs c)[i]?) →
                (∀ y < dst_s.length, dst_s.val[y]? = dstBefore[y]?) →
                ∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice ℂ),
                  first.val = s.1 → count.val = s.2 →
                  base.val = split.dst_start.val + s.1 * split.slab.val →
                  part.length = s.2 * split.slab.val →
                  (∀ y < part.length, part.val[y]? = dst_s.val[base.val + y]?) →
                  ∀ ssum sext dsum dext c1 c2 part',
                    mk.slabWalk selfInp.extent selfInp.sstride selfInp.sstart selfInp.outer_len
                      selfInp.run_len selfInp.srs selfInp.smax split.axis first count 0#usize =
                      ok (.Ok ssum, sext) →
                    mk.slabWalk selfInp.extent selfInp.dstride selfInp.dstart selfInp.outer_len
                      selfInp.run_len selfInp.drs selfInp.dmax split.axis first count base =
                      ok (.Ok dsum, dext) →
                    mk.copyRegion instCopy sext ssum.outer_len false ssum.start ssum.run_stride
                      selfInp.sstride selfInp.sc false dsum.start dsum.run_stride selfInp.dstride
                      selfInp.dc src_s part = ok (.Ok (), c1, c2, part') →
                    ∀ y < part.length, dstAfterSelf[base.val + y]? = part'.val[y]?)))) ∧
    (∀ j : Fin (P.parts t),
      (mk.peerTransfer (peers j) false (some selfCoord) none extra_count = ok (.Ok none) →
        dstBuf j.succ = dstBuf j.castSucc) ∧
      (∀ sl, mk.peerTransfer (peers j) false (some selfCoord) none extra_count =
          ok (.Ok (some sl)) →
        ∃ (peerInp : UnpackPeerInputs n), peerInp.Valid P Q t w c j ∧
          (((∀ x, (Q.layout c).localLen * E ≤ x → (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
            ∃ chunks : List (ℕ × ℕ),
              CoversSlabs E chunks ∧
              ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                ∀ (src_batch dst_batch : Std.Usize),
                  src_batch.val = ch.1 + i → dst_batch.val = i →
                  ∀ b, mk.batchBounds src_batch sl.segment_start sl.spatial_len dst_batch
                    0#usize dst_local_len = ok (.Ok b) →
                  ∀ (src_s dst_s : Slice ℂ),
                    src_s.length = sl.spatial_len.val → dst_s.length = (Q.layout c).localLen →
                    (∀ s < src_s.length, src_s.val[s]? = recv_buf[b.src_start.val + s]?) →
                    (∀ y < dst_s.length, dst_s.val[y]? =
                      (dstBuf j.castSucc)[ch.1 * (Q.layout c).localLen + b.dst_start.val + y]?) →
                    ∀ c1 c2 dst',
                      mk.copyRegion instCopy peerInp.extent peerInp.outer_len true peerInp.start
                        peerInp.rs peerInp.stride peerInp.sc false peerInp.start
                        peerInp.rs peerInp.stride peerInp.dc src_s dst_s =
                        ok (.Ok (), c1, c2, dst') →
                      ∀ y < (Q.layout c).localLen,
                        (dstBuf j.succ)[ch.1 * (Q.layout c).localLen + b.dst_start.val + y]? =
                          dst'.val[y]?)
          ∨
          (E = 1 ∧
            (∀ x, (Q.layout c).localLen ≤ x → (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
            ∃ split, mk.slabSplit peerInp.extent peerInp.stride peerInp.start =
                ok (.Ok (some split)) ∧
            ∀ b, mk.batchBounds 0#usize sl.segment_start sl.spatial_len 0#usize 0#usize
              dst_local_len = ok (.Ok b) →
            ∀ pmax pstride, mk.packedStrides peerInp.extent peerInp.pstride_buf =
              ok (.Ok pmax, pstride) →
            ∀ (ax : Fin (n + 1)), split.axis.val = ax.val →
            ∃ slabs : List (ℕ × ℕ),
              CoversSlabs ((permuteRegion w (recvRegion P Q t c j.val)).ext ax) slabs ∧
              (∀ x < (Q.layout c).localLen,
                x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
              ∀ (src_s dst_s : Slice ℂ),
                src_s.length = sl.spatial_len.val → dst_s.length = (Q.layout c).localLen →
                (∀ s < src_s.length, src_s.val[s]? = recv_buf[b.src_start.val + s]?) →
                (∀ y < dst_s.length, dst_s.val[y]? = (dstBuf j.castSucc)[y]?) →
                ∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice ℂ),
                  first.val = s.1 → count.val = s.2 →
                  base.val = split.dst_start.val + s.1 * split.slab.val →
                  part.length = s.2 * split.slab.val →
                  (∀ y < part.length, part.val[y]? = dst_s.val[base.val + y]?) →
                  ∀ ssum sext dsum dext c1 c2 part',
                    mk.slabWalk peerInp.extent pstride 0#usize peerInp.outer_len
                      peerInp.run_len 1#usize pmax split.axis first count 0#usize =
                      ok (.Ok ssum, sext) →
                    mk.slabWalk peerInp.extent peerInp.stride peerInp.start
                      peerInp.outer_len peerInp.run_len peerInp.rs
                      peerInp.max_off split.axis first count base = ok (.Ok dsum, dext) →
                    mk.copyRegion instCopy sext ssum.outer_len false ssum.start ssum.run_stride
                      pstride peerInp.sc false dsum.start dsum.run_stride peerInp.stride
                      peerInp.dc src_s part = ok (.Ok (), c1, c2, part') →
                    ∀ y < part.length, (dstBuf j.succ)[base.val + y]? = part'.val[y]?)))) ∧
    dstFinal = dstBuf (Fin.last (P.parts t)) ∧
    (Q.layout c).localLen * E ≤ dstFinal.length

/-- Which transport target executes a `MoveStep`:
- `inPlace`: `run_transition` (`TransitionTarget::InPlace`, `pack_source(skip_self=false)` + `unpack_in_place`)
- `views`: `run_transition_into` (`TransitionTarget::Views`, `pack_source(skip_self=true)` + `unpack_views` with direct self-copy)
- `overlapCallback`: `run_transition_and_stage` (`PointToPointTransposePlan::execute_in_place_with_callback`, `pack_source(skip_self=false)` + `unpack_in_place`). -/
inductive MoveTarget where
  | inPlace
  | views
  | overlapCallback
  deriving DecidableEq

open Classical in
/-- In-place / overlap-only move step (`run_in_place`, `run_transition`): uses only
`MoveInPlaceKernels` (no `region_spatial_len`). -/
noncomputable def MoveStepInPlace (mk : MoveInPlaceKernels) {N M : ℕ} (E : ℕ)
    (P Q : Pencil N M) (srcBufs dstBufs : (Fin M → ℕ) → List ℂ) : Prop :=
  if P = Q then
    ∀ c, Q.Valid c → (Q.layout c).localLen * E ≤ (dstBufs c).length ∧
      ∀ slot < (Q.layout c).localLen * E, (dstBufs c)[slot]? = (srcBufs c)[slot]?
  else if P.globalShape = Q.globalShape ∧ P.parts = Q.parts ∧ P.dec = Q.dec then
    ∀ c, Q.Valid c → ∃ dstBefore, LocalMoveExec mk E P Q c (srcBufs c) dstBefore (dstBufs c)
  else
    ∃ (n : ℕ) (hN : N = n + 1),
      let P' : Pencil (n + 1) M := hN ▸ P
      let Q' : Pencil (n + 1) M := hN ▸ Q
      ∃ (t : Fin M) (hch : DecompChange P' Q' t),
        ∀ c (hc : Q'.Valid c), DistInPlaceMoveExec mk E P' Q' t hch c hc srcBufs (dstBufs c)

open Classical in
/-- General move step (`execute_into`, `execute_real`, `forward_into`, `inverse_into`): allows
`inPlace`, `overlapCallback`, and `views` (`MoveOutOfPlaceKernels`). -/
noncomputable def MoveStep (mk : MoveOutOfPlaceKernels) (target : MoveTarget) {N M : ℕ} (E : ℕ)
    (P Q : Pencil N M) (srcBufs dstBufs : (Fin M → ℕ) → List ℂ) : Prop :=
  if P = Q then
    ∀ c, Q.Valid c → (Q.layout c).localLen * E ≤ (dstBufs c).length ∧
      ∀ slot < (Q.layout c).localLen * E, (dstBufs c)[slot]? = (srcBufs c)[slot]?
  else if P.globalShape = Q.globalShape ∧ P.parts = Q.parts ∧ P.dec = Q.dec then
    ∀ c, Q.Valid c → ∃ dstBefore, LocalMoveExec mk.toMoveInPlaceKernels E P Q c (srcBufs c) dstBefore (dstBufs c)
  else
    ∃ (n : ℕ) (hN : N = n + 1),
      let P' : Pencil (n + 1) M := hN ▸ P
      let Q' : Pencil (n + 1) M := hN ▸ Q
      ∃ (t : Fin M) (hch : DecompChange P' Q' t),
        ∀ c (hc : Q'.Valid c),
          match target with
          | .inPlace | .overlapCallback =>
              DistInPlaceMoveExec mk.toMoveInPlaceKernels E P' Q' t hch c hc srcBufs (dstBufs c)
          | .views => DistViewsMoveExec mk E P' Q' t hch c hc srcBufs (dstBufs c)

private lemma moveStep_local_eq {N M : ℕ} (E : ℕ) (P Q : Pencil N M)
    (heq : P ≠ Q) (hsame : P.globalShape = Q.globalShape ∧ P.parts = Q.parts ∧ P.dec = Q.dec)
    (srcBufs dstBufs : (Fin M → ℕ) → List ℂ) (b : (Fin M → ℕ) → ℕ → ℂ)
    (hsrc : ∀ c, P.Valid c → (P.layout c).localLen * E ≤ (srcBufs c).length ∧
      ∀ slot < (P.layout c).localLen * E, (srcBufs c)[slot]? = some (b c slot))
    (hlocAll : ∀ c, Q.Valid c → ∃ dstBefore,
      LocalMoveExec
        ⟨fused_copy, fused_copy_block, peer_transfer_slice, batch_block_bounds, copy_region,
         select_slab_split, packed_walk_strides, slab_walk⟩
        E P Q c (srcBufs c) dstBefore (dstBufs c)) :
    ∀ c, Q.Valid c → (Q.layout c).localLen * E ≤ (dstBufs c).length ∧
      ∀ slot < (Q.layout c).localLen * E, (dstBufs c)[slot]? = some (moveBuf E P Q b c slot) := by
  classical
  intro c hc
  have hcP : P.Valid c := fun t => hsame.2.1 ▸ hc t
  obtain ⟨hsrcLen, hsrcVal⟩ := hsrc c hcP
  obtain ⟨dstBefore, hdstLen, htail, hloc⟩ := hlocAll c hc
  refine ⟨hdstLen, fun slot hlt => ?_⟩
  have hbox : SameBox (P.layout c) (Q.layout c) := by
    refine ⟨fun a => ?_, fun a => ?_⟩ <;>
      simp [Pencil.layout, PencilSpec.Algorithm.Array.TransposeDistributed.Region.layout,
        Pencil.box, Pencil.axisParts, Pencil.axisCoord, hsame.1, hsame.2.1, hsame.2.2]
  have hLL := hbox.localLen_eq
  rcases hloc with h0 | ⟨instClone, hclone, hfit, local_len, hlen, summary, ext', ss', ds',
      hplan, hcases⟩
  · rw [hLL] at h0; omega
  · rcases hcases with ⟨hEpos, chunks, hcov, hchunks⟩ | ⟨hE1, h2, hpos, slabs, hcov, hslabs⟩
    · obtain ⟨hact, -⟩ := fused_copy_chunks_localTransposeAt (inst := instClone) hclone
        (P.layout c) (Q.layout c) hbox E hEpos hfit local_len hlen summary ext' ss' ds' hplan
        (srcBufs c) dstBefore (dstBufs c) (b c) hsrcLen hsrcVal hdstLen htail chunks hcov hchunks
      rw [hact slot hlt]
      unfold moveBuf; rw [ite_eq_right heq, dite_eq_left hsame, dite_eq_left hlt]
    · subst hE1
      have hmax : (P.layout c).localLen ≤ Usize.max := by simpa using hfit
      obtain ⟨hact, -⟩ := fused_copy_block_slabs_localTransposeAt (inst := instClone) hclone
        (P.layout c) (Q.layout c) hbox hpos hmax summary ext' ss' ds' hplan h2 (srcBufs c)
        dstBefore (dstBufs c) (b c) (by simpa using hsrcLen) (by simpa using hsrcVal)
        (by simpa using hdstLen) (by simpa using htail) slabs hcov hslabs
      rw [hact slot hlt]
      unfold moveBuf; rw [ite_eq_right heq, dite_eq_left hsame, dite_eq_left hlt]

private lemma row_peer_valid {N M : ℕ} {P Q : Pencil N M} {t : Fin M}
    (hch : DecompChange P Q t) {c : Fin M → ℕ} (hc : Q.Valid c) (p : Fin (P.parts t)) :
    P.Valid (Function.update c t p.val) := by
  intro s
  by_cases hs : s = t
  · subst hs; rw [Function.update_self]; exact p.isLt
  · rw [Function.update_of_ne hs, hch.parts]; exact hc s

private lemma distInPlaceMoveExec_eq_moveBuf {n M : ℕ} (E : ℕ) (P Q : Pencil (n + 1) M)
    (heq : P ≠ Q) (hsame : ¬ (P.globalShape = Q.globalShape ∧ P.parts = Q.parts ∧ P.dec = Q.dec))
    (t : Fin M) (hch : DecompChange P Q t) (c : Fin M → ℕ) (hc : Q.Valid c)
    (srcBufs : (Fin M → ℕ) → List ℂ) (dstFinal : List ℂ) (b : (Fin M → ℕ) → ℕ → ℂ)
    (hsrc : ∀ c', P.Valid c' → (P.layout c').localLen * E ≤ (srcBufs c').length ∧
      ∀ slot < (P.layout c').localLen * E, (srcBufs c')[slot]? = some (b c' slot))
    (htarget : DistInPlaceMoveExec
      ⟨fused_copy, fused_copy_block, peer_transfer_slice, batch_block_bounds, copy_region,
       select_slab_split, packed_walk_strides, slab_walk⟩
      E P Q t hch c hc srcBufs dstFinal) :
    (Q.layout c).localLen * E ≤ dstFinal.length ∧
    ∀ slot < (Q.layout c).localLen * E, dstFinal[slot]? = some (moveBuf E P Q b c slot) := by
  classical
  have hbuf_eq : ∀ c', P.Valid c' → ∀ i < (P.layout c').localLen * E,
      bufFn srcBufs c' i = b c' i := by
    intro c' hc' i hi
    simp [bufFn, (hsrc c' hc').2 i hi]
  obtain ⟨instCopy, w, extra_count, dst_local_len, selfCoord, peers, before, sendBufs,
    recv_buf, dstBuf, hex, hdstLoc, hpeers, hdstFit, hsendFit, hrecvFit, hpacks,
    hrLen, hmpi, h0, hbLen, hsteps, hfin, hfinLen⟩ := htarget
  subst hex
  have hct : c t < P.parts t := valid_of_change hch hc t
  have hcSelf : Function.update c t (c t) = c := Function.update_eq_self t c
  have hpackSelf : DistPackExec
      ⟨fused_copy, fused_copy_block, peer_transfer_slice, batch_block_bounds, copy_region,
       select_slab_split, packed_walk_strides, slab_walk⟩
      false extra_count.val P Q t w c instCopy extra_count (srcBufs c) (sendBufs c) := by
    simpa only [hcSelf] using hpacks ⟨c t, hct⟩
  obtain ⟨hsLen, hsValAll⟩ := distPackExec_refines false extra_count.val P Q t w c instCopy
    extra_count srcBufs (sendBufs c) (hsrc c (valid_of_change hch hc)).1 hpackSelf
  have hsVal : ∀ i : Fin (sendLen P Q t c extra_count.val),
      (sendBufs c)[(wireSendEquiv P Q t w c extra_count.val i).val]? =
        some (sendBuffer P Q t c extra_count.val (bufFn srcBufs) i) :=
    fun i => hsValAll i (Or.inl rfl)
  have hrVal : ∀ i : Fin (recvLen P Q t c extra_count.val),
      ((PeerSlot.peerEquiv (P.parts t) extra_count.val (recvSize P Q t c)).symm i).1.val ≠ c t →
      recv_buf[(wireRecvEquiv P Q t w c extra_count.val i).val]? =
        some (exchangedBuffer P Q t c hct extra_count.val (bufFn srcBufs) i) := by
    intro i hne
    set u := (PeerSlot.peerEquiv (P.parts t) extra_count.val (recvSize P Q t c)).symm i
    set cp := Function.update c t u.1.val
    have hcpVal : P.Valid cp := row_peer_valid hch hc u.1
    obtain ⟨-, hcpSend⟩ := distPackExec_refines false extra_count.val P Q t w cp instCopy
      extra_count srcBufs (sendBufs cp) (hsrc cp hcpVal).1 (hpacks u.1)
    rw [hmpi i hne, hcpSend (peerSendSlot P Q t c hct extra_count.val i) (Or.inl rfl),
      sendBuffer_peerSendSlot_eq_exchangedBuffer]
  have hUnpack := (unpack_from_in_place_final (inst := instCopy) P Q t hch w c hc
    extra_count dst_local_len selfCoord peers (bufFn srcBufs)
    (exchangedBuffer P Q t c hct extra_count.val (bufFn srcBufs))
    before hdstLoc hpeers hdstFit hsendFit hrecvFit).2
    (sendBufs c) recv_buf dstBuf hsLen hsVal hrLen hrVal h0 hbLen hsteps
  refine ⟨hfinLen, fun slot hlt => ?_⟩
  have hle0 : (Q.layout c).localLen * extra_count.val ≤ (dstBuf 0).length :=
    hbLen ⟨0, P.parts_pos t⟩
  rw [hfin, hUnpack.1 slot (lt_of_lt_of_le hlt hle0),
    unpackFrom_selfPacked_exchanged_eq_distributedDstBuf P Q t hch extra_count.val
      (bufFn srcBufs) 0 before c hc slot hlt,
    distributedDstBuf_congr P Q t hch extra_count.val (bufFn srcBufs) b 0 c hc hbuf_eq slot hlt]
  congr 1
  unfold moveBuf
  have hexist : ∃ t', DecompChange P Q t' := ⟨t, hch⟩
  rw [ite_eq_right heq, dite_eq_right hsame, dite_eq_left hexist]
  have ht_eq : hexist.choose = t := decompChange_unique_axis hexist.choose_spec hch
  subst ht_eq; rfl

private lemma distViewsMoveExec_eq_moveBuf {n M : ℕ} (E : ℕ) (P Q : Pencil (n + 1) M)
    (heq : P ≠ Q) (hsame : ¬ (P.globalShape = Q.globalShape ∧ P.parts = Q.parts ∧ P.dec = Q.dec))
    (t : Fin M) (hch : DecompChange P Q t) (c : Fin M → ℕ) (hc : Q.Valid c)
    (srcBufs : (Fin M → ℕ) → List ℂ) (dstFinal : List ℂ) (b : (Fin M → ℕ) → ℕ → ℂ)
    (hsrc : ∀ c', P.Valid c' → (P.layout c').localLen * E ≤ (srcBufs c').length ∧
      ∀ slot < (P.layout c').localLen * E, (srcBufs c')[slot]? = some (b c' slot))
    (htarget : DistViewsMoveExec
      ⟨⟨fused_copy, fused_copy_block, peer_transfer_slice, batch_block_bounds, copy_region,
        select_slab_split, packed_walk_strides, slab_walk⟩, region_spatial_len⟩
      E P Q t hch c hc srcBufs dstFinal) :
    (Q.layout c).localLen * E ≤ dstFinal.length ∧
    ∀ slot < (Q.layout c).localLen * E, dstFinal[slot]? = some (moveBuf E P Q b c slot) := by
  classical
  have hbuf_eq : ∀ c', P.Valid c' → ∀ i < (P.layout c').localLen * E,
      bufFn srcBufs c' i = b c' i := by
    intro c' hc' i hi
    simp [bufFn, (hsrc c' hc').2 i hi]
  obtain ⟨instCopy, w, extra_count, src_local_len, dst_local_len, self_ranges, selfCoord,
    peers, before, sendBufs, recv_buf, dstBefore, dstAfterSelf, dstBuf, hex, hstarts, hends, hszFit,
    hsrcLoc, hdstLoc, hpeers, hsrcFit, hdstFit, hrecvFit, hdb0, hpacks, hrLen, hmpi, hdbLen, hdbVal,
    hbLen, hE0, hselfSteps, hpeerSteps, hfin, hfinLen⟩ := htarget
  subst hex
  have hcP : P.Valid c := valid_of_change hch hc
  have hct : c t < P.parts t := hcP t
  have hrVal : ∀ i : Fin (recvLen P Q t c extra_count.val),
      ((PeerSlot.peerEquiv (P.parts t) extra_count.val (recvSize P Q t c)).symm i).1.val ≠ c t →
      recv_buf[(wireRecvEquiv P Q t w c extra_count.val i).val]? =
        some (exchangedBuffer P Q t c hct extra_count.val (bufFn srcBufs) i) := by
    intro i hne
    set u := (PeerSlot.peerEquiv (P.parts t) extra_count.val (recvSize P Q t c)).symm i
    set cp := Function.update c t u.1.val
    have hcpVal : P.Valid cp := row_peer_valid hch hc u.1
    obtain ⟨-, hcpSend⟩ := distPackExec_refines true extra_count.val P Q t w cp instCopy
      extra_count srcBufs (sendBufs cp) (hsrc cp hcpVal).1 (hpacks u.1)
    have hnotSelf :
        ((PeerSlot.peerEquiv (P.parts t) extra_count.val (sendSize P Q t cp)).symm
          (peerSendSlot P Q t c hct extra_count.val i)).1.val ≠ cp t := by
      rw [peerSendSlot_peer_val]
      simpa [cp, Function.update_self] using hne.symm
    rw [hmpi i hne, hcpSend (peerSendSlot P Q t c hct extra_count.val i) (Or.inr hnotSelf),
      sendBuffer_peerSendSlot_eq_exchangedBuffer]
  have hUnpack := (unpack_from_views_final (inst := instCopy) P Q t hch w c hc extra_count
    src_local_len dst_local_len self_ranges selfCoord peers (bufFn srcBufs)
    (exchangedBuffer P Q t c hct extra_count.val (bufFn srcBufs)) before hstarts hends hszFit
    hsrcLoc hdstLoc hpeers hsrcFit hdstFit hrecvFit).2.2
    (srcBufs c) recv_buf dstBefore dstAfterSelf dstBuf hdb0 (hsrc c hcP).1
    (fun i hi => by rw [(hsrc c hcP).2 i hi, hbuf_eq c hcP i hi])
    hrLen hrVal hdbLen hdbVal hbLen hE0 hselfSteps hpeerSteps
  refine ⟨hfinLen, fun slot hlt => ?_⟩
  rw [hfin, hUnpack.1 slot (lt_of_lt_of_le hlt hdbLen),
    unpackFrom_selfCopy_exchanged_eq_distributedDstBuf P Q t hch extra_count.val
      (bufFn srcBufs) 0 before c hc slot hlt,
    distributedDstBuf_congr P Q t hch extra_count.val (bufFn srcBufs) b 0 c hc hbuf_eq slot hlt]
  congr 1
  unfold moveBuf
  have hexist : ∃ t', DecompChange P Q t' := ⟨t, hch⟩
  rw [ite_eq_right heq, dite_eq_right hsame, dite_eq_left hexist]
  have ht_eq : hexist.choose = t := decompChange_unique_axis hexist.choose_spec hch
  subst ht_eq; rfl

/-- **`MoveStepInPlace` genuinely derives `StorageRun.moveBuf`**. -/
theorem moveStepInPlace_eq_moveBuf {N M : ℕ} (E : ℕ) (P Q : Pencil N M)
    (srcBufs dstBufs : (Fin M → ℕ) → List ℂ) (b : (Fin M → ℕ) → ℕ → ℂ)
    (hsrc : ∀ c, P.Valid c → (P.layout c).localLen * E ≤ (srcBufs c).length ∧
      ∀ slot < (P.layout c).localLen * E, (srcBufs c)[slot]? = some (b c slot))
    (hmove : MoveStepInPlace
      ⟨fused_copy, fused_copy_block, peer_transfer_slice, batch_block_bounds, copy_region,
       select_slab_split, packed_walk_strides, slab_walk⟩
      E P Q srcBufs dstBufs) :
    ∀ c, Q.Valid c → (Q.layout c).localLen * E ≤ (dstBufs c).length ∧
      ∀ slot < (Q.layout c).localLen * E, (dstBufs c)[slot]? = some (moveBuf E P Q b c slot) := by
  classical
  unfold MoveStepInPlace at hmove
  by_cases heq : P = Q
  · subst heq
    rw [ite_eq_left rfl] at hmove
    intro c hc
    refine ⟨(hmove c hc).1, fun slot hlt => ?_⟩
    rw [(hmove c hc).2 slot hlt, (hsrc c hc).2 slot hlt]
    simp [moveBuf]
  · rw [ite_eq_right heq] at hmove
    by_cases hsame : P.globalShape = Q.globalShape ∧ P.parts = Q.parts ∧ P.dec = Q.dec
    · rw [ite_eq_left hsame] at hmove
      exact moveStep_local_eq E P Q heq hsame srcBufs dstBufs b hsrc hmove
    · rw [ite_eq_right hsame] at hmove
      obtain ⟨n, hN, t, hch, hdist⟩ := hmove
      subst hN
      intro c hc
      exact distInPlaceMoveExec_eq_moveBuf E P Q heq hsame t hch c hc srcBufs (dstBufs c) b hsrc
        (hdist c hc)

/-- **`MoveStep` genuinely derives `StorageRun.moveBuf`** across Identity, local parallel
`fused_copy` chunks / `fused_copy_block` outer slabs, distributed `pack_source` (`pack_loop_refines`)
+ MPI wire delivery + `unpack_in_place` / overlap callback, and distributed `pack_source(skip_self)`
+ MPI wire delivery + `unpack_views` with direct self-copy. -/
theorem moveStep_eq_moveBuf (target : MoveTarget) {N M : ℕ} (E : ℕ) (P Q : Pencil N M)
    (srcBufs dstBufs : (Fin M → ℕ) → List ℂ) (b : (Fin M → ℕ) → ℕ → ℂ)
    (hsrc : ∀ c, P.Valid c → (P.layout c).localLen * E ≤ (srcBufs c).length ∧
      ∀ slot < (P.layout c).localLen * E, (srcBufs c)[slot]? = some (b c slot))
    (hmove : MoveStep
      ⟨⟨fused_copy, fused_copy_block, peer_transfer_slice, batch_block_bounds, copy_region,
        select_slab_split, packed_walk_strides, slab_walk⟩, region_spatial_len⟩
      target E P Q srcBufs dstBufs) :
    ∀ c, Q.Valid c → (Q.layout c).localLen * E ≤ (dstBufs c).length ∧
      ∀ slot < (Q.layout c).localLen * E, (dstBufs c)[slot]? = some (moveBuf E P Q b c slot) := by
  classical
  unfold MoveStep at hmove
  by_cases heq : P = Q
  · subst heq
    rw [ite_eq_left rfl] at hmove
    intro c hc
    refine ⟨(hmove c hc).1, fun slot hlt => ?_⟩
    rw [(hmove c hc).2 slot hlt, (hsrc c hc).2 slot hlt]
    simp [moveBuf]
  · rw [ite_eq_right heq] at hmove
    by_cases hsame : P.globalShape = Q.globalShape ∧ P.parts = Q.parts ∧ P.dec = Q.dec
    · rw [ite_eq_left hsame] at hmove
      exact moveStep_local_eq E P Q heq hsame srcBufs dstBufs b hsrc hmove
    · rw [ite_eq_right hsame] at hmove
      obtain ⟨n, hN, t, hch, hdist⟩ := hmove
      subst hN
      intro c hc
      cases target with
      | inPlace | overlapCallback =>
        exact distInPlaceMoveExec_eq_moveBuf E P Q heq hsame t hch c hc srcBufs (dstBufs c) b hsrc
          (hdist c hc)
      | views =>
        exact distViewsMoveExec_eq_moveBuf E P Q heq hsame t hch c hc srcBufs (dstBufs c) b hsrc
          (hdist c hc)

/-! ## `StageStep`: empty-fold no-write branch (`fold_len = Ok 0`) + non-empty `fold_strides` +
`fft_stage_op`/`effective_kind` + strided 1-D line write -/

/-- The 1-D line transform selected by `fft_stage_op` on real plans (`rfftn` / `irfftn`). -/
def SelectedLineOpReal
    (kFftOp : Option FftRouteKernel.Orientation → Bool → Bool → Result FftStageOp)
    {N : ℕ} (p : Plan N) (d : ApiDir) (a : Fin N) (line : (ℕ → ℂ) → ℕ → ℂ) : Prop :=
  match p.transform with
  | .r2c r norm =>
    ∃ op, kFftOp (some .R2c) (decide (d = .inverse)) (decide (a = r)) = ok op ∧
      line = lineOp (p.full a) (toStageOp p a op) (fftScaleOf p norm (toMathDir op) a)
  | .c2r r norm =>
    ∃ op, kFftOp (some .C2r) (decide (d = .inverse)) (decide (a = r)) = ok op ∧
      line = lineOp (p.full a) (toStageOp p a op) (fftScaleOf p norm (toMathDir op) a)
  | _ => False

/-- The 1-D line transform selected on same-type plans (`fft_stage_op` for C2C, `effective_kind`
for R2R, fixed Hartley kernel for DHT; falls back to `fft_stage_op` for real transforms). -/
def SelectedLineOpSameType
    (kFftOp : Option FftRouteKernel.Orientation → Bool → Bool → Result FftStageOp)
    (kEffKind : Bool → Std.Usize → Result Std.Usize)
    {N : ℕ} (p : Plan N) (bound : Fin N → Option R2rKind) (d : ApiDir) (a : Fin N)
    (line : (ℕ → ℂ) → ℕ → ℂ) : Prop :=
  match p.transform with
  | .c2c norm =>
    ∃ op, kFftOp none (decide (d = .inverse)) false = ok op ∧
      line = lineOp (p.full a) (toStageOp p a op) (fftScaleOf p norm (toMathDir op) a)
  | .r2c r norm =>
    ∃ op, kFftOp (some .R2c) (decide (d = .inverse)) (decide (a = r)) = ok op ∧
      line = lineOp (p.full a) (toStageOp p a op) (fftScaleOf p norm (toMathDir op) a)
  | .c2r r norm =>
    ∃ op, kFftOp (some .C2r) (decide (d = .inverse)) (decide (a = r)) = ok op ∧
      line = lineOp (p.full a) (toStageOp p a op) (fftScaleOf p norm (toMathDir op) a)
  | .r2r _ norm =>
    ∃ (kind e : Std.Usize) (K : R2rKind),
      kind.val = kindWord ((bound a).getD .dctI) ∧
      kEffKind (decide (d = .inverse)) kind = ok e ∧
      e.val = kindWord K ∧
      line = lineOp (p.full a) (.line fun j m => ↑(r2rCoeff K (p.full a) j m))
        (norm.scale (K.normalizationFactor (p.full a)))
  | .dht norm =>
    line = lineOp (p.full a) (.line fun j m =>
      (((dftKernel (p.full a) j m).re - (dftKernel (p.full a) j m).im : ℝ) : ℂ))
      (norm.scale (p.full a))

private lemma kindWord_inj {k₁ k₂ : R2rKind} (h : kindWord k₁ = kindWord k₂) : k₁ = k₂ := by
  cases k₁ <;> cases k₂ <;> simp [kindWord] at h ⊢

lemma selectedLineOpReal_eq_stageFor {N : ℕ} (p : Plan N) (bound : Fin N → Option R2rKind)
    (d : ApiDir) (a : Fin N) (line : (ℕ → ℂ) → ℕ → ℂ)
    (hsel : SelectedLineOpReal fft_stage_op p d a line) :
    line = lineOp (p.full a) (stageFor p bound d a).op (stageFor p bound d a).scale := by
  cases ht : p.transform with
  | r2c r norm =>
    simp only [SelectedLineOpReal, ht] at hsel
    obtain ⟨op, hop, rfl⟩ := hsel
    obtain ⟨_, _, _, op', hop', -, hsf⟩ :=
      execute_real_stageFor_final p bound d a .r2c r norm ht 1#usize
    obtain rfl : op = op' := by simpa using hop.symm.trans hop'
    rw [hsf]
  | c2r r norm =>
    simp only [SelectedLineOpReal, ht] at hsel
    obtain ⟨op, hop, rfl⟩ := hsel
    obtain ⟨_, _, _, op', hop', -, hsf⟩ :=
      execute_real_stageFor_final p bound d a .c2r r norm ht 1#usize
    obtain rfl : op = op' := by simpa using hop.symm.trans hop'
    rw [hsf]
  | c2c _ | r2r _ _ | dht _ =>
    simp [SelectedLineOpReal, ht] at hsel

lemma selectedLineOpSameType_eq_stageFor {N : ℕ} (p : Plan N) (bound : Fin N → Option R2rKind)
    (d : ApiDir) (a : Fin N) (line : (ℕ → ℂ) → ℕ → ℂ)
    (hsel : SelectedLineOpSameType fft_stage_op effective_kind p bound d a line) :
    line = lineOp (p.full a) (stageFor p bound d a).op (stageFor p bound d a).scale := by
  cases ht : p.transform with
  | c2c norm =>
    simp only [SelectedLineOpSameType, ht] at hsel
    obtain ⟨op, hop, rfl⟩ := hsel
    obtain ⟨op', hop', -, hsf⟩ := (run_c2c_stage_stageFor_final p bound d a).1 norm ht
    have hdir : decide (p.transform.direction d = .backward) = decide (d = .inverse) := by
      cases d <;> simp [ht, PencilSpec.Spec.Fft.DistributedFft.Transform.direction]
    rw [hdir] at hop'
    obtain rfl : op = op' := by simpa using hop.symm.trans hop'
    rw [hsf]
  | r2c r norm =>
    simp only [SelectedLineOpSameType, ht] at hsel
    obtain ⟨op, hop, rfl⟩ := hsel
    obtain ⟨_, _, _, op', hop', -, hsf⟩ :=
      execute_real_stageFor_final p bound d a .r2c r norm ht 1#usize
    obtain rfl : op = op' := by simpa using hop.symm.trans hop'
    rw [hsf]
  | c2r r norm =>
    simp only [SelectedLineOpSameType, ht] at hsel
    obtain ⟨op, hop, rfl⟩ := hsel
    obtain ⟨_, _, _, op', hop', -, hsf⟩ :=
      execute_real_stageFor_final p bound d a .c2r r norm ht 1#usize
    obtain rfl : op = op' := by simpa using hop.symm.trans hop'
    rw [hsf]
  | r2r kinds norm =>
    simp only [SelectedLineOpSameType, ht] at hsel
    obtain ⟨kind, e, K, hkind, he, hK, rfl⟩ := hsel
    obtain ⟨e', he', hev'⟩ :=
      PencilSpec.Impl.Fft.FftRoute.Stage.effective_kind_effectiveKind_final d
        ((bound a).getD .dctI) kind hkind
    obtain rfl : e = e' := by simpa using he.symm.trans he'
    have hKeq : K = PencilSpec.Algorithm.Fft.DistributedFftRoute.UnifiedBuildRoute.effectiveKind d
        ((bound a).getD .dctI) := kindWord_inj (hK.symm.trans hev')
    subst hKeq
    unfold stageFor; rw [ht]
  | dht norm =>
    simp only [SelectedLineOpSameType, ht] at hsel
    rw [hsel]
    obtain ⟨-, hdht⟩ := r2r_stages_run_stageFor_final p bound d a
    rw [hdht norm ht]

/-- Whether a stage selects its empty-fold no-write branch via `Fold::is_empty` (`fold_is_empty`),
and which fold (`true` = `src_fold`, `false` = `dst_fold`) is passed:
- `run_c2c_stage` (`unified.rs:785,793`): `stage.fold.is_empty()` (`some false`, `src_fold = dst_fold`),
- `rfft_folded` (`real.rs:143`): `complex.is_empty()` (`some false`, `dst_fold`),
- `irfft_folded` (`real.rs:165`): `complex.is_empty()` (`some true`, `src_fold`),
- `R2rOp::run` (`r2r_stage.rs:74,79`): checks `fold.len()? == 0` (`none`, no `fold_is_empty` call). -/
def stageIsEmptyArg {N : ℕ} (p : Plan N) (d : ApiDir) (a : Fin N) : Option Bool :=
  match p.transform with
  | .c2c _ => some false
  | .r2c r _ => if a = r ∧ d = .inverse then some true else some false
  | .c2r r _ => if a = r ∧ d = .forward then some true else some false
  | .r2r _ _ | .dht _ => none

/-- Per-rank folded 1-D stage step on finite rank buffers `srcBufs` (on `P_in`) to `dstBufs`
(on `P_out`), starting from `dstBefore`, for a single rank coordinate `c`:
- **Empty-fold no-write branch**: `check_stage` validates `fold_len = Ok 0`, C2C/R2C/C2R stages
  select the no-write return via `fold_is_empty = ok true` (`R2rOp::run` checks `len == 0`), and
  the stage returns before `fold_strides` / view construction, preserving `dstBufs c = dstBefore c`.
- **Non-empty branch**: `fold_len` succeeds with `0 < dst_len`, `fold_is_empty = ok false` on
  C2C/R2C/C2R stages, `fold_strides` succeeds on both folds, `sel` selects the 1-D operation, and
  the strided-view 1-D line transform (`trusted:tenferro`) writes every slot using the exact
  strides returned by `fold_strides`. -/
def StageStepCoreRank
    (kFoldLen : Array Std.Usize 3#usize → Result (core.result.Result Std.Usize RouteKernelError))
    (kFoldIsEmpty : Array Std.Usize 3#usize → Result Bool)
    (kFoldStrides : Array Std.Usize 3#usize →
      Result (core.result.Result (Array Std.Isize 3#usize) RouteKernelError))
    (isEmptyArg : Option Bool)
    (sel : ((ℕ → ℂ) → ℕ → ℂ) → Prop)
    {N M : ℕ} (a : Fin N) (E : ℕ) (P_in P_out : Pencil N M)
    (srcBufs dstBefore dstBufs : (Fin M → ℕ) → List ℂ) (c : Fin M → ℕ) : Prop :=
  let d_f := stageFold (P_out.layout c) a E
  (P_out.layout c).localLen * E ≤ (dstBufs c).length ∧
  ∃ (src_fold dst_fold : Array Std.Usize 3#usize),
    avals src_fold = [d_f.1, P_in.globalShape a, d_f.2.2] ∧
    avals dst_fold = [d_f.1, d_f.2.1, d_f.2.2] ∧
    ((kFoldLen src_fold = ok (.Ok 0#usize) ∧
      kFoldLen dst_fold = ok (.Ok 0#usize) ∧
      (match isEmptyArg with
       | none => True
       | some checkSrc => kFoldIsEmpty (if checkSrc then src_fold else dst_fold) = ok true) ∧
      dstBufs c = dstBefore c)
     ∨
     (∃ (src_len dst_len : Std.Usize)
        (s_str d_str : Array Std.Isize 3#usize)
        (line : (ℕ → ℂ) → ℕ → ℂ),
       kFoldLen src_fold = ok (.Ok src_len) ∧
       kFoldLen dst_fold = ok (.Ok dst_len) ∧
       0 < dst_len.val ∧
       (match isEmptyArg with
        | none => True
        | some checkSrc => kFoldIsEmpty (if checkSrc then src_fold else dst_fold) = ok false) ∧
       kFoldStrides src_fold = ok (.Ok s_str) ∧
       kFoldStrides dst_fold = ok (.Ok d_str) ∧
       sel line ∧
       ∀ p_i k_i q_i, p_i < d_f.1 → k_i < d_f.2.1 → q_i < d_f.2.2 →
         let dst_idx := ((p_i : ℤ) * (d_str.val[0]!).val + (k_i : ℤ) * (d_str.val[1]!).val +
           (q_i : ℤ) * (d_str.val[2]!).val).toNat
         (dstBufs c)[dst_idx]? =
           some (line (fun j =>
             let src_idx := ((p_i : ℤ) * (s_str.val[0]!).val + (j : ℤ) * (s_str.val[1]!).val +
               (q_i : ℤ) * (s_str.val[2]!).val).toNat
             ((srcBufs c)[src_idx]?).getD 0) k_i)))

/-- Collective (all-valid-ranks) folded 1-D stage step. -/
def StageStepCore
    (kFoldLen : Array Std.Usize 3#usize → Result (core.result.Result Std.Usize RouteKernelError))
    (kFoldIsEmpty : Array Std.Usize 3#usize → Result Bool)
    (kFoldStrides : Array Std.Usize 3#usize →
      Result (core.result.Result (Array Std.Isize 3#usize) RouteKernelError))
    (isEmptyArg : Option Bool)
    (sel : ((ℕ → ℂ) → ℕ → ℂ) → Prop)
    {N M : ℕ} (a : Fin N) (E : ℕ) (P_in P_out : Pencil N M)
    (srcBufs dstBefore dstBufs : (Fin M → ℕ) → List ℂ) : Prop :=
  ∀ c, P_out.Valid c →
    StageStepCoreRank kFoldLen kFoldIsEmpty kFoldStrides isEmptyArg sel a E P_in P_out
      srcBufs dstBefore dstBufs c

/-- Same-type stage step (`StageSameTypeKernels`). -/
def StageStepSameType (sk : StageSameTypeKernels) {N M : ℕ} (p : Plan N)
    (bound : Fin N → Option R2rKind) (d : ApiDir) (a : Fin N) (E : ℕ) (P_in P_out : Pencil N M)
    (srcBufs dstBefore dstBufs : (Fin M → ℕ) → List ℂ) : Prop :=
  StageStepCore sk.foldLen sk.foldIsEmpty sk.foldStrides (stageIsEmptyArg p d a)
    (SelectedLineOpSameType sk.fftStageOp sk.effectiveKind p bound d a)
    a E P_in P_out srcBufs dstBefore dstBufs

/-- Per-rank real-plan stage step (`StageRealKernels`, no `effective_kind`). -/
def StageStepRealRank (sk : StageRealKernels) {N M : ℕ} (p : Plan N) (d : ApiDir) (a : Fin N)
    (E : ℕ) (P_in P_out : Pencil N M) (srcBufs dstBefore dstBufs : (Fin M → ℕ) → List ℂ)
    (c : Fin M → ℕ) : Prop :=
  StageStepCoreRank sk.foldLen sk.foldIsEmpty sk.foldStrides (stageIsEmptyArg p d a)
    (SelectedLineOpReal sk.fftStageOp p d a) a E P_in P_out srcBufs dstBefore dstBufs c

/-- Real-plan stage step (`StageRealKernels`, no `effective_kind`). -/
def StageStepReal (sk : StageRealKernels) {N M : ℕ} (p : Plan N) (d : ApiDir) (a : Fin N)
    (E : ℕ) (P_in P_out : Pencil N M) (srcBufs dstBefore dstBufs : (Fin M → ℕ) → List ℂ) : Prop :=
  StageStepCore sk.foldLen sk.foldIsEmpty sk.foldStrides (stageIsEmptyArg p d a)
    (SelectedLineOpReal sk.fftStageOp p d a) a E P_in P_out srcBufs dstBefore dstBufs

private lemma layout_memExt_prod {N : ℕ} (L : Layout N) :
    (∏ q, L.memExt q) = L.localLen := by
  unfold Layout.memExt Layout.localLen
  exact Equiv.prod_comp L.perm L.ext

private lemma lineShape_fold_len {N M : ℕ} {a : Fin N} {P_in P_out : Pencil N M}
    (h : LineShape a P_in P_out) (c : Fin M → ℕ) (E : ℕ) :
    let d_f := stageFold (P_out.layout c) a E
    d_f.1 * d_f.2.1 * d_f.2.2 = (P_out.layout c).localLen * E ∧
    d_f.1 * P_in.globalShape a * d_f.2.2 = (P_in.layout c).localLen * E := by
  dsimp only [stageFold]
  have h1 := foldLen_eq (P_out.layout c).memExt ((P_out.layout c).perm.symm a) E
  rw [layout_memExt_prod] at h1
  refine ⟨h1, ?_⟩
  set p := (P_out.layout c).perm.symm a with hp
  have hperm : (P_in.layout c).perm = (P_out.layout c).perm := h.perm
  have hLp : (P_out.layout c).perm p = a := Equiv.apply_symm_apply _ a
  have hne : ∀ q, q ≠ p → (P_out.layout c).perm q ≠ a := fun q hq he =>
    hq (by rw [hp, ← he, Equiv.symm_apply_apply])
  have hbx : ∀ b ≠ a, (P_in.layout c).lo b = (P_out.layout c).lo b ∧
      (P_in.layout c).hi b = (P_out.layout c).hi b := fun b hb => by
    simp [Pencil.layout, PencilSpec.Algorithm.Array.TransposeDistributed.Region.layout,
      Pencil.box, Pencil.axisParts, Pencil.axisCoord, h.parts, h.dec, h.shape b hb]
  have hmem_ne : ∀ q ≠ p, (P_in.layout c).memExt q = (P_out.layout c).memExt q := fun q hq => by
    simp only [Layout.memExt, Layout.ext, hperm, (hbx _ (hne q hq)).1, (hbx _ (hne q hq)).2]
  have hmem_p : (P_in.layout c).memExt p = P_in.globalShape a := by
    simp only [Layout.memExt, Layout.ext, hperm, hLp]
    have hlo : (P_in.layout c).lo a = 0 := Pencil.box_lo_of_notMem P_in c a h.undivided
    have hhi : (P_in.layout c).hi a = P_in.globalShape a := Pencil.box_hi_of_notMem P_in c a h.undivided
    rw [hlo, hhi, Nat.sub_zero]
  have h2 := foldLen_eq (P_in.layout c).memExt p E
  rw [layout_memExt_prod] at h2
  have hbelow : (∏ q, maskBelow p (P_out.layout c).memExt 1 q) =
      ∏ q, maskBelow p (P_in.layout c).memExt 1 q :=
    Finset.prod_congr rfl fun q _ => by
      unfold maskBelow; split_ifs with hq
      · exact (hmem_ne q hq.ne).symm
      · rfl
  have habove : (∏ q, maskAbove p (P_out.layout c).memExt 1 q) =
      ∏ q, maskAbove p (P_in.layout c).memExt 1 q :=
    Finset.prod_congr rfl fun q _ => by
      unfold maskAbove; split_ifs with hq
      · exact (hmem_ne q hq.ne').symm
      · rfl
  simp only [foldDims] at h2 ⊢
  rw [hbelow, habove, ← hmem_p]
  exact h2

private lemma lineOp_congr_local (n : ℕ) (op : PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteExecution.StageOp)
    (c : ℝ) (f f' : ℕ → ℂ) (k : ℕ)
    (h : ∀ j < (lineLens n op).1, f j = f' j) : lineOp n op c f k = lineOp n op c f' k := by
  cases op with
  | line K =>
    simp only [lineOp]
    rw [Finset.sum_congr rfl fun j hj => by rw [h j (Finset.mem_range.mp hj)]]
  | r2c =>
    simp only [lineOp, PencilSpec.Spec.Fft.R2cNd.r2c, PencilSpec.Spec.Fft.Dft.dft]
    rw [Finset.sum_congr rfl fun j hj => by rw [h j (Finset.mem_range.mp hj)]]
  | c2r =>
    have ext (j) (hj : j ∈ Finset.range n) :
        PencilSpec.Spec.Fft.R2cNd.c2rExtend n f j = PencilSpec.Spec.Fft.R2cNd.c2rExtend n f' j := by
      have hj := Finset.mem_range.mp hj
      unfold PencilSpec.Spec.Fft.R2cNd.c2rExtend
      split_ifs with e
      · exact h j e
      · rw [h (n - j) (by simp only [lineLens, PencilSpec.Spec.Fft.FftApi.halfSpectrumLen]; omega)]
    simp only [lineOp, PencilSpec.Spec.Fft.R2cNd.c2r]
    rw [Finset.sum_congr rfl fun j hj => by rw [ext j hj]]

private lemma fold_len_zero_implies_prod_zero (dims : Array Std.Usize 3#usize) (a b c : ℕ)
    (hav : avals dims = [a, b, c]) (h0 : fold_len dims = ok (.Ok 0#usize)) :
    a * b * c = 0 := by
  obtain ⟨r, hr, hspec⟩ := fold_len_spec dims
  obtain rfl : r = .Ok 0#usize := by simpa using hr.symm.trans h0
  rw [hav] at hspec
  cases hcp : PencilSpec.Impl.Fft.FftRoute.Fold.checkedProd 1 [a, b, c] with
  | none => rw [hcp] at hspec; cases hspec
  | some n =>
    rw [hcp] at hspec
    obtain ⟨len, hlen, hval⟩ := hspec
    cases hlen
    have hprod := checkedProd_eq_prod hcp
    simp only [List.prod_cons, List.prod_nil, mul_one] at hprod
    have hval0 : n = 0 := by simpa using hval.symm
    rw [← Nat.mul_assoc] at hprod
    omega

private lemma fold_is_empty_true_implies_prod_zero (dims : Array Std.Usize 3#usize) (a b c : ℕ)
    (hav : avals dims = [a, b, c]) (he : fold_is_empty dims = ok true) :
    a = 0 ∨ b = 0 ∨ c = 0 := by
  obtain ⟨bv, hbv, hiff, -⟩ := fold_is_empty_foldEmpty_final dims
  obtain rfl : bv = true := by simpa using hbv.symm.trans he
  have hmem : 0 ∈ [a, b, c] := hav ▸ hiff.mp rfl
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
  omega

private lemma stageIsEmptyArg_true_pos_src {N M : ℕ} (p : Plan N) (bound : Fin N → Option R2rKind)
    (d : ApiDir) (a : Fin N) (P_in P_out : Pencil N M)
    (hlens : (P_in.globalShape a, P_out.globalShape a) =
      lineLens (p.full a) (stageFor p bound d a).op)
    (hsrcEmpty : stageIsEmptyArg p d a = some true) :
    0 < P_in.globalShape a := by
  have hfst := congrArg Prod.fst hlens
  cases ht : p.transform with
  | c2c _ | r2r _ _ | dht _ => simp [stageIsEmptyArg, ht] at hsrcEmpty
  | r2c r norm =>
    simp only [stageIsEmptyArg, ht] at hsrcEmpty
    split_ifs at hsrcEmpty with hcond
    · obtain ⟨rfl, rfl⟩ := hcond
      simp only [stageFor, ht, PencilSpec.Spec.Fft.DistributedFft.Transform.direction, ↓reduceIte,
        lineLens, PencilSpec.Spec.Fft.FftApi.halfSpectrumLen] at hfst
      omega
    · cases hsrcEmpty
  | c2r r norm =>
    simp only [stageIsEmptyArg, ht] at hsrcEmpty
    split_ifs at hsrcEmpty with hcond
    · obtain ⟨rfl, rfl⟩ := hcond
      simp only [stageFor, ht, PencilSpec.Spec.Fft.DistributedFft.Transform.direction, ↓reduceIte,
        lineLens, PencilSpec.Spec.Fft.FftApi.halfSpectrumLen] at hfst
      omega
    · cases hsrcEmpty

/-- **`StageStepCore` genuinely derives `StorageRun.foldStage`** on both empty folds (composing
`fold_is_empty_foldEmpty_final` on C2C/R2C/C2R stages and `fold_len_spec` on R2R/DHT stages,
without requiring `fold_strides`) and non-empty folds (composing `fold_strides_foldStage_final`
with `hselEq`). -/
theorem stageStepCore_eq_foldStage {N M : ℕ} (p : Plan N) (bound : Fin N → Option R2rKind)
    (d : ApiDir) (a : Fin N) (E : ℕ) (P_in P_out : Pencil N M)
    (hline : LineShape a P_in P_out)
    (hlens : (P_in.globalShape a, P_out.globalShape a) =
      lineLens (p.full a) (stageFor p bound d a).op)
    (isEmptyArg : Option Bool)
    (hsrcPos : isEmptyArg = some true → 0 < P_in.globalShape a)
    (sel : ((ℕ → ℂ) → ℕ → ℂ) → Prop)
    (hselEq : ∀ line, sel line →
      line = lineOp (p.full a) (stageFor p bound d a).op (stageFor p bound d a).scale)
    (srcBufs dstBefore dstBufs : (Fin M → ℕ) → List ℂ) (b : (Fin M → ℕ) → ℕ → ℂ)
    (hsrc : ∀ c, P_in.Valid c → (P_in.layout c).localLen * E ≤ (srcBufs c).length ∧
      ∀ slot < (P_in.layout c).localLen * E, (srcBufs c)[slot]? = some (b c slot))
    (hstage : StageStepCore fold_len fold_is_empty fold_strides isEmptyArg sel a E P_in P_out
      srcBufs dstBefore dstBufs) :
    ∀ c, P_out.Valid c → (P_out.layout c).localLen * E ≤ (dstBufs c).length ∧
      ∀ slot < (P_out.layout c).localLen * E,
        (dstBufs c)[slot]? = some (let d_f := stageFold (P_out.layout c) a E
          foldStage d_f.1 (P_in.globalShape a) d_f.2.1
            (lineOp (p.full a) (stageFor p bound d a).op (stageFor p bound d a).scale)
            (b c) slot) := by
  intro c hc
  have hcIn : P_in.Valid c := fun t => hline.parts ▸ hc t
  obtain ⟨hdstLen, src_fold, dst_fold, hsf, hdf, hbranch⟩ := hstage c hc
  refine ⟨hdstLen, fun slot hlt => ?_⟩
  set d_f := stageFold (P_out.layout c) a E with hdf_def
  obtain ⟨hprod_out, hprod_in⟩ := lineShape_fold_len hline c E
  rcases hbranch with ⟨_, hlen0, hempty, _⟩ | ⟨src_len, dst_len, s_str, d_str, line, _, _, _, _,
      hrs_call, hrd_call, hsel, hwrite⟩
  · cases isEmptyArg with
    | none =>
      have hzero := fold_len_zero_implies_prod_zero dst_fold d_f.1 d_f.2.1 d_f.2.2 hdf hlen0
      rw [hprod_out] at hzero
      omega
    | some checkSrc =>
      cases checkSrc with
      | false =>
        have hzero := fold_is_empty_true_implies_prod_zero dst_fold d_f.1 d_f.2.1 d_f.2.2 hdf
          (by simpa using hempty)
        have hmul0 : d_f.1 * d_f.2.1 * d_f.2.2 = 0 := by
          rcases hzero with h0 | h0 | h0 <;> simp [h0]
        rw [hprod_out] at hmul0
        omega
      | true =>
        have hpos := hsrcPos rfl
        have hzero := fold_is_empty_true_implies_prod_zero src_fold d_f.1 (P_in.globalShape a) d_f.2.2
          hsf (by simpa using hempty)
        have hmul0 : d_f.1 * d_f.2.1 * d_f.2.2 = 0 := by
          rcases hzero with h0 | h0 | h0
          · simp [h0]
          · omega
          · simp [h0]
        rw [hprod_out] at hmul0
        omega
  · obtain ⟨rs, rd, hrs, hrd, hps, hpd, hcov, hfoldEq⟩ :=
      fold_strides_foldStage_final src_fold dst_fold d_f.1 (P_in.globalShape a) d_f.2.1 d_f.2.2 hsf hdf
    obtain rfl : rs = .Ok s_str := by simpa using hrs.symm.trans hrs_call
    obtain rfl : rd = .Ok d_str := by simpa using hrd.symm.trans hrd_call
    have hs_vals : s_str.val.map (fun x : Std.Isize => x.val) =
        [1, (d_f.1 : ℤ), (d_f.1 * P_in.globalShape a : ℤ)] := by
      by_cases hbad : Isize.max < (d_f.1 : ℤ) ∨ Isize.max < (P_in.globalShape a : ℤ) ∨
          Isize.max < (d_f.1 * P_in.globalShape a : ℤ)
      · rw [ite_eq_left hbad] at hps; cases hps
      · rw [ite_eq_right hbad] at hps
        obtain ⟨s', hs', hv⟩ := hps
        cases hs'
        exact hv
    have hd_vals : d_str.val.map (fun x : Std.Isize => x.val) =
        [1, (d_f.1 : ℤ), (d_f.1 * d_f.2.1 : ℤ)] := by
      by_cases hbad : Isize.max < (d_f.1 : ℤ) ∨ Isize.max < (d_f.2.1 : ℤ) ∨
          Isize.max < (d_f.1 * d_f.2.1 : ℤ)
      · rw [ite_eq_left hbad] at hpd; cases hpd
      · rw [ite_eq_right hbad] at hpd
        obtain ⟨t', ht', hv⟩ := hpd
        cases ht'
        exact hv
    have hs_at : ∀ k (hk : k < 3), (s_str.val[k]!).val =
        ([1, (d_f.1 : ℤ), (d_f.1 * P_in.globalShape a : ℤ)] : List ℤ)[k]! := by
      intro k hk
      have hlen : s_str.val.length = 3 := s_str.property
      have hk' : k < s_str.val.length := by omega
      have hget := congrArg (fun l => l[k]!) hs_vals
      have hmap : (s_str.val.map (fun x : Std.Isize => x.val))[k]! = (s_str.val[k]!).val := by
        simp [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hk']
      rw [← hmap, hget]
    have hd_at : ∀ k (hk : k < 3), (d_str.val[k]!).val =
        ([1, (d_f.1 : ℤ), (d_f.1 * d_f.2.1 : ℤ)] : List ℤ)[k]! := by
      intro k hk
      have hlen : d_str.val.length = 3 := d_str.property
      have hk' : k < d_str.val.length := by omega
      have hget := congrArg (fun l => l[k]!) hd_vals
      have hmap : (d_str.val.map (fun x : Std.Isize => x.val))[k]! = (d_str.val[k]!).val := by
        simp [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hk']
      rw [← hmap, hget]
    obtain ⟨p_i, k_i, q_i, hp, hk, hq, hslot⟩ := hcov slot (by rw [hprod_out]; exact hlt)
    have hdst_idx : ((p_i : ℤ) * (d_str.val[0]!).val + (k_i : ℤ) * (d_str.val[1]!).val +
        (q_i : ℤ) * (d_str.val[2]!).val).toNat = slot := by
      rw [hd_at 0 (by decide), hd_at 1 (by decide), hd_at 2 (by decide)]
      simp only [List.getElem!_cons_zero, List.getElem!_cons_succ]
      have hcast : (p_i : ℤ) * 1 + (k_i : ℤ) * (d_f.1 : ℤ) + (q_i : ℤ) * ((d_f.1 : ℤ) * (d_f.2.1 : ℤ)) =
          ((p_i + k_i * d_f.1 + q_i * (d_f.1 * d_f.2.1) : ℕ) : ℤ) := by push_cast; ring
      rw [hcast, Int.toNat_natCast, ← hslot]
    have hw := hwrite p_i k_i q_i hp hk hq
    dsimp only at hw
    rw [hdst_idx] at hw
    rw [hw, hslot, hfoldEq (lineOp (p.full a) (stageFor p bound d a).op (stageFor p bound d a).scale)
      (b c) p_i k_i q_i hp hk hq]
    congr 1
    rw [hselEq line hsel]
    apply lineOp_congr_local
    intro j hj
    have hj' : j < P_in.globalShape a := by
      have := congrArg Prod.fst hlens
      omega
    have hsrc_idx : ((p_i : ℤ) * (s_str.val[0]!).val + (j : ℤ) * (s_str.val[1]!).val +
        (q_i : ℤ) * (s_str.val[2]!).val).toNat = p_i + j * d_f.1 + q_i * (d_f.1 * P_in.globalShape a) := by
      rw [hs_at 0 (by decide), hs_at 1 (by decide), hs_at 2 (by decide)]
      simp only [List.getElem!_cons_zero, List.getElem!_cons_succ]
      have hcast : (p_i : ℤ) * 1 + (j : ℤ) * (d_f.1 : ℤ) +
          (q_i : ℤ) * ((d_f.1 : ℤ) * (P_in.globalShape a : ℤ)) =
          ((p_i + j * d_f.1 + q_i * (d_f.1 * P_in.globalShape a) : ℕ) : ℤ) := by push_cast; ring
      rw [hcast, Int.toNat_natCast]
    rw [hsrc_idx]
    have hsrc_lt : p_i + j * d_f.1 + q_i * (d_f.1 * P_in.globalShape a) < (P_in.layout c).localLen * E := by
      rw [← hprod_in]
      have h1 : (j + 1) * d_f.1 ≤ P_in.globalShape a * d_f.1 :=
        Nat.mul_le_mul_right _ (Nat.succ_le_of_lt hj')
      have h2 : (q_i + 1) * (d_f.1 * P_in.globalShape a) ≤ d_f.2.2 * (d_f.1 * P_in.globalShape a) :=
        Nat.mul_le_mul_right _ (Nat.succ_le_of_lt hq)
      rw [Nat.add_mul, Nat.one_mul] at h1 h2
      have h3 : d_f.2.2 * (d_f.1 * P_in.globalShape a) = d_f.1 * P_in.globalShape a * d_f.2.2 := by ring
      have h4 : P_in.globalShape a * d_f.1 = d_f.1 * P_in.globalShape a := Nat.mul_comm _ _
      have h5 : p_i + j * d_f.1 < d_f.1 * P_in.globalShape a := by omega
      have h6 : p_i + j * d_f.1 + q_i * (d_f.1 * P_in.globalShape a) <
          d_f.1 * P_in.globalShape a * d_f.2.2 := by omega
      exact h6
    rw [(hsrc c hcIn).2 _ hsrc_lt]
    rfl

theorem stageStepSameType_eq_foldStage {N M : ℕ} (p : Plan N) (bound : Fin N → Option R2rKind)
    (d : ApiDir) (a : Fin N) (E : ℕ) (P_in P_out : Pencil N M)
    (hline : LineShape a P_in P_out)
    (hlens : (P_in.globalShape a, P_out.globalShape a) =
      lineLens (p.full a) (stageFor p bound d a).op)
    (srcBufs dstBefore dstBufs : (Fin M → ℕ) → List ℂ) (b : (Fin M → ℕ) → ℕ → ℂ)
    (hsrc : ∀ c, P_in.Valid c → (P_in.layout c).localLen * E ≤ (srcBufs c).length ∧
      ∀ slot < (P_in.layout c).localLen * E, (srcBufs c)[slot]? = some (b c slot))
    (hstage : StageStepSameType ⟨⟨fold_len, fold_is_empty, fold_strides, fft_stage_op⟩, effective_kind⟩
      p bound d a E P_in P_out srcBufs dstBefore dstBufs) :
    ∀ c, P_out.Valid c → (P_out.layout c).localLen * E ≤ (dstBufs c).length ∧
      ∀ slot < (P_out.layout c).localLen * E,
        (dstBufs c)[slot]? = some (let d_f := stageFold (P_out.layout c) a E
          foldStage d_f.1 (P_in.globalShape a) d_f.2.1
            (lineOp (p.full a) (stageFor p bound d a).op (stageFor p bound d a).scale)
            (b c) slot) :=
  stageStepCore_eq_foldStage p bound d a E P_in P_out hline hlens (stageIsEmptyArg p d a)
    (stageIsEmptyArg_true_pos_src p bound d a P_in P_out hlens)
    (SelectedLineOpSameType fft_stage_op effective_kind p bound d a)
    (selectedLineOpSameType_eq_stageFor p bound d a) srcBufs dstBefore dstBufs b hsrc hstage

theorem stageStepReal_eq_foldStage {N M : ℕ} (p : Plan N) (bound : Fin N → Option R2rKind)
    (d : ApiDir) (a : Fin N) (E : ℕ) (P_in P_out : Pencil N M)
    (hline : LineShape a P_in P_out)
    (hlens : (P_in.globalShape a, P_out.globalShape a) =
      lineLens (p.full a) (stageFor p bound d a).op)
    (srcBufs dstBefore dstBufs : (Fin M → ℕ) → List ℂ) (b : (Fin M → ℕ) → ℕ → ℂ)
    (hsrc : ∀ c, P_in.Valid c → (P_in.layout c).localLen * E ≤ (srcBufs c).length ∧
      ∀ slot < (P_in.layout c).localLen * E, (srcBufs c)[slot]? = some (b c slot))
    (hstage : StageStepReal ⟨fold_len, fold_is_empty, fold_strides, fft_stage_op⟩
      p d a E P_in P_out srcBufs dstBefore dstBufs) :
    ∀ c, P_out.Valid c → (P_out.layout c).localLen * E ≤ (dstBufs c).length ∧
      ∀ slot < (P_out.layout c).localLen * E,
        (dstBufs c)[slot]? = some (let d_f := stageFold (P_out.layout c) a E
          foldStage d_f.1 (P_in.globalShape a) d_f.2.1
            (lineOp (p.full a) (stageFor p bound d a).op (stageFor p bound d a).scale)
            (b c) slot) :=
  stageStepCore_eq_foldStage p bound d a E P_in P_out hline hlens (stageIsEmptyArg p d a)
    (stageIsEmptyArg_true_pos_src p bound d a P_in P_out hlens)
    (SelectedLineOpReal fft_stage_op p d a)
    (selectedLineOpReal_eq_stageFor p bound d a) srcBufs dstBefore dstBufs b hsrc hstage

end PencilSpec.Impl.Fft.FftRoute.Steps
