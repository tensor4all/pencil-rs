import Aeneas
import PencilSpec.Algorithm.Fft.DistributedFftRoute.StorageRun
import PencilSpec.Impl.FftRouteKernel
import PencilSpec.Impl.TransposeKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Array.Transpose.LocalOdometer
import PencilSpec.Impl.Array.Transpose.LocalTranspose
import PencilSpec.Impl.Array.Transpose.ExecutionSteps
import PencilSpec.Impl.Fft.FftRoute.Axis
import PencilSpec.Impl.Fft.FftRoute.Fold
import PencilSpec.Impl.Fft.FftRoute.Stage
import PencilSpec.Impl.Fft.FftRoute.Storage
import PencilSpec.Impl.Fft.FftRoute.Run

/-! Local parallel transpose (`fused_copy` chunks and `fused_copy_block` outer slabs), distributed
in-place and views unpack, and folded-stage step semantics (`MoveStep` and `StageStep`) used by
`PencilSpec.Impl.Fft.FftRoute.Execution`. -/
namespace PencilSpec.Impl.Fft.FftRoute.MoveLocal

open Aeneas Aeneas.Std Result
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Impl.TransposeKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.Array.Transpose.Shared (starts ends)
open PencilSpec.Impl.Array.Transpose.LocalCopy (CloneFromValid writeAll runWrites tileWrites)
open PencilSpec.Impl.Array.Transpose.LocalOdometer (blockWrites fused_copy_block_spec
  odoAxes runsAt tilesAt)
open PencilSpec.Impl.Array.Transpose.LocalTranspose (FusedPlanOf fused_copy_localTransposeAt_final
  fop_mem_iff axesOf runs_trace_eq tiles_trace_mem srcOf fop_fuse_mem fop_fuse_cover srcOf_off
  fuseAxes_length_le ext_mul_le_prod writeAll_getElem?_opt shiftPairs)
open PencilSpec.Impl.Array.Transpose.ExecutionSteps (unpack_from_in_place_final
  unpack_from_views_final)
open PencilSpec.Impl.Array.Transpose.ExchangeBuffers (UnpackPeerInputs SelfCopyInputs)
open PencilSpec.Impl.Array.Transpose.SlabCopy (CoversSlabs)
open PencilSpec.Impl.Array.Transpose.TransferBounds (wireSendEquiv wireRecvEquiv)
open PencilSpec.Impl.Fft.FftRoute.Axis (avals)
open PencilSpec.Impl.Fft.FftRoute.Stage (r2r_stages_run_stageFor_final)
open PencilSpec.Impl.Fft.FftRoute.Storage (fold_strides_foldStage_final)
open PencilSpec.Impl.Fft.FftRoute.Run (realOrientation toStageOp toMathDir fftScaleOf
  run_c2c_stage_stageFor_final execute_real_stageFor_final)
open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal (Layout SameBox localTransposeAt
  localTranspose_value)
open PencilSpec.Algorithm.Array.Transpose.FusedPlan (FusedAxis fuseStep rawAxisTriples fuseAxes
  fusedOffsetPairs fusedOffsetPairs_append fusedOffsetPairs_singleton fuseAxes_prod
  fuseAxes_ext_gt_one)
open PencilSpec.Algorithm.Array.TransposeDistributed (Pencil DecompChange sendSize sendDisp
  recvSize recvDisp sendLen recvLen sendRegion recvRegion unpackWriter unpackWriter_spec)
open PencilSpec.Algorithm.Array.TransposeExchange (sendBuffer exchangedBuffer distributedDstBuf
  unpackSlot_value valid_of_change)
open PencilSpec.Algorithm.Array.TransposeExecution (unpackFrom selfPacked selfPacked_eq selfCopy)
open PencilSpec.Algorithm.Array.TransposeBuffer (PeerSlot)
open PencilSpec.Algorithm.Array.RegionWalk.Distributed (permuteRegion)
open PencilSpec.Spec.Fft.Dft (R2rKind r2rCoeff dftKernel)
open PencilSpec.Spec.Fft.FftApi (FftNorm)
open PencilSpec.Spec.Fft.DistributedFft (ApiDir Plan)
open PencilSpec.Algorithm.Fft.PlanBuild (kindWord)
open PencilSpec.Algorithm.Fft.DistributedFftRoute
open PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold (stageFold foldDims foldLen_eq)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteExecution (stageFor)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.StorageRun (moveBuf foldStage lineOp lineLens
  LineShape)

/-- Constructs a `Std.Usize` from any `v ≤ Usize.max` (valid on 32- and 64-bit `usize`). -/
def mkUsize (v : ℕ) (hv : v ≤ Usize.max) : Std.Usize :=
  Usize.ofNatCore v (by
    have h1 := usize_max_eq
    have h2 : 0 < 2 ^ System.Platform.numBits := Nat.two_pow_pos _
    change v < 2 ^ System.Platform.numBits
    omega)

@[simp] lemma mkUsize_val (v : ℕ) (hv : v ≤ Usize.max) : (mkUsize v hv).val = v := rfl

/-- Builds a `Slice T` from any list whose length fits in `Usize.max`. -/
def mkSlice {T : Type} (l : List T) (hl : l.length ≤ Usize.max) : Slice T :=
  Slice.from l hl

@[simp] lemma mkSlice_val {T : Type} (l : List T) (hl : l.length ≤ Usize.max) :
    (mkSlice l hl).val = l :=
  Slice.from_val l hl

@[simp] lemma mkSlice_length {T : Type} (l : List T) (hl : l.length ≤ Usize.max) :
    (mkSlice l hl).length = l.length := by
  simp [Slice.length]

/-! ## `fuseAxes` destination strides and outer-axis slab geometry -/

private lemma fuseStep_dstStride_inv (acc : List FusedAxis) (ext ss ds : ℕ)
    (hext : 0 < ext)
    (hacc : ∀ k < acc.length, acc[k]!.dstStride = ((acc.take k).map (·.ext)).prod)
    (hds : ds = (acc.map (·.ext)).prod) :
    (∀ k < (fuseStep acc ext ss ds).length,
      (fuseStep acc ext ss ds)[k]!.dstStride =
        (((fuseStep acc ext ss ds).take k).map (·.ext)).prod) ∧
    ((fuseStep acc ext ss ds).map (·.ext)).prod = (acc.map (·.ext)).prod * ext := by
  unfold fuseStep
  split_ifs with hle
  · obtain rfl : ext = 1 := by omega
    exact ⟨hacc, by simp⟩
  · cases hrev : acc.reverse with
    | nil =>
      have hnil : acc = [] := List.reverse_eq_nil_iff.mp hrev
      subst hnil
      simp only [List.length_singleton, List.map_nil, List.prod_nil] at hds ⊢
      refine ⟨fun k hk => ?_, by simp⟩
      obtain rfl : k = 0 := by omega
      simp [hds]
    | cons last revInit =>
      have hacc_eq : acc = revInit.reverse ++ [last] := by
        simpa using congrArg List.reverse hrev
      dsimp only
      split_ifs with hm
      · refine ⟨fun k hk => ?_, ?_⟩
        · have hlen : (revInit.reverse ++ [{ last with ext := last.ext * ext }]).length =
              revInit.reverse.length + 1 := by simp
          by_cases hlt : k < revInit.reverse.length
          · have h1 := hacc k (by rw [hacc_eq]; simp; rw [List.length_reverse] at hlt; omega)
            rw [hacc_eq] at h1
            simp only [List.getElem!_eq_getElem?_getD, List.getElem?_append_left hlt,
              List.take_append_of_le_length (le_of_lt hlt)] at h1 ⊢
            exact h1
          · obtain rfl : k = revInit.reverse.length := by omega
            have h1 := hacc revInit.reverse.length (by rw [hacc_eq]; simp)
            rw [hacc_eq] at h1
            simp only [List.getElem!_eq_getElem?_getD, List.getElem?_append_right le_rfl,
              Nat.sub_self, List.getElem?_cons_zero, Option.getD_some,
              List.take_append_of_le_length le_rfl, List.take_length] at h1 ⊢
            exact h1
        · rw [hacc_eq]; simp [Nat.mul_assoc]
      · refine ⟨fun k hk => ?_, by simp⟩
        by_cases hlt : k < acc.length
        · have h1 := hacc k hlt
          simp only [List.getElem!_eq_getElem?_getD, List.getElem?_append_left hlt,
            List.take_append_of_le_length (le_of_lt hlt)] at h1 ⊢
          exact h1
        · have hlen : (acc ++ [({ ext := ext, srcStride := ss, dstStride := ds } : FusedAxis)]).length =
              acc.length + 1 := by simp
          obtain rfl : k = acc.length := by omega
          simp only [List.getElem!_eq_getElem?_getD, List.getElem?_append_right le_rfl,
            Nat.sub_self, List.getElem?_cons_zero, Option.getD_some,
            List.take_append_of_le_length le_rfl, List.take_length]
          exact hds

/-- Every axis `k` of `fuseAxes Ls Ld` has `dstStride = ((take k).map ext).prod`. -/
theorem fuseAxes_dstStride_eq {N : ℕ} (Ls Ld : Layout N) (hbox : SameBox Ls Ld)
    (hpos : 0 < Ls.localLen) :
    ∀ k < (fuseAxes Ls Ld).length,
      (fuseAxes Ls Ld)[k]!.dstStride = (((fuseAxes Ls Ld).take k).map (·.ext)).prod := by
  have hext : ∀ a : Fin N, 0 < Ls.ext a := Layout.ext_pos Ls hpos
  have hfold : ∀ (m : ℕ) (hm : m ≤ N),
      let acc := ((rawAxisTriples Ls Ld).take m).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) []
      (∀ k < acc.length, acc[k]!.dstStride = ((acc.take k).map (·.ext)).prod) ∧
      (acc.map (·.ext)).prod = ∏ q ∈ Finset.univ.filter (fun q : Fin N => q.val < m),
        Ld.ext (Ld.perm q) := by
    intro m hm
    induction m with
    | zero => simp
    | succ m ih =>
      obtain ⟨hinv, hprod⟩ := ih (by omega)
      have hlt : m < (rawAxisTriples Ls Ld).length := by simp [rawAxisTriples]; omega
      have htake : (rawAxisTriples Ls Ld).take (m + 1) =
          (rawAxisTriples Ls Ld).take m ++ [(rawAxisTriples Ls Ld)[m]'hlt] :=
        List.take_add_one .. ▸ by rw [List.getElem?_eq_getElem hlt]; simp
      dsimp only
      rw [htake, List.foldl_append, List.foldl_cons, List.foldl_nil]
      have hget : (rawAxisTriples Ls Ld)[m]'hlt =
          (Ls.ext (Ld.perm ⟨m, hm⟩), Ls.stride (Ld.perm ⟨m, hm⟩), Ld.stride (Ld.perm ⟨m, hm⟩)) := by
        simp [rawAxisTriples]
      rw [hget]
      have hds : Ld.stride (Ld.perm ⟨m, hm⟩) =
          ∏ q ∈ Finset.univ.filter (fun q : Fin N => q.val < m), Ld.ext (Ld.perm q) := by
        simp only [Layout.stride, Equiv.symm_apply_apply]
        exact Finset.prod_congr (by ext q; simp [Fin.lt_def]) (fun _ _ => rfl)
      obtain ⟨h1, h2⟩ := fuseStep_dstStride_inv _ _ _ _ (hext _) hinv (hds.trans hprod.symm)
      refine ⟨h1, h2.trans ?_⟩
      rw [hprod, hbox.ext_eq]
      have hfil : Finset.univ.filter (fun q : Fin N => q.val < m + 1) =
          insert ⟨m, hm⟩ (Finset.univ.filter (fun q : Fin N => q.val < m)) := by
        ext q; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert,
          Fin.ext_iff]; omega
      have hnot : (⟨m, hm⟩ : Fin N) ∉ Finset.univ.filter (fun q : Fin N => q.val < m) := by simp
      rw [hfil, Finset.prod_insert hnot, Nat.mul_comm]
  have hN := (hfold N le_rfl).1
  have hlen : (rawAxisTriples Ls Ld).length = N := by simp [rawAxisTriples]
  simpa [fuseAxes, ← hlen] using hN

lemma fop_dst_lt_prod (A : List FusedAxis)
    (hds : ∀ k < A.length, A[k]!.dstStride = ((A.take k).map (·.ext)).prod) :
    ∀ w ∈ fusedOffsetPairs A, w.2 < (A.map (·.ext)).prod := by
  induction A using List.reverseRecOn with
  | nil => intro w hw; simp [fusedOffsetPairs] at hw; rw [hw]; decide
  | append_singleton init last ih =>
    intro w hw
    rw [fusedOffsetPairs_append, fusedOffsetPairs_singleton, List.mem_flatMap] at hw
    obtain ⟨p, hp, hmem⟩ := hw
    rw [List.mem_map] at hp
    obtain ⟨c, hc, rfl⟩ := hp
    rw [List.mem_range] at hc
    rw [List.mem_map] at hmem
    obtain ⟨q, hq, rfl⟩ := hmem
    have hinit : ∀ k < init.length, init[k]!.dstStride = ((init.take k).map (·.ext)).prod := by
      intro k hk
      have h1 := hds k (by simp; omega)
      simp only [List.getElem!_eq_getElem?_getD, List.getElem?_append_left hk,
        List.take_append_of_le_length (le_of_lt hk)] at h1 ⊢
      exact h1
    have hq_lt := ih hinit q hq
    have hlast_ds : last.dstStride = (init.map (·.ext)).prod := by
      have h1 := hds init.length (by simp)
      simp only [List.getElem!_eq_getElem?_getD, List.getElem?_append_right le_rfl,
        Nat.sub_self, List.getElem?_cons_zero, Option.getD_some,
        List.take_append_of_le_length le_rfl, List.take_length] at h1
      exact h1
    simp only [List.map_append, List.map_singleton, List.prod_append, List.prod_singleton]
    rw [hlast_ds]
    have hmul : (c + 1) * (init.map (·.ext)).prod ≤ last.ext * (init.map (·.ext)).prod :=
      Nat.mul_le_mul_right _ (Nat.succ_le_of_lt hc)
    rw [Nat.add_mul, Nat.one_mul] at hmul
    rw [Nat.mul_comm (init.map (·.ext)).prod last.ext]
    omega

/-! ## Local parallel transpose: chunked `fused_copy` and outer-slab `fused_copy_block` -/

/-- Shifting `localTransposeAt` by `first` full blocks (`first * localLen`) matches the sub-range
of `count` batches starting at `first`. -/
lemma localTransposeAt_shift {N : ℕ} {T : Type} (Ls Ld : Layout N) (hbox : SameBox Ls Ld)
    (E first count : ℕ) (hfc : first + count ≤ E) (f : ℕ → T) (y : ℕ)
    (hy : y < Ld.localLen * count) :
    localTransposeAt Ls Ld hbox count (fun i => f (first * Ls.localLen + i)) ⟨y, hy⟩ =
      localTransposeAt Ls Ld hbox E f
        ⟨first * Ld.localLen + y, by
          have : first * Ld.localLen + Ld.localLen * count ≤ Ld.localLen * E := by
            have := Nat.mul_le_mul_left Ld.localLen hfc
            linarith
          omega⟩ := by
  have hLL := hbox.localLen_eq
  have hposD : 0 < Ld.localLen := Nat.pos_of_ne_zero fun h => by simp [h] at hy
  have hextD : ∀ a, 0 < Ld.ext a := Layout.ext_pos Ld hposD
  obtain ⟨g, hgD, hoff⟩ := Layout.off_exists Ld hextD (y % Ld.localLen) (Nat.mod_lt _ hposD)
  have hg : Ls.inBox g := (hbox.inBox_iff g).mpr hgD
  have he : y / Ld.localLen < count := by
    rw [Nat.div_lt_iff_lt_mul hposD, Nat.mul_comm]; exact hy
  have hy_eq : y = y / Ld.localLen * Ld.localLen + Ld.off g := by
    rw [hoff, Nat.div_add_mod']
  have hbig_eq : first * Ld.localLen + y = (first + y / Ld.localLen) * Ld.localLen + Ld.off g := by
    conv_lhs => rw [hy_eq]
    ring
  have hbig_lt : first * Ld.localLen + y < Ld.localLen * E := by
    have := Nat.mul_le_mul_left Ld.localLen hfc; linarith
  have h1 := localTranspose_value Ls Ld hbox count (fun i => f (first * Ls.localLen + i)) g
    (y / Ld.localLen) hg he (hy_eq ▸ hy)
  have h2 := localTranspose_value Ls Ld hbox E f g (first + y / Ld.localLen) hg (by omega)
    (hbig_eq ▸ hbig_lt)
  have hidx1 : (⟨y, hy⟩ : Fin (Ld.localLen * count)) =
      ⟨y / Ld.localLen * Ld.localLen + Ld.off g, hy_eq ▸ hy⟩ := Fin.ext hy_eq
  have hidx2 : (⟨first * Ld.localLen + y, hbig_lt⟩ : Fin (Ld.localLen * E)) =
      ⟨(first + y / Ld.localLen) * Ld.localLen + Ld.off g, hbig_eq ▸ hbig_lt⟩ := Fin.ext hbig_eq
  rw [hidx1, h1, hidx2, h2]
  congr 1; ring

/-- **Multi-batch chunked `fused_copy`** (`FusedPlan::copy_with_exec` for serial, `rank ≤ 1`, and
parallel multi-batch `for_each_slab` over `CoversSlabs E chunks`): reassembles chunk outputs into
`localTransposeAt Ls Ld hbox E f` at every active slot `< Ld.localLen * E`. -/
theorem fused_copy_chunks_localTransposeAt {N : ℕ} {T : Type} {inst : core.clone.Clone T}
    (hclone : CloneFromValid inst) (Ls Ld : Layout N) (hbox : SameBox Ls Ld)
    (E : ℕ) (hEpos : 0 < E) (hfit : Ls.localLen * E ≤ Usize.max)
    (local_len : Std.Usize) (hlen : local_len.val = Ls.localLen)
    (summary : FusedPlanSummary) (ext' ss' ds' : Slice Std.Usize)
    (hplan : FusedPlanOf Ls Ld summary ext' ss' ds')
    (srcBuf dstBefore dstFinal : List T) (f : ℕ → T)
    (hsrcLen : Ls.localLen * E ≤ srcBuf.length)
    (hf : ∀ i < Ls.localLen * E, srcBuf[i]? = some (f i))
    (_hdstLen : Ld.localLen * E ≤ dstFinal.length)
    (htail : ∀ x, Ld.localLen * E ≤ x → dstFinal[x]? = dstBefore[x]?)
    (chunks : List (ℕ × ℕ)) (hcov : CoversSlabs E chunks)
    (hchunks : ∀ ch ∈ chunks,
      ∀ (counter : Slice Std.Usize), counter.length = N →
        (∀ p < counter.length, (vals counter)[p]! = 0) →
      ∀ (src_s dst_s : Slice T) (req_ch : Std.Usize),
        req_ch.val = Ls.localLen * ch.2 →
        req_ch.val ≤ src_s.length → dst_s.length = req_ch.val →
        (∀ i < req_ch.val, src_s.val[i]? = srcBuf[ch.1 * Ls.localLen + i]?) →
      ∀ counter' dst_s',
        fused_copy inst local_len summary.rank ext' ss' ds' summary.src_unit_axis
          counter src_s dst_s req_ch = ok (counter', dst_s') →
        ∀ y < req_ch.val, dstFinal[ch.1 * Ls.localLen + y]? = dst_s'.val[y]?) :
    (∀ slot (hlt : slot < Ld.localLen * E),
      dstFinal[slot]? = some (localTransposeAt Ls Ld hbox E f ⟨slot, hlt⟩)) ∧
    (∀ slot, Ld.localLen * E ≤ slot → dstFinal[slot]? = dstBefore[slot]?) := by
  refine ⟨fun slot hlt => ?_, htail⟩
  have hLL := hbox.localLen_eq
  have hposS : 0 < Ls.localLen := Nat.pos_of_ne_zero fun h => by rw [← hLL, h] at hlt; simp at hlt
  have hmax : Ls.localLen ≤ Usize.max :=
    le_trans (Nat.le_mul_of_pos_right _ hEpos) hfit
  have he : slot / Ls.localLen < E := by
    rw [Nat.div_lt_iff_lt_mul hposS, Nat.mul_comm]; rwa [hLL]
  obtain ⟨ch, hch_mem, hch_lo, hch_hi⟩ := hcov.2 (slot / Ls.localLen) he
  obtain ⟨hch_pos, hch_end⟩ := hcov.1 ch hch_mem
  have hreq_fit : Ls.localLen * ch.2 ≤ Usize.max :=
    le_trans (Nat.mul_le_mul_left _ (by omega : ch.2 ≤ E)) hfit
  have hN_fit : N ≤ Usize.max := hplan.1 ▸ Slice.length_ineq ext'
  let counter : Slice Std.Usize := mkSlice (List.replicate N 0#usize) (by simp [hN_fit])
  let src_l : List T := (srcBuf.drop (ch.1 * Ls.localLen)).take (Ls.localLen * ch.2)
  have hsrc_l_len : src_l.length = Ls.localLen * ch.2 := by
    simp only [src_l, List.length_take, List.length_drop]
    have : ch.1 * Ls.localLen + Ls.localLen * ch.2 ≤ Ls.localLen * E := by
      have := Nat.mul_le_mul_left Ls.localLen hch_end; linarith
    omega
  let src_s : Slice T := mkSlice src_l (by rw [hsrc_l_len]; exact hreq_fit)
  let dst_s : Slice T := mkSlice src_l (by rw [hsrc_l_len]; exact hreq_fit)
  let req_ch : Std.Usize := mkUsize (Ls.localLen * ch.2) hreq_fit
  have hsrc_eq : ∀ i < req_ch.val, src_s.val[i]? = srcBuf[ch.1 * Ls.localLen + i]? := by
    intro i hi
    have hi' : i < Ls.localLen * ch.2 := hi
    simp only [src_s, mkSlice_val, src_l, List.getElem?_take_of_lt hi', List.getElem?_drop]
  have hf_ch : ∀ i < req_ch.val, src_s.val[i]? = some (f (ch.1 * Ls.localLen + i)) := by
    intro i hi
    rw [hsrc_eq i hi]
    apply hf
    have : ch.1 * Ls.localLen + Ls.localLen * ch.2 ≤ Ls.localLen * E := by
      have := Nat.mul_le_mul_left Ls.localLen hch_end; linarith
    have hi' : i < Ls.localLen * ch.2 := hi
    omega
  obtain ⟨counter', dst_s', hcall, -, hact, -⟩ :=
    fused_copy_localTransposeAt_final (inst := inst) hclone Ls Ld hbox hmax local_len hlen
      summary ext' ss' ds' hplan counter (by simp [counter])
      (fun p hp => by
        have hp' : p < N := by simpa [counter] using hp
        simp [counter, vals, hp'])
      src_s dst_s ch.2 req_ch rfl (by simp [src_s, hsrc_l_len, req_ch])
      (by simp [dst_s, hsrc_l_len, req_ch])
      (fun i => f (ch.1 * Ls.localLen + i)) hf_ch
  let y := slot - ch.1 * Ls.localLen
  have hslot_ge : ch.1 * Ls.localLen ≤ slot := by
    have hdiv := Nat.div_add_mod slot Ls.localLen
    have h1 := Nat.mul_le_mul_right Ls.localLen hch_lo
    rw [Nat.mul_comm Ls.localLen (slot / Ls.localLen)] at hdiv
    omega
  have hy_lt : y < Ls.localLen * ch.2 := by
    have hdiv := Nat.div_add_mod slot Ls.localLen
    have hmod := Nat.mod_lt slot hposS
    have h2 := Nat.mul_le_mul_right Ls.localLen (Nat.succ_le_of_lt hch_hi)
    rw [Nat.succ_mul, Nat.add_mul] at h2
    rw [Nat.mul_comm Ls.localLen (slot / Ls.localLen)] at hdiv
    rw [Nat.mul_comm Ls.localLen ch.2]
    omega
  have hslot_eq : ch.1 * Ls.localLen + y = slot := by omega
  have hglue := hchunks ch hch_mem counter (by simp [counter])
    (fun p hp => by
      have hp' : p < N := by simpa [counter] using hp
      simp [counter, vals, hp'])
    src_s dst_s req_ch rfl (by simp [src_s, hsrc_l_len, req_ch])
    (by simp [dst_s, hsrc_l_len, req_ch]) hsrc_eq counter' dst_s' hcall y hy_lt
  rw [hslot_eq] at hglue
  rw [hglue, hact y (by rwa [← hLL])]
  congr 1
  have hsh := localTransposeAt_shift Ls Ld hbox E ch.1 ch.2 hch_end f y (by rwa [← hLL])
  rw [hsh]
  congr 1
  apply Fin.ext
  show ch.1 * Ld.localLen + y = slot
  rw [← hLL, hslot_eq]

/-- **Single-batch parallel outer-axis slab split via `fused_copy_block`**
(`FusedPlan::copy_with_exec` -> `for_each_slab` -> `FusedPlan::copy_single` -> `fused_copy_block`
when `E = 1` and `2 ≤ summary.rank.val`): reassembles slab outputs across
`CoversSlabs ((vals ext')[rank - 1]!) slabs` into `localTransposeAt Ls Ld hbox 1 f`. -/
theorem fused_copy_block_slabs_localTransposeAt {N : ℕ} {T : Type} {inst : core.clone.Clone T}
    (hclone : CloneFromValid inst) (Ls Ld : Layout N) (hbox : SameBox Ls Ld)
    (hpos : 0 < Ls.localLen) (hmax : Ls.localLen ≤ Usize.max)
    (summary : FusedPlanSummary) (ext' ss' ds' : Slice Std.Usize)
    (hplan : FusedPlanOf Ls Ld summary ext' ss' ds')
    (h2 : 2 ≤ summary.rank.val)
    (srcBuf dstBefore dstFinal : List T) (f : ℕ → T)
    (hsrcLen : Ls.localLen ≤ srcBuf.length)
    (hf : ∀ i < Ls.localLen, srcBuf[i]? = some (f i))
    (_hdstLen : Ld.localLen ≤ dstFinal.length)
    (htail : ∀ x, Ld.localLen ≤ x → dstFinal[x]? = dstBefore[x]?)
    (slabs : List (ℕ × ℕ))
    (hcov : CoversSlabs ((vals ext')[summary.rank.val - 1]!) slabs)
    (hslabs : ∀ s ∈ slabs,
      let outer := summary.rank.val - 1
      let slab_len := (vals ds')[outer]!
      let outer_ss := (vals ss')[outer]!
      ∀ (ext_slab counter : Slice Std.Usize),
        ext_slab.length = N →
        (∀ p < N, (vals ext_slab)[p]! = if p = outer then s.2 else (vals ext')[p]!) →
        counter.length = N →
        (∀ p < counter.length, (vals counter)[p]! = 0) →
      ∀ (src_s dst_s : Slice T),
        Ls.localLen - s.1 * outer_ss ≤ src_s.length →
        dst_s.length = s.2 * slab_len →
        (∀ i < Ls.localLen - s.1 * outer_ss, src_s.val[i]? = srcBuf[s.1 * outer_ss + i]?) →
      ∀ counter' dst_s',
        fused_copy_block inst summary.rank ext_slab ss' ds' summary.src_unit_axis
          counter src_s dst_s 0#usize = ok (counter', dst_s') →
        ∀ y < s.2 * slab_len, dstFinal[s.1 * slab_len + y]? = dst_s'.val[y]?) :
    (∀ slot (hlt : slot < Ld.localLen * 1),
      dstFinal[slot]? = some (localTransposeAt Ls Ld hbox 1 f ⟨slot, hlt⟩)) ∧
    (∀ slot, Ld.localLen * 1 ≤ slot → dstFinal[slot]? = dstBefore[slot]?) := by
  have hLL := hbox.localLen_eq
  refine ⟨fun slot hlt => ?_, fun slot hge => htail slot (by simpa using hge)⟩
  obtain ⟨hl3, hl4, hl5, hfacts⟩ := hplan
  obtain ⟨hrank, hent, hpos0⟩ := hfacts hpos
  set F := fuseAxes Ls Ld with hFdef
  set r := summary.rank.val with hrdef
  set outer := r - 1 with houter
  have hrN : r ≤ N := by rw [hrank]; exact fuseAxes_length_le Ls Ld
  have hFext := fuseAxes_ext_gt_one Ls Ld
  have hFds := fuseAxes_dstStride_eq Ls Ld hbox hpos
  have houter_lt : outer < F.length := by omega
  have hF_split : F = F.take outer ++ [F[outer]!] := by
    have h1 := List.take_append_drop outer F
    have hdrop : F.drop outer = [F[outer]!] := by
      rw [List.drop_eq_getElem_cons houter_lt]
      have hnil : F.drop (outer + 1) = [] := List.drop_eq_nil_iff.mpr (by omega)
      rw [hnil, getElem!_pos F outer houter_lt]
    rw [← hdrop, h1]
  have hE_outer : (vals ext')[outer]! = F[outer]!.ext := (hent outer houter_lt).1
  have hS_outer : (vals ss')[outer]! = F[outer]!.srcStride := (hent outer houter_lt).2.1
  have hD_outer : (vals ds')[outer]! = F[outer]!.dstStride := (hent outer houter_lt).2.2
  have hslab_eq : F[outer]!.dstStride = ((F.take outer).map (·.ext)).prod := hFds outer houter_lt
  have hprod_split : F[outer]!.ext * F[outer]!.dstStride = Ls.localLen := by
    have hp : (F.map (·.ext)).prod = Ls.localLen := fuseAxes_prod Ls Ld hbox hpos
    conv_lhs at hp => rw [hF_split]
    simp only [List.map_append, List.map_singleton, List.prod_append, List.prod_singleton] at hp
    rw [← hslab_eq, Nat.mul_comm] at hp
    exact hp
  have hslab_pos : 0 < F[outer]!.dstStride := by
    by_contra h0; push Not at h0
    have : F[outer]!.dstStride = 0 := by omega
    rw [this, Nat.mul_zero] at hprod_split; omega
  have hslot_lt : slot < Ls.localLen := by rw [hLL]; omega
  have hq_lt : slot / F[outer]!.dstStride < (vals ext')[outer]! := by
    rw [hE_outer, Nat.div_lt_iff_lt_mul hslab_pos, hprod_split]; exact hslot_lt
  obtain ⟨s, hs_mem, hs_lo, hs_hi⟩ := hcov.2 (slot / F[outer]!.dstStride) hq_lt
  obtain ⟨hs_pos, hs_end⟩ := hcov.1 s hs_mem
  rw [hE_outer] at hs_end
  have hs_cnt_fit : s.2 ≤ Usize.max := by
    have h1 : s.2 ≤ F[outer]!.ext := by omega
    have h2 : F[outer]!.ext ≤ Ls.localLen := by
      rw [← hprod_split]; exact Nat.le_mul_of_pos_right _ hslab_pos
    omega
  have hN_fit : N ≤ Usize.max := hl3 ▸ Slice.length_ineq ext'
  let ext_slab_list : List Std.Usize := ext'.val.set outer (mkUsize s.2 hs_cnt_fit)
  have hext_slab_len : ext_slab_list.length = N := by simp [ext_slab_list, hl3]
  let ext_slab : Slice Std.Usize := mkSlice ext_slab_list (by rw [hext_slab_len]; exact hN_fit)
  have hext_slab_vals : ∀ p < N, (vals ext_slab)[p]! = if p = outer then s.2 else (vals ext')[p]! := by
    intro p hp
    simp only [ext_slab, mkSlice_val, ext_slab_list, vals, List.getElem!_eq_getElem?_getD,
      List.getElem?_map, List.getElem?_set]
    by_cases hpo : p = outer
    · subst hpo
      have hol : outer < ext'.val.length := by rw [show ext'.val.length = N from hl3]; omega
      simp [hol]
    · simp [hpo, Ne.symm hpo]
  let counter : Slice Std.Usize := mkSlice (List.replicate N 0#usize) (by simp [hN_fit])
  let src_l : List T := (srcBuf.drop (s.1 * F[outer]!.srcStride)).take
    (Ls.localLen - s.1 * F[outer]!.srcStride)
  have hsrc_l_len : src_l.length = Ls.localLen - s.1 * F[outer]!.srcStride := by
    simp only [src_l, List.length_take, List.length_drop]; omega
  let src_s : Slice T := mkSlice src_l (by rw [hsrc_l_len]; omega)
  have hdst_slab_fit : s.2 * F[outer]!.dstStride ≤ Ls.localLen := by
    rw [← hprod_split]; exact Nat.mul_le_mul_right _ (by omega)
  let dst_l : List T := List.replicate (s.2 * F[outer]!.dstStride) (f 0)
  let dst_s : Slice T := mkSlice dst_l (by
    rw [List.length_replicate]; exact le_trans hdst_slab_fit hmax)
  -- Characterize `axesOf (vals ext_slab) (vals ss') (vals ds') 0 r` as `F_slab`.
  set F_slab : List FusedAxis := F.take outer ++ [{ F[outer]! with ext := s.2 }] with hFslab_def
  have hFslab_eq : axesOf (vals ext_slab) (vals ss') (vals ds') 0 r = F_slab := by
    apply List.ext_getElem
    · simp [axesOf, F_slab, List.length_take]; omega
    · intro k hk1 hk2
      simp only [axesOf, List.getElem_map, List.getElem_range', Nat.zero_add, Nat.one_mul]
      have hk_r : k < r := by simp [axesOf] at hk1; exact hk1
      have hk_F : k < F.length := by omega
      obtain ⟨he, hs, hd⟩ := hent k hk_F
      rw [hext_slab_vals k (by omega), he, hs, hd]
      by_cases hko : k = outer
      · subst hko
        have hlen_t : (F.take outer).length = outer := by rw [List.length_take]; omega
        simp only [ite_true, F_slab, List.getElem_append_right (by omega : (F.take outer).length ≤ outer),
          hlen_t, Nat.sub_self, List.getElem_singleton]
      · have hlt_o : k < (F.take outer).length := by rw [List.length_take]; omega
        simp only [ite_eq_right hko, F_slab, List.getElem_append_left hlt_o, List.getElem_take]
        rw [← getElem!_pos F k hk_F]
  have hFslab_shift : ∀ w ∈ fusedOffsetPairs F_slab,
      (s.1 * F[outer]!.srcStride + w.1, s.1 * F[outer]!.dstStride + w.2) ∈ fusedOffsetPairs F ∧
      w.2 < s.2 * F[outer]!.dstStride := by
    intro w hw
    rw [hFslab_def, fusedOffsetPairs_append, fusedOffsetPairs_singleton, List.mem_flatMap] at hw
    obtain ⟨p, hp, hq⟩ := hw
    rw [List.mem_map] at hp
    obtain ⟨c, hc, rfl⟩ := hp
    rw [List.mem_range] at hc
    dsimp only at hc
    rw [List.mem_map] at hq
    obtain ⟨q, hq_mem, rfl⟩ := hq
    have hq_lt : q.2 < F[outer]!.dstStride := by
      rw [hslab_eq]
      apply fop_dst_lt_prod (F.take outer) _ q hq_mem
      intro k hk
      have hk_o : k < outer := by rw [List.length_take] at hk; omega
      have h1 := hFds k (by rw [← hFdef]; omega)
      simp only [← hFdef, List.getElem!_eq_getElem?_getD, List.getElem?_take_of_lt hk_o,
        List.take_take, Nat.min_eq_left (le_of_lt hk_o)] at h1 ⊢
      exact h1
    refine ⟨?_, ?_⟩
    · rw [hF_split, fusedOffsetPairs_append, fusedOffsetPairs_singleton, List.mem_flatMap]
      refine ⟨((s.1 + c) * F[outer]!.srcStride, (s.1 + c) * F[outer]!.dstStride),
        List.mem_map.mpr ⟨s.1 + c, List.mem_range.mpr (by omega), rfl⟩,
        List.mem_map.mpr ⟨q, hq_mem, ?_⟩⟩
      ext <;> dsimp only <;> rw [← hF_split] <;> ring
    · dsimp only
      have : (c + 1) * F[outer]!.dstStride ≤ s.2 * F[outer]!.dstStride :=
        Nat.mul_le_mul_right _ (Nat.succ_le_of_lt hc)
      rw [Nat.add_mul, Nat.one_mul] at this
      omega
  obtain ⟨hd0, unit, hsomeU, hu_lt, hsu⟩ := hpos0 (by omega)
  have hunit_ne0 : (vals ss')[0]! ≠ 1 → 1 ≤ unit.val := by
    intro hne; by_contra h; rw [show unit.val = 0 by omega] at hsu; exact hne hsu
  have hext_slab_pos : ∀ p < r, 1 ≤ (vals ext_slab)[p]! := by
    intro p hp
    rw [hext_slab_vals p (by omega)]
    split_ifs with hpo
    · exact hs_pos
    · rw [(hent p (by omega)).1]
      have hpF : p < F.length := by omega
      have hgt := hFext (F[p]'hpF) (by rw [← hFdef]; exact List.getElem_mem hpF)
      rw [getElem!_pos F p hpF]; omega
  have hunit_prod : (vals ss')[0]! ≠ 1 →
      1 ≤ unit.val ∧ unit.val < r ∧ (vals ext_slab)[unit.val]! * (vals ext_slab)[0]! ≤ Usize.max := by
    intro hne
    have hu1 := hunit_ne0 hne
    refine ⟨hu1, hu_lt, ?_⟩
    have h0_eq : (vals ext_slab)[0]! = F[0]!.ext := by
      rw [hext_slab_vals 0 (by omega), ite_eq_right (by omega), (hent 0 (by omega)).1]
    have hu_le : (vals ext_slab)[unit.val]! ≤ F[unit.val]!.ext := by
      rw [hext_slab_vals unit.val (by omega)]
      split_ifs with hpo
      · rw [hpo]; omega
      · rw [(hent unit.val (by omega)).1]
    have hprod := ext_mul_le_prod F hFext unit.val hu1 (by omega)
    rw [fuseAxes_prod Ls Ld hbox hpos] at hprod
    rw [h0_eq]
    have := Nat.mul_le_mul_right F[0]!.ext hu_le
    omega
  have hblk_mem : ∀ w, w ∈ blockWrites (vals ext_slab) (vals ss') (vals ds') r unit.val 0 ↔
      w ∈ fusedOffsetPairs F_slab := by
    intro w
    unfold blockWrites
    by_cases hs0 : (vals ss')[0]! = 1
    · rw [ite_eq_left hs0, runs_trace_eq _ _ _ r 0 h2 hs0 hd0, hFslab_eq]
      simp [shiftPairs]
    · rw [ite_eq_right hs0, tiles_trace_mem _ _ _ r unit.val 0 (hunit_ne0 hs0) hu_lt hsu hd0, hFslab_eq]
      simp [shiftPairs]
  have hbR : (vals ss')[0]! = 1 →
      ∀ p ∈ fusedOffsetPairs (odoAxes (vals ext_slab) (vals ss') (vals ds') 1 1 (r - 1)),
        ∀ c < (vals ext_slab)[1]!, ∀ k < (vals ext_slab)[0]!,
          0 + p.1 + c * (vals ss')[1]! + k < src_s.length ∧
            0 + p.2 + c * (vals ds')[1]! + k < dst_s.length := by
    intro hs0 p hp c hc k hk
    have hm : (0 + p.1 + c * (vals ss')[1]! + k, 0 + p.2 + c * (vals ds')[1]! + k) ∈
        blockWrites (vals ext_slab) (vals ss') (vals ds') r unit.val 0 := by
      unfold blockWrites; rw [ite_eq_left hs0]
      simp only [List.mem_flatMap, runsAt, runWrites, List.mem_map, List.mem_range]
      exact ⟨p, hp, c, hc, k, hk, rfl⟩
    obtain ⟨hmemF, hwd⟩ := hFslab_shift _ ((hblk_mem _).mp hm)
    have hws := (fop_fuse_mem Ls Ld hbox hpos _ hmemF).2.1
    have hlen_src : src_s.length = Ls.localLen - s.1 * F[outer]!.srcStride := by
      simp [src_s, hsrc_l_len]
    have hlen_dst : dst_s.length = s.2 * F[outer]!.dstStride := by
      simp [dst_s, dst_l]
    dsimp only at hws hwd
    omega
  have hbT : (vals ss')[0]! ≠ 1 →
      ∀ p ∈ fusedOffsetPairs (odoAxes (vals ext_slab) (vals ss') (vals ds') unit.val 1 (r - 1)),
        ∀ rr < (vals ext_slab)[unit.val]!, ∀ c < (vals ext_slab)[0]!,
          0 + p.1 + rr + c * (vals ss')[0]! < src_s.length ∧
            0 + p.2 + rr * (vals ds')[unit.val]! + c < dst_s.length := by
    intro hs0 p hp rr hrr c hc
    have hm : (0 + p.1 + rr + c * (vals ss')[0]!, 0 + p.2 + rr * (vals ds')[unit.val]! + c) ∈
        blockWrites (vals ext_slab) (vals ss') (vals ds') r unit.val 0 := by
      unfold blockWrites; rw [ite_eq_right hs0]
      simp only [List.mem_flatMap, tilesAt, tileWrites, List.mem_map]
      exact ⟨p, hp, (rr, c),
        (PencilSpec.Algorithm.Array.RegionWalk.Oblivious.obliviousVisit_mem_iff _ _ _ _ _ _).2
          ⟨Nat.zero_le _, by simpa using hrr, Nat.zero_le _, by simpa using hc⟩,
        by simp [PencilSpec.Algorithm.Array.RegionWalk.Oblivious.strided2dOffsets]⟩
    obtain ⟨hmemF, hwd⟩ := hFslab_shift _ ((hblk_mem _).mp hm)
    have hws := (fop_fuse_mem Ls Ld hbox hpos _ hmemF).2.1
    have hlen_src : src_s.length = Ls.localLen - s.1 * F[outer]!.srcStride := by
      simp [src_s, hsrc_l_len]
    have hlen_dst : dst_s.length = s.2 * F[outer]!.dstStride := by
      simp [dst_s, dst_l]
    dsimp only at hws hwd
    omega
  obtain ⟨⟨counter', dst_s'⟩, hcall, hdst_w, -, -, -⟩ := wp_spec_to_exists
    (fused_copy_block_spec (inst := inst) hclone summary.rank unit ext_slab ss' ds' counter src_s
      dst_s 0#usize h2 (by simp [ext_slab, hext_slab_len]; omega)
      (by rw [hl4]; omega) (by rw [hl5]; omega)
      (by simp [counter]; omega)
      (fun p hp => by
        have hp' : p < N := by simpa [counter] using hp
        simp [counter, vals, hp'])
      hext_slab_pos hunit_prod hbR hbT)
  -- Apply `hslabs` at `y = slot - s.1 * F[outer]!.dstStride`!
  let y := slot - s.1 * F[outer]!.dstStride
  have hslot_ge : s.1 * F[outer]!.dstStride ≤ slot := by
    have hdiv := Nat.div_add_mod slot F[outer]!.dstStride
    have h1 := Nat.mul_le_mul_right F[outer]!.dstStride hs_lo
    rw [Nat.mul_comm F[outer]!.dstStride (slot / F[outer]!.dstStride)] at hdiv
    omega
  have hy_lt : y < s.2 * F[outer]!.dstStride := by
    have hdiv := Nat.div_add_mod slot F[outer]!.dstStride
    have hmod := Nat.mod_lt slot hslab_pos
    have h2' := Nat.mul_le_mul_right F[outer]!.dstStride (Nat.succ_le_of_lt hs_hi)
    rw [Nat.succ_mul, Nat.add_mul] at h2'
    rw [Nat.mul_comm F[outer]!.dstStride (slot / F[outer]!.dstStride)] at hdiv
    omega
  have hslot_eq : s.1 * F[outer]!.dstStride + y = slot := by omega
  have hglue := hslabs s hs_mem ext_slab counter
    (by simp [ext_slab, hext_slab_len]) hext_slab_vals
    (by simp [counter])
    (fun p hp => by
      have hp' : p < N := by simpa [counter] using hp
      simp [counter, vals, hp'])
    src_s dst_s
    (by simp [src_s, hsrc_l_len, hS_outer])
    (by simp [dst_s, dst_l, hD_outer])
    (fun i hi => by
      rw [hS_outer] at hi
      simp only [src_s, mkSlice_val, src_l, List.getElem?_take_of_lt hi, List.getElem?_drop, hS_outer])
    counter' dst_s' (by rw [hsomeU]; exact hcall) y (by rwa [hD_outer])
  rw [hD_outer, hslot_eq] at hglue
  rw [hglue, hdst_w]
  -- Evaluate `writeAll` at `y`: every write in `blockWrites` maps `w.2` to `f (srcOf Ls Ld (s.1 * D_out + w.2))`!
  have hsrc_get : ∀ w ∈ blockWrites (vals ext_slab) (vals ss') (vals ds') r unit.val 0,
      src_s.val[w.1]? = some (f (srcOf Ls Ld (s.1 * F[outer]!.dstStride + w.2))) ∧
        w.1 < src_s.val.length := by
    intro w hw
    obtain ⟨hmemF, -⟩ := hFslab_shift w ((hblk_mem w).mp hw)
    obtain ⟨-, hws_lt, hsrcOf⟩ := fop_fuse_mem Ls Ld hbox hpos _ hmemF
    simp only at hws_lt hsrcOf
    have hw1_lt : w.1 < Ls.localLen - s.1 * F[outer]!.srcStride := by omega
    refine ⟨?_, by simp only [src_s, mkSlice_val, hsrc_l_len]; exact hw1_lt⟩
    simp only [src_s, mkSlice_val, src_l, List.getElem?_take_of_lt hw1_lt, List.getElem?_drop]
    rw [hf _ hws_lt, hsrcOf]
  have hzero : (0#usize : Std.Usize).val = 0 := rfl
  rw [hzero]
  rw [writeAll_getElem?_opt
    (fun x => some (f (srcOf Ls Ld (s.1 * F[outer]!.dstStride + x)))) _ _ _ hsrc_get y]
  -- Show `y` is covered by `blockWrites`!
  have hy_cov : y ∈ (blockWrites (vals ext_slab) (vals ss') (vals ds') r unit.val 0).map Prod.snd := by
    have hcovF := fop_fuse_cover Ls Ld hbox hpos slot hslot_lt
    rw [← hFdef, hF_split, fusedOffsetPairs_append, fusedOffsetPairs_singleton, List.mem_flatMap] at hcovF
    obtain ⟨p, hp, hq⟩ := hcovF
    rw [List.mem_map] at hp
    obtain ⟨c, hc, rfl⟩ := hp
    rw [List.mem_range] at hc
    rw [List.mem_map] at hq
    obtain ⟨q, hq_mem, hpair⟩ := hq
    have hq_lt : q.2 < F[outer]!.dstStride := by
      rw [hslab_eq]
      apply fop_dst_lt_prod (F.take outer) _ q hq_mem
      intro k hk
      have hk_o : k < outer := by rw [List.length_take] at hk; omega
      have h1 := hFds k (by rw [← hFdef]; omega)
      simp only [← hFdef, List.getElem!_eq_getElem?_getD, List.getElem?_take_of_lt hk_o,
        List.take_take, Nat.min_eq_left (le_of_lt hk_o)] at h1 ⊢
      exact h1
    have hpair_d : c * F[outer]!.dstStride + q.2 = slot := congrArg Prod.snd hpair
    have hc_eq : c = slot / F[outer]!.dstStride := by
      rw [← hpair_d, Nat.mul_comm, Nat.mul_add_div hslab_pos, Nat.div_eq_of_lt hq_lt, Nat.add_zero]
    have hsub_lt : c - s.1 < s.2 := by omega
    have hw_in : ((c - s.1) * F[outer]!.srcStride + q.1, y) ∈ fusedOffsetPairs F_slab := by
      rw [hFslab_def, fusedOffsetPairs_append, fusedOffsetPairs_singleton, List.mem_flatMap]
      refine ⟨((c - s.1) * F[outer]!.srcStride, (c - s.1) * F[outer]!.dstStride),
        List.mem_map.mpr ⟨c - s.1, List.mem_range.mpr hsub_lt, rfl⟩,
        List.mem_map.mpr ⟨q, hq_mem, ?_⟩⟩
      ext
      · rfl
      · dsimp only
        have hc_ge : s.1 ≤ c := by omega
        have : (c - s.1) * F[outer]!.dstStride + s.1 * F[outer]!.dstStride =
            c * F[outer]!.dstStride := by rw [← Nat.add_mul, Nat.sub_add_cancel hc_ge]
        omega
    exact List.mem_map.mpr ⟨_, (hblk_mem _).mpr hw_in, rfl⟩
  rw [ite_eq_left ⟨hy_cov, by simp [dst_s, dst_l]; simpa using hy_lt⟩, hslot_eq]
  -- Finally relate `f (srcOf Ls Ld slot)` to `localTransposeAt Ls Ld hbox 1 f ⟨slot, hlt⟩`.
  congr 1
  have hextD : ∀ a, 0 < Ld.ext a := fun a => hbox.ext_eq a ▸ Layout.ext_pos Ls hpos a
  obtain ⟨g, hgD, hoff⟩ := Layout.off_exists Ld hextD slot (by rwa [← hLL])
  have hg : Ls.inBox g := (hbox.inBox_iff g).mpr hgD
  have hval := localTranspose_value Ls Ld hbox 1 f g 0 hg Nat.one_pos
    (by rw [Nat.zero_mul, Nat.zero_add, hoff]; exact hlt)
  have hfin : (⟨slot, hlt⟩ : Fin (Ld.localLen * 1)) =
      ⟨0 * Ld.localLen + Ld.off g, by rw [Nat.zero_mul, Nat.zero_add, hoff]; exact hlt⟩ :=
    Fin.ext (by simp [hoff])
  rw [hfin, hval, Nat.zero_mul, Nat.zero_add, ← hoff, srcOf_off Ls Ld hbox g hg]

end PencilSpec.Impl.Fft.FftRoute.MoveLocal
